//! V7 Track A synergy sidecar loader, dynamic `feat4.1` graph & scalar builder, E0 verifier, and combo miner.

use std::collections::BTreeMap;

use tcg_core::CardDefId;

use crate::{riftbound::feat4::Symbol, v4::UniversalWorldIr};

pub mod combo_miner;
pub mod dfs;
pub mod dynamic;
pub mod e0_verifier;
pub mod pool;
pub mod sidecar;

pub use sidecar::{LoadedSynergySidecar, syn_bits};

/// Populate `world.syn_bitmask_u16` and `world.syn_entity_scalars` in-place using pure public state.
///
/// Never touches `Session`/`Duel`, never invokes `PublicSanitizedSandbox`, and strictly preserves
/// hidden-zone privacy (`is_face_down_hidden`, opponent hand, unknown deck order, and closed-list
/// opponent deck inventory all produce zero edges and zero scalar contributions).
pub fn populate_world_synergy(
    world: &mut UniversalWorldIr,
    sidecar: &LoadedSynergySidecar,
    rune_mask: &[bool],
    own_main_counts: Option<&BTreeMap<CardDefId, u16>>,
    legal_paths: Option<&[Vec<Symbol>]>,
) {
    let ctx = dynamic::FrameSynergyContext::from_world(world, sidecar, rune_mask);
    let bitmask = dynamic::build_dynamic_syn_bitmask(&ctx, sidecar, legal_paths);
    let own_rem = pool::OwnDeckRemaining::from_world(world, own_main_counts);
    let mut scalars = vec![[0.0f32; 5]; ctx.num_tokens];
    pool::compute_pool_scalars(&ctx, world, sidecar, &own_rem, &mut scalars);
    dfs::compute_dfs_scalars(&ctx, world, sidecar, &own_rem, &mut scalars);
    world.syn_bitmask_u16 = Some(bitmask);
    world.syn_entity_scalars = Some(scalars);
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::{
        e0_verifier::{
            AllowedIntentEvents, evaluate_spot_checks, finalize_mined_dataset,
            load_pack_and_decks_recursive, run_e0_cohort_parallel,
        },
        sidecar::{LoadedSynergySidecar, syn_bits},
    };

    fn workspace_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .expect("workspace root")
            .to_path_buf()
    }

    #[test]
    fn exported_sidecars_pass_all_spot_checks_and_mini_e0_causal_recall() {
        let root = workspace_root();
        let v6_sidecar_path =
            root.join("target/v7-1a/riftbound_v136_tournament-validation.synergy.bin");
        let b10_sidecar_path =
            root.join("target/v7-1a/riftbound_v136_cards-batch10-953.synergy.bin");
        let Some((v6_pack_path, tour_decks_dir)) = crate::tests::real_pack_and_decks() else {
            return;
        };
        if !v6_sidecar_path.exists() {
            return;
        }

        let (v6_pack, tour_decks) =
            load_pack_and_decks_recursive(&v6_pack_path, &tour_decks_dir).expect("load V6");
        assert_eq!(tour_decks.len(), 36);
        let v6_sidecar = LoadedSynergySidecar::load_for_pack(&v6_sidecar_path, v6_pack)
            .expect("load V6 sidecar");

        // 1. Assert spot-checks on V6 production pack sidecar
        let spot_v6 =
            evaluate_spot_checks(v6_pack, &v6_sidecar, &tour_decks).expect("spot checks V6");
        assert!(
            spot_v6.adaptatron_answers_gears_count >= 50,
            "adaptatron must ANSWERS all playable gears, got {}",
            spot_v6.adaptatron_answers_gears_count
        );
        assert!(
            spot_v6
                .adaptatron_triggers_gear_dies_targets
                .contains(&"riftbound:bomb".to_owned())
                && spot_v6
                    .adaptatron_triggers_gear_dies_targets
                    .contains(&"riftbound:sprite-fountain".to_owned()),
            "adaptatron must TRIGGERS gear_dies listeners in V6: {:?}",
            spot_v6.adaptatron_triggers_gear_dies_targets
        );
        assert!(
            spot_v6
                .adaptatron_enables_buff_consumers_sample
                .contains(&"riftbound:call-to-glory".to_owned()),
            "adaptatron add_counters(buff) must ENABLES buff consumers: {:?}",
            spot_v6.adaptatron_enables_buff_consumers_sample
        );
        assert!(
            spot_v6.spells_triggering_abandoned_hall_count >= 150,
            "every playable spell must TRIGGERS abandoned-hall, got {}",
            spot_v6.spells_triggering_abandoned_hall_count
        );
        assert_eq!(
            spot_v6.abandoned_hall_spell_triggers_marked_specific, 0,
            "spell -> abandoned-hall must NOT be marked SPECIFIC"
        );
        assert!(
            spot_v6
                .abandoned_hall_triggers_might_threshold_targets
                .contains(&"riftbound:fiora-worthy".to_owned())
                && spot_v6
                    .abandoned_hall_triggers_might_threshold_targets
                    .contains(&"riftbound:grand-duelist".to_owned()),
            "abandoned-hall +1 might must TRIGGERS might_threshold_up listeners: {:?}",
            spot_v6.abandoned_hall_triggers_might_threshold_targets
        );

        // Non-degeneracy assertions on Manila Kennen & Budapest Master Yi deck graphs
        assert!(
            spot_v6.manila_kennen.constructive_density > 0.08
                && spot_v6.manila_kennen.constructive_density < 0.45,
            "manila-kennen constructive density must be sparse and non-degenerate: {}",
            spot_v6.manila_kennen.constructive_density
        );
        assert!(spot_v6.manila_kennen.specific_constructive_edges >= 10);
        assert!(
            spot_v6.budapest_master_yi.constructive_density > 0.05
                && spot_v6.budapest_master_yi.constructive_density < 0.35,
            "budapest-master-yi constructive density must be sparse and non-degenerate: {}",
            spot_v6.budapest_master_yi.constructive_density
        );
        assert!(spot_v6.budapest_master_yi.specific_constructive_edges >= 8);

        // If Batch 10 sidecar & pack are also present, verify `battlefield-armorer` (`gear_dies`) too!
        let b10_pack_path = std::env::var_os("TCG_B10_PACK_PATH")
            .map(PathBuf::from)
            .or_else(|| {
                v6_pack_path.parent().and_then(|p| p.parent()).map(|packs| {
                    packs.join(
                        "v136-candidate/riftbound_2026-11-29_standard_v136_cards-batch10-953.tcgpak",
                    )
                })
            });
        if let Some(b10_path) = b10_pack_path
            && b10_path.exists()
            && b10_sidecar_path.exists()
        {
            let (b10_pack, _) =
                load_pack_and_decks_recursive(&b10_path, &tour_decks_dir).expect("load Batch 10");
            let b10_sidecar = LoadedSynergySidecar::load_for_pack(&b10_sidecar_path, b10_pack)
                .expect("load Batch 10 sidecar");
            let spot_b10 = evaluate_spot_checks(b10_pack, &b10_sidecar, &tour_decks)
                .expect("spot checks Batch 10");
            assert!(
                spot_b10
                    .adaptatron_triggers_gear_dies_targets
                    .contains(&"riftbound:battlefield-armorer".to_owned())
                    && spot_b10
                        .adaptatron_triggers_gear_dies_targets
                        .contains(&"riftbound:gravity-field".to_owned()),
                "Batch 10 adaptatron must TRIGGERS battlefield-armorer & gravity-field via gear_dies: {:?}",
                spot_b10.adaptatron_triggers_gear_dies_targets
            );
        }

        // 2. Mini 64-game deterministic E0 recall + replay smoke test
        let allowed_ie = AllowedIntentEvents::from_yaml_path(
            &root.join("rulesets/riftbound/intent-events.yaml"),
        )
        .expect("load intent-events.yaml");
        let (report, qualifying, mined, _) = run_e0_cohort_parallel(
            "unit_test_64",
            64,
            20261217,
            v6_pack,
            &tour_decks,
            &v6_sidecar,
            &allowed_ie,
        );
        assert_eq!(
            report.out_of_table_intent_event_count, 0,
            "out-of-table intent->event pairs: {:?}",
            report.out_of_table_intent_events
        );
        for rel in ["TRIGGERS", "ANSWERS", "MODIFIES"] {
            let r = &report.relations[rel];
            assert_eq!(
                r.missed_unique_card_pairs, 0,
                "missed {rel} edges: {:?}",
                report.missed_edge_samples
            );
        }
        let ds = finalize_mined_dataset(
            "tournament_36",
            "test_combo",
            v6_pack,
            &tour_decks,
            64,
            qualifying,
            mined,
            16,
            16,
        )
        .expect("mined combo replay check");
        assert_eq!(ds.replay_self_check_passed, ds.replay_self_check_sampled);
    }

    fn build_synthetic_sidecar_bytes(
        raw_sha256: [u8; 32],
        card_ids: Vec<String>,
        matrix: &[u16],
    ) -> Vec<u8> {
        use super::sidecar::{
            SYNERGY_SIDECAR_MAGIC, SYNERGY_SIDECAR_VERSION, SynergySidecarMeta, hex_lower,
        };
        let n = card_ids.len();
        assert_eq!(matrix.len(), n * n);
        let meta = SynergySidecarMeta {
            game_id: "riftbound".to_owned(),
            pack_sha256: hex_lower(&raw_sha256),
            card_count: n as u32,
            card_ids,
            suppressed_rules_mask: vec![0; n],
            has_escape_hatch: vec![false; n],
        };
        let meta_json = serde_json::to_vec(&meta).expect("serialize meta");
        let mut out = Vec::with_capacity(52 + meta_json.len() + matrix.len() * 2);
        out.extend_from_slice(SYNERGY_SIDECAR_MAGIC);
        out.extend_from_slice(&SYNERGY_SIDECAR_VERSION.to_le_bytes());
        out.extend_from_slice(&raw_sha256);
        out.extend_from_slice(&(n as u32).to_le_bytes());
        out.extend_from_slice(&(meta_json.len() as u32).to_le_bytes());
        out.extend_from_slice(&meta_json);
        for &cell in matrix {
            out.extend_from_slice(&cell.to_le_bytes());
        }
        out
    }

    #[test]
    fn sidecar_same_seat_queries_permutation_invariants_and_pack_sha_rejection() {
        use super::sidecar::syn_bits;
        use tcg_core::CardDefId;

        let n = 6usize;
        let ids: Vec<String> = (0..n).map(|i| format!("riftbound:card-{i}")).collect();
        let mut mat = vec![0u16; n * n];
        // Card 1 -> Card 0 (`TRIGGERS_FWD | SPECIFIC | LOOP`); transpose cell (0, 1) holds `TRIGGERS_REV`.
        mat[n] = syn_bits::TRIGGERS_FWD | syn_bits::SPECIFIC | syn_bits::LOOP;
        mat[1] = syn_bits::TRIGGERS_REV;
        // Mixed cell test: (2 -> 3) has non-specific ENABLES_FWD, while (3 -> 2) has SPECIFICANSWERS_FWD only.
        // Ensure `is_specific_same_seat_synergy(2, 3)` does NOT misread ANSWERS SPECIFIC from (3 -> 2).
        mat[2 * n + 3] = syn_bits::ENABLES_FWD | syn_bits::ANSWERS_REV;
        mat[3 * n + 2] = syn_bits::ENABLES_REV | syn_bits::ANSWERS_FWD | syn_bits::SPECIFIC;

        let raw_sha = [0x42u8; 32];
        let bytes = build_synthetic_sidecar_bytes(raw_sha, ids, &mat);
        let sidecar = LoadedSynergySidecar::from_bytes(&bytes).expect("parse synthetic sidecar");

        // Bidirectional same-seat query must catch engine-first (0 -> 1 has only TRIGGERS_REV).
        assert!(sidecar.is_same_seat_synergy(CardDefId(0), CardDefId(1)));
        assert!(sidecar.is_specific_same_seat_synergy(CardDefId(0), CardDefId(1)));
        assert!(sidecar.is_same_seat_loop(CardDefId(0), CardDefId(1)));
        assert!(sidecar.is_specific_same_seat_synergy(CardDefId(1), CardDefId(0)));

        // Mixed-direction non-bleed assertion:
        assert!(sidecar.is_same_seat_synergy(CardDefId(2), CardDefId(3)));
        assert!(!sidecar.is_specific_same_seat_synergy(CardDefId(2), CardDefId(3)));
        assert!(sidecar.answers(CardDefId(3), CardDefId(2)));
        assert!(sidecar.is_specific_answer(CardDefId(3), CardDefId(2)));
        assert!(!sidecar.is_specific_answer(CardDefId(2), CardDefId(3)));

        // Deterministic permutation invariants (`G' = \pi(G)`):
        let perm_a1 = sidecar.with_permuted_cards(20261218);
        let perm_a2 = sidecar.with_permuted_cards(20261218);
        let perm_b = sidecar.with_permuted_cards(20261219);
        assert_eq!(
            perm_a1.matrix, perm_a2.matrix,
            "same seed must be bit-exact"
        );
        assert_ne!(
            perm_a1.matrix, sidecar.matrix,
            "permutation must be non-identity"
        );
        assert_ne!(
            perm_a1.matrix, perm_b.matrix,
            "distinct seeds must permute differently"
        );
        assert_eq!(
            sidecar.compute_static_summary(),
            perm_a1.compute_static_summary(),
            "graph isomorphism must preserve all edge counts, densities, SPECIFIC ratios, and LOOP counts"
        );

        // Wrong pack SHA-256 rejection test against real pack if present:
        if let Some((v6_pack_path, tour_decks_dir)) = crate::tests::real_pack_and_decks() {
            let (v6_pack, _) =
                load_pack_and_decks_recursive(&v6_pack_path, &tour_decks_dir).expect("load V6");
            let mut wrong_sha = v6_pack.sha256;
            wrong_sha[0] ^= 0xFF;
            let bad_bytes = build_synthetic_sidecar_bytes(
                wrong_sha,
                v6_pack.card_ids.clone(),
                &vec![0u16; v6_pack.card_ids.len() * v6_pack.card_ids.len()],
            );
            let tmp_path = std::env::temp_dir()
                .join(format!("v7_1a2_bad_sha_{}.synergy.bin", std::process::id()));
            std::fs::write(&tmp_path, &bad_bytes).expect("write temp bad sidecar");
            let err = LoadedSynergySidecar::load_for_pack(&tmp_path, v6_pack)
                .expect_err("wrong pack_sha256 must be rejected");
            assert!(
                err.contains("pack_sha256 mismatch"),
                "unexpected error: {err}"
            );
            let err_cached = LoadedSynergySidecar::load_cached_for_pack(&tmp_path, v6_pack, None)
                .expect_err("cached loader must also reject wrong pack_sha256");
            assert!(
                err_cached.contains("pack_sha256 mismatch"),
                "unexpected cached error: {err_cached}"
            );
            let bad_sidecar =
                std::sync::Arc::new(LoadedSynergySidecar::from_bytes(&bad_bytes).unwrap());
            let pool_err = crate::riftbound::feat4::env::EnvPool::new(
                &v6_pack_path,
                &tour_decks_dir,
                1,
                crate::v4::OppDecklistVisibility::KnownToViewer,
            )
            .unwrap()
            .with_synergy(bad_sidecar)
            .err()
            .expect("EnvPool::with_synergy must reject wrong pack_sha256");
            assert!(pool_err.contains("pack_sha256 mismatch"), "{pool_err}");
            let _ = std::fs::remove_file(&tmp_path);
        }
    }

    #[test]
    fn dynamic_now_bit_privacy_redaction_pool_and_dfs_on_synthetic_world() {
        use std::collections::BTreeMap;

        use tcg_core::CardDefId;

        use crate::{
            riftbound::feat4::Symbol,
            v4::{
                EntityRole, EntityTokenVec, FEAT_ABI_VERSION, GlobalStateVec,
                OppDecklistVisibility, PlayerHeaderVec, RelBitmaskMatrix, Relation,
                RequestEntityKey, TokenKind, UniversalWorldIr, Verb, WorldToken, WorldTokenHeader,
                ZoneTopology,
            },
        };

        // 5 card defs:
        // 0: spell in own hand (cost 2), TRIGGERS -> 1 (battlefield), ANSWERS -> 3 (opp unit)
        // 1: battlefield on board, TRIGGERS -> 2 (own unit on board)
        // 2: own unit on board, LOOP + ENABLES <-> 4 (card in own remaining deck)
        // 3: opp unit on board, ANSWERS -> 2 (threatens own unit 2)
        // 4: combo card in own remaining deck (2 copies left), ANSWERS -> 2 in opp open deck
        let n_cards = 5usize;
        let ids: Vec<String> = (0..n_cards).map(|i| format!("riftbound:c-{i}")).collect();
        let mut mat = vec![0u16; n_cards * n_cards];
        let set_pair = |m: &mut [u16], a: usize, b: usize, fwd: u16, rev: u16, flags: u16| {
            m[a * n_cards + b] |= fwd | flags;
            m[b * n_cards + a] |= rev | flags;
        };
        set_pair(
            &mut mat,
            0,
            1,
            syn_bits::TRIGGERS_FWD,
            syn_bits::TRIGGERS_REV,
            0,
        );
        set_pair(
            &mut mat,
            0,
            3,
            syn_bits::ANSWERS_FWD,
            syn_bits::ANSWERS_REV,
            syn_bits::SPECIFIC,
        );
        set_pair(
            &mut mat,
            1,
            2,
            syn_bits::TRIGGERS_FWD,
            syn_bits::TRIGGERS_REV,
            syn_bits::SPECIFIC,
        );
        set_pair(
            &mut mat,
            2,
            4,
            syn_bits::ENABLES_FWD,
            syn_bits::ENABLES_REV,
            syn_bits::SPECIFIC | syn_bits::LOOP,
        );
        set_pair(
            &mut mat,
            3,
            2,
            syn_bits::ANSWERS_FWD,
            syn_bits::ANSWERS_REV,
            0,
        );
        set_pair(
            &mut mat,
            4,
            2,
            syn_bits::ANSWERS_FWD,
            syn_bits::ANSWERS_REV,
            0,
        );

        let sidecar =
            LoadedSynergySidecar::from_bytes(&build_synthetic_sidecar_bytes([0x11; 32], ids, &mat))
                .unwrap();
        let rune_mask = vec![false; n_cards];

        let mk_tok = |kind: TokenKind,
                      role: EntityRole,
                      def: Option<u32>,
                      is_own: bool,
                      hidden: bool|
         -> WorldToken {
            let entity = EntityTokenVec {
                is_own,
                is_face_down_hidden: hidden,
                ..Default::default()
            };
            WorldToken {
                header: WorldTokenHeader {
                    kind,
                    role,
                    topology: ZoneTopology::UnorderedSet,
                    local_position: 0,
                    definition: def,
                },
                entity,
                event: None,
            }
        };

        // Tokens:
        // 0: GameState, 1: OwnPlayer, 2: OppPlayer
        // 3: OwnHand zone, 4: OppHand zone, 5: Battlefield (def 1, neutral)
        // 6: Own spell in hand (def 0, quote cost 2, prompt source)
        // 7: Own unit on board (def 2)
        // 8: Opp unit on board (def 3)
        // 9: Concealed face-down token (def 0 leaked in raw field -> MUST be 100% zeroed!)
        // 10: Revealed opp hand token (def 3 in OppHand -> MUST be 100% zeroed!)
        let mut tokens = vec![
            mk_tok(
                TokenKind::GameState,
                EntityRole::Container,
                None,
                false,
                false,
            ),
            mk_tok(TokenKind::Player, EntityRole::Container, None, true, false),
            mk_tok(TokenKind::Player, EntityRole::Container, None, false, false),
            mk_tok(TokenKind::Hand, EntityRole::Container, None, true, false),
            mk_tok(TokenKind::Hand, EntityRole::Container, None, false, false),
            mk_tok(
                TokenKind::Battlefield,
                EntityRole::Battlefield,
                Some(1),
                false,
                false,
            ),
            mk_tok(TokenKind::Card, EntityRole::Spell, Some(0), true, false),
            mk_tok(TokenKind::Card, EntityRole::Unit, Some(2), true, false),
            mk_tok(TokenKind::Card, EntityRole::Unit, Some(3), false, false),
            mk_tok(TokenKind::Card, EntityRole::Unit, Some(0), false, true),
            mk_tok(TokenKind::Card, EntityRole::Unit, Some(3), false, false),
        ];
        tokens[6].entity.quotes.push((2, 0));
        tokens[6].entity.is_prompt_source = true;

        let n = tokens.len();
        let mut relations = RelBitmaskMatrix::new(n);
        relations.add(6, 3, Relation::InZone); // own spell in own hand
        relations.add(7, 5, Relation::InZone); // own unit on battlefield
        relations.add(8, 5, Relation::InZone); // opp unit on battlefield
        relations.add(9, 5, Relation::InZone); // concealed on battlefield
        relations.add(10, 4, Relation::InZone); // opp card in opp hand

        let p0 = PlayerHeaderVec {
            is_own: true,
            available_resources: 2,
            deck_left: 10,
            ..Default::default()
        };
        let p1 = PlayerHeaderVec {
            is_own: false,
            deck_left: 10,
            ..Default::default()
        };

        let mut world = UniversalWorldIr {
            abi: FEAT_ABI_VERSION,
            viewer: 0,
            request: 9,
            global: GlobalStateVec::default(),
            players: [p0, p1],
            tokens,
            relations,
            ordered_targets: vec![],
            decklist_visibility: OppDecklistVisibility::KnownToViewer,
            opp_pool: BTreeMap::from([(4, 3)]),
            own_pool: None,
            syn_bitmask_u16: None,
            syn_entity_scalars: None,
            known_deck_positions: vec![],
            revealed_faces: vec![],
            untrimmed_len: n,
        };
        let own_main = BTreeMap::from([
            (CardDefId(0), 1u16),
            (CardDefId(2), 1u16),
            (CardDefId(4), 2u16),
        ]);

        // 1. Pure `observe()` (`legal_paths = None`): NOW bit must be 0 everywhere.
        super::populate_world_synergy(&mut world, &sidecar, &rune_mask, Some(&own_main), None);
        world.validate().unwrap();
        let bits_no_paths = world.syn_bitmask_u16.as_ref().unwrap();
        assert!(
            bits_no_paths.iter().all(|&b| b & syn_bits::NOW == 0),
            "pure observe() without legal_paths must keep NOW == 0"
        );

        // 2. With legal target paths:
        //    - `[SelectTarget, Pointer(8), Stop]` via prompt_source=6 -> (6 -> 8) has ANSWERS_FWD -> NOW set!
        //    - `[Play, Pointer(6), Pointer(5), Stop]` -> (6 -> 5) has TRIGGERS_FWD -> NOW set!
        //    - `[SelectTarget, Pointer(7), Stop]` -> (6 -> 7) has NO static edge -> NOW stays 0!
        let ptr = |idx: usize| {
            Symbol::Pointer(RequestEntityKey {
                viewer: 0,
                request: 9,
                index: idx,
            })
        };
        let paths = vec![
            vec![
                Symbol::Verb(Verb::SelectTarget),
                ptr(8),
                Symbol::Verb(Verb::Stop),
            ],
            vec![
                Symbol::Verb(Verb::Play),
                ptr(6),
                ptr(5),
                Symbol::Verb(Verb::Stop),
            ],
            vec![
                Symbol::Verb(Verb::SelectTarget),
                ptr(7),
                Symbol::Verb(Verb::Stop),
            ],
        ];
        super::populate_world_synergy(
            &mut world,
            &sidecar,
            &rune_mask,
            Some(&own_main),
            Some(&paths),
        );
        world.validate().unwrap();
        let bits = world.syn_bitmask_u16.as_ref().unwrap();
        let sc = world.syn_entity_scalars.as_ref().unwrap();

        assert_ne!(
            bits[6 * n + 8] & syn_bits::NOW,
            0,
            "prompt target NOW must hit"
        );
        assert_ne!(
            bits[6 * n + 5] & syn_bits::NOW,
            0,
            "multi-ptr Play NOW must hit"
        );
        assert_eq!(
            bits[6 * n + 7] & syn_bits::NOW,
            0,
            "NOW must not fire without static edge"
        );

        // Concealed (9) and opponent hand (10) rows/cols & scalars must be strictly 0.
        for hidden_idx in [9usize, 10usize] {
            for k in 0..n {
                assert_eq!(bits[hidden_idx * n + k], 0);
                assert_eq!(bits[k * n + hidden_idx], 0);
            }
            assert_eq!(sc[hidden_idx], [0.0; 5]);
        }

        // Token 6 (spell cost 2 -> battlefield 5 cost 0 -> unit 7 cost 0): 2 hops => combo_depth = 0.50!
        assert!(
            (sc[6][3] - 0.50).abs() < 1e-6,
            "expected 2-hop combo_depth=0.5, got {}",
            sc[6][3]
        );
        // Token 7 (own unit def 2):
        // - partner_deck_mass: 2 copies of def 4 in 10-card own deck => 0.2
        // - exposure (open-list): 1 visible opp answer (tok 8, def 3) + 3/10 deck mass (def 4) => 1.3
        // - on_loop: LOOP edge with def 4 in own deck => 1.0
        assert!((sc[7][1] - 0.2).abs() < 1e-6, "got {}", sc[7][1]);
        assert!((sc[7][2] - 1.3).abs() < 1e-6, "got {}", sc[7][2]);
        assert_eq!(sc[7][4], 1.0);

        // Closed-list mode: opp_pool must be empty and contribute strictly 0.0 to exposure (1.0 only).
        world.decklist_visibility = OppDecklistVisibility::UnknownToViewer;
        world.opp_pool.clear();
        super::populate_world_synergy(
            &mut world,
            &sidecar,
            &rune_mask,
            Some(&own_main),
            Some(&paths),
        );
        let sc_closed = world.syn_entity_scalars.as_ref().unwrap();
        assert!(
            (sc_closed[7][2] - 1.0).abs() < 1e-6,
            "got {}",
            sc_closed[7][2]
        );
    }

    #[test]
    fn real_pack_feat41_off_parity_17_world_hidden_permutation_closed_swap_and_live_now_hits() {
        use crate::{
            common::schema::BridgeAction,
            riftbound::feat4::env::EnvPool,
            v4::{OppDecklistVisibility, pack::PackedWorldBatch},
        };

        let root = workspace_root();
        let v6_sidecar_path =
            root.join("target/v7-1a/riftbound_v136_tournament-validation.synergy.bin");
        let Some((v6_pack_path, tour_decks_dir)) = crate::tests::real_pack_and_decks() else {
            return;
        };
        if !v6_sidecar_path.exists() {
            return;
        }

        // 1. Off-mode vs compute_synergy=false exact parity & zero new buffer keys.
        let mut pool_off = EnvPool::new_with_payment(
            &v6_pack_path,
            &tour_decks_dir,
            17,
            OppDecklistVisibility::KnownToViewer,
            tcg_riftbound::resources::PaymentVersion::Auto,
        )
        .unwrap()
        .with_fold_equivalent_runes(true)
        .with_skip_forced(true)
        .with_privileged(true);

        let mut pool_on = EnvPool::new_with_payment(
            &v6_pack_path,
            &tour_decks_dir,
            17,
            OppDecklistVisibility::KnownToViewer,
            tcg_riftbound::resources::PaymentVersion::Auto,
        )
        .unwrap()
        .with_fold_equivalent_runes(true)
        .with_skip_forced(true)
        .with_privileged(true)
        .with_synergy_path(&v6_sidecar_path, None)
        .unwrap();

        let games: Vec<_> = (0..17)
            .map(|i| (i % 36, (i * 7 + 3) % 36, 20261218 + i as u64))
            .collect();
        pool_off.reset(&games).unwrap();
        pool_on.reset(&games).unwrap();
        pool_off
            .fold_forced_slots(&(0..17).collect::<Vec<_>>(), 64)
            .unwrap();
        pool_on
            .fold_forced_slots(&(0..17).collect::<Vec<_>>(), 64)
            .unwrap();

        let batch_off = pool_off
            .observe_and_legal_batch(&[0, 1, 2, 3], 4096)
            .unwrap();
        let batch_skip = pool_on
            .observe_and_legal_batch_with_options(&[0, 1, 2, 3], 4096, true, false)
            .unwrap();
        assert_eq!(batch_off.worlds, batch_skip.worlds);
        let packed_off = PackedWorldBatch::pack(&batch_off.worlds.iter().collect::<Vec<_>>())
            .unwrap()
            .into_buffers();
        assert_eq!(packed_off.len(), PackedWorldBatch::COLUMNS.len());

        // Advance slot 0 into mid-game while also checking live `NOW` hits across 4 active games.
        let mut saw_now_hit = false;
        let mut checked_17_world = false;
        for step in 0..24 {
            let active_slots: Vec<usize> = pool_on
                .active_actors()
                .unwrap()
                .slot_ids
                .into_iter()
                .take(4)
                .map(|s| s as usize)
                .collect();
            if active_slots.is_empty() {
                break;
            }
            let obs_batch = pool_on
                .observe_and_legal_batch(&active_slots, 4096)
                .unwrap();
            let pure_obs = pool_on
                .observe_for_slots(
                    &obs_batch
                        .model_slots
                        .iter()
                        .map(|&s| s as usize)
                        .collect::<Vec<_>>(),
                )
                .unwrap();
            for (w_legal, w_pure) in obs_batch.worlds.iter().zip(pure_obs.iter()) {
                w_legal.validate().unwrap();
                w_pure.validate().unwrap();
                let bits_legal = w_legal.syn_bitmask_u16.as_ref().unwrap();
                let bits_pure = w_pure.syn_bitmask_u16.as_ref().unwrap();
                assert!(bits_pure.iter().all(|&b| b & syn_bits::NOW == 0));
                if bits_legal.iter().any(|&b| b & syn_bits::NOW != 0) {
                    saw_now_hit = true;
                }
                // Any concealed face-down token must have zero row/col and zero scalars.
                let n = w_legal.tokens.len();
                let sc = w_legal.syn_entity_scalars.as_ref().unwrap();
                for (ti, tok) in w_legal.tokens.iter().enumerate() {
                    if tok.entity.is_face_down_hidden {
                        for k in 0..n {
                            assert_eq!(bits_legal[ti * n + k], 0);
                            assert_eq!(bits_legal[k * n + ti], 0);
                        }
                        assert_eq!(sc[ti], [0.0; 5]);
                    }
                }
            }

            if step == 12 && pool_on.winner(0).unwrap().is_none() && pool_on.root(0).is_ok() {
                let seeds: Vec<u64> = (1..=16).map(|k| 880_000 + k).collect();
                pool_on.diagnostic_worlds(0, &seeds).unwrap();
                let truth_0 = pool_on.privileged_cards(0, 3).unwrap();
                let truth_1 = pool_on.privileged_cards(1, 3).unwrap();
                assert_ne!(truth_0, truth_1, "hidden zones must genuinely differ");
                let all_17: Vec<usize> = (0..17).collect();
                let res_17 = pool_on.observe_and_legal_batch(&all_17, 4096).unwrap();
                if !res_17.worlds.is_empty() {
                    assert_eq!(res_17.worlds.len(), 17);
                    let ref_bits = res_17.worlds[0].syn_bitmask_u16.as_ref().unwrap();
                    let ref_sc: Vec<[u32; 5]> = res_17.worlds[0]
                        .syn_entity_scalars
                        .as_ref()
                        .unwrap()
                        .iter()
                        .map(|r| r.map(f32::to_bits))
                        .collect();
                    for w in &res_17.worlds[1..] {
                        assert_eq!(w.syn_bitmask_u16.as_ref().unwrap(), ref_bits);
                        let sc_bits: Vec<[u32; 5]> = w
                            .syn_entity_scalars
                            .as_ref()
                            .unwrap()
                            .iter()
                            .map(|r| r.map(f32::to_bits))
                            .collect();
                        assert_eq!(sc_bits, ref_sc);
                    }
                    checked_17_world = true;
                }
            }

            let acts = pool_on
                .tactical_actions_for_slots(&active_slots, 0.4, 0.0, false, false)
                .unwrap();
            let moves: Vec<_> = acts
                .into_iter()
                .map(|(s, w)| (s, crate::riftbound::feat4::env::from_wire(&w).unwrap()))
                .collect();
            let _ = pool_on.step_resilient_and_fold_forced(&moves, 64).unwrap();
        }
        assert!(saw_now_hit, "expected live NOW bit hit during V6 gameplay");
        assert!(
            checked_17_world,
            "expected 17-world hidden-zone permutation check to run"
        );

        // 3. Closed-list (`known_to_viewer = false`) opponent deck swap test: `exposure` diff == 0!
        let mut closed = EnvPool::new_with_payment(
            &v6_pack_path,
            &tour_decks_dir,
            2,
            OppDecklistVisibility::UnknownToViewer,
            tcg_riftbound::resources::PaymentVersion::Auto,
        )
        .unwrap()
        .with_fold_equivalent_runes(true)
        .with_skip_forced(true)
        .with_synergy_path(&v6_sidecar_path, None)
        .unwrap();

        let base_idx = closed
            .catalog
            .iter()
            .position(|d| d.deck_id == "budapest-04")
            .unwrap_or(0);
        // Construct an alternate template sharing exact Legend/Champion/Battlefields while swapping main-deck cards.
        let mut alt = closed.catalog[base_idx].clone();
        alt.deck_id = "closed-alt-template".into();
        let keys: Vec<_> = alt.main_counts.keys().copied().collect();
        for (&k_dec, &k_inc) in keys.iter().zip(keys.iter().skip(1)) {
            let c_dec = alt.main_counts[&k_dec];
            let c_inc = alt.main_counts[&k_inc];
            if c_dec >= 2 && c_inc <= 2 {
                *alt.main_counts.get_mut(&k_dec).unwrap() = c_dec - 1;
                *alt.main_counts.get_mut(&k_inc).unwrap() = c_inc + 1;
                for row in alt.spec.sections.get_mut("main").unwrap() {
                    if closed.pack.id_to_def.get(&row.card_id) == Some(&k_dec) {
                        row.count -= 1;
                    } else if closed.pack.id_to_def.get(&row.card_id) == Some(&k_inc) {
                        row.count += 1;
                    }
                }
                break;
            }
        }
        assert_ne!(alt.main_counts, closed.catalog[base_idx].main_counts);
        let alt_idx = closed.catalog.len();
        closed.catalog.push(alt);

        closed
            .reset_with_first(
                &[(base_idx, base_idx, 136), (base_idx, base_idx, 136)],
                Some(0),
            )
            .unwrap();
        for _ in 0..2 {
            let actions: Vec<_> = (0..2)
                .map(|i| {
                    let p = closed
                        .decision(i)
                        .unwrap()
                        .encode(&BridgeAction::Set(vec![]))
                        .unwrap();
                    (i, p)
                })
                .collect();
            closed.step(&actions).unwrap();
        }
        closed.fold_forced_slots(&[0, 1], 64).unwrap();
        // Replace slot 1's actual opponent decklist, opponent hand, and deck order while keeping public state fixed.
        closed
            .test_replace_closed_opponent_world(1, alt_idx, 85_034, 761)
            .unwrap();
        let closed_obs = closed.observe_and_legal_batch(&[0, 1], 4096).unwrap();
        assert_eq!(closed_obs.worlds.len(), 2);
        assert_eq!(
            closed_obs.worlds[0].syn_bitmask_u16, closed_obs.worlds[1].syn_bitmask_u16,
            "closed-list syn_bitmask_u16 drifted under opponent deck swap"
        );
        let sc0: Vec<[u32; 5]> = closed_obs.worlds[0]
            .syn_entity_scalars
            .as_ref()
            .unwrap()
            .iter()
            .map(|r| r.map(f32::to_bits))
            .collect();
        let sc1: Vec<[u32; 5]> = closed_obs.worlds[1]
            .syn_entity_scalars
            .as_ref()
            .unwrap()
            .iter()
            .map(|r| r.map(f32::to_bits))
            .collect();
        assert_eq!(
            sc0, sc1,
            "closed-list opponent deck swap must leave exposure and all syn_entity_scalars bit-exact"
        );

        // Also verify `restricted_forks` preserves synergy configuration on forked closed-list worlds.
        let (mut forks, _, _, errs) = closed
            .restricted_forks(&[0, 1], &[42, 42], &[1, 1])
            .unwrap();
        assert_eq!(errs, vec![None, None]);
        let fork_obs = forks.observe_and_legal_batch(&[0, 4], 4096).unwrap();
        assert_eq!(
            fork_obs.worlds[0].syn_bitmask_u16,
            fork_obs.worlds[1].syn_bitmask_u16
        );
    }
}
