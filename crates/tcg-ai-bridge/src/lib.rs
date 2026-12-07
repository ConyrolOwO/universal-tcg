//! High-throughput Rust AI acceleration bridge for `omni-tcg`.

pub mod analysis;
pub mod common;
pub mod mcts;
pub mod riftbound;
pub mod tactical_bot;

#[cfg(feature = "python")]
mod py_bindings;

#[cfg(feature = "python")]
use pyo3::prelude::*;

#[cfg(feature = "python")]
#[pymodule]
fn _tcg_ai_bridge(m: &Bound<'_, PyModule>) -> PyResult<()> {
    py_bindings::register_module(m)
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use tcg_core::{
        CardDefId, SeatId,
        random::{Xoshiro256PlusPlus, shuffle},
    };
    use tcg_riftbound::{
        ballots::{PriorityActionKind, REVEALED_UNIT},
        duel::{Duel, RiftboundSession},
        setup::{OpeningProgress, PreparedOpening, SeatZone},
    };

    use crate::{
        common::{
            folding::FoldingConfig,
            schema::{
                BridgeAction, CARD_ID_OFFSET, HIDDEN_BACK_CARD_ID, HISTORY_FEAT_DIM, PAD_CARD_ID,
                PublicObsFrame,
            },
        },
        riftbound::{
            adapter::{RiftboundEnvPoolCore, RiftboundEnvSlot, encode_public},
            pack_store::load_pack_and_decks,
        },
        tactical_bot::PersonaSuite,
    };

    fn real_pack_and_decks() -> Option<(PathBuf, PathBuf)> {
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let rel_pack = "packs/stage4-validation/riftbound_2026-11-29_standard_v136_tournament-validation.tcgpak";
        let pack = std::env::var("TCG_PACK_PATH")
            .ok()
            .map(PathBuf::from)
            .or_else(|| {
                std::env::var("TCG_DATA_DIR")
                    .ok()
                    .map(|dir| PathBuf::from(dir).join(rel_pack))
            })
            .or_else(|| {
                let in_repo = manifest_dir.join("../../assets").join(rel_pack);
                in_repo.exists().then_some(in_repo)
            })
            .unwrap_or_else(|| manifest_dir.join("../../../tcg_database_v2").join(rel_pack));
        let decks = manifest_dir.join("../../decks/reference/tournament");
        (pack.exists() && decks.exists()).then_some((pack, decks))
    }

    #[test]
    fn stage1_personas_yaml_round_trip() {
        let yaml = r#"
personas:
  - name: tempo_aggro
    unit_weight: 1.45
    move_weight: 1.55
    use_clone_lookahead: false
  - name: balanced_lookahead
    use_clone_lookahead: true
    lookahead_weight: 1.2
    mulligan_max_cost: 3
"#;
        let suite = PersonaSuite::from_yaml(yaml).expect("valid personas YAML");
        assert_eq!(suite.personas.len(), 2);
        assert_eq!(suite.personas[0].name, "tempo_aggro");
        assert!(suite.personas[1].use_clone_lookahead);
    }

    #[test]
    fn public_encoder_is_byte_identical_under_hidden_zone_perturbation() {
        let Some((pack_path, decks_dir)) = real_pack_and_decks() else {
            return;
        };
        let (pack, decks) = load_pack_and_decks(&pack_path, &decks_dir).expect("load pack+decks");
        let start_session = |seed: u64, permute_opp_hidden: bool| {
            let prepared = PreparedOpening::new(&pack.view, [&decks[0].spec, &decks[1].spec])
                .expect("prepare");
            let mut opening = prepared
                .start(None, Xoshiro256PlusPlus::from_seed(seed))
                .expect("start");
            for _ in 0..2 {
                if let OpeningProgress::Mulligan { actor, request_id } = opening.advance() {
                    opening
                        .submit_mulligan(actor, request_id, &[])
                        .expect("mulligan");
                }
            }
            let mut entry = opening.into_beginning().expect("beginning");
            if permute_opp_hidden {
                // Directly mutate opponent's hidden deck & hand card definitions in WorldState
                // to verify the public encoder never reads a single byte of opponent hidden zones.
                let opp = SeatId::new(1).unwrap();
                if let Some(hand_z) = entry.zones.owned(opp, SeatZone::Hand)
                    && let Some(members) = entry.world.members(hand_z).map(|m| m.to_vec())
                {
                    let alt_defs: Vec<_> = members
                        .iter()
                        .rev()
                        .filter_map(|&e| entry.world.entity(e).map(|s| s.definition))
                        .collect();
                    for (eid, new_def) in members.into_iter().zip(alt_defs) {
                        let _ = entry.world.set_definition(eid, new_def);
                    }
                }
                if let Some(deck_z) = entry.zones.owned(opp, SeatZone::Deck)
                    && let Some(members) = entry.world.members(deck_z).map(|m| m.to_vec())
                {
                    let alt_defs: Vec<_> = members
                        .iter()
                        .rev()
                        .filter_map(|&e| entry.world.entity(e).map(|s| s.definition))
                        .collect();
                    for (eid, new_def) in members.into_iter().zip(alt_defs) {
                        let _ = entry.world.set_definition(eid, new_def);
                    }
                }
            }
            let duel = Duel::from_prepared(
                &pack.view,
                entry,
                std::sync::Arc::clone(&pack.default_rules),
            )
            .expect("duel");
            let mut session = RiftboundSession::new(duel);
            let progress = session.advance().expect("advance");
            let req = match progress {
                tcg_riftbound::duel::SessionProgress::Choice(r) => r,
                tcg_riftbound::duel::SessionProgress::Finished { .. } => {
                    panic!("unexpected finish")
                }
            };
            let mut frame = PublicObsFrame::default();
            encode_public(
                &session,
                SeatId::new(0).unwrap(),
                Some(req),
                [&decks[0], &decks[1]],
                &[],
                &mut frame,
            );
            frame.digest_bytes()
        };

        let baseline = start_session(42, false);
        let perturbed = start_session(42, true);
        assert_eq!(
            baseline, perturbed,
            "PRIVACY LEAK: PublicObsFrame changed when opponent hidden hand/deck was perturbed!"
        );
    }

    #[test]
    fn public_history_redacts_a_real_hide_until_a_separate_reveal() {
        let Some((pack_path, decks_dir)) = real_pack_and_decks() else {
            return;
        };
        let mut pool =
            RiftboundEnvPoolCore::new(&pack_path, &decks_dir, 1, false, FoldingConfig::default())
                .expect("pool init");
        let deck_ids = pool.deck_ids();
        let deck = |id| deck_ids.iter().position(|name| name == id).unwrap();
        let personas = include_str!("../../../ai/configs/stage1_personas.yaml");
        let persona = pool
            .load_personas_yaml(personas)
            .unwrap()
            .iter()
            .position(|name| name == "ability_hidden")
            .unwrap();
        pool.reset_slots(&[(
            0,
            deck("manila-07"),
            deck("budapest-09"),
            20261210,
            persona,
            persona,
        )])
        .unwrap();

        let pyke_index = pool
            .card_ids()
            .iter()
            .position(|id| id == "riftbound:pyke-returned")
            .unwrap();
        let pyke_def = CardDefId(pyke_index.try_into().unwrap());
        let pyke_id = u16::try_from(pyke_index).unwrap() + CARD_ID_OFFSET;
        let hider = SeatId::new(0).unwrap();
        let opponent = SeatId::new(1).unwrap();
        let mut hide_event = None;
        let mut reveal_event = None;
        let mut checked_frames = 0;

        for step in 0..256 {
            let mut actions = pool.select_tactical_actions(0.4, 0.15);
            let slot = &pool.slots[0];
            let req = slot.pending.expect("duel still active");
            let session = slot.session.as_ref().unwrap();
            let duel = session.duel();
            let view = session.observe(req.actor).unwrap();
            let Some(candidates) = view.candidates() else {
                let result = pool.step_all(&actions).unwrap().remove(0);
                assert!(result.error.is_none(), "step {step}: {result:?}");
                continue;
            };
            let is_pyke = |definition| definition == pyke_def;
            let pyke_action = |kind, flags| {
                candidates.iter().position(|candidate| {
                    candidate.kind == kind
                        && candidate.flags & flags == flags
                        && candidate
                            .subject
                            .and_then(|handle| duel.visible_choice_entity(req.actor, handle))
                            .and_then(|entity| duel.world().resolve_entity(entity))
                            .is_some_and(|state| is_pyke(state.definition))
                })
            };

            if let Some(index) = reveal_event {
                if req.actor == opponent {
                    assert_history_card(slot, index, pyke_id, false);
                    assert_history_card(slot, hide_event.unwrap(), PAD_CARD_ID, false);
                    assert!(slot.public_frame.entity_card_id.contains(&pyke_id));
                    return;
                }
            } else if let Some(index) = hide_event {
                let hidden_back = view
                    .hidden_cards_with_faces()
                    .find(|hidden| hidden.back.actor == hider);
                if req.actor == opponent && view.priority_request().is_some() {
                    let hidden = hidden_back.expect("unrevealed face down card");
                    assert_eq!(hidden.face, None);
                    assert_history_card(slot, index, PAD_CARD_ID, false);
                    assert!(
                        slot.public_frame
                            .entity_card_id
                            .contains(&HIDDEN_BACK_CARD_ID)
                    );
                    assert!(!slot.public_frame.entity_card_id.contains(&pyke_id));
                    assert_hidden_permutation_invariance(
                        slot,
                        &pool,
                        hidden.back.private_zone,
                        index,
                        u64::try_from(step).unwrap(),
                    );
                    checked_frames += 1;
                }
                if req.actor == hider {
                    assert_history_card(slot, index, pyke_id, true);
                    if let Some(option) =
                        pyke_action(PriorityActionKind::PlayUnit as u16, REVEALED_UNIT)
                    {
                        if checked_frames >= 3 {
                            reveal_event = Some(slot.history.len());
                            actions[0] = BridgeAction::Option(option.try_into().unwrap());
                        } else if matches!(actions[0], BridgeAction::Option(picked) if usize::from(picked) == option)
                        {
                            let pass = candidates
                                .iter()
                                .position(|candidate| {
                                    matches!(candidate.kind, kind if kind == PriorityActionKind::EndTurn as u16 || kind == PriorityActionKind::Pass as u16)
                                })
                                .expect("priority can pass without revealing Pyke");
                            actions[0] = BridgeAction::Option(pass.try_into().unwrap());
                        }
                    }
                }
            } else if let Some(option) = pyke_action(PriorityActionKind::Hide as u16, 0) {
                assert_eq!(req.actor, hider);
                assert_eq!(step, 12);
                hide_event = Some(slot.history.len());
                actions[0] = BridgeAction::Option(option.try_into().unwrap());
            }

            let result = pool.step_all(&actions).unwrap().remove(0);
            assert!(result.error.is_none(), "step {step}: {result:?}");
        }
        panic!("did not see the public reveal after {checked_frames} hidden permutations");
    }

    fn assert_history_card(slot: &RiftboundEnvSlot, index: usize, expected: u16, own: bool) {
        let offset = slot.history.len() - index - 1;
        let frame = &slot.public_frame;
        assert!(frame.history_mask[offset]);
        assert_eq!(frame.history_card_id[offset], expected);
        assert_eq!(
            frame.history_feat[offset * HISTORY_FEAT_DIM],
            f32::from(u8::from(own))
        );
    }

    fn assert_hidden_permutation_invariance(
        slot: &RiftboundEnvSlot,
        pool: &RiftboundEnvPoolCore,
        concealed_zone: tcg_core::ZoneId,
        hide_event: usize,
        seed: u64,
    ) {
        let req = slot.pending.unwrap();
        let session = slot.session.as_ref().unwrap();
        let duel = session.duel();
        let hider = SeatId::new(1 - req.actor.index()).unwrap();
        let world = duel.world();
        let zones = duel.zones();
        let hand = zones.owned(hider, SeatZone::Hand).unwrap();
        let deck = zones.owned(hider, SeatZone::Deck).unwrap();
        let entities: Vec<_> = [concealed_zone, hand, deck]
            .into_iter()
            .flat_map(|zone| {
                let view = session.observe(req.actor).unwrap();
                assert!(view.cards_in(zone).unwrap_or_default().is_empty());
                assert!(
                    !view
                        .known_deck_positions()
                        .iter()
                        .any(|known| known.zone == zone)
                );
                world.members(zone).unwrap().iter().copied()
            })
            .collect();
        let mut definitions: Vec<_> = entities
            .iter()
            .map(|&id| world.entity(id).unwrap().definition)
            .collect();
        let original_face = definitions[0];
        let mut rng = Xoshiro256PlusPlus::from_seed(seed);
        shuffle(&mut definitions, &mut rng).unwrap();
        if definitions[0] == original_face {
            let different = definitions
                .iter()
                .position(|&definition| definition != original_face)
                .unwrap();
            definitions.swap(0, different);
        }
        let altered_face_id = u16::try_from(definitions[0].0).unwrap() + CARD_ID_OFFSET;
        let replacements: Vec<_> = entities.into_iter().zip(definitions).collect();
        let perturbed = RiftboundSession::new(
            duel.privacy_test_fork_with_definitions(&replacements)
                .unwrap(),
        );
        let mut history = slot.history.clone();
        history[hide_event].actor_card_def_idx = altered_face_id;
        let mut frame = PublicObsFrame::default();
        encode_public(
            &perturbed,
            req.actor,
            Some(req),
            slot.deck_indices.map(|index| &pool.decks[index]),
            &history,
            &mut frame,
        );
        assert_eq!(slot.public_frame.digest_bytes(), frame.digest_bytes());
    }

    #[test]
    fn rayon_env_pool_runs_parallel_tactical_steps_and_blocks_priv_when_disabled() {
        let Some((pack_path, decks_dir)) = real_pack_and_decks() else {
            return;
        };
        let mut pool = RiftboundEnvPoolCore::new(
            &pack_path,
            &decks_dir,
            8,
            false,
            FoldingConfig {
                fold_forced_single: true,
                record_trace: true,
                max_consecutive_folds: 32,
            },
        )
        .expect("pool init");

        // Privacy guard must refuse privileged observations when `enable_privileged = false`.
        assert!(pool.observe_privileged_batch().is_err());

        let matchups: Vec<_> = (0..8).map(|i| (i, (i + 1) % 36, 100 + i as u64)).collect();
        pool.reset_all(&matchups).expect("reset");
        let obs0 = pool.observe_public_batch();
        assert_eq!(obs0.batch_size, 8);
        assert!(
            obs0.choice_meta
                .iter()
                .any(|m| !m.done && m.candidate_count > 0)
        );

        // Step 10 parallel turns with the universal Rust tactical engine (stochastic & lookahead).
        let assigns: Vec<_> = (0..8).map(|i| (i % 4, (i + 1) % 4)).collect();
        pool.set_slot_personas(&assigns).expect("set personas");
        for _ in 0..10 {
            let acts = pool.select_tactical_actions(0.85, 0.10);
            assert_eq!(acts.len(), 8);
            let _ = pool.step_all(&acts).expect("step");
        }
        // Verify at least one slot accumulated native trace records.
        assert!(pool.slots.iter().any(|s| !s.trace.is_empty()));
        // Verify stepping a valid BridgeAction::Option(0) compiles & works.
        let dummy = vec![BridgeAction::Option(0); 8];
        let _ = pool.step_all(&dummy).expect("step");
    }
}
