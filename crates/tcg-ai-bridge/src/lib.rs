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

    use tcg_core::{SeatId, random::Xoshiro256PlusPlus};
    use tcg_riftbound::{
        duel::{Duel, RiftboundSession},
        setup::{OpeningProgress, PreparedOpening, SeatZone},
    };

    use crate::{
        common::{
            folding::FoldingConfig,
            schema::{BridgeAction, PublicObsFrame},
        },
        riftbound::{
            adapter::{RiftboundEnvPoolCore, encode_public},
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
