//! V7 Track A synergy sidecar loader, E0 `10^5`-game causal recall verifier, and combo auto-miner.

pub mod combo_miner;
pub mod e0_verifier;
pub mod sidecar;

pub use sidecar::{LoadedSynergySidecar, syn_bits};

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::{
        e0_verifier::{
            AllowedIntentEvents, evaluate_spot_checks, finalize_mined_dataset,
            load_pack_and_decks_recursive, run_e0_cohort_parallel,
        },
        sidecar::LoadedSynergySidecar,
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
}
