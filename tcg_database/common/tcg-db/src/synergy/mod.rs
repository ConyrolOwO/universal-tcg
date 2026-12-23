//! 离线 AST 卡牌协同端口签名提取、Kleene 三值抽象匹配与 16 位两两关系表导出。

pub mod export;
pub mod extract;
pub mod matcher;
pub mod matrix;
pub mod model;
pub mod tables;

#[cfg(test)]
mod tests {
    use std::{collections::BTreeMap, fs, path::Path};

    use super::{
        export::{
            SynergySidecarMeta, decode_sidecar_bytes, encode_sidecar_bytes, load_card_behaviors_dir,
        },
        extract::{build_vocab, extract_all_signatures},
        matcher::{MatchContext, may_match_filter},
        matrix::build_pairwise_matrix,
        model::{MatchTruth, ObjDesc, SeatAlignment, syn_bits},
        tables::{DialectOpSignaturesTable, IntentEventsTable},
    };
    use crate::ir::{expr::FilterExpr, parse_card_behavior, validation::parse_schema_dict};

    fn database_root() -> &'static Path {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(Path::parent)
            .expect("database root")
    }

    #[test]
    fn kleene_three_valued_logic_truth_tables_hold() {
        assert_eq!(MatchTruth::Yes.negate(), MatchTruth::No);
        assert_eq!(MatchTruth::No.negate(), MatchTruth::Yes);
        assert_eq!(MatchTruth::Maybe.negate(), MatchTruth::Maybe);

        assert_eq!(MatchTruth::No.and(MatchTruth::Maybe), MatchTruth::No);
        assert_eq!(MatchTruth::Yes.and(MatchTruth::Maybe), MatchTruth::Maybe);
        assert_eq!(MatchTruth::Yes.and(MatchTruth::Yes), MatchTruth::Yes);

        assert_eq!(MatchTruth::Yes.or(MatchTruth::Maybe), MatchTruth::Yes);
        assert_eq!(MatchTruth::No.or(MatchTruth::Maybe), MatchTruth::Maybe);
        assert_eq!(MatchTruth::No.or(MatchTruth::No), MatchTruth::No);

        let dict = parse_schema_dict(
            &fs::read_to_string(database_root().join("games/riftbound/rulesets/schema-dict.yaml"))
                .unwrap(),
        )
        .unwrap();
        let vocab = build_vocab(&dict, None);
        let union_unit_or_gear = ObjDesc {
            card_types: vocab.card_type_bit("unit") | vocab.card_type_bit("gear"),
            ..ObjDesc::any(vocab.all_card_types_mask, vocab.all_zones_mask)
        };
        let ctx = MatchContext {
            vocab: &vocab,
            consumer_card: Some(0),
            subject_as_source: false,
            alignment: SeatAlignment::SameSeat,
        };
        let is_unit = FilterExpr::CardType {
            card_type: "unit".to_owned(),
        };
        let is_spell = FilterExpr::CardType {
            card_type: "spell".to_owned(),
        };
        assert_eq!(
            may_match_filter(&is_unit, &union_unit_or_gear, ctx),
            MatchTruth::Maybe
        );
        assert_eq!(
            may_match_filter(
                &FilterExpr::Not {
                    filter: Box::new(is_unit)
                },
                &union_unit_or_gear,
                ctx
            ),
            MatchTruth::Maybe
        );
        assert_eq!(
            may_match_filter(&is_spell, &union_unit_or_gear, ctx),
            MatchTruth::No
        );
    }

    #[test]
    fn riftbound_declarative_tables_validate_all_candidate_cards_and_reject_unknowns() {
        let root = database_root();
        let dict = parse_schema_dict(
            &fs::read_to_string(root.join("games/riftbound/rulesets/schema-dict.yaml")).unwrap(),
        )
        .unwrap();
        let ie = IntentEventsTable::parse_and_validate(
            &fs::read_to_string(root.join("games/riftbound/rulesets/intent-events.yaml")).unwrap(),
            &dict,
        )
        .unwrap();
        let dops = DialectOpSignaturesTable::parse_and_validate(
            &fs::read_to_string(root.join("games/riftbound/rulesets/dialect-op-signatures.yaml"))
                .unwrap(),
            &dict,
            &ie,
        )
        .unwrap();

        let mut behaviors =
            load_card_behaviors_dir(&root.join("games/riftbound/rulesets/v136-candidate/cards"))
                .unwrap();
        assert_eq!(behaviors.len(), 1106);

        let mut dict_with_cards = dict;
        dict_with_cards.cards.extend(behaviors.keys().cloned());
        let vocab = build_vocab(&dict_with_cards, None);

        let sigs = extract_all_signatures(None, &vocab, &ie, &dops, &behaviors, true).unwrap();
        assert_eq!(sigs.len(), behaviors.len());
        assert!(sigs.iter().any(|s| s.has_escape_hatch));

        // 硬规则验证：未登记的 dialect_op 必须立即报错，不得静默忽略
        let bogus = parse_card_behavior(
            r#"
card: riftbound:test-unknown-op
effects:
  - kind: resolve
    id: r
    body:
      - op: dialect_op
        op_id: nonexistent_escape_hatch_op
"#,
        )
        .unwrap();
        behaviors.insert(bogus.card.clone(), bogus);
        let err = extract_all_signatures(None, &vocab, &ie, &dops, &behaviors, true).unwrap_err();
        assert!(err.contains("nonexistent_escape_hatch_op"), "got: {err}");
    }

    #[test]
    fn cross_game_zero_fork_smoke_ptcg_and_mtg_produce_nonempty_synergy() {
        let root = database_root();

        // 1. PTCG reproduction-candidate (9 张卡)
        let ptcg_dict = parse_schema_dict(
            &fs::read_to_string(root.join("games/ptcg/rulesets/schema-dict.yaml")).unwrap(),
        )
        .unwrap();
        let ptcg_cards =
            load_card_behaviors_dir(&root.join("games/ptcg/rulesets/reproduction-candidate/cards"))
                .unwrap();
        assert_eq!(ptcg_cards.len(), 9);
        let mut ptcg_dict_full = ptcg_dict;
        ptcg_dict_full.cards.extend(ptcg_cards.keys().cloned());
        let ptcg_vocab = build_vocab(&ptcg_dict_full, None);
        let ptcg_ie = IntentEventsTable::minimal_for_smoke_test(&ptcg_dict_full);
        let ptcg_dops = DialectOpSignaturesTable::empty_for_smoke_test(&ptcg_dict_full);
        let ptcg_sigs =
            extract_all_signatures(None, &ptcg_vocab, &ptcg_ie, &ptcg_dops, &ptcg_cards, false)
                .unwrap();
        assert_eq!(ptcg_sigs.len(), 9);
        assert!(ptcg_sigs.iter().all(|s| !s.produces.is_empty()));
        let (ptcg_matrix, ptcg_sum) = build_pairwise_matrix(&ptcg_sigs, &ptcg_vocab, "ptcg-smoke");
        assert!(ptcg_sum.non_zero_cells > 0);
        // Ultra Ball (`ptcg:sv1-196`) 检索 Pokemon (`FETCHES`)
        let ultra_ball_idx = ptcg_sigs
            .iter()
            .position(|s| s.card_id == "ptcg:sv1-196")
            .unwrap();
        assert!(
            !ptcg_sigs[ultra_ball_idx].fetches.is_empty(),
            "Ultra Ball must extract a FETCHES port from select_cards + move to hand"
        );
        assert!(
            (0..ptcg_sigs.len()).any(|j| ptcg_matrix[ultra_ball_idx * ptcg_sigs.len() + j]
                & syn_bits::FETCHES_FWD
                != 0)
        );

        // 2. MTG probe-candidate (15 张卡)
        let mtg_dict = parse_schema_dict(
            &fs::read_to_string(root.join("games/mtg/rulesets/schema-dict.yaml")).unwrap(),
        )
        .unwrap();
        let mtg_cards =
            load_card_behaviors_dir(&root.join("games/mtg/rulesets/probe-candidate/cards"))
                .unwrap();
        assert_eq!(mtg_cards.len(), 15);
        let mut mtg_dict_full = mtg_dict;
        mtg_dict_full.cards.extend(mtg_cards.keys().cloned());
        let mtg_vocab = build_vocab(&mtg_dict_full, None);
        let mtg_ie = IntentEventsTable::minimal_for_smoke_test(&mtg_dict_full);
        let mtg_dops = DialectOpSignaturesTable::empty_for_smoke_test(&mtg_dict_full);
        let mtg_sigs =
            extract_all_signatures(None, &mtg_vocab, &mtg_ie, &mtg_dops, &mtg_cards, false)
                .unwrap();
        assert_eq!(mtg_sigs.len(), 15);
        let (mtg_matrix, mtg_sum) = build_pairwise_matrix(&mtg_sigs, &mtg_vocab, "mtg-smoke");
        assert!(mtg_sum.non_zero_cells > 0);
        // Glorious Anthem (`mtg:e3886fe8-9b76-4613-8891-4ec74657c087`) 正向修正生物 (`MODIFIES`)
        let anthem_idx = mtg_sigs
            .iter()
            .position(|s| s.card_id == "mtg:e3886fe8-9b76-4613-8891-4ec74657c087")
            .unwrap();
        // Soul Warden (`mtg:f3fad295-1af2-4ecc-8546-b121ad6be27b`) 被生物进场触发 (`TRIGGERS`)
        let warden_idx = mtg_sigs
            .iter()
            .position(|s| s.card_id == "mtg:f3fad295-1af2-4ecc-8546-b121ad6be27b")
            .unwrap();
        // Disenchant (`mtg:a7e97fa9-4b72-4548-b854-5be5f18a6f1a`) 解结界 (`ANSWERS`)
        let disenchant_idx = mtg_sigs
            .iter()
            .position(|s| s.card_id == "mtg:a7e97fa9-4b72-4548-b854-5be5f18a6f1a")
            .unwrap();
        assert!(
            mtg_matrix[anthem_idx * mtg_sigs.len() + warden_idx] & syn_bits::MODIFIES_FWD != 0,
            "Glorious Anthem must MODIFIES Soul Warden"
        );
        assert!(
            mtg_matrix[disenchant_idx * mtg_sigs.len() + anthem_idx] & syn_bits::ANSWERS_FWD != 0,
            "Disenchant must ANSWERS Glorious Anthem"
        );
        assert!(
            (0..mtg_sigs.len()).any(|i| i != warden_idx
                && mtg_matrix[i * mtg_sigs.len() + warden_idx] & syn_bits::TRIGGERS_FWD != 0),
            "Creatures entering must TRIGGERS Soul Warden"
        );
    }

    #[test]
    fn sidecar_binary_round_trip_is_deterministic() {
        let meta = SynergySidecarMeta {
            game_id: "riftbound".to_owned(),
            pack_sha256: "aa".repeat(32),
            card_count: 2,
            card_ids: vec!["riftbound:a".to_owned(), "riftbound:b".to_owned()],
            suppressed_rules_mask: vec![0, 1],
            has_escape_hatch: vec![false, true],
        };
        let matrix = vec![0u16, syn_bits::TRIGGERS_FWD, syn_bits::TRIGGERS_REV, 0u16];
        let raw_sha = [0xaau8; 32];
        let encoded = encode_sidecar_bytes(raw_sha, &meta, &matrix).unwrap();
        let (decoded_meta, decoded_sha, decoded_matrix) = decode_sidecar_bytes(&encoded).unwrap();
        assert_eq!(decoded_sha, raw_sha);
        assert_eq!(decoded_meta.card_ids, meta.card_ids);
        assert_eq!(decoded_matrix, matrix);
        let _ = BTreeMap::<u8, u8>::new();
    }
}
