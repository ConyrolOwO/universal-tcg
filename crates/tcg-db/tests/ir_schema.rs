use std::{fs, path::Path};

use tcg_db::ir::{card_behavior_schema, parse_card_behavior};

#[test]
fn strict_yaml_accepts_base_rules_and_rejects_extra_fields() {
    let card = parse_card_behavior("card: example:card\n").unwrap();
    assert_eq!(card.card, "example:card");
    assert!(card.effects.is_empty());
    assert!(parse_card_behavior("card: example:card\nbase_cost: 5\n").is_err());
    assert!(parse_card_behavior("card: example:card\nplay: {unexpected: true}\n").is_err());
    assert!(parse_card_behavior("card: example:card\ncard: example:other\n").is_err());
}

#[test]
fn parses_each_behavior_section_and_rejects_nested_extra_fields() {
    let yaml = r#"card: example:card
play:
  default:
    origin_zones: [hand]
  targets:
    - bind: recipient
      count: [1, 1]
      item_filter: {kind: card_type, card_type: unit}
static_abilities:
  - id: aura
    active_zones: [board]
    layer: modifiers
    filter: {kind: any}
    modifiers:
      - kind: stat
        stat: strength
        operation: {kind: add}
        amount: {kind: constant, value: 1}
replacements:
  - id: redirect
    active_zones: [board]
    filter: {intent: move}
    body: []
effects:
  - kind: triggered
    id: on_entry
    active_zones: [board]
    event: {event: enters}
    usage_limit:
      kind: per_entity
      count: 1
      reset: {kind: per_turn}
    body: []
"#;
    let card = parse_card_behavior(yaml).unwrap();
    assert!(card.play.is_some());
    assert_eq!(card.static_abilities.len(), 1);
    assert_eq!(card.replacements.len(), 1);
    assert_eq!(card.effects.len(), 1);
    assert!(
        parse_card_behavior(&yaml.replace(
            "reset: {kind: per_turn}",
            "reset: {kind: per_turn, legacy_generation: 136}"
        ))
        .is_err()
    );
}

#[test]
fn published_schema_matches_the_compilers_ast() {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../schemas/card-behavior-ir.schema.json");
    let file = fs::read_to_string(path).unwrap();
    let generated = serde_json::to_string_pretty(&card_behavior_schema()).unwrap();
    assert_eq!(file, format!("{generated}\n"));

    let schema: serde_json::Value = serde_json::from_str(&file).unwrap();
    assert_eq!(schema["additionalProperties"], false);
    for definition in [
        "PlaySpec",
        "TargetSpec",
        "StaticAbility",
        "Effect",
        "Instruction",
    ] {
        assert!(schema["$defs"].get(definition).is_some(), "{definition}");
    }
}
