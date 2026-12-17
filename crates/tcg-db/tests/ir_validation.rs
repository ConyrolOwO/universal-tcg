use tcg_db::ir::{
    parse_card_behavior,
    validation::{parse_schema_dict, validate_card_ir, validate_schema_dict},
};

const DICT: &str = r#"game_id: example
ir_abi_version: 1
dialect_abi_version: 1
cards: [example:sample]
zones: [board, hand]
resources: [mana]
events: [entered]
intents: [destroy]
stats: {strength: {payload_pointer: /strength}}
layers: [modifiers]
dialect_ops:
  announce: {id: 1, args: [text, zone]}
"#;

fn check(yaml: &str) -> Result<(), String> {
    let dict = parse_schema_dict(DICT).unwrap();
    let ir = parse_card_behavior(yaml).expect("test must reach semantic validation");
    validate_card_ir(&dict, &ir).map_err(|error| error.to_string())
}

fn rejects(yaml: &str, message: &str) {
    let error = check(yaml).unwrap_err();
    assert!(error.contains(message), "{error}");
}

#[test]
fn static_activation_grants_require_a_local_activated_effect() {
    let valid = r#"card: example:sample
static_abilities:
  - id: lender
    active_zones: [board]
    filter: {kind: controlled_by, player: {kind: actor}}
    layer: modifiers
    modifiers: [{kind: grant_activation, ability_id: use}]
effects:
  - kind: activated
    id: use
    active_zones: [board]
    timing: {kind: inherit}
    usage_limit: {kind: per_entity_per_player, count: 1, reset: {kind: per_turn}}
    body: []
"#;
    check(valid).unwrap();
    rejects(
        &valid.replace("ability_id: use", "ability_id: missing"),
        "local activated effect",
    );
    rejects(
        &valid
            .replace("kind: activated", "kind: resolve")
            .replace("    timing: {kind: inherit}\n", ""),
        "local activated effect",
    );
}

#[test]
fn validate_directory_resolves_sibling_cards_without_accepting_unknown_references() {
    use std::{fs, process::Command};

    let temp = tempfile::tempdir().unwrap();
    let schema = temp.path().join("schema.yaml");
    let cards = temp.path().join("cards");
    let nested = cards.join("nested");
    fs::create_dir_all(&nested).unwrap();
    fs::write(&schema, DICT.replace("cards: [example:sample]", "")).unwrap();
    fs::write(cards.join("README.md"), "not a program").unwrap();
    let validate = || {
        Command::new(env!("CARGO_BIN_EXE_tcg-db"))
            .arg("validate-ir")
            .arg(&schema)
            .arg(&cards)
            .output()
            .unwrap()
    };
    assert!(!validate().status.success());
    fs::write(
        cards.join("producer.yaml"),
        r#"card: example:sample
effects:
- kind: resolve
  id: effect
  body:
  - op: emit_intent
    intent:
      kind: play_unit_tokens
      player: {kind: actor}
      token_card: example:token
      count: {kind: constant, value: 1}
"#,
    )
    .unwrap();
    let missing = validate();
    assert!(!missing.status.success());
    assert!(String::from_utf8_lossy(&missing.stderr).contains("example:token"));
    fs::write(nested.join("token.yml"), "card: example:token\n").unwrap();
    let valid = validate();
    assert!(
        valid.status.success(),
        "{}",
        String::from_utf8_lossy(&valid.stderr)
    );
    fs::write(&schema, DICT).unwrap();
    assert!(!validate().status.success());
}

#[test]
fn reflexive_fees_and_card_filters_use_declared_symbols() {
    let valid = r#"card: example:sample
effects:
- kind: resolve
  id: effect
  body:
  - op: emit_reflexive_trigger
    body_ref: follow-up
    after_source_exit:
      zone: hand
      optional: true
      optional_fee: {resource: mana, amount: 1}
    capture_regs:
    - kind: entity_set
      value:
        kind: matching
        filter: {kind: card_identity, card: example:sample}
subroutines:
- id: follow-up
  parameters: [{name: created, register_type: entity_set}]
  body:
  - op: emit_intent
    intent: {kind: destroy, cards: {kind: input, name: created}}
"#;
    check(valid).unwrap();
    rejects(
        &valid.replace("mana", "unknown_resource"),
        "unknown_resource",
    );
    rejects(&valid.replace("amount: 1", "amount: 0"), "positive amount");
    rejects(
        &valid.replace("optional: true", "optional: false"),
        "optional trigger",
    );
    rejects(
        &valid.replace("card: example:sample}", "card: example:other}"),
        "example:other",
    );
}

#[test]
fn delegated_destruction_requires_a_player_and_an_entity_set() {
    let valid = r#"card: example:sample
effects:
- kind: resolve
  id: effect
  body:
  - op: bind
    bind: chooser
    value: {kind: player, value: {kind: opponent, player: {kind: actor}}}
  - op: bind
    bind: objects
    value: {kind: entity_set, value: {kind: matching, filter: {kind: zone_kind, zone: board}}}
  - op: emit_intent
    intent:
      kind: destroy_by
      player: {kind: register, name: chooser}
      cards: {kind: register, name: objects}
"#;
    check(valid).unwrap();
    rejects(
        &valid.replace("name: chooser", "name: objects"),
        "expected Player",
    );
    rejects(
        &valid.replace("name: objects", "name: chooser"),
        "expected EntitySet",
    );
}

#[test]
fn declaration_only_filters_are_confined_to_target_conjuncts() {
    let valid = r#"card: example:sample
play:
  default: {origin_zones: [hand]}
  targets:
  - bind: recipient
    count: [1, 1]
    item_filter:
      kind: all
      filters:
      - {kind: any}
      - {kind: at_declaration, filter: {kind: zone_kind, zone: board}}
"#;
    check(valid).unwrap();
    rejects(
        &valid.replace("kind: all", "kind: any_of"),
        "declaration-only filter must be a top-level target conjunct",
    );
}

#[test]
fn validates_turn_registration_against_a_bound_replacement_of_the_same_card() {
    let valid = r#"card: example:sample
replacements:
- id: redirect
  active_zones: []
  requires_registration: true
  filter: {intent: destroy, subject: {kind: any}}
  bind_subject: subject
  body: [{op: replace_original}]
effects:
- kind: resolve
  id: effect
  body:
  - op: emit_intent
    intent: {kind: register_turn_replacement, rule_ref: redirect, subject: {kind: self}}
"#;
    check(valid).unwrap();
    rejects(
        &valid.replace("rule_ref: redirect", "rule_ref: unrelated"),
        "invalid replacement registration",
    );
    rejects(
        &valid.replace(
            "requires_registration: true",
            "requires_registration: false",
        ),
        "invalid replacement registration",
    );
    rejects(
        &valid.replace("active_zones: []", "active_zones: [board]"),
        "has no active source zone",
    );
}

#[test]
fn resolves_targets_typed_registers_and_acyclic_calls() {
    check(
        r#"card: example:sample
play:
  default: {origin_zones: [hand]}
  targets:
  - bind: victim
    count: [1, 1]
    item_filter: {kind: zone_kind, zone: board}
effects:
- kind: resolve
  id: deploy
  body:
  - op: call_subroutine
    name: relay
    args: [{kind: entity, value: {kind: target, bind: victim}}]
    bind: power
  - op: bind
    bind: recorded
    value: {kind: int, value: {kind: register, name: power}}
  - op: dialect_op
    op_id: announce
    imm_args: [{kind: text, value: power}, {kind: zone, id: board}]
subroutines:
- id: relay
  parameters: [{name: target, register_type: entity}]
  return_type: int
  body:
  - op: call_subroutine
    name: read_strength
    args: [{kind: entity, value: {kind: input, name: target}}]
    bind: result
  - op: return
    value: {kind: int, value: {kind: register, name: result}}
- id: read_strength
  parameters: [{name: target, register_type: entity}]
  return_type: int
  body:
  - op: return
    value:
      kind: int
      value: {kind: derived_stat, entity: {kind: input, name: target}, stat: strength}
"#,
    )
    .unwrap();
}

#[test]
fn rejects_wrong_register_type_and_undeclared_target() {
    rejects(
        r#"card: example:sample
effects:
- kind: resolve
  id: example
  body:
  - {op: bind, bind: damage, value: {kind: int, value: {kind: constant, value: 2}}}
  - {op: branch, condition: {kind: register, name: damage}, then: []}
"#,
        "expected Bool",
    );
    rejects(
        r#"card: example:sample
effects:
- kind: resolve
  id: example
  body:
  - {op: bind, bind: victim, value: {kind: entity, value: {kind: target, bind: missing}}}
"#,
        "undeclared target",
    );
}

#[test]
fn rejects_unknown_dictionary_symbols_and_duplicate_dialect_ids() {
    rejects(
        r#"card: example:sample
effects:
- kind: triggered
  id: example
  active_zones: [board]
  event: {event: absent}
  body: []
"#,
        "unknown event",
    );
    let duplicate = format!("{DICT}  other: {{id: 1}}\n");
    let error = validate_schema_dict(&parse_schema_dict(&duplicate).unwrap()).unwrap_err();
    assert!(error.to_string().contains("both use id 1"));
}

#[test]
fn rejects_cycles_through_nested_resolution() {
    rejects(
        r#"card: example:sample
subroutines:
- id: first
  body:
  - op: branch
    condition: {kind: constant, value: true}
    then: [{op: call_subroutine, name: second}]
- id: second
  body: [{op: call_subroutine, name: first}]
"#,
        "cyclic subroutine",
    );
}

#[test]
fn rejects_replacing_snapshot_base_cost() {
    rejects(
        r#"card: example:sample
play:
  default:
    origin_zones: [hand]
    cost_override: {kind: free}
"#,
        "base",
    );
}

#[test]
fn rejects_unregistered_ops_and_bad_signatures() {
    let yaml = r#"card: example:sample
effects:
- kind: resolve
  id: example
  body: [{op: dialect_op, op_id: absent}]
"#;
    rejects(yaml, "absent");
    rejects(&yaml.replace("absent", "announce"), "announce");
}
