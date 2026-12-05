use serde::de::IgnoredAny;
use serde::{Deserialize, Serialize};

use super::{CardInput, Face, NormalizedCard, PayloadError};

pub(super) fn migrate_ygo(input: CardInput<'_>) -> Result<NormalizedCard, PayloadError> {
    let stats: YgoStats<i32> = serde_json::from_str(input.stats_json)?;
    let details: LegacyDetails<YgoDetails> = serde_json::from_str(input.extension_json)?;
    let mut effects: Vec<YgoEffect> = serde_json::from_str(input.effects_json)?;
    // The provider's ordinary effect slot repeats the canonical rules text.
    if let [effect] = effects.as_slice()
        && effect.key == "card_text"
        && input.rules_text == Some(effect.text.as_str())
    {
        effects.clear();
    }

    let pendulum = stats.left_scale.is_some() && stats.right_scale.is_some();
    let faces = if pendulum {
        input
            .rules_text
            .and_then(|text| pendulum_faces(input.name, text))
            .unwrap_or_default()
    } else {
        Vec::new()
    };

    let payload = YgoPayload {
        stats: stats.normalize()?,
        details: details.details,
        effects,
    };

    Ok(NormalizedCard {
        layout: if pendulum { "pendulum" } else { "single" }.into(),
        payload: serde_json::to_string(&payload)?,
        faces,
    })
}

pub(super) fn validate_ygo(payload: &str) -> Result<(), PayloadError> {
    serde_json::from_str::<YgoPayload>(payload)?;
    Ok(())
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LegacyDetails<T> {
    details: T,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct YgoPayload {
    stats: YgoStats<YgoValue>,
    details: YgoDetails,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    effects: Vec<YgoEffect>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct YgoStats<Value> {
    #[serde(skip_serializing_if = "Option::is_none")]
    atk: Option<Value>,
    #[serde(rename = "def", skip_serializing_if = "Option::is_none")]
    defense: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    level: Option<u8>,
    #[serde(skip_serializing_if = "Option::is_none")]
    rank: Option<u8>,
    #[serde(skip_serializing_if = "Option::is_none")]
    left_scale: Option<u8>,
    #[serde(skip_serializing_if = "Option::is_none")]
    right_scale: Option<u8>,
    #[serde(skip_serializing_if = "Option::is_none")]
    link_rating: Option<u8>,
    #[serde(skip_serializing_if = "Option::is_none")]
    link_arrow_mask: Option<u16>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    link_arrows: Vec<LinkArrow>,
}

impl YgoStats<i32> {
    fn normalize(self) -> Result<YgoStats<YgoValue>, PayloadError> {
        Ok(YgoStats {
            atk: self.atk.map(YgoValue::from_legacy).transpose()?,
            defense: self.defense.map(YgoValue::from_legacy).transpose()?,
            level: self.level,
            rank: self.rank,
            left_scale: self.left_scale,
            right_scale: self.right_scale,
            link_rating: self.link_rating,
            link_arrow_mask: self.link_arrow_mask,
            link_arrows: self.link_arrows,
        })
    }
}

#[derive(Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum YgoValue {
    Fixed { value: u32 },
    Unknown,
}

impl YgoValue {
    fn from_legacy(value: i32) -> Result<Self, PayloadError> {
        if value == -2 {
            return Ok(Self::Unknown);
        }
        let value = u32::try_from(value)
            .map_err(|_| PayloadError::Invalid(format!("无法识别游戏王数值 {value}")))?;
        Ok(Self::Fixed { value })
    }
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum LinkArrow {
    BottomLeft,
    Bottom,
    BottomRight,
    Left,
    Right,
    TopLeft,
    Top,
    TopRight,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct YgoDetails {
    #[serde(skip_serializing_if = "Option::is_none")]
    alias: Option<String>,
    type_mask: u64,
    race_mask: u64,
    attribute_mask: u64,
    races: Vec<String>,
    attributes: Vec<String>,
    setcode: u64,
    extra_deck_monster: bool,
    is_token: bool,
    ocg: bool,
    tcg: bool,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    flavor_text: String,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct YgoEffect {
    key: String,
    kind: YgoEffectKind,
    text: String,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum YgoEffectKind {
    RulesText,
}

fn pendulum_faces(name: &str, text: &str) -> Option<Vec<Face>> {
    const PENDULUM_HEADING: &str = "[ Pendulum Effect ]";
    const MONSTER_HEADING: &str = "[ Monster Effect ]";
    const DIVIDER: &str = "----------------------------------------";
    let body = text.trim_start().strip_prefix(PENDULUM_HEADING)?;
    let (pendulum, monster) = body.split_once(MONSTER_HEADING)?;
    if pendulum.contains(PENDULUM_HEADING)
        || monster.contains(PENDULUM_HEADING)
        || monster.contains(MONSTER_HEADING)
    {
        return None;
    }
    let pendulum = pendulum.trim_end().strip_suffix(DIVIDER)?.trim();
    let monster = monster.trim();
    let face = |kind: &str, rules: &str| Face {
        kind: kind.into(),
        name: name.into(),
        rules_text: Some(rules.into()),
    };
    Some(vec![face("pendulum", pendulum), face("monster", monster)])
}

pub(super) fn migrate_opcg(input: CardInput<'_>) -> Result<NormalizedCard, PayloadError> {
    let details: LegacyDetails<OpcgDetails> = serde_json::from_str(input.extension_json)?;
    let payload = OpcgPayload {
        stats: serde_json::from_str(input.stats_json)?,
        details: details.details,
        effects: serde_json::from_str(input.effects_json)?,
    };
    Ok(NormalizedCard {
        layout: "single".into(),
        payload: serde_json::to_string(&payload)?,
        faces: Vec::new(),
    })
}

pub(super) fn validate_opcg(payload: &str) -> Result<(), PayloadError> {
    serde_json::from_str::<OpcgPayload>(payload)?;
    Ok(())
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct OpcgPayload {
    stats: OpcgStats,
    details: OpcgDetails,
    effects: Vec<OpcgEffect>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct OpcgStats {
    #[serde(skip_serializing_if = "Option::is_none")]
    cost: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    counter: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    life: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    power: Option<u32>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct OpcgDetails {
    category: OpcgCategory,
    colors: Vec<OpcgColor>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    attributes: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    traits: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    block: Option<u8>,
    #[serde(skip_serializing_if = "Option::is_none")]
    rarity: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    set_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    upstream_printing_id: Option<String>,
}

#[derive(Deserialize, Serialize)]
enum OpcgCategory {
    Character,
    #[serde(rename = "DON!!")]
    Don,
    Event,
    Leader,
    Stage,
}

#[derive(Deserialize, Serialize)]
enum OpcgColor {
    Black,
    Blue,
    Green,
    Purple,
    Red,
    Yellow,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct OpcgEffect {
    key: String,
    kind: OpcgEffectKind,
    text: String,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum OpcgEffectKind {
    ActivateMain,
    Counter,
    Effect,
    Keyword,
    Main,
    OnBlock,
    #[serde(rename = "on_k_o")]
    OnKnockout,
    OnPlay,
    Trigger,
    WhenAttacking,
}

pub(super) fn migrate_riftbound(input: CardInput<'_>) -> Result<NormalizedCard, PayloadError> {
    let stats: LegacyRiftboundStats = serde_json::from_str(input.stats_json)?;
    let extension: LegacyRiftboundExtension = serde_json::from_str(input.extension_json)?;
    let effects: Vec<IgnoredAny> = serde_json::from_str(input.effects_json)?;
    if !effects.is_empty() {
        return Err(PayloadError::Invalid(
            "V1 符文战场目录存在未识别的牌效槽位".into(),
        ));
    }
    let rules = extension.rule_extensions;
    let payload = RiftboundPayload {
        cost: RiftboundCost {
            energy: stats.energy,
            power: stats.power,
        },
        stats: RiftboundStats {
            might: stats.might,
            might_bonus: stats.might_bonus,
        },
        card_types: Vec::new(),
        super_types: Vec::new(),
        domains: Vec::new(),
        tags: Vec::new(),
        keywords: Vec::new(),
        deckbuilding: rules.deckbuilding,
        effect_constraints: Some(rules.effect_constraints),
        token_card_ids: rules.token_card_ids,
    };
    Ok(NormalizedCard {
        layout: "single".into(),
        payload: serde_json::to_string(&payload)?,
        faces: Vec::new(),
    })
}

pub(super) fn validate_riftbound(payload: &str) -> Result<(), PayloadError> {
    serde_json::from_str::<RiftboundPayload>(payload)?;
    Ok(())
}

pub(super) fn migrate_riftbound_revision(fields_json: &str) -> Result<String, PayloadError> {
    let payload: RiftboundPayload = serde_json::from_str(fields_json)?;
    Ok(serde_json::to_string(&payload)?)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LegacyRiftboundStats {
    energy: Option<u32>,
    power: Option<u32>,
    might: Option<u32>,
    might_bonus: Option<i32>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LegacyRiftboundExtension {
    rule_extensions: LegacyRiftboundRules,
    #[serde(rename = "errata_applied")]
    _errata_applied: Vec<IgnoredAny>,
    #[serde(rename = "errata_pending")]
    _errata_pending: Vec<IgnoredAny>,
    #[serde(rename = "source_errata")]
    _source_errata: Vec<IgnoredAny>,
    #[serde(rename = "source_bans")]
    _source_bans: Vec<IgnoredAny>,
    #[serde(rename = "source_circuit_bans")]
    _source_circuit_bans: Vec<IgnoredAny>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LegacyRiftboundRules {
    deckbuilding: RiftboundDeckbuilding,
    effect_constraints: RiftboundEffectConstraints,
    token_card_ids: Vec<String>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct RiftboundPayload {
    cost: RiftboundCost,
    stats: RiftboundStats,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    card_types: Vec<RiftboundCardType>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    super_types: Vec<RiftboundSuperType>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    domains: Vec<RiftboundDomain>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    tags: Vec<RiftboundTag>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    keywords: Vec<RiftboundKeyword>,
    deckbuilding: RiftboundDeckbuilding,
    #[serde(skip_serializing_if = "Option::is_none")]
    effect_constraints: Option<RiftboundEffectConstraints>,
    token_card_ids: Vec<String>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct RiftboundCost {
    energy: Option<u32>,
    power: Option<u32>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct RiftboundStats {
    might: Option<u32>,
    might_bonus: Option<i32>,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum RiftboundCardType {
    Battlefield,
    Gear,
    Legend,
    Other,
    Rune,
    Spell,
    Unit,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum RiftboundSuperType {
    Basic,
    Champion,
    Signature,
    Token,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum RiftboundDomain {
    Body,
    Calm,
    Chaos,
    Colorless,
    Fury,
    Mind,
    Neutral,
    Order,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct RiftboundTag {
    name: String,
    category: Option<RiftboundTagCategory>,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum RiftboundTagCategory {
    Legend,
    Region,
    Species,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct RiftboundKeyword {
    name: String,
    source_listed: bool,
    is_cost_keyword: bool,
    is_card_modifier: bool,
    occurrences: Vec<RiftboundKeywordOccurrence>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct RiftboundKeywordOccurrence {
    slot: RiftboundKeywordSlot,
    argument: String,
    parameters: Option<RiftboundKeywordParameters>,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum RiftboundKeywordSlot {
    Effect,
    Rules,
}

#[derive(Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum RiftboundKeywordParameters {
    Amount {
        value: u32,
    },
    Cost {
        energy: u32,
        power_symbols: Vec<RiftboundPowerSymbol>,
    },
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum RiftboundPowerSymbol {
    Body,
    Calm,
    Chaos,
    Fury,
    Mind,
    Order,
    Rainbow,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct RiftboundDeckbuilding {
    extra_legend_count_source: Option<u32>,
    extra_legends: Option<RiftboundExtraLegends>,
    max_copies_override: Option<u32>,
    // Some historical rows used the deckbuilding object for effect constraints.
    #[serde(skip_serializing_if = "Option::is_none")]
    targeting: Option<RiftboundTargeting>,
    #[serde(skip_serializing_if = "Option::is_none")]
    trash_play: Option<RiftboundTrashPlay>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct RiftboundExtraLegends {
    min_count: u32,
    max_count: u32,
    exclude_starting_legend: bool,
    unique_by_name: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    enabled_if_card_in: Vec<RiftboundDeckSection>,
    #[serde(skip_serializing_if = "Option::is_none")]
    shared_pool: Option<bool>,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum RiftboundDeckSection {
    MainDeck,
    Sideboard,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct RiftboundEffectConstraints {
    #[serde(skip_serializing_if = "Option::is_none")]
    play_permission: Option<RiftboundPlayPermission>,
    #[serde(skip_serializing_if = "Option::is_none")]
    targeting: Option<RiftboundTargeting>,
    #[serde(skip_serializing_if = "Option::is_none")]
    trash_play: Option<RiftboundTrashPlay>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct RiftboundPlayPermission {
    includes_playing_face_down_card: bool,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct RiftboundTargeting {
    excludes_self: bool,
    unit_relation: RiftboundUnitRelation,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum RiftboundUnitRelation {
    Friendly,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct RiftboundTrashPlay {
    banish_linked_to_trash_trigger: bool,
    min_trigger_energy: u32,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ygo_maps_the_unknown_number_and_splits_labelled_pendulum_rules() {
        let stats: YgoStats<i32> =
            serde_json::from_str(r#"{"atk":-2,"def":1000,"left_scale":1,"right_scale":1}"#)
                .unwrap();
        let migrated = serde_json::to_value(stats.normalize().unwrap()).unwrap();
        assert_eq!(migrated["atk"]["kind"], "unknown");
        assert_eq!(migrated["def"]["kind"], "fixed");
        assert_eq!(migrated["def"]["value"], 1000);
        assert!(serde_json::from_str::<YgoStats<YgoValue>>(r#"{"atk":-2}"#).is_err());

        let original = "[ Pendulum Effect ]\r\nP effect\r\n----------------------------------------\r\n[ Monster Effect ]\r\nM effect";
        let faces = pendulum_faces("Card", original).unwrap();
        assert_eq!(faces[0].rules_text.as_deref(), Some("P effect"));
        assert_eq!(faces[1].rules_text.as_deref(), Some("M effect"));
        assert!(pendulum_faces("Card", "[ Pendulum Effect ]\nOne section").is_none());
    }

    #[test]
    fn riftbound_revision_keeps_effective_cost_and_constraints() {
        let original = r#"{
            "card_types":["unit"],"cost":{"energy":3,"power":1},
            "deckbuilding":{"extra_legend_count_source":null,"extra_legends":null,
                            "max_copies_override":null},
            "domains":["mind"],
            "effect_constraints":{"targeting":{"excludes_self":true,"unit_relation":"friendly"}},
            "keywords":[{"name":"Repeat","source_listed":true,"is_cost_keyword":true,
                         "is_card_modifier":false,"occurrences":[{"slot":"rules","argument":"2",
                         "parameters":{"kind":"amount","value":2}}]}],
            "stats":{"might":4,"might_bonus":null},"super_types":[],"tags":[],
            "token_card_ids":[]
        }"#;
        let migrated = migrate_riftbound_revision(original).unwrap();
        validate_riftbound(&migrated).unwrap();
        let fields: serde_json::Value = serde_json::from_str(&migrated).unwrap();
        assert_eq!(fields["cost"]["energy"], 3);
        assert_eq!(fields["stats"]["might"], 4);
        assert_eq!(
            fields["effect_constraints"]["targeting"]["excludes_self"],
            true
        );
        assert_eq!(
            fields["keywords"][0]["occurrences"][0]["parameters"]["value"],
            2
        );
        let misspelled = original.replace("excludes_self", "exludes_self");
        assert!(migrate_riftbound_revision(&misspelled).is_err());
    }
}
