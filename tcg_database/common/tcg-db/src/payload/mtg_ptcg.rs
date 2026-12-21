use serde::{Deserialize, Serialize};

use super::{CardInput, Face, NormalizedCard, PayloadError};

pub(super) fn migrate_mtg(input: CardInput<'_>) -> Result<NormalizedCard, PayloadError> {
    let stats: MtgLegacyStats = serde_json::from_str(input.stats_json)?;
    let source: Details<MtgLegacyDetails> = serde_json::from_str(input.extension_json)?;
    let details = source.details;
    let mut faces = Vec::with_capacity(details.faces.len());
    let mut face_payloads = Vec::with_capacity(details.faces.len());

    for (position, face) in details.faces.into_iter().enumerate() {
        let kind = match position {
            0 => "front",
            1 => "back",
            _ => "face",
        };
        faces.push(Face {
            kind: kind.into(),
            name: face.name,
            rules_text: Some(face.raw_text),
        });
        face_payloads.push(MtgFace {
            type_line: face.type_line,
            card_types: face.card_types,
            supertypes: face.supertypes,
            subtypes: face.subtypes,
            stats: face.base_stats.normalize()?,
        });
    }

    let payload = MtgPayload {
        stats: stats.normalize()?,
        type_line: details.type_line,
        supertypes: details.supertypes,
        subtypes: details.subtypes,
        is_basic_land: details.is_basic_land,
        color_identity: details.color_identity,
        faces: face_payloads,
    };
    Ok(NormalizedCard {
        layout: details.layout,
        payload: serde_json::to_string(&payload)?,
        faces,
    })
}

pub(super) fn migrate_ptcg(input: CardInput<'_>) -> Result<NormalizedCard, PayloadError> {
    let stats: PtcgStats = serde_json::from_str(input.stats_json)?;
    let source: Details<PtcgLegacyDetails> = serde_json::from_str(input.extension_json)?;
    let details = source.details;
    let payload = PtcgPayload {
        stats,
        supertype: details.supertype,
        subtypes: details.subtypes,
        types: details.types,
        evolves_from: details.evolves_from,
        evolves_to: details.evolves_to,
        retreat_cost: details.retreat_cost,
        attacks: details
            .attacks
            .into_iter()
            .map(PtcgLegacyAttack::normalize)
            .collect::<Result<_, _>>()?,
        abilities: details.abilities,
        weaknesses: normalize_modifiers(details.weaknesses)?,
        resistances: normalize_modifiers(details.resistances)?,
        rules: ptcg_rules(input.effects_json)?,
    };
    Ok(NormalizedCard {
        layout: "single".into(),
        payload: serde_json::to_string(&payload)?,
        faces: Vec::new(),
    })
}

pub(super) fn validate_mtg(payload: &str) -> Result<(), PayloadError> {
    let card: MtgPayload = serde_json::from_str(payload)?;
    for stats in std::iter::once(&card.stats).chain(card.faces.iter().map(|face| &face.stats)) {
        if let Some(mana_cost) = &stats.mana_cost {
            validate_mana_cost(mana_cost)?;
        }
    }
    Ok(())
}

pub(super) fn validate_ptcg(payload: &str) -> Result<(), PayloadError> {
    let _: PtcgPayload = serde_json::from_str(payload)?;
    Ok(())
}

#[derive(Deserialize)]
struct Details<T> {
    details: T,
}

#[derive(Deserialize)]
struct MtgLegacyDetails {
    layout: String,
    type_line: String,
    supertypes: Vec<String>,
    subtypes: Vec<String>,
    is_basic_land: bool,
    color_identity: Vec<MtgColor>,
    faces: Vec<MtgLegacyFace>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MtgLegacyFace {
    name: String,
    raw_text: String,
    type_line: String,
    card_types: Vec<String>,
    supertypes: Vec<String>,
    subtypes: Vec<String>,
    base_stats: MtgLegacyStats,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MtgLegacyStats {
    mana_cost: Option<String>,
    cmc: Option<f64>,
    power: Option<String>,
    toughness: Option<String>,
    loyalty: Option<String>,
    defense: Option<String>,
    colors: Option<Vec<MtgColor>>,
}

impl MtgLegacyStats {
    fn normalize(self) -> Result<MtgStats, PayloadError> {
        if let Some(mana_cost) = &self.mana_cost {
            validate_mana_cost(mana_cost)?;
        }
        Ok(MtgStats {
            mana_cost: self.mana_cost,
            mana_value: self.cmc,
            power: self.power.as_deref().map(mtg_number).transpose()?,
            toughness: self.toughness.as_deref().map(mtg_number).transpose()?,
            loyalty: self.loyalty.as_deref().map(mtg_number).transpose()?,
            defense: self.defense.as_deref().map(mtg_number).transpose()?,
            colors: self.colors,
        })
    }
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct MtgPayload {
    stats: MtgStats,
    type_line: String,
    supertypes: Vec<String>,
    subtypes: Vec<String>,
    is_basic_land: bool,
    color_identity: Vec<MtgColor>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    faces: Vec<MtgFace>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct MtgFace {
    type_line: String,
    card_types: Vec<String>,
    supertypes: Vec<String>,
    subtypes: Vec<String>,
    stats: MtgStats,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct MtgStats {
    #[serde(skip_serializing_if = "Option::is_none")]
    mana_cost: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    mana_value: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    power: Option<MtgNumber>,
    #[serde(skip_serializing_if = "Option::is_none")]
    toughness: Option<MtgNumber>,
    #[serde(skip_serializing_if = "Option::is_none")]
    loyalty: Option<MtgNumber>,
    #[serde(skip_serializing_if = "Option::is_none")]
    defense: Option<MtgNumber>,
    #[serde(skip_serializing_if = "Option::is_none")]
    colors: Option<Vec<MtgColor>>,
}

#[derive(Deserialize, Serialize)]
enum MtgColor {
    W,
    U,
    B,
    R,
    G,
}

#[derive(Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields, rename_all = "snake_case", tag = "kind")]
enum MtgNumber {
    Fixed { value: i32 },
    Fraction { half_units: i32 },
    Star,
    X,
    Unknown,
    Infinity,
    PlusStar { constant: i32 },
    StarPlus { constant: i32 },
    MinusStar { constant: i32 },
    StarSquared,
    Dice { count: u32, sides: u32, offset: i32 },
}

fn mtg_number(text: &str) -> Result<MtgNumber, PayloadError> {
    let invalid = || PayloadError::Invalid(format!("万智牌数值语法无效：{text:?}"));
    let constant = |part: &str| part.parse().map_err(|_| invalid());
    if let Ok(value) = text.parse::<i32>() {
        return Ok(MtgNumber::Fixed { value });
    }

    Ok(match text {
        "*" => MtgNumber::Star,
        "X" => MtgNumber::X,
        "?" => MtgNumber::Unknown,
        "∞" => MtgNumber::Infinity,
        "*²" => MtgNumber::StarSquared,
        _ if let Some(value) = text.strip_suffix("+*") => MtgNumber::PlusStar {
            constant: constant(value)?,
        },
        _ if let Some(value) = text.strip_prefix("*+") => MtgNumber::StarPlus {
            constant: constant(value)?,
        },
        _ if let Some(value) = text.strip_suffix("-*") => MtgNumber::MinusStar {
            constant: constant(value)?,
        },
        _ if let Some(whole) = text.strip_suffix(".5") => {
            let negative = whole.starts_with('-');
            let digits = whole.trim_start_matches(['-', '+']);
            let units = if digits.is_empty() {
                0
            } else {
                digits.parse::<i32>().map_err(|_| invalid())?
            };
            let half_units = units
                .checked_mul(2)
                .and_then(|value| value.checked_add(1))
                .ok_or_else(invalid)?;
            MtgNumber::Fraction {
                half_units: if negative { -half_units } else { half_units },
            }
        }
        _ if let Some((count, roll)) = text.split_once('d') => {
            let (sides, offset) = roll.split_once('+').ok_or_else(invalid)?;
            MtgNumber::Dice {
                count: count.parse().map_err(|_| invalid())?,
                sides: sides.parse().map_err(|_| invalid())?,
                offset: constant(offset)?,
            }
        }
        _ => return Err(invalid()),
    })
}

fn validate_mana_cost(cost: &str) -> Result<(), PayloadError> {
    for mut group in cost.split(" // ") {
        while !group.is_empty() {
            let Some((symbol, rest)) = group
                .strip_prefix('{')
                .and_then(|part| part.split_once('}'))
            else {
                return Err(PayloadError::Invalid(format!(
                    "万智牌法力费用语法无效：{cost:?}"
                )));
            };
            if !valid_mana_symbol(symbol) {
                return Err(PayloadError::Invalid(format!(
                    "万智牌法力符号无效：{symbol:?}"
                )));
            }
            group = rest;
        }
    }
    Ok(())
}

fn valid_mana_symbol(symbol: &str) -> bool {
    const COLORED: [&str; 5] = ["W", "U", "B", "R", "G"];
    if let Some((left, right)) = symbol.split_once('/') {
        if let Some(right_color) = right.strip_suffix("/P") {
            return COLORED.contains(&left)
                && COLORED.contains(&right_color)
                && left != right_color;
        }
        return (right == "P" && (COLORED.contains(&left) || left == "C"))
            || (COLORED.contains(&right)
                && (COLORED.contains(&left) || matches!(left, "2" | "C"))
                && left != right);
    }
    COLORED.contains(&symbol)
        || matches!(symbol, "C" | "X" | "Y" | "Z" | "S" | "L" | "HW" | "D")
        || (!symbol.is_empty()
            && symbol.bytes().all(|byte| byte.is_ascii_digit())
            && symbol.parse::<u32>().is_ok())
}

#[derive(Deserialize)]
struct PtcgLegacyDetails {
    supertype: PtcgSupertype,
    subtypes: Vec<String>,
    types: Vec<PtcgEnergy>,
    evolves_from: Option<String>,
    #[serde(default)]
    evolves_to: Vec<String>,
    retreat_cost: Vec<PtcgEnergy>,
    attacks: Vec<PtcgLegacyAttack>,
    abilities: Vec<PtcgAbility>,
    weaknesses: Vec<PtcgLegacyModifier>,
    resistances: Vec<PtcgLegacyModifier>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct PtcgPayload {
    stats: PtcgStats,
    supertype: PtcgSupertype,
    subtypes: Vec<String>,
    types: Vec<PtcgEnergy>,
    #[serde(skip_serializing_if = "Option::is_none")]
    evolves_from: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    evolves_to: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    retreat_cost: Vec<PtcgEnergy>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    attacks: Vec<PtcgAttack>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    abilities: Vec<PtcgAbility>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    weaknesses: Vec<PtcgModifier>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    resistances: Vec<PtcgModifier>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    rules: Vec<PtcgRule>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct PtcgStats {
    #[serde(skip_serializing_if = "Option::is_none")]
    hp: Option<u16>,
    #[serde(skip_serializing_if = "Option::is_none")]
    retreat_cost: Option<u16>,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum PtcgSupertype {
    #[serde(alias = "Pokémon")]
    Pokemon,
    #[serde(alias = "Energy")]
    Energy,
    #[serde(alias = "Trainer")]
    Trainer,
}

#[derive(Deserialize, Serialize)]
enum PtcgEnergy {
    Colorless,
    Darkness,
    Dragon,
    Fairy,
    Fighting,
    Fire,
    Free,
    Grass,
    Lightning,
    Metal,
    Psychic,
    Water,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PtcgLegacyAttack {
    name: String,
    cost: Vec<PtcgEnergy>,
    #[serde(rename = "convertedEnergyCost")]
    converted_energy_cost: u16,
    damage: Option<String>,
    text: Option<String>,
}

impl PtcgLegacyAttack {
    fn normalize(self) -> Result<PtcgAttack, PayloadError> {
        Ok(PtcgAttack {
            name: self.name,
            cost: self.cost,
            converted_energy_cost: self.converted_energy_cost,
            damage: self.damage.as_deref().map(ptcg_damage).transpose()?,
            text: self.text,
        })
    }
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct PtcgAttack {
    name: String,
    cost: Vec<PtcgEnergy>,
    converted_energy_cost: u16,
    #[serde(skip_serializing_if = "Option::is_none")]
    damage: Option<PtcgDamage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    text: Option<String>,
}

#[derive(Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields, rename_all = "snake_case", tag = "kind")]
enum PtcgDamage {
    Fixed { value: u16 },
    Add { base: u16 },
    Subtract { base: u16 },
    Multiply { base: u16 },
    None,
    Unknown,
}

fn ptcg_damage(text: &str) -> Result<PtcgDamage, PayloadError> {
    let invalid = || PayloadError::Invalid(format!("宝可梦招式伤害语法无效：{text:?}"));
    let base = |digits: &str| digits.parse().map_err(|_| invalid());
    Ok(match text {
        "" => PtcgDamage::None,
        "?" => PtcgDamage::Unknown,
        _ if let Some(digits) = text.strip_suffix('+') => PtcgDamage::Add {
            base: base(digits)?,
        },
        _ if let Some(digits) = text.strip_suffix('-') => PtcgDamage::Subtract {
            base: base(digits)?,
        },
        _ if let Some(digits) = text.strip_suffix('×') => PtcgDamage::Multiply {
            base: base(digits)?,
        },
        _ => PtcgDamage::Fixed { value: base(text)? },
    })
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct PtcgAbility {
    name: String,
    #[serde(rename = "type")]
    kind: PtcgAbilityKind,
    text: String,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum PtcgAbilityKind {
    #[serde(alias = "Ability")]
    Ability,
    #[serde(alias = "Pokémon Power")]
    PokemonPower,
    #[serde(alias = "Poké-Power", alias = "Poké-POWER")]
    PokePower,
    #[serde(alias = "Poké-Body", alias = "Poké-BODY")]
    PokeBody,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PtcgLegacyModifier {
    #[serde(rename = "type")]
    energy: PtcgEnergy,
    value: String,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct PtcgModifier {
    #[serde(rename = "type")]
    energy: PtcgEnergy,
    adjustment: PtcgAdjustment,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields, rename_all = "snake_case", tag = "kind")]
enum PtcgAdjustment {
    Add { value: i16 },
    Multiply { factor: u16 },
}

fn normalize_modifiers(input: Vec<PtcgLegacyModifier>) -> Result<Vec<PtcgModifier>, PayloadError> {
    input
        .into_iter()
        .map(|modifier| {
            let invalid = || {
                PayloadError::Invalid(format!("宝可梦弱点或抵抗力数值无效：{:?}", modifier.value))
            };
            let adjustment = if let Some(digits) = modifier.value.strip_prefix('×') {
                PtcgAdjustment::Multiply {
                    factor: digits.parse().map_err(|_| invalid())?,
                }
            } else {
                PtcgAdjustment::Add {
                    value: modifier.value.parse().map_err(|_| invalid())?,
                }
            };
            Ok(PtcgModifier {
                energy: modifier.energy,
                adjustment,
            })
        })
        .collect()
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PtcgLegacyEffect {
    key: String,
    kind: PtcgEffectKind,
    text: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum PtcgEffectKind {
    Attack,
    Ability,
    Rule,
    Trainer,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct PtcgRule {
    kind: PtcgRuleKind,
    position: usize,
    text: String,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum PtcgRuleKind {
    Rule,
    Trainer,
}

fn ptcg_rules(effects_json: &str) -> Result<Vec<PtcgRule>, PayloadError> {
    let effects: Vec<PtcgLegacyEffect> = serde_json::from_str(effects_json)?;
    let mut rules = Vec::new();
    for effect in effects {
        let kind = match effect.kind {
            PtcgEffectKind::Attack | PtcgEffectKind::Ability => continue,
            PtcgEffectKind::Rule => PtcgRuleKind::Rule,
            PtcgEffectKind::Trainer => PtcgRuleKind::Trainer,
        };
        let position = effect
            .key
            .strip_prefix("rule:")
            .and_then(|position| position.parse().ok())
            .ok_or_else(|| {
                PayloadError::Invalid(format!("宝可梦规则槽位无效：{:?}", effect.key))
            })?;
        rules.push(PtcgRule {
            kind,
            position,
            text: effect.text,
        });
    }
    Ok(rules)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mtg_keeps_signed_and_contextual_printed_numbers_distinct() {
        for (input, expected) in [
            ("-2", MtgNumber::Fixed { value: -2 }),
            (".5", MtgNumber::Fraction { half_units: 1 }),
            ("3.5", MtgNumber::Fraction { half_units: 7 }),
            ("*+1", MtgNumber::StarPlus { constant: 1 }),
            ("7-*", MtgNumber::MinusStar { constant: 7 }),
            ("*²", MtgNumber::StarSquared),
            ("∞", MtgNumber::Infinity),
            ("X", MtgNumber::X),
            (
                "1d4+1",
                MtgNumber::Dice {
                    count: 1,
                    sides: 4,
                    offset: 1,
                },
            ),
        ] {
            assert_eq!(mtg_number(input).unwrap(), expected);
        }
        assert!(validate_mana_cost("{2}{W/U}{G/W/P} // {HW}{D}{1000000}").is_ok());
        assert!(validate_mana_cost("{Gold}").is_err());
        assert!(mtg_number("*.5").is_err());
    }

    #[test]
    fn ptcg_distinguishes_numeric_damage_and_dynamic_operators() {
        for (input, expected) in [
            ("20", PtcgDamage::Fixed { value: 20 }),
            ("10+", PtcgDamage::Add { base: 10 }),
            ("50-", PtcgDamage::Subtract { base: 50 }),
            ("30×", PtcgDamage::Multiply { base: 30 }),
            ("", PtcgDamage::None),
            ("?", PtcgDamage::Unknown),
        ] {
            assert_eq!(ptcg_damage(input).unwrap(), expected);
        }
        assert!(
            serde_json::from_str::<PtcgDamage>(r#"{"kind":"add","base":10,"raw":"10+"}"#).is_err()
        );
    }
}
