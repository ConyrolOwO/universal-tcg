//! Printed combat characteristics for the signed reproduction pool.

use crate::combat::Technique;
use crate::duel::abilities::Ability;
use crate::duel::equipment::Tool;
use tcg_pack::game_pack::{
    ArchivedCardDef, ArchivedCellValue, ArchivedGamePack, ArchivedOperandCell, ArchivedSpan,
    PayloadTag,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Element {
    Colorless,
    Wild,
    Rocket,
    Darkness,
    Grass,
    Fire,
    Water,
    Metal,
    Dragon,
    Fighting,
    Lightning,
    Psychic,
}

impl Element {
    fn named(text: &str) -> Option<Self> {
        Some(match text {
            "Colorless" => Self::Colorless,
            "Darkness" => Self::Darkness,
            "Grass" => Self::Grass,
            "Fire" => Self::Fire,
            "Water" => Self::Water,
            "Metal" => Self::Metal,
            "Dragon" => Self::Dragon,
            "Fighting" => Self::Fighting,
            "Lightning" => Self::Lightning,
            "Psychic" => Self::Psychic,
            _ => return None,
        })
    }

    pub(crate) fn provides(self, other: Self) -> bool {
        self == other
            || self == Self::Wild
            || (self == Self::Rocket && matches!(other, Self::Psychic | Self::Darkness))
    }
    pub(crate) fn provides_index(self, index: usize) -> bool {
        self == Self::Wild
            || self.energy_index() == Some(index)
            || (self == Self::Rocket && matches!(index, 2 | 6))
    }
    pub(crate) const fn energy_index(self) -> Option<usize> {
        match self {
            Self::Fighting => Some(0),
            Self::Lightning => Some(1),
            Self::Psychic => Some(2),
            Self::Grass => Some(3),
            Self::Fire => Some(4),
            Self::Water => Some(5),
            Self::Darkness => Some(6),
            Self::Metal => Some(7),
            Self::Colorless | Self::Dragon | Self::Wild | Self::Rocket => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Attack<'a> {
    pub name: &'a str,
    pub damage: u16,
    pub technique: Technique,
    pub cost: [u8; 8],
    pub total: u8,
}

impl Attack<'_> {
    pub(crate) fn can_pay(self, attached: impl Iterator<Item = Element>) -> bool {
        let mut available = [0u16; 8];
        let mut total = 0;
        let mut wild = 0;
        let mut rocket = 0;
        for kind in attached {
            if let Some(index) = kind.energy_index() {
                available[index] += 1;
            }
            wild += u16::from(kind == Element::Wild);
            rocket += u16::from(kind == Element::Rocket);
            total += 1;
        }
        // Pay typed deficits with the restricted energy before spending any wild units.
        for index in [2, 6] {
            let paid = rocket.min(u16::from(self.cost[index]).saturating_sub(available[index]));
            available[index] += paid;
            rocket -= paid;
        }
        total >= u16::from(self.total)
            && available
                .into_iter()
                .zip(self.cost)
                .map(|(have, needed)| u16::from(needed).saturating_sub(have))
                .sum::<u16>()
                <= wild
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct Pokemon<'a> {
    pub evolves_from: Option<&'a str>,
    pub evolves_from_basic: Option<&'a str>,
    pub hp: u16,
    pub retreat: u8,
    pub prizes: u8,
    pub tera: bool,
    pub stage: u8,
    pub future: bool,
    pub attacks: Box<[Attack<'a>]>,
    pub ability: Ability,
    pub ability_name: Option<&'a str>,
    pub element: Element,
    pub weakness: Option<(Element, u8)>,
    pub resistance: Option<(Element, u16)>,
}

impl Pokemon<'_> {
    /// This profile is used only while the Item occupies a field slot.
    fn fossil(effect: &str) -> Option<Self> {
        let (ability, name) = match effect {
            "setup_doll" => (Ability::None, None),
            "bench_guard" => (Ability::BenchGuard, None),
            "guard_effects" => (Ability::GuardEffects, None),
            "basic_cost" => (Ability::BasicAttackCost, Some("原始之根")),
            "stadium_lock" => (Ability::StadiumLock, Some("贝壳潮漩")),
            "shell_armor" => (Ability::Reduce(30), Some("甲壳铠甲")),
            "guard_abilities" => (Ability::GuardAbilities, Some("琥珀守护")),
            _ => return None,
        };
        Some(Self {
            ability,
            ability_name: name,
            hp: if effect == "setup_doll" { 120 } else { 60 },
            element: Element::Colorless,
            stage: 0,
            prizes: u8::from(effect != "setup_doll"),
            retreat: 0,
            tera: false,
            future: false,
            evolves_from: None,
            evolves_from_basic: None,
            attacks: Box::new([]),
            weakness: None,
            resistance: None,
        })
    }

    pub(crate) fn damage_against(
        &self,
        target: &Self,
        attack: Attack<'_>,
        weakness: Option<(Element, u8)>,
    ) -> Option<u16> {
        let mut damage = attack.damage;
        use crate::combat::Effect;
        if matches!(
            attack.technique,
            Technique::Shred
                | Technique::Printed(
                    Effect::Neutral
                        | Effect::NeutralEx
                        | Effect::NeedEx
                        | Effect::FoeTails
                        | Effect::NeutralTarget,
                    _
                )
        ) {
            return Some(damage);
        }
        if let Some((_, factor)) = weakness.filter(|&(kind, _)| kind == self.element)
            && !matches!(
                attack.technique,
                Technique::Printed(
                    Effect::LightningBench | Effect::CynthiaMarks | Effect::OurPower,
                    _
                )
            )
        {
            damage = damage.checked_mul(u16::from(factor))?;
        }
        if let Some((_, amount)) = target.resistance.filter(|&(kind, _)| {
            kind == self.element && attack.technique != Technique::IgnoreResistance
        }) {
            damage = damage.saturating_sub(amount);
        }
        Some(damage)
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum CardRules<'a> {
    Pokemon(Pokemon<'a>),
    Energy(Element),
    Special(crate::duel::special::Special),
    Item,
    Fossil(Pokemon<'a>),
    Supporter,
    Tool(Tool),
    Stadium(crate::duel::stadium::Stadium),
}

impl<'a> CardRules<'a> {
    pub(crate) fn from_archive(
        pack: &'a ArchivedGamePack,
        card: &'a ArchivedCardDef,
        name: &'a str,
    ) -> Option<Self> {
        let reader = Payload { pack, card };
        let root = reader.object(card.payload_root.to_native())?;
        let kind = reader.string(reader.field(root, "supertype")?)?;
        Some(match kind {
            "pokemon" => Self::Pokemon(reader.pokemon(root)?),
            "trainer" if crate::pool::has_subtype(pack, card, "Fossil") => Self::Fossil(
                Pokemon::fossil(reader.string(reader.field(root, "fossil")?)?)?,
            ),
            "trainer" if reader.field(root, "stadium").is_some() => {
                Self::Stadium(crate::duel::stadium::Stadium::parse(
                    reader.string(reader.field(root, "stadium")?)?,
                )?)
            }
            // The data's Basic Energy payload does not carry an element field.
            // Its signed English printing supplies the element in its title.
            "energy" if reader.field(root, "special").is_some() => {
                Self::Special(crate::duel::special::Special::parse(
                    reader.string(reader.field(root, "special")?)?,
                )?)
            }
            "energy" => {
                let named = if let Some(field) = reader.field(root, "provides") {
                    reader.string(field)?
                } else {
                    name.strip_prefix("Basic ")?.strip_suffix(" Energy")?
                };
                let element = Element::named(named)?;
                element.energy_index()?;
                Self::Energy(element)
            }
            "trainer"
                if reader
                    .field(root, "trainer")
                    .and_then(|value| reader.string(value))
                    == Some("supporter") =>
            {
                Self::Supporter
            }
            "trainer"
                if reader.field(root, "trainer").and_then(|v| reader.string(v)) == Some("tool") =>
            {
                let tool = reader.node_value(reader.field(root, "tool")?)?;
                Self::Tool(Tool::parse(reader.string(reader.field(tool, "effect")?)?)?)
            }
            "trainer" => Self::Item,
            _ => return None,
        })
    }
}

struct Payload<'a> {
    pack: &'a ArchivedGamePack,
    card: &'a ArchivedCardDef,
}

impl<'a> Payload<'a> {
    fn object(&self, node: u32) -> Option<&'a [ArchivedOperandCell]> {
        let node = self.card.payload.nodes.get(node as usize)?;
        if node.tag.to_native() != PayloadTag::Object as u32 {
            return None;
        }
        self.cells(&node.fields)
    }

    fn cells(&self, span: &ArchivedSpan) -> Option<&'a [ArchivedOperandCell]> {
        let start = span.start.to_native() as usize;
        let end = start.checked_add(span.len.to_native() as usize)?;
        self.card.payload.operands.get(start..end)
    }

    fn field(
        &self,
        object: &'a [ArchivedOperandCell],
        name: &str,
    ) -> Option<&'a ArchivedCellValue> {
        object
            .iter()
            .find(|cell| {
                self.pack
                    .strings
                    .get(cell.key.to_native() as usize)
                    .is_some_and(|key| key.as_str() == name)
            })
            .map(|cell| &cell.value)
    }

    fn string(&self, value: &ArchivedCellValue) -> Option<&'a str> {
        let ArchivedCellValue::String(id) = value else {
            return None;
        };
        self.pack
            .strings
            .get(id.to_native() as usize)
            .map(|value| value.as_str())
    }

    fn list(&self, value: &ArchivedCellValue) -> Option<&'a [ArchivedOperandCell]> {
        let ArchivedCellValue::List(span) = value else {
            return None;
        };
        self.cells(span)
    }

    fn node_value(&self, value: &ArchivedCellValue) -> Option<&'a [ArchivedOperandCell]> {
        let ArchivedCellValue::Node(id) = value else {
            return None;
        };
        self.object(id.to_native())
    }

    fn number(&self, object: &'a [ArchivedOperandCell], field: &str) -> Option<i64> {
        match self.field(object, field)? {
            ArchivedCellValue::Int(value) => Some(value.to_native()),
            ArchivedCellValue::Unsigned(value) => i64::try_from(value.to_native()).ok(),
            _ => None,
        }
    }

    fn pokemon(&self, root: &'a [ArchivedOperandCell]) -> Option<Pokemon<'a>> {
        let stats = self.node_value(self.field(root, "stats")?)?;
        let hp = u16::try_from(self.number(stats, "hp")?).ok()?;
        let retreat = u8::try_from(self.number(stats, "retreat_cost")?).ok()?;
        let [element] = self.list(self.field(root, "types")?)? else {
            return None;
        };
        let element = Element::named(self.string(&element.value)?)?;
        let subtypes = self.list(self.field(root, "subtypes")?)?;
        let tera = subtypes
            .iter()
            .any(|entry| self.string(&entry.value) == Some("tera"));
        let prizes = if subtypes
            .iter()
            .any(|entry| self.string(&entry.value) == Some("mega"))
        {
            3
        } else if subtypes
            .iter()
            .any(|entry| self.string(&entry.value) == Some("ex"))
        {
            2
        } else {
            1
        };
        let attacks = self
            .list(self.field(root, "attacks")?)?
            .iter()
            .map(|entry| self.attack(&entry.value))
            .collect::<Option<_>>()?;
        let weakness = self.adjustment(root, "weaknesses", "multiply", "factor", |factor| {
            u8::try_from(factor).ok().filter(|&factor| factor > 0)
        })?;
        let resistance = self.adjustment(root, "resistances", "add", "value", |delta| {
            u16::try_from(delta.checked_neg()?).ok()
        })?;
        let (ability, ability_name) = if let Some(v) = self.field(root, "ability") {
            let spec = self.node_value(v)?;
            let name = self.string(self.field(spec, "name")?)?;
            let ability = Ability::parse(
                self.string(self.field(spec, "kind")?)?,
                u16::try_from(self.number(spec, "value")?).ok()?,
                u16::try_from(self.number(spec, "n")?).ok()?,
            )?;
            (ability, Some(name))
        } else {
            (Ability::None, None)
        };
        Some(Pokemon {
            ability,
            ability_name,
            evolves_from_basic: self
                .field(root, "evolves_from_basic")
                .and_then(|value| self.string(value)),
            evolves_from: self
                .field(root, "evolves_from")
                .and_then(|value| self.string(value)),
            hp,
            retreat,
            prizes,
            tera,
            stage: if subtypes
                .iter()
                .any(|x| self.string(&x.value) == Some("Stage 2"))
            {
                2
            } else {
                u8::from(self.field(root, "evolves_from").is_some())
            },
            future: subtypes
                .iter()
                .any(|x| self.string(&x.value) == Some("future")),
            attacks,
            element,
            weakness,
            resistance,
        })
    }

    fn attack(&self, value: &ArchivedCellValue) -> Option<Attack<'a>> {
        let attack = self.node_value(value)?;
        let name = self.string(self.field(attack, "name")?)?;
        if !self.string(self.field(attack, "text")?)?.is_empty() {
            return None;
        }
        let damage = self.node_value(self.field(attack, "damage")?)?;
        if self.string(self.field(damage, "kind")?)? != "fixed" {
            return None;
        }
        let damage = u16::try_from(self.number(damage, "value")?).ok()?;
        let mut cost = [0u8; 8];
        let elements = self.list(self.field(attack, "cost")?)?;
        for value in elements {
            let element = Element::named(self.string(&value.value)?)?;
            if element != Element::Colorless {
                let index = element.energy_index()?;
                cost[index] = cost[index].checked_add(1)?;
            }
        }
        let total = u8::try_from(elements.len()).ok()?;
        let technique = if let Some(v) = self.field(attack, "technique") {
            let spec = self.node_value(v)?;
            Technique::parse(
                self.string(self.field(spec, "kind")?)?,
                u16::try_from(self.number(spec, "value")?).ok()?,
                u16::try_from(self.number(spec, "n")?).ok()?,
            )?
        } else {
            Technique::Hit
        };
        Some(Attack {
            technique,
            name,
            damage,
            cost,
            total,
        })
    }

    fn adjustment<T>(
        &self,
        root: &'a [ArchivedOperandCell],
        field: &str,
        kind: &str,
        value: &str,
        read: impl FnOnce(i64) -> Option<T>,
    ) -> Option<Option<(Element, T)>> {
        let Some(values) = self.field(root, field) else {
            return Some(None);
        };
        let [entry] = self.list(values)? else {
            return None;
        };
        let entry = self.node_value(&entry.value)?;
        let element = Element::named(self.string(self.field(entry, "type")?)?)?;
        let adjustment = self.node_value(self.field(entry, "adjustment")?)?;
        if self.string(self.field(adjustment, "kind")?)? != kind {
            return None;
        }
        Some(Some((element, read(self.number(adjustment, value)?)?)))
    }
}
