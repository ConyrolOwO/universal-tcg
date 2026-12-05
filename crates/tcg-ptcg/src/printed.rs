//! Printed combat characteristics for the signed reproduction pool.

use tcg_pack::game_pack::{
    ArchivedCardDef, ArchivedCellValue, ArchivedGamePack, ArchivedOperandCell, ArchivedSpan,
    PayloadTag,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Element {
    Colorless,
    Darkness,
    Fighting,
    Lightning,
    Psychic,
}

impl Element {
    fn named(text: &str) -> Option<Self> {
        Some(match text {
            "Colorless" => Self::Colorless,
            "Darkness" => Self::Darkness,
            "Fighting" => Self::Fighting,
            "Lightning" => Self::Lightning,
            "Psychic" => Self::Psychic,
            _ => return None,
        })
    }

    pub(crate) const fn energy_index(self) -> Option<usize> {
        match self {
            Self::Fighting => Some(0),
            Self::Lightning => Some(1),
            Self::Psychic => Some(2),
            Self::Colorless | Self::Darkness => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Attack<'a> {
    pub name: &'a str,
    pub damage: u16,
    cost: [u8; 3],
    total: u8,
}

impl Attack<'_> {
    pub(crate) fn can_pay(self, attached: impl Iterator<Item = Element>) -> bool {
        let mut available = [0u16; 3];
        let mut total = 0;
        for kind in attached {
            if let Some(index) = kind.energy_index() {
                available[index] += 1;
            }
            total += 1;
        }
        total >= u16::from(self.total)
            && available
                .into_iter()
                .zip(self.cost)
                .all(|(have, needed)| have >= u16::from(needed))
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct Pokemon<'a> {
    pub hp: u16,
    pub retreat: u8,
    pub prizes: u8,
    pub attacks: Box<[Attack<'a>]>,
    element: Element,
    weakness: Option<(Element, u8)>,
    resistance: Option<(Element, u16)>,
}

impl Pokemon<'_> {
    pub(crate) fn damage_against(&self, target: &Self, attack: Attack<'_>) -> Option<u16> {
        let mut damage = attack.damage;
        if let Some((_, factor)) = target.weakness.filter(|&(kind, _)| kind == self.element) {
            damage = damage.checked_mul(u16::from(factor))?;
        }
        if let Some((_, amount)) = target.resistance.filter(|&(kind, _)| kind == self.element) {
            damage = damage.saturating_sub(amount);
        }
        Some(damage)
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum CardRules<'a> {
    Pokemon(Pokemon<'a>),
    Energy(Element),
    Item,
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
            // The data's Basic Energy payload does not carry an element field.
            // Its signed English printing supplies the element in its title.
            "energy" => {
                let named = name.strip_prefix("Basic ")?.strip_suffix(" Energy")?;
                let element = Element::named(named)?;
                element.energy_index()?;
                Self::Energy(element)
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
        let prizes = if subtypes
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
        Some(Pokemon {
            hp,
            retreat,
            prizes,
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
        let mut cost = [0u8; 3];
        let elements = self.list(self.field(attack, "cost")?)?;
        for value in elements {
            let element = Element::named(self.string(&value.value)?)?;
            if element != Element::Colorless {
                let index = element.energy_index()?;
                cost[index] = cost[index].checked_add(1)?;
            }
        }
        let total = u8::try_from(elements.len()).ok()?;
        Some(Attack {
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
