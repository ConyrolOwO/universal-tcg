use std::collections::BTreeMap;

use tcg_core::{CardDefId, EntityRef, SeatId, WorldState, ZoneId};
use tcg_ir::{
    ArchivedCellValue, ArchivedGamePack, ArchivedOperandCell, RuleProgram,
    eval::ExprHost,
    static_spec::StaticSpecRef,
    vm::{Orientation, VmModifier},
};
use tcg_pack::{
    ArchivedSlotKind,
    game_pack::{
        ArchivedBaseStatValue, ArchivedCardDef, ArchivedSlotStatus, PayloadTag, symbol_tag,
    },
};

use super::{Characteristics, Layer, LayerError};

pub(super) struct Symbols<'a> {
    pub(super) power: u32,
    pub(super) toughness: u32,
    mana_value: Option<u32>,
    attachment: Option<u32>,
    types: BTreeMap<u32, &'a str>,
    traits: BTreeMap<&'a str, u32>,
    layers: BTreeMap<u32, &'a str>,
}

impl<'a> Symbols<'a> {
    pub(super) fn from_pack(pack: &'a ArchivedGamePack) -> Result<Self, LayerError> {
        let mut power = None;
        let mut toughness = None;
        let mut mana_value = None;
        let mut attachment = None;
        let mut types = BTreeMap::new();
        let mut traits = BTreeMap::new();
        let mut layers = BTreeMap::new();
        for symbol in pack.schema.symbols.iter() {
            let kind = string(pack, symbol.kind.to_native())?;
            let name = string(pack, symbol.name.to_native())?;
            let id = symbol.id.to_native();
            match (kind, name) {
                ("stat", "power") => power = Some(id),
                ("stat", "toughness") => toughness = Some(id),
                ("stat", "mana_value") => mana_value = Some(id),
                ("relation", "attached") => attachment = Some(id),
                ("card_type", _) => {
                    types.insert(id, name);
                }
                ("trait", _) => {
                    traits.insert(name, id);
                }
                ("layer", _) => {
                    layers.insert(id, name);
                }
                _ => {}
            }
        }
        Ok(Self {
            power: power.ok_or(LayerError::Invalid("power stat"))?,
            toughness: toughness.ok_or(LayerError::Invalid("toughness stat"))?,
            mana_value,
            attachment,
            types,
            traits,
            layers,
        })
    }

    pub(super) fn layer_name(&self, id: u32) -> Option<&str> {
        self.layers.get(&id).copied()
    }
}

/// A layer's effective view of ordinary pack cards and their current zones.
#[derive(Clone)]
pub struct LayerView<'a> {
    world: &'a WorldState,
    symbols: &'a Symbols<'a>,
    objects: BTreeMap<EntityRef, Characteristics>,
    attachments: Option<&'a BTreeMap<EntityRef, EntityRef>>,
}

impl<'a> LayerView<'a> {
    pub(super) fn printed(
        world: &'a WorldState,
        pack: &'a ArchivedGamePack,
        symbols: &'a Symbols<'a>,
        attachments: Option<&'a BTreeMap<EntityRef, EntityRef>>,
    ) -> Result<Self, LayerError> {
        let mut objects = BTreeMap::new();
        for (id, entity) in world.entities() {
            let object = world
                .bind_entity(id)
                .ok_or(LayerError::Invalid("missing live reference"))?;
            let mut characteristics = printed_card(pack, symbols, entity.definition)?;
            characteristics.keywords.extend(
                (0..128)
                    .filter(|&id| entity.keywords.contains(id))
                    .map(u32::from),
            );
            objects.insert(object, characteristics);
        }
        Ok(Self {
            world,
            symbols,
            objects,
            attachments,
        })
    }

    pub fn object(&self, entity: EntityRef) -> Option<&Characteristics> {
        self.objects.get(&entity)
    }

    pub(super) fn apply(
        &mut self,
        layer: Layer,
        modifiers: &[(EntityRef, VmModifier)],
    ) -> Result<(), LayerError> {
        for (target, modifier) in modifiers {
            self.objects
                .get_mut(target)
                .ok_or(LayerError::Invalid("missing modifier target"))?
                .apply(self.symbols, layer, modifier)?;
        }
        Ok(())
    }

    pub(super) fn static_active(&self, source: EntityRef, part: &StaticSpecRef<'_>) -> bool {
        if self.card_definition(source) != Some(part.card)
            || !self
                .object(source)
                .is_some_and(|object| object.has_ability(part.slot_index))
        {
            return false;
        }
        part.active_zones.is_empty()
            || self
                .entity_zone(source)
                .and_then(|zone| self.zone_kind(zone))
                .is_some_and(|kind| part.active_zones.iter().any(|zone| zone.id == kind))
    }
}

impl ExprHost for LayerView<'_> {
    fn entities(&self) -> Vec<EntityRef> {
        self.objects.keys().copied().collect()
    }

    fn is_live(&self, entity: EntityRef) -> bool {
        self.objects.contains_key(&entity)
    }

    fn same_allocation(&self, candidate: EntityRef, earlier: EntityRef) -> bool {
        self.world.same_object(candidate, earlier)
    }

    fn card_definition(&self, entity: EntityRef) -> Option<CardDefId> {
        Some(self.world.resolve_entity(entity)?.definition)
    }

    fn entity_zone(&self, entity: EntityRef) -> Option<ZoneId> {
        self.world.resolve_entity(entity)?;
        Some(self.world.locate(entity.entity)?.zone)
    }

    fn zone_kind(&self, zone: ZoneId) -> Option<u32> {
        Some(self.world.zone(zone)?.kind.into())
    }

    fn zone_members(&self, zone: ZoneId) -> Option<Vec<EntityRef>> {
        Some(
            self.world
                .members(zone)?
                .iter()
                .filter_map(|&id| self.world.bind_entity(id))
                .collect(),
        )
    }

    fn orientation(&self, entity: EntityRef) -> Option<Orientation> {
        match self.world.resolve_entity(entity)?.orientation {
            0 => Some(Orientation::Ready),
            1 => Some(Orientation::Exhausted),
            _ => None,
        }
    }

    fn owner(&self, entity: EntityRef) -> Option<SeatId> {
        Some(self.world.resolve_entity(entity)?.owner)
    }

    fn controller(&self, entity: EntityRef) -> Option<SeatId> {
        Some(self.world.resolve_entity(entity)?.controller)
    }

    fn derived_stat(&self, entity: EntityRef, stat: u32) -> Option<i32> {
        let object = self.object(entity)?;
        if stat == self.symbols.power {
            return object.power;
        }
        if stat == self.symbols.toughness {
            return object.toughness;
        }
        if self.symbols.mana_value == Some(stat) {
            return object.mana_value;
        }
        None
    }

    fn has_card_type(&self, entity: EntityRef, card_type: u32) -> Option<bool> {
        Some(self.object(entity)?.has_type(card_type))
    }

    fn has_trait(&self, entity: EntityRef, trait_id: u32) -> Option<bool> {
        Some(self.object(entity)?.traits.contains(&trait_id))
    }

    fn has_keyword(&self, entity: EntityRef, keyword: u32) -> Option<bool> {
        Some(self.object(entity)?.keywords.contains(&keyword))
    }

    fn related(&self, relation: u32, from: EntityRef, to: EntityRef) -> Option<bool> {
        if self.symbols.attachment != Some(relation) {
            return None;
        }
        Some(
            self.is_live(from)
                && self.is_live(to)
                && self
                    .attachments
                    .is_some_and(|attachments| attachments.get(&from) == Some(&to)),
        )
    }
}

fn printed_card(
    pack: &ArchivedGamePack,
    symbols: &Symbols<'_>,
    id: CardDefId,
) -> Result<Characteristics, LayerError> {
    let card = pack
        .cards
        .get(id.0 as usize)
        .ok_or(LayerError::Invalid("missing card definition"))?;
    let fields = fields(card)?;
    let Some(ArchivedCellValue::String(index)) = field(pack, fields, "type_line") else {
        return Err(LayerError::Invalid("MTG type line"));
    };
    let line = string(pack, index.to_native())?;
    if line.contains(" // ") || field(pack, fields, "faces").is_some() {
        return Err(LayerError::Invalid(
            "face-dependent printed characteristics",
        ));
    }
    let prefix = line.split_once(" — ").map_or(line, |(prefix, _)| prefix);
    let types = symbols
        .types
        .iter()
        .filter_map(|(&id, name)| {
            prefix
                .split_ascii_whitespace()
                .any(|word| word.eq_ignore_ascii_case(name))
                .then_some(id)
        })
        .collect();
    let Some(ArchivedCellValue::List(span)) = field(pack, fields, "subtypes") else {
        return Err(LayerError::Invalid("MTG subtypes"));
    };
    let mut traits = std::collections::BTreeSet::new();
    for item in operands(card, span.start.to_native(), span.len.to_native())? {
        let ArchivedCellValue::String(index) = item.value else {
            return Err(LayerError::Invalid("MTG subtype string"));
        };
        if let Some(&id) = symbols.traits.get(string(pack, index.to_native())?) {
            traits.insert(id);
        }
    }
    let mut abilities = std::collections::BTreeSet::new();
    let start = card.slots.start.to_native();
    let end = start
        .checked_add(card.slots.len.to_native())
        .filter(|&end| end as usize <= pack.bytecode.slots.len())
        .ok_or(LayerError::Invalid("card slot range"))?;
    for index in start..end {
        let slot = &pack.bytecode.slots[index as usize];
        if !matches!(slot.status, ArchivedSlotStatus::Executable) {
            continue;
        }
        if matches!(
            slot.kind,
            ArchivedSlotKind::StaticAbility | ArchivedSlotKind::Replacement
        ) {
            abilities.insert(index);
        } else if matches!(slot.kind, ArchivedSlotKind::Effect) {
            let program = RuleProgram::new(pack, index)
                .map_err(|_| LayerError::Invalid("ability slot program"))?;
            let root = program
                .root()
                .ok_or(LayerError::Invalid("effect slot root"))?;
            let tag = root.tag.to_native();
            if [symbol_tag("triggered"), symbol_tag("activated")].contains(&tag) {
                abilities.insert(index);
            }
        }
    }
    let keywords = card
        .keyword_mask
        .iter()
        .enumerate()
        .flat_map(|(word, bits)| {
            let bits = bits.to_native();
            (0..64)
                .filter_map(move |bit| ((bits >> bit) & 1 != 0).then_some((word * 64 + bit) as u32))
        })
        .collect();
    Ok(Characteristics {
        power: fixed_stat(card, symbols.power)?,
        toughness: fixed_stat(card, symbols.toughness)?,
        mana_value: symbols
            .mana_value
            .map(|id| fixed_stat(card, id))
            .transpose()?
            .flatten(),
        types,
        traits,
        abilities,
        keywords,
    })
}

fn fixed_stat(card: &ArchivedCardDef, stat: u32) -> Result<Option<i32>, LayerError> {
    let Some(value) = card
        .base_stats
        .iter()
        .find(|entry| entry.stat_id.to_native() == stat)
    else {
        return Ok(None);
    };
    match value.value {
        ArchivedBaseStatValue::Int(value) => i32::try_from(value.to_native())
            .map(Some)
            .map_err(|_| LayerError::StatOverflow),
        ArchivedBaseStatValue::Unsigned(value) => i32::try_from(value.to_native())
            .map(Some)
            .map_err(|_| LayerError::StatOverflow),
        ArchivedBaseStatValue::FloatBits(bits) => {
            let value = f64::from_bits(bits.to_native());
            let integer = value as i32;
            if f64::from(integer) != value {
                return Err(LayerError::Invalid("noninteger printed or dynamic stat"));
            }
            Ok(Some(integer))
        }
        _ => Err(LayerError::Invalid("noninteger printed power or toughness")),
    }
}

fn fields(card: &ArchivedCardDef) -> Result<&[ArchivedOperandCell], LayerError> {
    let node = card
        .payload
        .nodes
        .get(card.payload_root.to_native() as usize)
        .filter(|node| node.tag.to_native() == PayloadTag::Object as u32)
        .ok_or(LayerError::Invalid("MTG payload root"))?;
    operands(
        card,
        node.fields.start.to_native(),
        node.fields.len.to_native(),
    )
}

fn field<'a>(
    pack: &ArchivedGamePack,
    fields: &'a [ArchivedOperandCell],
    name: &str,
) -> Option<&'a ArchivedCellValue> {
    fields
        .iter()
        .find(|field| string(pack, field.key.to_native()).is_ok_and(|key| key == name))
        .map(|field| &field.value)
}

fn operands(
    card: &ArchivedCardDef,
    start: u32,
    count: u32,
) -> Result<&[ArchivedOperandCell], LayerError> {
    start
        .checked_add(count)
        .and_then(|end| card.payload.operands.get(start as usize..end as usize))
        .ok_or(LayerError::Invalid("MTG payload range"))
}

fn string(pack: &ArchivedGamePack, index: u32) -> Result<&str, LayerError> {
    pack.strings
        .get(index as usize)
        .map(|value| value.as_str())
        .ok_or(LayerError::Invalid("MTG pack string"))
}
