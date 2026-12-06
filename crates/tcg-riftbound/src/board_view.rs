//! Trusted live view for evaluating compiled Riftbound expressions.

#[cfg(test)]
mod tests;

use std::{
    cell::RefCell,
    collections::{BTreeMap, BTreeSet},
    fmt,
    sync::Arc,
};

use tcg_core::{
    CardDefId, EntityRef, KeywordBitset, SeatId, WorldState, ZoneId,
    derived::{
        BaseProperties, DerivedCache, DerivedEntity, DerivedError, LayerOrder, LayerRule,
        STAT_CAPACITY,
    },
    play::{ResourceId, ResourcePools},
};
use tcg_ir::{eval::ExprHost, vm::Orientation};
use tcg_pack::{
    ArchivedGamePack,
    game_pack::{
        ArchivedBaseStatValue, ArchivedCardDef, ArchivedCellValue, ArchivedOperandCell,
        ArchivedSpan, PayloadTag,
    },
};

use crate::{history::TurnHistory, setup::READY, spells::SpellState, turn::EXHAUSTED};

trait BaseReader: FnMut(CardDefId) -> BaseProperties + Send + Sync {
    fn clone_reader(&self) -> Box<dyn BaseReader>;
}

impl<F> BaseReader for F
where
    F: FnMut(CardDefId) -> BaseProperties + Clone + Send + Sync + 'static,
{
    fn clone_reader(&self) -> Box<dyn BaseReader> {
        Box::new(self.clone())
    }
}

impl Clone for Box<dyn BaseReader> {
    fn clone(&self) -> Self {
        (**self).clone_reader()
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BoardError {
    InvalidSymbol(&'static str, u32),
    InvalidStat(CardDefId, u32),
    InvalidPrintedList(CardDefId, &'static str),
    Derived(DerivedError),
}

impl fmt::Display for BoardError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSymbol(namespace, id) => write!(f, "invalid {namespace} symbol {id}"),
            Self::InvalidStat(card, stat) => {
                write!(f, "invalid printed stat {stat} on card {}", card.0)
            }
            Self::InvalidPrintedList(card, name) => {
                write!(f, "invalid printed {name} list on card {}", card.0)
            }
            Self::Derived(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for BoardError {}

impl From<DerivedError> for BoardError {
    fn from(error: DerivedError) -> Self {
        Self::Derived(error)
    }
}

#[derive(Default)]
struct Printed<'p> {
    base: BaseProperties,
    stats: u16,
    traits: u128,
    keywords: KeywordBitset,
    domains: Vec<&'p str>,
}

/// Mutable rule facts owned by the host. All keys bind exact incarnations, so
/// moving through an identity boundary cannot grant an old object's counters
/// or attachments to a later incarnation.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct BoardFacts {
    counters: BTreeMap<(EntityRef, u32), i32>,
    associated: BTreeMap<(EntityRef, u32), ZoneId>,
    site_controllers: BTreeMap<EntityRef, Option<SeatId>>,
    related: BTreeSet<(u32, EntityRef, EntityRef)>,
    runtime_stats: BTreeSet<(EntityRef, u32)>,
    traits: BTreeMap<(EntityRef, u32), bool>,
}

impl BoardFacts {
    pub fn set_counter(&mut self, entity: EntityRef, counter: u32, value: i32) {
        if value == 0 {
            self.counters.remove(&(entity, counter));
        } else {
            self.counters.insert((entity, counter), value);
        }
    }

    pub fn set_associated_zone(&mut self, entity: EntityRef, relation: u32, zone: Option<ZoneId>) {
        if let Some(zone) = zone {
            self.associated.insert((entity, relation), zone);
        } else {
            self.associated.remove(&(entity, relation));
        }
    }

    pub(crate) fn set_site_controller(&mut self, site: EntityRef, controller: Option<SeatId>) {
        self.site_controllers.insert(site, controller);
    }

    pub fn set_relation(
        &mut self,
        relation: u32,
        source: EntityRef,
        target: EntityRef,
        present: bool,
    ) {
        if present {
            self.related.insert((relation, source, target));
        } else {
            self.related.remove(&(relation, source, target));
        }
    }

    /// Declare that a stat whose value is provided by the runtime layers exists
    /// on an object even when its effective value is zero.
    pub fn set_runtime_stat(&mut self, entity: EntityRef, stat: u32, present: bool) {
        if present {
            self.runtime_stats.insert((entity, stat));
        } else {
            self.runtime_stats.remove(&(entity, stat));
        }
    }

    /// Represent an explicitly granted or removed trait after other rules apply.
    /// Passing None restores the printed or copied trait membership.
    pub fn set_trait(&mut self, entity: EntityRef, trait_id: u32, value: Option<bool>) {
        if let Some(value) = value {
            self.traits.insert((entity, trait_id), value);
        } else {
            self.traits.remove(&(entity, trait_id));
        }
    }

    pub fn retain_live(&mut self, world: &WorldState) {
        let live = |entity| world.resolve_entity(entity).is_some();
        self.counters.retain(|&(entity, _), _| live(entity));
        self.associated
            .retain(|&(entity, _), &mut zone| live(entity) && world.zone(zone).is_some());
        self.site_controllers.retain(|&site, _| live(site));
        self.related.retain(|&(_, from, to)| live(from) && live(to));
        self.runtime_stats.retain(|&(entity, _)| live(entity));
        self.traits.retain(|&(entity, _), _| live(entity));
    }
}

/// Archive rules and the single-world derived-property cache. World changes
/// invalidate the underlying cache even inside a speculative payment.
pub struct BoardModel<'p> {
    catalog: Arc<BoardCatalog<'p>>,
    derived: RefCell<DerivedCache<Box<dyn BaseReader>>>,
}

impl Clone for BoardModel<'_> {
    fn clone(&self) -> Self {
        Self {
            catalog: Arc::clone(&self.catalog),
            derived: RefCell::new(self.derived.borrow().fork_invalidated()),
        }
    }
}

pub(crate) struct BoardCatalog<'p> {
    printed: Vec<Printed<'p>>,
    base: Arc<[BaseProperties]>,
    layers: LayerOrder,
    types: BTreeSet<u32>,
    keywords: BTreeSet<u32>,
    traits: BTreeSet<u32>,
    counters: BTreeSet<u32>,
    relations: BTreeSet<u32>,
    resources: BTreeSet<u32>,
    stats: BTreeSet<u32>,
}

impl<'p> BoardCatalog<'p> {
    pub(crate) fn from_archive(pack: &'p ArchivedGamePack) -> Result<Arc<Self>, BoardError> {
        let symbols = |namespace| {
            pack.schema.symbols.iter().filter_map(move |symbol| {
                let kind = pack.strings.get(symbol.kind.to_native() as usize)?.as_str();
                let name = pack.strings.get(symbol.name.to_native() as usize)?.as_str();
                (kind == namespace).then_some((symbol.id.to_native(), name))
            })
        };
        let traits = symbols("trait").collect::<Vec<_>>();
        let stats = symbols("stat").map(|(id, _)| id).collect::<BTreeSet<_>>();
        let layers = symbols("layer")
            .map(|(id, _)| u8::try_from(id).map_err(|_| BoardError::InvalidSymbol("layer", id)))
            .collect::<Result<Vec<_>, _>>()?;
        let types = symbols("card_type")
            .map(|(id, _)| id)
            .collect::<BTreeSet<_>>();
        let keywords = symbols("keyword")
            .map(|(id, _)| id)
            .collect::<BTreeSet<_>>();
        let trait_ids = traits.iter().map(|&(id, _)| id).collect::<BTreeSet<_>>();
        for (namespace, ids, limit) in [
            ("stat", &stats, STAT_CAPACITY as u32),
            ("card_type", &types, 128),
            ("keyword", &keywords, 128),
            ("trait", &trait_ids, 128),
        ] {
            if let Some(&id) = ids.iter().find(|&&id| id >= limit) {
                return Err(BoardError::InvalidSymbol(namespace, id));
            }
        }
        let printed = pack
            .cards
            .iter()
            .enumerate()
            .map(|(index, card)| {
                Printed::read(pack, card, CardDefId(index as u32), &stats, &traits)
            })
            .collect::<Result<Vec<_>, _>>()?;

        let base = printed.iter().map(|card| card.base).collect::<Arc<[_]>>();
        Ok(Arc::new(Self {
            printed,
            base,
            layers: LayerOrder::new(&layers)?,
            types,
            keywords,
            traits: trait_ids,
            counters: symbols("counter").map(|(id, _)| id).collect(),
            relations: symbols("relation").map(|(id, _)| id).collect(),
            resources: symbols("resource").map(|(id, _)| id).collect(),
            stats,
        }))
    }
}

impl<'p> BoardModel<'p> {
    pub fn from_archive(pack: &'p ArchivedGamePack) -> Result<Self, BoardError> {
        Ok(Self::from_catalog(BoardCatalog::from_archive(pack)?))
    }

    pub(crate) fn from_catalog(catalog: Arc<BoardCatalog<'p>>) -> Self {
        let base = Arc::clone(&catalog.base);
        let reader: Box<dyn BaseReader> =
            Box::new(move |id| base.get(id.0 as usize).copied().unwrap_or_default());
        let derived = RefCell::new(DerivedCache::new(catalog.layers.clone(), reader));
        Self { catalog, derived }
    }

    pub fn replace_rules(&self, rules: Vec<LayerRule>) -> Result<(), DerivedError> {
        self.derived.borrow_mut().replace_rules(rules)
    }

    pub fn set_time(&self, time: u64) {
        self.derived.borrow_mut().set_time(time);
    }

    pub fn refresh(&self, world: &WorldState) -> Result<bool, DerivedError> {
        self.derived.borrow_mut().refresh(world)
    }

    /// Seed a newly created object's keyword flags from its signed printing.
    /// Thereafter the world's runtime flags and derived keyword layers are used.
    pub fn printed_keywords(&self, card: CardDefId) -> Option<KeywordBitset> {
        self.card(card).map(|card| card.keywords)
    }

    pub fn view<'a>(
        &'a self,
        world: &'a WorldState,
        services: BoardServices<'a>,
    ) -> BoardView<'a, 'p> {
        BoardView {
            world,
            model: self,
            services,
        }
    }

    /// Use the live expression view with the ordinary archived spell path.
    pub fn spells<'a>(&'a self, services: BoardServices<'a>) -> impl SpellState + 'a {
        SpellBoard {
            model: self,
            services,
        }
    }

    fn card(&self, card: CardDefId) -> Option<&Printed<'p>> {
        self.catalog.printed.get(card.0 as usize)
    }

    pub(crate) fn derived(
        &self,
        world: &WorldState,
        reference: EntityRef,
    ) -> Option<DerivedEntity> {
        let current = world.resolve_entity(reference)?;
        self.card(current.definition)?;
        if let Some(entry) = self.derived.borrow().entity(world, reference.entity) {
            return Some(*entry);
        }
        self.derived
            .borrow_mut()
            .get(world, reference.entity)
            .ok()
            .flatten()
            .copied()
    }
}

/// Optional resources represent contexts that cannot answer expense queries
/// (for example, a separate quoting adapter before receiving its payment context).
#[derive(Clone, Copy)]
pub struct BoardServices<'a> {
    pub history: &'a TurnHistory,
    pub resources: Option<&'a ResourcePools>,
    pub facts: &'a BoardFacts,
}

struct SpellBoard<'a, 'p> {
    model: &'a BoardModel<'p>,
    services: BoardServices<'a>,
}

impl SpellState for SpellBoard<'_, '_> {
    fn expressions<'a>(&'a self, world: &'a WorldState) -> impl ExprHost + 'a {
        self.model.view(world, self.services)
    }
}

/// This view includes hidden cards and is only for authoritative rule execution.
pub struct BoardView<'a, 'p> {
    world: &'a WorldState,
    model: &'a BoardModel<'p>,
    services: BoardServices<'a>,
}

impl<'p> BoardView<'_, 'p> {
    pub(crate) fn active_traits(&self, entity: EntityRef) -> Option<u128> {
        let mut traits = self.model.card(self.card_definition(entity)?)?.traits;
        for &trait_id in &self.model.catalog.traits {
            if let Some(&active) = self.services.facts.traits.get(&(entity, trait_id)) {
                let bit = 1_u128.checked_shl(trait_id)?;
                if active {
                    traits |= bit;
                } else {
                    traits &= !bit;
                }
            }
        }
        Some(traits)
    }

    pub fn printed_domains(&self, entity: EntityRef) -> Option<&[&'p str]> {
        self.model
            .card(self.card_definition(entity)?)
            .map(|card| card.domains.as_slice())
    }

    pub fn effective(&self, entity: EntityRef) -> Option<DerivedEntity> {
        self.model.derived(self.world, entity)
    }
}

impl ExprHost for BoardView<'_, '_> {
    fn entities(&self) -> Vec<EntityRef> {
        self.world
            .entities()
            .map(|(entity, state)| EntityRef {
                entity,
                incarnation: state.incarnation,
            })
            .collect()
    }

    fn is_live(&self, entity: EntityRef) -> bool {
        self.world.resolve_entity(entity).is_some()
    }

    fn same_allocation(&self, candidate: EntityRef, earlier: EntityRef) -> bool {
        self.world.same_object(candidate, earlier)
    }

    fn card_definition(&self, entity: EntityRef) -> Option<CardDefId> {
        self.effective(entity).map(|card| card.definition)
    }

    fn entity_zone(&self, entity: EntityRef) -> Option<ZoneId> {
        self.world.resolve_entity(entity)?;
        self.world
            .locate(entity.entity)
            .map(|location| location.zone)
    }

    fn zone(&self, kind: u32, owner: Option<SeatId>) -> Option<ZoneId> {
        let mut matches = (0..self.world.zone_count()).map(ZoneId).filter(|&id| {
            self.world
                .zone(id)
                .is_some_and(|zone| u32::from(zone.kind) == kind && zone.owner == owner)
        });
        let first = matches.next()?;
        matches.next().is_none().then_some(first)
    }

    fn zone_kind(&self, zone: ZoneId) -> Option<u32> {
        self.world.zone(zone).map(|zone| u32::from(zone.kind))
    }

    fn associated_zone(&self, relation: u32, entity: EntityRef) -> Option<ZoneId> {
        self.world.resolve_entity(entity)?;
        let zone = *self.services.facts.associated.get(&(entity, relation))?;
        self.world.zone(zone).map(|_| zone)
    }

    fn orientation(&self, entity: EntityRef) -> Option<Orientation> {
        match self.world.resolve_entity(entity)?.orientation {
            READY => Some(Orientation::Ready),
            EXHAUSTED => Some(Orientation::Exhausted),
            _ => None,
        }
    }

    fn zone_members(&self, zone: ZoneId) -> Option<Vec<EntityRef>> {
        self.world
            .members(zone)?
            .iter()
            .map(|&id| self.world.bind_entity(id))
            .collect()
    }

    fn owner(&self, entity: EntityRef) -> Option<SeatId> {
        self.world.resolve_entity(entity).map(|state| state.owner)
    }

    fn controller(&self, entity: EntityRef) -> Option<SeatId> {
        if let Some(controller) = self.services.facts.site_controllers.get(&entity) {
            self.world.resolve_entity(entity)?;
            return *controller;
        }
        self.effective(entity).map(|card| card.controller)
    }

    fn controlled_by(&self, entity: EntityRef, player: SeatId) -> Option<bool> {
        if let Some(controller) = self.services.facts.site_controllers.get(&entity) {
            self.world.resolve_entity(entity)?;
            return Some(*controller == Some(player));
        }
        self.controller(entity)
            .map(|controller| controller == player)
    }

    fn opponent(&self, player: SeatId) -> Option<SeatId> {
        (self.world.seat_count() == 2 && player.index() < 2)
            .then(|| SeatId::new(player.index() ^ 1))
            .flatten()
    }

    fn derived_stat(&self, entity: EntityRef, stat: u32) -> Option<i32> {
        if !self.model.catalog.stats.contains(&stat) {
            return None;
        }
        let effective = self.effective(entity)?;
        let card = self.model.card(effective.definition)?;
        let value = effective.stats[stat as usize];
        (card.stats & (1 << stat) != 0
            || value != 0
            || self.services.facts.runtime_stats.contains(&(entity, stat)))
        .then_some(value)
    }

    fn counter(&self, entity: EntityRef, counter: u32) -> Option<i32> {
        self.world.resolve_entity(entity)?;
        self.model.catalog.counters.contains(&counter).then(|| {
            self.services
                .facts
                .counters
                .get(&(entity, counter))
                .copied()
                .unwrap_or(0)
        })
    }

    fn resource_amount(&self, player: SeatId, resource: u32) -> Option<u32> {
        if player.index() >= self.world.seat_count()
            || !self.model.catalog.resources.contains(&resource)
        {
            return None;
        }
        self.services
            .resources?
            .amount(player, ResourceId(u8::try_from(resource).ok()?))
    }

    fn player_metric(&self, player: SeatId, metric: u32) -> Option<i32> {
        self.services.history.player_metric(player, metric)
    }

    fn has_player_history(
        &self,
        player: SeatId,
        history: u32,
        excluding: EntityRef,
    ) -> Option<bool> {
        self.services
            .history
            .has_player_history(self.world, player, history, excluding)
    }

    fn has_card_type(&self, entity: EntityRef, card_type: u32) -> Option<bool> {
        if !self.model.catalog.types.contains(&card_type) {
            return None;
        }
        Some(self.effective(entity)?.types & (1 << card_type) != 0)
    }

    fn has_trait(&self, entity: EntityRef, trait_id: u32) -> Option<bool> {
        if !self.model.catalog.traits.contains(&trait_id) {
            return None;
        }
        let card = self.model.card(self.card_definition(entity)?)?;
        Some(
            self.services
                .facts
                .traits
                .get(&(entity, trait_id))
                .copied()
                .unwrap_or(card.traits & (1 << trait_id) != 0),
        )
    }

    fn has_keyword(&self, entity: EntityRef, keyword: u32) -> Option<bool> {
        if !self.model.catalog.keywords.contains(&keyword) {
            return None;
        }
        Some(self.effective(entity)?.keywords.contains(keyword as u8))
    }

    fn related(&self, relation: u32, from: EntityRef, to: EntityRef) -> Option<bool> {
        if !self.model.catalog.relations.contains(&relation) {
            return None;
        }
        Some(
            self.is_live(from)
                && self.is_live(to)
                && self.services.facts.related.contains(&(relation, from, to)),
        )
    }
}

impl<'p> Printed<'p> {
    fn read(
        pack: &'p ArchivedGamePack,
        card: &'p ArchivedCardDef,
        definition: CardDefId,
        known_stats: &BTreeSet<u32>,
        traits: &[(u32, &str)],
    ) -> Result<Self, BoardError> {
        let words = |index: usize| {
            card.card_type_mask
                .get(index)
                .map_or(0, |word| word.to_native())
        };
        let keywords = KeywordBitset::from_words(std::array::from_fn(|i| {
            card.keyword_mask.get(i).map_or(0, |word| word.to_native())
        }));
        let mut base = BaseProperties {
            types: u128::from(words(0)) | (u128::from(words(1)) << 64),
            ..BaseProperties::default()
        };
        let mut stats = 0u16;
        for stat in card.base_stats.iter() {
            let id = stat.stat_id.to_native();
            if !known_stats.contains(&id) {
                return Err(BoardError::InvalidStat(definition, id));
            }
            let value = match &stat.value {
                ArchivedBaseStatValue::Int(value) => i32::try_from(value.to_native()),
                ArchivedBaseStatValue::Unsigned(value) => i32::try_from(value.to_native()),
                ArchivedBaseStatValue::Dynamic(_) | ArchivedBaseStatValue::FloatBits(_) => continue,
            }
            .map_err(|_| BoardError::InvalidStat(definition, id))?;
            base.stats[id as usize] = value;
            stats |= 1 << id;
        }
        let list = |field| {
            printed_list(pack, card, field).ok_or(BoardError::InvalidPrintedList(definition, field))
        };
        let tags = list("tags")?;
        let super_types = list("super_types")?;
        let traits = traits.iter().fold(0u128, |flags, &(id, label)| {
            let found = tags
                .iter()
                .chain(&super_types)
                .any(|text| text.eq_ignore_ascii_case(label));
            flags | (u128::from(found) << id)
        });
        Ok(Self {
            base,
            stats,
            traits,
            keywords,
            domains: list("domains")?,
        })
    }
}

pub(crate) fn printed_list<'p>(
    pack: &'p ArchivedGamePack,
    card: &'p ArchivedCardDef,
    field: &str,
) -> Option<Vec<&'p str>> {
    let cells = |span: &ArchivedSpan| -> Option<&'p [ArchivedOperandCell]> {
        let start = span.start.to_native();
        let end = start.checked_add(span.len.to_native())?;
        card.payload.operands.get(start as usize..end as usize)
    };
    let member = |node: u32, name: &str| -> Option<Option<&'p ArchivedCellValue>> {
        let root = card.payload.nodes.get(node as usize)?;
        if root.tag.to_native() != PayloadTag::Object as u32 {
            return None;
        }
        Some(cells(&root.fields)?.iter().find_map(|cell| {
            let key = pack.strings.get(cell.key.to_native() as usize)?;
            (key.as_str() == name).then_some(&cell.value)
        }))
    };
    let Some(values) = member(card.payload_root.to_native(), field)? else {
        return Some(Vec::new());
    };
    match values {
        ArchivedCellValue::List(span) => cells(span)?
            .iter()
            .map(|cell| {
                let value = match (&cell.value, field) {
                    (ArchivedCellValue::Node(node), "tags") => member(node.to_native(), "name")??,
                    (value, _) => value,
                };
                let ArchivedCellValue::String(text) = value else {
                    return None;
                };
                pack.strings
                    .get(text.to_native() as usize)
                    .map(|text| text.as_str())
            })
            .collect(),
        _ => None,
    }
}
