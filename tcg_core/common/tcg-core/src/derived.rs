//! Ordered continuous effects and a lazy cache of derived entity properties.

use std::fmt;

use crate::{
    CardDefId, EntityId, EntityRef, EntityState, KeywordBitset, SeatId, WorldState, ZoneId,
};

pub const STAT_CAPACITY: usize = 16;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct BaseProperties {
    pub types: u128,
    pub stats: [i32; STAT_CAPACITY],
    pub restrictions: u128,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DerivedEntity {
    pub definition: CardDefId,
    pub controller: SeatId,
    pub owner: SeatId,
    pub keywords: KeywordBitset,
    pub types: u128,
    pub stats: [i32; STAT_CAPACITY],
    pub restrictions: u128,
}

impl DerivedEntity {
    fn from_base(state: EntityState, base: BaseProperties) -> Self {
        Self {
            definition: state.definition,
            controller: state.controller,
            owner: state.owner,
            keywords: state.keywords,
            types: base.types,
            stats: base.stats,
            restrictions: base.restrictions,
        }
    }

    fn copy_characteristics(&mut self, source: Self) {
        self.definition = source.definition;
        self.keywords = source.keywords;
        self.types = source.types;
        self.stats = source.stats;
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LayerOrder {
    ranks: [u16; u8::MAX as usize + 1],
}

impl LayerOrder {
    const ABSENT: u16 = u16::MAX;

    pub fn new(layers: &[u8]) -> Result<Self, DerivedError> {
        let mut ranks = [Self::ABSENT; u8::MAX as usize + 1];
        for (rank, &layer) in layers.iter().enumerate() {
            let entry = &mut ranks[usize::from(layer)];
            if *entry != Self::ABSENT {
                return Err(DerivedError::DuplicateLayer(layer));
            }
            // A list of distinct u8 IDs contains at most 256 entries.
            *entry = rank as u16;
        }
        Ok(Self { ranks })
    }

    pub fn contains(&self, layer: u8) -> bool {
        self.rank(layer) != Self::ABSENT
    }

    fn rank(&self, layer: u8) -> u16 {
        self.ranks[usize::from(layer)]
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum LayerPredicate {
    Any,
    Entity(EntityRef),
    InZone(ZoneId),
    Controller(SeatId),
    Owner(SeatId),
    AllTypes(u128),
    Keyword(u8),
    All(Vec<Self>),
    AnyOf(Vec<Self>),
    Not(Box<Self>),
}

impl LayerPredicate {
    fn validate(&self) -> Result<(), DerivedError> {
        match self {
            Self::Keyword(keyword) => check_keyword(*keyword),
            Self::All(terms) | Self::AnyOf(terms) => terms.iter().try_for_each(Self::validate),
            Self::Not(term) => term.validate(),
            _ => Ok(()),
        }
    }

    fn matches(&self, world: &WorldState, id: EntityId, entity: &DerivedEntity) -> bool {
        match self {
            Self::Any => true,
            Self::Entity(reference) => {
                reference.entity == id && world.resolve_entity(*reference).is_some()
            }
            Self::InZone(zone) => world
                .locate(id)
                .is_some_and(|location| location.zone == *zone),
            Self::Controller(seat) => entity.controller == *seat,
            Self::Owner(seat) => entity.owner == *seat,
            Self::AllTypes(mask) => entity.types & mask == *mask,
            Self::Keyword(keyword) => entity.keywords.contains(*keyword),
            Self::All(terms) => terms.iter().all(|term| term.matches(world, id, entity)),
            Self::AnyOf(terms) => terms.iter().any(|term| term.matches(world, id, entity)),
            Self::Not(term) => !term.matches(world, id, entity),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LayerOp {
    /// Read the source characteristics as they stand when this rule begins.
    CopyFrom(EntityRef),
    /// Apply a definition and its base characteristics captured during resolution.
    CopyCharacteristics {
        definition: CardDefId,
        properties: BaseProperties,
        keywords: KeywordBitset,
    },
    Control(SeatId),
    SetTypes(u128),
    ChangeTypes {
        add: u128,
        remove: u128,
    },
    SetKeywords(KeywordBitset),
    Keyword {
        keyword: u8,
        present: bool,
    },
    SetStat {
        index: u8,
        value: i32,
    },
    AddStat {
        index: u8,
        amount: i32,
    },
    MultiplyStat {
        index: u8,
        factor: i32,
    },
    SwapStats {
        left: u8,
        right: u8,
    },
    Restrictions {
        add: u128,
        remove: u128,
    },
}

pub const OP_COPY: u8 = 1 << 0;
pub const OP_CONTROL: u8 = 1 << 1;
pub const OP_TYPES: u8 = 1 << 2;
pub const OP_KEYWORDS: u8 = 1 << 3;
pub const OP_STATS: u8 = 1 << 4;
pub const OP_RESTRICTIONS: u8 = 1 << 5;
pub const OP_COPY_FROM: u8 = 1 << 6;

impl LayerOp {
    #[inline]
    fn mask_bit(self) -> u8 {
        match self {
            Self::CopyFrom(_) => OP_COPY | OP_COPY_FROM | OP_TYPES | OP_KEYWORDS | OP_STATS,
            Self::CopyCharacteristics { .. } => OP_COPY | OP_TYPES | OP_KEYWORDS | OP_STATS,
            Self::Control(_) => OP_CONTROL,
            Self::SetTypes(_) | Self::ChangeTypes { .. } => OP_TYPES,
            Self::SetKeywords(_) | Self::Keyword { .. } => OP_KEYWORDS,
            Self::SetStat { .. }
            | Self::AddStat { .. }
            | Self::MultiplyStat { .. }
            | Self::SwapStats { .. } => OP_STATS,
            Self::Restrictions { .. } => OP_RESTRICTIONS,
        }
    }

    fn validate(self) -> Result<(), DerivedError> {
        match self {
            Self::Keyword { keyword, .. } => check_keyword(keyword),
            Self::SetStat { index, .. }
            | Self::AddStat { index, .. }
            | Self::MultiplyStat { index, .. } => check_stat(index),
            Self::SwapStats { left, right } => {
                check_stat(left)?;
                check_stat(right)
            }
            _ => Ok(()),
        }
    }

    fn apply(
        self,
        entity: &mut DerivedEntity,
        id: EntityId,
        copied: Option<DerivedEntity>,
        seat_count: u8,
    ) -> Result<(), DerivedError> {
        match self {
            Self::CopyFrom(_) => {
                if let Some(source) = copied {
                    entity.copy_characteristics(source);
                }
            }
            Self::CopyCharacteristics {
                definition,
                properties,
                keywords,
            } => {
                entity.definition = definition;
                entity.types = properties.types;
                entity.stats = properties.stats;
                entity.keywords = keywords;
            }
            Self::Control(seat) => {
                if seat.index() >= seat_count {
                    return Err(DerivedError::ControllerOutsideWorld(seat));
                }
                entity.controller = seat;
            }
            Self::SetTypes(types) => entity.types = types,
            Self::ChangeTypes { add, remove } => entity.types = (entity.types & !remove) | add,
            Self::SetKeywords(keywords) => entity.keywords = keywords,
            Self::Keyword { keyword, present } => {
                entity.keywords = entity
                    .keywords
                    .with(keyword, present)
                    .ok_or(DerivedError::InvalidKeyword(keyword))?;
            }
            Self::SetStat { index, value } => entity.stats[usize::from(index)] = value,
            Self::AddStat { index, amount } => {
                let stat = &mut entity.stats[usize::from(index)];
                *stat = stat
                    .checked_add(amount)
                    .ok_or(DerivedError::StatOverflow { entity: id, index })?;
            }
            Self::MultiplyStat { index, factor } => {
                let stat = &mut entity.stats[usize::from(index)];
                *stat = stat
                    .checked_mul(factor)
                    .ok_or(DerivedError::StatOverflow { entity: id, index })?;
            }
            Self::SwapStats { left, right } => {
                entity.stats.swap(usize::from(left), usize::from(right))
            }
            Self::Restrictions { add, remove } => {
                entity.restrictions = (entity.restrictions & !remove) | add;
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum LayerDuration {
    #[default]
    Ongoing,
    /// The rule applies strictly before this caller-supplied boundary.
    Until(u64),
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LayerRule {
    pub layer: u8,
    pub timestamp: u64,
    /// Rules bound to an entity stop applying when its reference expires.
    pub source: Option<EntityRef>,
    pub duration: LayerDuration,
    pub predicate: LayerPredicate,
    pub operation: LayerOp,
}

impl LayerRule {
    fn active(&self, world: &WorldState, time: u64) -> bool {
        (match self.duration {
            LayerDuration::Ongoing => true,
            LayerDuration::Until(end) => time < end,
        }) && self
            .source
            .is_none_or(|source| world.resolve_entity(source).is_some())
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DerivedError {
    DuplicateLayer(u8),
    UnknownLayer(u8),
    InvalidKeyword(u8),
    InvalidStat(u8),
    ControllerOutsideWorld(SeatId),
    StatOverflow { entity: EntityId, index: u8 },
}

impl fmt::Display for DerivedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::DuplicateLayer(layer) => write!(f, "duplicate continuous layer {layer}"),
            Self::UnknownLayer(layer) => write!(f, "unknown continuous layer {layer}"),
            Self::InvalidKeyword(keyword) => write!(f, "keyword {keyword} exceeds the bitset"),
            Self::InvalidStat(index) => write!(f, "stat {index} exceeds the stat array"),
            Self::ControllerOutsideWorld(seat) => {
                write!(f, "controller {} is outside the world", seat.index())
            }
            Self::StatOverflow { entity, index } => {
                write!(f, "stat {index} overflow on entity {}", entity.0)
            }
        }
    }
}

impl std::error::Error for DerivedError {}

/// Keeps single-world derived data until the world, rules, or time changes.
///
/// The provider reads base properties from one frozen ruleset. Call invalidate
/// if data behind the provider changes.
#[derive(Clone)]
pub struct DerivedCache<B> {
    order: LayerOrder,
    base: B,
    rules: Vec<LayerRule>,
    op_mask: u8,
    all_entity_predicates: bool,
    targeted_words: [u64; 4],
    targeted_overflow: bool,
    time: u64,
    key: Option<(u64, u64)>,
    entries: Vec<DerivedEntity>,
}

impl<B: FnMut(CardDefId) -> BaseProperties> DerivedCache<B> {
    pub fn new(order: LayerOrder, base: B) -> Self {
        Self {
            order,
            base,
            rules: Vec::new(),
            op_mask: 0,
            all_entity_predicates: true,
            targeted_words: [0; 4],
            targeted_overflow: false,
            time: 0,
            key: None,
            entries: Vec::new(),
        }
    }

    /// Returns `true` if any continuous layer rule is installed.
    #[inline]
    pub fn has_rules(&self) -> bool {
        !self.rules.is_empty()
    }

    /// Bitmask of `OP_*` categories currently present in installed layer rules.
    #[inline]
    pub fn op_mask(&self) -> u8 {
        self.op_mask
    }

    /// Returns `false` when no installed continuous layer rule can affect `id`.
    #[inline]
    pub fn has_rule_for(&self, id: EntityId) -> bool {
        !self.rules.is_empty()
            && (!self.all_entity_predicates
                || (self.op_mask & OP_COPY_FROM) != 0
                || self.is_entity_targeted(id))
    }

    #[inline]
    fn is_entity_targeted(&self, id: EntityId) -> bool {
        let idx = usize::from(id.0);
        let word = idx / 64;
        if let Some(&bits) = self.targeted_words.get(word) {
            (bits & (1u64 << (idx % 64))) != 0
        } else {
            self.targeted_overflow
        }
    }

    /// Copy the rules and their clock for a separate world. Cached results
    /// belong to the source world, so the fork builds them on its first query.
    pub fn fork_invalidated(&self) -> Self
    where
        B: Clone,
    {
        Self {
            order: self.order.clone(),
            base: self.base.clone(),
            rules: self.rules.clone(),
            op_mask: self.op_mask,
            all_entity_predicates: self.all_entity_predicates,
            targeted_words: self.targeted_words,
            targeted_overflow: self.targeted_overflow,
            time: self.time,
            key: None,
            entries: Vec::new(),
        }
    }

    /// Install a complete rule set. Equal timestamps maintain registration order.
    pub fn replace_rules(&mut self, mut rules: Vec<LayerRule>) -> Result<(), DerivedError> {
        if rules.is_empty() && self.rules.is_empty() {
            return Ok(());
        }
        for rule in &rules {
            if !self.order.contains(rule.layer) {
                return Err(DerivedError::UnknownLayer(rule.layer));
            }
            rule.predicate.validate()?;
            rule.operation.validate()?;
        }
        rules.sort_by_key(|rule| (self.order.rank(rule.layer), rule.timestamp));
        if self.rules != rules {
            let mut op_mask = 0u8;
            let mut all_entity_predicates = true;
            let mut targeted_words = [0u64; 4];
            let mut targeted_overflow = false;
            for rule in &rules {
                op_mask |= rule.operation.mask_bit();
                if let LayerPredicate::Entity(reference) = rule.predicate {
                    let idx = usize::from(reference.entity.0);
                    let word = idx / 64;
                    if let Some(slot) = targeted_words.get_mut(word) {
                        *slot |= 1u64 << (idx % 64);
                    } else {
                        targeted_overflow = true;
                    }
                } else {
                    all_entity_predicates = false;
                }
            }
            self.rules = rules;
            self.op_mask = op_mask;
            self.all_entity_predicates = all_entity_predicates;
            self.targeted_words = targeted_words;
            self.targeted_overflow = targeted_overflow;
            self.invalidate();
        }
        Ok(())
    }

    /// Set the continuous-effect clock, including restoring an earlier checkpoint.
    pub fn set_time(&mut self, time: u64) {
        if self.time != time {
            self.time = time;
            self.invalidate();
        }
    }

    pub fn invalidate(&mut self) {
        self.key = None;
    }

    /// Refresh when layer inputs change. Orientation and order within a zone
    /// are used by observation, but are not inputs to layer predicates or operations.
    pub fn refresh(&mut self, world: &WorldState) -> Result<bool, DerivedError> {
        let key = world.characteristics_key();
        if self.key == Some(key) {
            return Ok(false);
        }
        self.invalidate();
        let entries = &mut self.entries;
        entries.resize(
            world.entity_index_bound(),
            DerivedEntity::from_base(EntityState::default(), BaseProperties::default()),
        );
        for (id, state) in world.entities() {
            entries[usize::from(id.0)] =
                DerivedEntity::from_base(*state, (self.base)(state.definition));
        }

        for rule in &self.rules {
            if rule.active(world, self.time) {
                apply_rule(&mut entries[..], rule, world)?;
            }
        }
        self.key = Some(key);
        Ok(true)
    }

    /// Read a refreshed entry for the given world and revision.
    #[inline]
    pub fn entity(&self, world: &WorldState, id: EntityId) -> Option<&DerivedEntity> {
        if self.key == Some(world.characteristics_key()) && world.entity(id).is_some() {
            self.entries.get(usize::from(id.0))
        } else {
            None
        }
    }

    #[inline]
    pub fn get(
        &mut self,
        world: &WorldState,
        id: EntityId,
    ) -> Result<Option<&DerivedEntity>, DerivedError> {
        self.refresh(world)?;
        Ok(self.entity(world, id))
    }

    /// Read one derived value without materializing the other entries when there are no layers
    /// or when all layers target individual entities without cross-entity `CopyFrom`.
    #[inline]
    pub fn get_copied(
        &mut self,
        world: &WorldState,
        id: EntityId,
    ) -> Result<Option<DerivedEntity>, DerivedError> {
        if self.rules.is_empty() {
            return Ok(world
                .entity(id)
                .map(|state| DerivedEntity::from_base(*state, (self.base)(state.definition))));
        }
        if self.all_entity_predicates && (self.op_mask & OP_COPY_FROM == 0) {
            let Some(state) = world.entity(id) else {
                return Ok(None);
            };
            let mut entry = DerivedEntity::from_base(*state, (self.base)(state.definition));
            if self.is_entity_targeted(id) {
                let seat_count = world.seat_count();
                for rule in &self.rules {
                    if let LayerPredicate::Entity(reference) = rule.predicate
                        && reference.entity == id
                        && reference.incarnation == state.incarnation
                        && rule.active(world, self.time)
                    {
                        rule.operation.apply(&mut entry, id, None, seat_count)?;
                    }
                }
            }
            return Ok(Some(entry));
        }
        self.get(world, id).map(|entry| entry.copied())
    }
}

fn apply_rule(
    entries: &mut [DerivedEntity],
    rule: &LayerRule,
    world: &WorldState,
) -> Result<(), DerivedError> {
    let copied = match rule.operation {
        LayerOp::CopyFrom(reference) => {
            if world.resolve_entity(reference).is_none() {
                return Ok(());
            }
            Some(entries[usize::from(reference.entity.0)])
        }
        _ => None,
    };
    if let LayerPredicate::Entity(reference) = rule.predicate {
        if world.resolve_entity(reference).is_some() {
            rule.operation.apply(
                &mut entries[usize::from(reference.entity.0)],
                reference.entity,
                copied,
                world.seat_count(),
            )?;
        }
        return Ok(());
    }
    for (id, _) in world.entities() {
        let entry = &mut entries[usize::from(id.0)];
        if rule.predicate.matches(world, id, entry) {
            rule.operation
                .apply(entry, id, copied, world.seat_count())?;
        }
    }
    Ok(())
}

fn check_keyword(keyword: u8) -> Result<(), DerivedError> {
    if KeywordBitset::default().with(keyword, false).is_none() {
        return Err(DerivedError::InvalidKeyword(keyword));
    }
    Ok(())
}

fn check_stat(index: u8) -> Result<(), DerivedError> {
    if usize::from(index) >= STAT_CAPACITY {
        return Err(DerivedError::InvalidStat(index));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use crate::{IncarnationChange, Location, ZoneSpec};

    use super::*;

    fn fixture() -> (WorldState, EntityRef, EntityRef, ZoneId) {
        let mut world = WorldState::new(2).unwrap();
        let first = world.add_zone(ZoneSpec::default()).unwrap();
        let second = world.add_zone(ZoneSpec::default()).unwrap();
        let add = |world: &mut WorldState, definition, slot, keyword| {
            let id = world
                .add_entity(
                    EntityState {
                        definition: CardDefId(definition),
                        keywords: KeywordBitset::default().with(keyword, true).unwrap(),
                        ..EntityState::default()
                    },
                    Location { zone: first, slot },
                )
                .unwrap();
            world.bind_entity(id).unwrap()
        };
        let source = add(&mut world, 1, 0, 3);
        let target = add(&mut world, 2, 1, 5);
        (world, source, target, second)
    }

    fn base(definition: CardDefId) -> BaseProperties {
        let mut base = BaseProperties {
            types: 1 << definition.0,
            restrictions: 1 << (definition.0 - 1),
            ..BaseProperties::default()
        };
        base.stats[0] = definition.0 as i32 * 3;
        base.stats[1] = 4;
        base
    }

    fn rule(layer: u8, timestamp: u64, predicate: LayerPredicate, operation: LayerOp) -> LayerRule {
        LayerRule {
            layer,
            timestamp,
            source: None,
            duration: LayerDuration::Ongoing,
            predicate,
            operation,
        }
    }

    #[test]
    fn retired_entries_are_skipped_and_a_reused_id_gets_fresh_base_properties() {
        let (mut world, source, target, home) = fixture();
        let mut cache = DerivedCache::new(LayerOrder::new(&[1]).unwrap(), base);
        cache
            .replace_rules(vec![rule(
                1,
                1,
                LayerPredicate::Any,
                LayerOp::AddStat {
                    index: 0,
                    amount: 4,
                },
            )])
            .unwrap();
        assert_eq!(
            cache.get(&world, source.entity).unwrap().unwrap().stats[0],
            7
        );
        world.set_orientation(source.entity, 1).unwrap();
        assert!(!cache.refresh(&world).unwrap());
        let zone = world.locate(source.entity).unwrap().zone;
        world
            .move_entity(
                source.entity,
                Location { zone, slot: 1 },
                IncarnationChange::Preserve,
            )
            .unwrap();
        assert!(!cache.refresh(&world).unwrap());

        let savepoint = world.begin().unwrap();
        world.retire_entity(source).unwrap();
        assert!(cache.get(&world, source.entity).unwrap().is_none());
        assert_eq!(
            cache.get(&world, target.entity).unwrap().unwrap().stats[0],
            10
        );
        world.rollback(savepoint).unwrap();
        assert_eq!(
            cache.get(&world, source.entity).unwrap().unwrap().stats[0],
            7
        );

        world.retire_entity(source).unwrap();
        let replacement = world
            .add_entity(
                EntityState {
                    definition: CardDefId(3),
                    ..EntityState::default()
                },
                Location {
                    zone: home,
                    slot: 0,
                },
            )
            .unwrap();
        assert_eq!(replacement, source.entity);
        assert!(world.resolve_entity(source).is_none());
        assert_eq!(
            cache.get(&world, replacement).unwrap().unwrap().stats[0],
            13
        );
    }

    #[test]
    fn layers_and_timestamps_apply_in_declared_order() {
        let (world, source, target, _) = fixture();
        let new_controller = SeatId::new(1).unwrap();
        let target_predicate = LayerPredicate::Entity(target);
        let adjusted = LayerPredicate::All(vec![
            target_predicate.clone(),
            LayerPredicate::Controller(new_controller),
            LayerPredicate::AllTypes(0b1010),
            LayerPredicate::Keyword(4),
        ]);

        let mut cache = DerivedCache::new(LayerOrder::new(&[9, 2, 4]).unwrap(), base);
        cache
            .replace_rules(vec![
                rule(
                    4,
                    20,
                    adjusted.clone(),
                    LayerOp::AddStat {
                        index: 0,
                        amount: 2,
                    },
                ),
                rule(
                    4,
                    10,
                    adjusted.clone(),
                    LayerOp::SetStat { index: 0, value: 7 },
                ),
                rule(
                    4,
                    10,
                    adjusted.clone(),
                    LayerOp::AddStat {
                        index: 0,
                        amount: 3,
                    },
                ),
                rule(
                    4,
                    25,
                    adjusted.clone(),
                    LayerOp::MultiplyStat {
                        index: 0,
                        factor: 2,
                    },
                ),
                rule(
                    4,
                    30,
                    adjusted.clone(),
                    LayerOp::SwapStats { left: 0, right: 1 },
                ),
                rule(4, 40, adjusted, LayerOp::Restrictions { add: 4, remove: 2 }),
                rule(
                    2,
                    5,
                    target_predicate.clone(),
                    LayerOp::Control(new_controller),
                ),
                rule(
                    2,
                    10,
                    target_predicate.clone(),
                    LayerOp::ChangeTypes { add: 8, remove: 0 },
                ),
                rule(
                    2,
                    15,
                    LayerPredicate::All(vec![target_predicate.clone(), LayerPredicate::Keyword(3)]),
                    LayerOp::SetKeywords(KeywordBitset::default().with(4, true).unwrap()),
                ),
                rule(9, 99, target_predicate, LayerOp::CopyFrom(source)),
            ])
            .unwrap();

        assert!(cache.refresh(&world).unwrap());
        let derived = cache.entity(&world, target.entity).unwrap();
        assert_eq!(derived.definition, CardDefId(1));
        assert_eq!(derived.controller, new_controller);
        assert_eq!(derived.owner, SeatId::default());
        assert_eq!(derived.types, 0b1010);
        assert!(derived.keywords.contains(4));
        assert!(!derived.keywords.contains(3) && !derived.keywords.contains(5));
        assert_eq!(derived.stats[..2], [4, 24]);
        assert_eq!(derived.restrictions, 4);
        assert_eq!(
            cache.entity(&world, source.entity).unwrap().stats[..2],
            [3, 4]
        );
        assert_eq!(
            LayerOrder::new(&[9, 9]),
            Err(DerivedError::DuplicateLayer(9))
        );
    }

    #[test]
    fn world_changes_rollbacks_and_forks_invalidate_cached_properties() {
        let (mut world, source, target, destination) = fixture();
        let provider_calls = Cell::new(0);
        let mut cache = DerivedCache::new(LayerOrder::new(&[0, 8]).unwrap(), |id| {
            provider_calls.set(provider_calls.get() + 1);
            base(id)
        });
        let mut source_bound = rule(
            8,
            0,
            LayerPredicate::Entity(target),
            LayerOp::AddStat {
                index: 0,
                amount: 10,
            },
        );
        source_bound.source = Some(source);
        cache
            .replace_rules(vec![
                rule(
                    0,
                    0,
                    LayerPredicate::Entity(target),
                    LayerOp::CopyFrom(source),
                ),
                source_bound,
                rule(
                    8,
                    1,
                    LayerPredicate::InZone(destination),
                    LayerOp::AddStat {
                        index: 0,
                        amount: 100,
                    },
                ),
            ])
            .unwrap();

        assert_eq!(
            cache.get(&world, target.entity).unwrap().unwrap().stats[0],
            13
        );
        assert!(!cache.refresh(&world).unwrap());
        assert_eq!(provider_calls.get(), 2);

        let mark = world.begin().unwrap();
        world
            .move_entity(
                source.entity,
                Location {
                    zone: destination,
                    slot: 0,
                },
                IncarnationChange::Advance,
            )
            .unwrap();
        assert!(world.resolve_entity(source).is_none());
        assert!(cache.entity(&world, target.entity).is_none());
        assert_eq!(
            cache.get(&world, source.entity).unwrap().unwrap().stats[0],
            103
        );
        assert_eq!(cache.entity(&world, target.entity).unwrap().stats[0], 6);
        assert_eq!(provider_calls.get(), 4);

        world.rollback(mark).unwrap();
        assert!(cache.entity(&world, target.entity).is_none());
        assert_eq!(
            cache.get(&world, target.entity).unwrap().unwrap().stats[0],
            13
        );
        assert_eq!(provider_calls.get(), 6);
        let fork = world.clone();
        assert!(cache.entity(&fork, target.entity).is_none());
        assert_eq!(
            cache.get(&fork, target.entity).unwrap().unwrap().stats[0],
            13
        );
        assert_eq!(provider_calls.get(), 8);
    }

    #[test]
    fn invalidated_fork_uses_its_own_entries_rules_and_clock() {
        let (world, source, _, _) = fixture();
        let mut original = DerivedCache::new(LayerOrder::new(&[0]).unwrap(), base);
        let mut timed = rule(
            0,
            0,
            LayerPredicate::Entity(source),
            LayerOp::AddStat {
                index: 0,
                amount: 10,
            },
        );
        timed.duration = LayerDuration::Until(5);
        original.replace_rules(vec![timed]).unwrap();
        original.set_time(4);
        assert!(original.refresh(&world).unwrap());

        let branch_world = world.clone();
        let mut branch = original.fork_invalidated();
        assert!(branch.entries.is_empty());
        assert!(branch.entity(&world, source.entity).is_none());
        assert!(branch.entity(&branch_world, source.entity).is_none());
        let stat_value =
            |cache: &DerivedCache<_>, world| cache.entity(world, source.entity).unwrap().stats[0];
        assert!(branch.refresh(&branch_world).unwrap());
        assert_eq!(branch.entries.len(), branch_world.entity_index_bound());
        assert_eq!(stat_value(&branch, &branch_world), 13);

        branch.set_time(5);
        assert!(branch.refresh(&branch_world).unwrap());
        assert_eq!(stat_value(&branch, &branch_world), 3);
        branch
            .replace_rules(vec![rule(
                0,
                0,
                LayerPredicate::Entity(source),
                LayerOp::SetStat { index: 0, value: 9 },
            )])
            .unwrap();
        assert!(branch.refresh(&branch_world).unwrap());
        assert_eq!(stat_value(&branch, &branch_world), 9);
        assert!(!original.refresh(&world).unwrap());
        assert_eq!(stat_value(&original, &world), 13);
    }

    #[test]
    fn timed_expiration_and_rule_changes_rebuild_from_base() {
        let (world, source, _, _) = fixture();
        let mut cache = DerivedCache::new(LayerOrder::new(&[0]).unwrap(), base);
        let mut timed = rule(
            0,
            0,
            LayerPredicate::Entity(source),
            LayerOp::SetStat {
                index: 0,
                value: 40,
            },
        );
        timed.duration = LayerDuration::Until(5);
        cache.replace_rules(vec![timed]).unwrap();

        cache.set_time(4);
        assert_eq!(
            cache.get(&world, source.entity).unwrap().unwrap().stats[0],
            40
        );
        cache.set_time(5);
        assert!(cache.entity(&world, source.entity).is_none());
        assert_eq!(
            cache.get(&world, source.entity).unwrap().unwrap().stats[0],
            3
        );
        cache.set_time(4);
        assert_eq!(
            cache.get(&world, source.entity).unwrap().unwrap().stats[0],
            40
        );

        let invalid = rule(
            0,
            0,
            LayerPredicate::Any,
            LayerOp::SetStat {
                index: STAT_CAPACITY as u8,
                value: 0,
            },
        );
        assert_eq!(
            cache.replace_rules(vec![invalid]),
            Err(DerivedError::InvalidStat(STAT_CAPACITY as u8))
        );
        assert!(!cache.refresh(&world).unwrap());
        cache
            .replace_rules(vec![rule(
                0,
                0,
                LayerPredicate::Entity(source),
                LayerOp::MultiplyStat {
                    index: 0,
                    factor: i32::MAX,
                },
            )])
            .unwrap();
        assert_eq!(
            cache.refresh(&world),
            Err(DerivedError::StatOverflow {
                entity: source.entity,
                index: 0
            }),
        );
        assert!(cache.entity(&world, source.entity).is_none());
        cache.replace_rules(Vec::new()).unwrap();
        assert_eq!(
            cache.get(&world, source.entity).unwrap().unwrap().stats[0],
            3
        );
    }
}
