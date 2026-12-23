//! Evaluate slot-local typed expressions against a read-only game view.

use std::fmt;

use tcg_core::{CardDefId, EntityRef, SeatId, ZoneId};
use tcg_pack::game_pack::symbol_tag;

use crate::vm::{
    Bindings, Orientation, OutcomeLki, OutcomeStatus, TargetBindings, VmOutcome, VmValue,
    decode_orientation,
};
use crate::{ArchivedCellValue, ArchivedGamePack, ArchivedOperandCell, ProgramError, RuleProgram};

/// Queries use namespace-local symbol IDs. A missing answer is distinct from a
/// known false predicate or a zero-valued stat.
pub trait ExprHost {
    /// Return each live entity once, in stable game order.
    fn entities(&self) -> Vec<EntityRef>;

    /// Visit candidate entities, optionally narrowed by a bitmask of allowed
    /// zone kinds (`u128::MAX` visits all zones). When `ordered` is true,
    /// entities must be visited in `entities()` order.
    fn visit_entities(
        &self,
        _zone_kind_mask: u128,
        _ordered: bool,
        visit: &mut dyn FnMut(EntityRef) -> bool,
    ) {
        for entity in self.entities() {
            if !visit(entity) {
                break;
            }
        }
    }

    /// Visit live objects in `zone` in physical zone order without allocating.
    fn visit_zone_members(
        &self,
        zone: ZoneId,
        visit: &mut dyn FnMut(EntityRef) -> bool,
    ) -> Option<()> {
        let members = self.zone_members(zone)?;
        for entity in members {
            if !visit(entity) {
                break;
            }
        }
        Some(())
    }

    /// Check the specified incarnation, including after the card changes zones.
    fn is_live(&self, entity: EntityRef) -> bool {
        self.entity_zone(entity).is_some()
    }

    /// Match a live candidate with an earlier reference to the same allocation.
    /// Hosts tracking incarnation changes can use `WorldState::same_object`.
    fn same_allocation(&self, candidate: EntityRef, earlier: EntityRef) -> bool {
        candidate == earlier && self.is_live(candidate)
    }

    /// Read the live object's current logical definition, including copy effects.
    fn card_definition(&self, _entity: EntityRef) -> Option<CardDefId> {
        None
    }

    fn entity_zone(&self, _entity: EntityRef) -> Option<ZoneId> {
        None
    }

    fn zone(&self, _kind: u32, _owner: Option<SeatId>) -> Option<ZoneId> {
        None
    }

    fn zone_kind(&self, _zone: ZoneId) -> Option<u32> {
        None
    }

    fn associated_zone(&self, _relation: u32, _entity: EntityRef) -> Option<ZoneId> {
        None
    }

    fn orientation(&self, _entity: EntityRef) -> Option<Orientation> {
        None
    }

    /// Return the zone's live objects in their physical zone order.
    fn zone_members(&self, _zone: ZoneId) -> Option<Vec<EntityRef>> {
        None
    }

    fn owner(&self, _entity: EntityRef) -> Option<SeatId> {
        None
    }

    fn controller(&self, _entity: EntityRef) -> Option<SeatId> {
        None
    }

    /// Whether a spell or ability can announce a target under live restrictions.
    fn allows_target(&self, _actor: SeatId, _source: EntityRef, _target: EntityRef) -> bool {
        true
    }

    /// An object may be known to have no controller. Such an object fails a
    /// controller predicate, while a missing host answer remains unavailable.
    fn controlled_by(&self, entity: EntityRef, player: SeatId) -> Option<bool> {
        self.controller(entity).map(|actual| actual == player)
    }

    /// The seat currently holding the turn, independent of action priority.
    fn active_player(&self) -> Option<SeatId> {
        None
    }

    fn opponent(&self, _player: SeatId) -> Option<SeatId> {
        None
    }

    fn derived_stat(&self, _entity: EntityRef, _stat: u32) -> Option<i32> {
        None
    }

    /// A known empty counter has a value of zero.
    fn counter(&self, _entity: EntityRef, _counter: u32) -> Option<i32> {
        None
    }

    /// Read a counter evaluated against an object's pre-event location.
    /// Hosts can recover position-derived counters even after the object leaves play.
    fn counter_at_snapshot(
        &self,
        snapshot: &tcg_core::events::LkiSnapshot,
        counter: u32,
    ) -> Option<i32> {
        self.counter(snapshot.entity, counter)
    }

    /// Read the current amount in a player's resource pool. A known empty pool returns zero.
    fn resource_amount(&self, _player: SeatId, _resource: u32) -> Option<u32> {
        None
    }

    /// Read a game-defined measure. A known measure without events can return zero.
    fn player_metric(&self, _player: SeatId, _metric: u32) -> Option<i32> {
        None
    }

    fn has_player_history(
        &self,
        _player: SeatId,
        _history: u32,
        _excluding: EntityRef,
    ) -> Option<bool> {
        None
    }

    fn entity_event_this_turn(&self, _entity: EntityRef, _event: u32) -> Option<bool> {
        None
    }

    fn moved_this_turn(&self, _entity: EntityRef) -> Option<bool> {
        None
    }

    /// Whether the object is a token, independent of its copied characteristics.
    fn is_token(&self, _entity: EntityRef) -> Option<bool> {
        None
    }

    fn has_card_type(&self, _entity: EntityRef, _card_type: u32) -> Option<bool> {
        None
    }

    fn has_trait(&self, _entity: EntityRef, _trait_id: u32) -> Option<bool> {
        None
    }

    fn has_keyword(&self, _entity: EntityRef, _keyword: u32) -> Option<bool> {
        None
    }

    fn related(&self, _relation: u32, _from: EntityRef, _to: EntityRef) -> Option<bool> {
        None
    }
}

pub struct EvalContext<'a, 'p, H: ?Sized> {
    pub program: RuleProgram<'p>,
    pub pack: &'p ArchivedGamePack,
    pub host: &'a H,
    pub registers: &'a Bindings,
    pub inputs: &'a Bindings,
    pub targets: &'a TargetBindings,
    pub actor: SeatId,
    pub source: EntityRef,
}

type Result<T> = std::result::Result<T, EvalError>;

impl<H: ExprHost + ?Sized> EvalContext<'_, '_, H> {
    pub fn entity(&self, node: u32) -> Result<EntityRef> {
        Evaluator::new(self).entity(node)
    }

    pub fn set(&self, node: u32) -> Result<Vec<EntityRef>> {
        Evaluator::new(self).set(node)
    }

    pub fn player(&self, node: u32) -> Result<SeatId> {
        Evaluator::new(self).player(node)
    }

    pub fn zone(&self, node: u32) -> Result<ZoneId> {
        Evaluator::new(self).zone(node)
    }

    /// Evaluate a destination relative to the object that would pay a cost.
    pub fn zone_for_candidate(&self, node: u32, candidate: EntityRef) -> Result<ZoneId> {
        Evaluator::new(self)
            .with_candidate(Some(candidate))
            .zone(node)
    }

    pub fn int(&self, node: u32) -> Result<i32> {
        Evaluator::new(self).int(node)
    }

    pub fn bool(&self, node: u32) -> Result<bool> {
        Evaluator::new(self).bool(node)
    }

    /// Type and optional origin guards on a copied activation describe its
    /// provider. Orientation, counters and all effect operands use the recipient.
    pub fn inherited_condition(
        &self,
        node: u32,
        provider: EntityRef,
        use_provider_zone: bool,
    ) -> Result<bool> {
        let mut evaluator = Evaluator::new(self);
        evaluator.inherited_from = Some((provider, use_provider_zone));
        evaluator.bool(node)
    }

    pub fn filter(&self, node: u32, candidate: EntityRef) -> Result<bool> {
        Evaluator::new(self).filter_for(node, candidate)
    }

    pub fn target_filter(&self, node: u32, target: EntityRef) -> Result<bool> {
        if !self.host.allows_target(self.actor, self.source, target) {
            return Ok(false);
        }
        self.filter(node, target)
    }

    /// Revalidate an announced target's live incarnation and resolution predicates.
    pub fn filter_at_resolution(&self, node: u32, candidate: EntityRef) -> Result<bool> {
        if !self.host.allows_target(self.actor, self.source, candidate) {
            return Ok(false);
        }
        let mut evaluator = Evaluator::new(self);
        let root = self.program.node(node)?.tag.to_native();
        evaluator.declaration_conjunct_depth = Some(if root == tag::ALL { 2 } else { 1 });
        evaluator.filter_for(node, candidate)
    }

    pub fn group(&self, node: u32, members: &[EntityRef]) -> Result<bool> {
        Evaluator::new(self).group(node, members)
    }

    pub(crate) fn int_at(&self, node: u32, candidate: Option<EntityRef>) -> Result<i32> {
        Evaluator::new(self).with_candidate(candidate).int(node)
    }

    pub(crate) fn player_at(&self, node: u32, candidate: Option<EntityRef>) -> Result<SeatId> {
        Evaluator::new(self).with_candidate(candidate).player(node)
    }

    pub(crate) fn entity_at(&self, node: u32, candidate: Option<EntityRef>) -> Result<EntityRef> {
        Evaluator::new(self).with_candidate(candidate).entity(node)
    }

    pub(crate) fn zone_at(&self, node: u32, candidate: Option<EntityRef>) -> Result<ZoneId> {
        Evaluator::new(self).with_candidate(candidate).zone(node)
    }

    pub(crate) fn bool_at(&self, node: u32, candidate: EntityRef) -> Result<bool> {
        Evaluator::new(self)
            .with_candidate(Some(candidate))
            .bool(node)
    }

    /// Return every live entity satisfying `filter` in deterministic host order.
    pub fn matching_entities(&self, filter: u32) -> Result<Vec<EntityRef>> {
        let mut matches = Vec::new();
        Evaluator::new(self).visit_matching(filter, true, &mut |_, entity| {
            if !matches.contains(&entity) {
                matches.push(entity);
            }
            Ok(())
        })?;
        Ok(matches)
    }
}

/// Returns `true` if any expression node in `program` references `tag::TARGET`.
#[inline]
pub fn program_references_target(program: RuleProgram<'_>) -> bool {
    program.has_node_tag(tag::TARGET)
}

/// Statically derive a conservative bitmask of zone kinds that can satisfy
/// `filter`. Returns `u128::MAX` when no static zone-kind bound applies.
pub fn filter_zone_kind_mask(
    pack: &ArchivedGamePack,
    program: RuleProgram<'_>,
    filter: u32,
) -> u128 {
    fn visit(pack: &ArchivedGamePack, program: RuleProgram<'_>, index: u32, depth: usize) -> u128 {
        if depth >= 8 {
            return u128::MAX;
        }
        let Ok(raw) = program.node(index) else {
            return u128::MAX;
        };
        let Ok(fields) = program.node_fields(index) else {
            return u128::MAX;
        };
        let node = Node {
            index,
            tag: raw.tag.to_native(),
            fields,
        };
        match node.tag {
            tag::ZONE_KIND => {
                let Ok(ArchivedCellValue::Symbol(sym_idx)) = node.field("zone") else {
                    return u128::MAX;
                };
                let Some(entry) = pack.schema.symbols.get(sym_idx.to_native() as usize) else {
                    return u128::MAX;
                };
                let kind_name = pack
                    .strings
                    .get(entry.kind.to_native() as usize)
                    .map(|s| s.as_str());
                if kind_name != Some("zone") {
                    return u128::MAX;
                }
                let id = entry.id.to_native();
                if id < 128 { 1u128 << id } else { u128::MAX }
            }
            tag::IN_ZONE => {
                let Ok(zone_idx) = node.child("zone") else {
                    return u128::MAX;
                };
                let Ok(zone_raw) = program.node(zone_idx) else {
                    return u128::MAX;
                };
                let zone_tag = zone_raw.tag.to_native();
                if zone_tag != tag::OWNED && zone_tag != tag::ZONE_KIND {
                    return u128::MAX;
                }
                let Ok(zone_fields) = program.node_fields(zone_idx) else {
                    return u128::MAX;
                };
                let zone_node = Node {
                    index: zone_idx,
                    tag: zone_tag,
                    fields: zone_fields,
                };
                let Ok(ArchivedCellValue::Symbol(sym_idx)) = zone_node.field("zone") else {
                    return u128::MAX;
                };
                let Some(entry) = pack.schema.symbols.get(sym_idx.to_native() as usize) else {
                    return u128::MAX;
                };
                let kind_name = pack
                    .strings
                    .get(entry.kind.to_native() as usize)
                    .map(|s| s.as_str());
                if kind_name != Some("zone") {
                    return u128::MAX;
                }
                let id = entry.id.to_native();
                if id < 128 { 1u128 << id } else { u128::MAX }
            }
            tag::AT_DECLARATION => match node.child("filter") {
                Ok(child) => visit(pack, program, child, depth + 1),
                Err(_) => u128::MAX,
            },
            tag::ALL => {
                let Ok(ArchivedCellValue::List(span)) = node.field("filters") else {
                    return u128::MAX;
                };
                let Ok(items) = program.operands_in(span) else {
                    return u128::MAX;
                };
                let mut mask = u128::MAX;
                for item in items {
                    if let Ok(child) = node.child_cell(&item.value, "filters") {
                        mask &= visit(pack, program, child, depth + 1);
                    }
                }
                mask
            }
            tag::ANY_OF => {
                let Ok(ArchivedCellValue::List(span)) = node.field("filters") else {
                    return u128::MAX;
                };
                let Ok(items) = program.operands_in(span) else {
                    return u128::MAX;
                };
                if items.is_empty() {
                    return u128::MAX;
                }
                let mut mask = 0u128;
                for item in items {
                    let Ok(child) = node.child_cell(&item.value, "filters") else {
                        return u128::MAX;
                    };
                    let child_mask = visit(pack, program, child, depth + 1);
                    if child_mask == u128::MAX {
                        return u128::MAX;
                    }
                    mask |= child_mask;
                }
                mask
            }
            _ => u128::MAX,
        }
    }
    visit(pack, program, filter, 0)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EvalError {
    Program(ProgramError),
    UnknownNode {
        node: u32,
        tag: u32,
        expected: &'static str,
    },
    MissingField {
        node: u32,
        field: &'static str,
    },
    WrongFieldType {
        node: u32,
        field: &'static str,
    },
    InvalidString(u32),
    InvalidSymbol {
        index: u32,
        expected: &'static str,
    },
    MissingBinding {
        scope: &'static str,
        name: u32,
    },
    WrongBindingType {
        name: u32,
        expected: &'static str,
    },
    TargetCount {
        name: u32,
        actual: usize,
    },
    Unavailable(&'static str),
    PrintedPayload(&'static str),
    MissingAssociatedZone {
        relation: u32,
        entity: EntityRef,
    },
    CyclicNode(u32),
    NestingLimit,
    Overflow,
    DivisionByZero,
}

impl From<ProgramError> for EvalError {
    fn from(value: ProgramError) -> Self {
        Self::Program(value)
    }
}

impl fmt::Display for EvalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Program(error) => write!(f, "{error}"),
            Self::UnknownNode {
                node,
                tag,
                expected,
            } => {
                write!(f, "node {node} has tag {tag:#x}, expected {expected}")
            }
            Self::MissingField { node, field } => write!(f, "node {node} is missing {field}"),
            Self::WrongFieldType { node, field } => write!(f, "node {node} has an invalid {field}"),
            Self::InvalidString(index) => write!(f, "invalid binding name index {index}"),
            Self::InvalidSymbol { index, expected } => {
                write!(f, "symbol {index} is absent from the {expected} namespace")
            }
            Self::MissingBinding { scope, name } => write!(f, "missing {scope} binding {name}"),
            Self::WrongBindingType { name, expected } => {
                write!(f, "binding {name} does not hold {expected}")
            }
            Self::TargetCount { name, actual } => {
                write!(f, "target {name} requires one entity, received {actual}")
            }
            Self::Unavailable(value) => write!(f, "{value} is unavailable"),
            Self::PrintedPayload(error) => write!(f, "{error}"),
            Self::MissingAssociatedZone { relation, entity } => {
                write!(
                    f,
                    "entity {} has no zone for relation {relation}",
                    entity.entity.0
                )
            }
            Self::CyclicNode(node) => write!(f, "expression revisits active node {node}"),
            Self::NestingLimit => write!(f, "expression nesting limit exceeded"),
            Self::Overflow => write!(f, "integer expression overflow"),
            Self::DivisionByZero => write!(f, "integer division or remainder by zero"),
        }
    }
}

impl std::error::Error for EvalError {}

const MAX_DEPTH: usize = 64;
const INLINE_DEPTH: usize = 8;

struct Evaluator<'ctx, 'a, 'p, H: ?Sized> {
    context: &'ctx EvalContext<'a, 'p, H>,
    candidate: Option<EntityRef>,
    root_candidate: Option<EntityRef>,
    inherited_from: Option<(EntityRef, bool)>,
    active: [u32; INLINE_DEPTH],
    overflow_active: Option<Box<[u32; MAX_DEPTH]>>,
    depth: usize,
    declaration_conjunct_depth: Option<usize>,
}

impl<'ctx, 'a, 'p, H: ExprHost + ?Sized> Evaluator<'ctx, 'a, 'p, H> {
    #[inline]
    fn new(context: &'ctx EvalContext<'a, 'p, H>) -> Self {
        Self {
            context,
            candidate: None,
            root_candidate: None,
            inherited_from: None,
            active: [0; INLINE_DEPTH],
            overflow_active: None,
            depth: 0,
            declaration_conjunct_depth: None,
        }
    }

    #[inline]
    fn with_candidate(mut self, candidate: Option<EntityRef>) -> Self {
        self.candidate = candidate;
        self.root_candidate = candidate;
        self
    }

    #[inline]
    fn node<T>(
        &mut self,
        index: u32,
        evaluate: impl FnOnce(&mut Self, Node<'p>) -> Result<T>,
    ) -> Result<T> {
        let depth = self.depth;
        if depth > 0 {
            let active = match self.overflow_active.as_deref() {
                Some(buf) => &buf[..depth],
                None => &self.active[..depth],
            };
            if active.contains(&index) {
                return Err(EvalError::CyclicNode(index));
            }
            if depth == MAX_DEPTH {
                return Err(EvalError::NestingLimit);
            }
        }
        let program = self.context.program;
        let raw = program.node(index)?;
        let fields = program.operands_in(&raw.fields)?;
        let node = Node {
            index,
            tag: raw.tag.to_native(),
            fields,
        };
        // A fieldless leaf node cannot recurse into another expression node.
        if fields.is_empty() {
            return evaluate(self, node);
        }
        if let Some(buf) = self.overflow_active.as_deref_mut() {
            buf[depth] = index;
        } else if depth < INLINE_DEPTH {
            self.active[depth] = index;
        } else {
            let mut buf = Box::new([0u32; MAX_DEPTH]);
            buf[..INLINE_DEPTH].copy_from_slice(&self.active);
            buf[depth] = index;
            self.overflow_active = Some(buf);
        }
        self.depth = depth + 1;
        let result = evaluate(self, node);
        self.depth = depth;
        result
    }

    fn entity(&mut self, index: u32) -> Result<EntityRef> {
        self.node(index, |this, node| match node.tag {
            tag::SELF => Ok(this.context.source),
            tag::CURRENT_TARGET => this
                .candidate
                .ok_or(EvalError::Unavailable("current candidate")),
            tag::ROOT_CANDIDATE => this
                .root_candidate
                .ok_or(EvalError::Unavailable("root candidate")),
            tag::REGISTER | tag::INPUT => match this.bound(node)? {
                (_, VmValue::Entity(value)) => Ok(*value),
                (name, _) => Err(wrong_binding(name, "an entity")),
            },
            tag::TARGET => match this.target(node)? {
                (_, [entity]) => Ok(*entity),
                (name, items) => Err(EvalError::TargetCount {
                    name,
                    actual: items.len(),
                }),
            },
            _ => Err(node.unknown("an entity")),
        })
    }

    fn visit_set(
        &mut self,
        index: u32,
        ordered: bool,
        visit: &mut dyn FnMut(&mut Self, EntityRef) -> Result<()>,
    ) -> Result<()> {
        let tag = self.context.program.node(index)?.tag.to_native();
        if !matches!(
            tag,
            tag::REGISTER
                | tag::INPUT
                | tag::TARGET
                | tag::MATCHING
                | tag::FILTERED
                | tag::ZONE_MEMBERS
        ) {
            for entity in self.set(index)? {
                visit(self, entity)?;
            }
            return Ok(());
        }
        self.node(index, |this, node| match node.tag {
            tag::REGISTER | tag::INPUT => {
                let values = match this.bound(node)? {
                    (_, VmValue::EntitySet(values)) => values,
                    (name, _) => return Err(wrong_binding(name, "an entity set")),
                };
                for &entity in values {
                    visit(this, entity)?;
                }
                Ok(())
            }
            tag::TARGET => {
                let members = this.target(node)?.1;
                for &entity in members {
                    visit(this, entity)?;
                }
                Ok(())
            }
            tag::MATCHING => this.visit_matching(node.child("filter")?, ordered, visit),
            tag::FILTERED => {
                let filter = node.child("filter")?;
                let entities = node.child("entities")?;
                this.visit_set(entities, ordered, &mut |eval, entity| {
                    if eval.filter_for(filter, entity)? {
                        visit(eval, entity)?;
                    }
                    Ok(())
                })
            }
            tag::ZONE_MEMBERS => {
                let zone = this.zone(node.child("zone")?)?;
                let filter = node.child("filter")?;
                let host = this.context.host;
                let mut err = None;
                host.visit_zone_members(zone, &mut |entity| {
                    match this.filter_for_live(filter, entity) {
                        Ok(true) => match visit(this, entity) {
                            Ok(()) => true,
                            Err(e) => {
                                err = Some(e);
                                false
                            }
                        },
                        Ok(false) => true,
                        Err(e) => {
                            err = Some(e);
                            false
                        }
                    }
                })
                .ok_or(EvalError::Unavailable("ordered zone membership"))?;
                if let Some(e) = err {
                    return Err(e);
                }
                Ok(())
            }
            _ => unreachable!(),
        })
    }

    fn filter_zone_hint(&mut self, filter: u32) -> (Option<ZoneId>, u128) {
        if self.inherited_from.is_some() {
            return (None, u128::MAX);
        }
        let saved_candidate = self.candidate.take();
        let hint = self.filter_zone_hint_inner(filter, 0);
        self.candidate = saved_candidate;
        hint
    }

    fn filter_zone_hint_inner(&mut self, filter: u32, depth: usize) -> (Option<ZoneId>, u128) {
        if depth >= 8 {
            return (None, u128::MAX);
        }
        let program = self.context.program;
        let Ok(raw_node) = program.node(filter) else {
            return (None, u128::MAX);
        };
        let Ok(fields) = program.operands_in(&raw_node.fields) else {
            return (None, u128::MAX);
        };
        let node = Node {
            index: filter,
            tag: raw_node.tag.to_native(),
            fields,
        };
        match node.tag {
            tag::ZONE_KIND => {
                let mask = self
                    .symbol(node, "zone", "zone")
                    .ok()
                    .filter(|&k| k < 128)
                    .map_or(u128::MAX, |k| 1u128 << k);
                (None, mask)
            }
            tag::IN_ZONE => {
                let Ok(zone_idx) = node.child("zone") else {
                    return (None, u128::MAX);
                };
                let Ok(zone) = self.zone(zone_idx) else {
                    return (None, u128::MAX);
                };
                let mask = self
                    .context
                    .host
                    .zone_kind(zone)
                    .filter(|&k| k < 128)
                    .map_or(u128::MAX, |k| 1u128 << k);
                (Some(zone), mask)
            }
            tag::AT_DECLARATION if self.declaration_conjunct_depth.is_none() => {
                match node.child("filter") {
                    Ok(child) => self.filter_zone_hint_inner(child, depth + 1),
                    Err(_) => (None, u128::MAX),
                }
            }
            tag::ALL => {
                let Ok(list) = self.list(node, "filters") else {
                    return (None, u128::MAX);
                };
                let mut exact = None;
                let mut mask = u128::MAX;
                for item in list {
                    let Ok(child) = node.child_cell(&item.value, "filters") else {
                        continue;
                    };
                    let (child_zone, child_mask) = self.filter_zone_hint_inner(child, depth + 1);
                    if exact.is_none() && child_zone.is_some() {
                        exact = child_zone;
                    }
                    mask &= child_mask;
                }
                (exact, mask)
            }
            tag::ANY_OF => {
                let Ok(list) = self.list(node, "filters") else {
                    return (None, u128::MAX);
                };
                if list.is_empty() {
                    return (None, u128::MAX);
                }
                let mut union_mask = 0u128;
                for item in list {
                    let Ok(child) = node.child_cell(&item.value, "filters") else {
                        return (None, u128::MAX);
                    };
                    let (_, child_mask) = self.filter_zone_hint_inner(child, depth + 1);
                    if child_mask == u128::MAX {
                        return (None, u128::MAX);
                    }
                    union_mask |= child_mask;
                }
                (None, union_mask)
            }
            _ => (None, u128::MAX),
        }
    }

    fn visit_matching(
        &mut self,
        filter: u32,
        ordered: bool,
        visit: &mut dyn FnMut(&mut Self, EntityRef) -> Result<()>,
    ) -> Result<()> {
        let (exact_zone, zone_mask) = self.filter_zone_hint(filter);
        let host = self.context.host;
        let mut err = None;
        if !ordered
            && let Some(zone) = exact_zone
            && host
                .visit_zone_members(zone, &mut |entity| {
                    match self.filter_for_live(filter, entity) {
                        Ok(true) => match visit(self, entity) {
                            Ok(()) => true,
                            Err(e) => {
                                err = Some(e);
                                false
                            }
                        },
                        Ok(false) => true,
                        Err(e) => {
                            err = Some(e);
                            false
                        }
                    }
                })
                .is_some()
        {
            if let Some(e) = err {
                return Err(e);
            }
            return Ok(());
        }
        host.visit_entities(zone_mask, ordered, &mut |entity| {
            match self.filter_for_live(filter, entity) {
                Ok(true) => match visit(self, entity) {
                    Ok(()) => true,
                    Err(e) => {
                        err = Some(e);
                        false
                    }
                },
                Ok(false) => true,
                Err(e) => {
                    err = Some(e);
                    false
                }
            }
        });
        if let Some(e) = err {
            return Err(e);
        }
        Ok(())
    }

    fn set_contains(&mut self, index: u32, target: EntityRef) -> Result<bool> {
        let tag = self.context.program.node(index)?.tag.to_native();
        match tag {
            tag::REGISTER | tag::INPUT => self.node(index, |this, node| match this.bound(node)? {
                (_, VmValue::EntitySet(values)) => Ok(values.contains(&target)),
                (name, _) => Err(wrong_binding(name, "an entity set")),
            }),
            tag::TARGET => self.node(index, |this, node| {
                Ok(this.target(node)?.1.contains(&target))
            }),
            tag::ENTITIES => self.node(index, |this, node| {
                for item in this.list(node, "entities")? {
                    if this.entity(node.child_cell(&item.value, "entities")?)? == target {
                        return Ok(true);
                    }
                }
                Ok(false)
            }),
            tag::MATCHING => self.node(index, |this, node| {
                let filter = node.child("filter")?;
                this.filter_for(filter, target)
            }),
            tag::FILTERED => self.node(index, |this, node| {
                let filter = node.child("filter")?;
                let entities = node.child("entities")?;
                Ok(this.set_contains(entities, target)? && this.filter_for(filter, target)?)
            }),
            tag::ZONE_MEMBERS => self.node(index, |this, node| {
                let zone = this.zone(node.child("zone")?)?;
                let filter = node.child("filter")?;
                if !this.context.host.is_live(target) {
                    return Ok(false);
                }
                if this.entity_zone(target)? != zone {
                    return Ok(false);
                }
                this.filter_for(filter, target)
            }),
            _ => Ok(self.set(index)?.contains(&target)),
        }
    }

    fn set(&mut self, index: u32) -> Result<Vec<EntityRef>> {
        self.node(index, |this, node| match node.tag {
            tag::REGISTER | tag::INPUT => match this.bound(node)? {
                (_, VmValue::EntitySet(values)) => Ok(values.clone()),
                (name, _) => Err(wrong_binding(name, "an entity set")),
            },
            tag::TARGET => Ok(this.target(node)?.1.to_vec()),
            tag::ENTITIES => {
                let mut members = Vec::new();
                for item in this.list(node, "entities")? {
                    let entity = this.entity(node.child_cell(&item.value, "entities")?)?;
                    if !members.contains(&entity) {
                        members.push(entity);
                    }
                }
                Ok(members)
            }
            tag::MATCHING => {
                let filter = node.child("filter")?;
                let mut matches = Vec::new();
                this.visit_matching(filter, true, &mut |_, entity| {
                    matches.push(entity);
                    Ok(())
                })?;
                Ok(matches)
            }
            tag::FILTERED => {
                let filter = node.child("filter")?;
                let entities = this.set(node.child("entities")?)?;
                let mut matches = Vec::new();
                for entity in entities {
                    if this.filter_for(filter, entity)? {
                        matches.push(entity);
                    }
                }
                Ok(matches)
            }
            tag::ZONE_PREFIX => {
                let zone = this.zone(node.child("zone")?)?;
                let ArchivedCellValue::Unsigned(count) = node.field("count")? else {
                    return Err(node.wrong_field("count"));
                };
                let count = u16::try_from(count.to_native()).map_err(|_| EvalError::Overflow)?;
                let mut members = this
                    .context
                    .host
                    .zone_members(zone)
                    .ok_or(EvalError::Unavailable("ordered zone membership"))?;
                members.truncate(usize::from(count));
                if let Some(cell) = node.optional_field("stop_after") {
                    let filter = node.child_cell(cell, "stop_after")?;
                    for (index, &member) in members.iter().enumerate() {
                        if this.filter_for(filter, member)? {
                            members.truncate(index + 1);
                            break;
                        }
                    }
                }
                Ok(members)
            }
            tag::ZONE_MEMBERS => {
                let zone = this.zone(node.child("zone")?)?;
                let filter = node.child("filter")?;
                let mut matches = Vec::new();
                let mut err = None;
                this.context
                    .host
                    .visit_zone_members(zone, &mut |entity| {
                        match this.filter_for_live(filter, entity) {
                            Ok(true) => {
                                matches.push(entity);
                                true
                            }
                            Ok(false) => true,
                            Err(e) => {
                                err = Some(e);
                                false
                            }
                        }
                    })
                    .ok_or(EvalError::Unavailable("ordered zone membership"))?;
                if let Some(e) = err {
                    return Err(e);
                }
                Ok(matches)
            }
            _ => Err(node.unknown("an entity set")),
        })
    }

    fn player(&mut self, index: u32) -> Result<SeatId> {
        self.node(index, |this, node| {
            let host = this.context.host;
            match node.tag {
                tag::ACTOR => Ok(this.context.actor),
                tag::OPPONENT => host
                    .opponent(this.player(node.child("player")?)?)
                    .ok_or(EvalError::Unavailable("opponent")),
                tag::CONTROLLER => host
                    .controller(this.entity(node.child("entity")?)?)
                    .ok_or(EvalError::Unavailable("entity controller")),
                tag::OWNER => host
                    .owner(this.entity(node.child("entity")?)?)
                    .ok_or(EvalError::Unavailable("entity owner")),
                tag::REGISTER | tag::INPUT => match this.bound(node)? {
                    (_, VmValue::Player(value)) => Ok(*value),
                    (name, _) => Err(wrong_binding(name, "a player")),
                },
                tag::OUTCOME_LKI_CONTROLLER => Ok(this.lki(node)?.controller),
                tag::OUTCOME_LKI_OWNER => Ok(this.lki(node)?.owner),
                _ => Err(node.unknown("a player")),
            }
        })
    }

    fn zone(&mut self, index: u32) -> Result<ZoneId> {
        self.node(index, |this, node| match node.tag {
            tag::ZONE_KIND | tag::OWNED => {
                let kind = this.symbol(node, "zone", "zone")?;
                let owner = if node.tag == tag::OWNED {
                    Some(this.player(node.child("owner")?)?)
                } else {
                    None
                };
                this.context
                    .host
                    .zone(kind, owner)
                    .ok_or(EvalError::Unavailable("zone"))
            }
            tag::ENTITY_ZONE => {
                let entity = this.entity(node.child("entity")?)?;
                this.entity_zone(entity)
            }
            tag::ASSOCIATED => {
                let entity = this.entity(node.child("entity")?)?;
                let relation = this.symbol(node, "relation", "relation")?;
                this.context
                    .host
                    .associated_zone(relation, entity)
                    .ok_or(EvalError::MissingAssociatedZone { relation, entity })
            }
            tag::REGISTER | tag::INPUT => match this.bound(node)? {
                (_, VmValue::Zone(value)) => Ok(*value),
                (name, _) => Err(wrong_binding(name, "a zone")),
            },
            tag::OUTCOME_DESTINATION => this
                .outcome(node)?
                .destination
                .ok_or(EvalError::Unavailable("outcome destination")),
            tag::OUTCOME_LKI_ZONE => Ok(this.lki(node)?.zone),
            _ => Err(node.unknown("a zone")),
        })
    }

    fn int(&mut self, index: u32) -> Result<i32> {
        self.node(index, |this, node| match node.tag {
            tag::CONSTANT => match node.field("value")? {
                ArchivedCellValue::Int(value) => {
                    i32::try_from(value.to_native()).map_err(|_| EvalError::Overflow)
                }
                _ => Err(node.wrong_field("value")),
            },
            tag::REGISTER | tag::INPUT => match this.bound(node)? {
                (_, VmValue::Int(value)) => Ok(*value),
                (name, _) => Err(wrong_binding(name, "an integer")),
            },
            tag::COUNT => {
                let mut count = 0usize;
                this.visit_set(node.child("entities")?, false, &mut |_, _| {
                    count += 1;
                    Ok(())
                })?;
                i32::try_from(count).map_err(|_| EvalError::Overflow)
            }
            tag::MAX_STAT => {
                let stat = this.symbol(node, "stat", "stat")?;
                let mut best: Option<i32> = None;
                this.visit_set(node.child("entities")?, false, &mut |eval, entity| {
                    let value = eval.derived_stat(entity, stat)?;
                    best = Some(best.map_or(value, |prior| prior.max(value)));
                    Ok(())
                })?;
                Ok(best.unwrap_or(0))
            }
            tag::SUM_STAT | tag::SUM_PRINTED_STAT => {
                let stat = this.symbol(node, "stat", "stat")?;
                let printed = node.tag == tag::SUM_PRINTED_STAT;
                let mut sum = 0i32;
                this.visit_set(node.child("entities")?, false, &mut |eval, entity| {
                    let value = if printed {
                        eval.printed_stat(entity, stat)?
                    } else {
                        eval.derived_stat(entity, stat)?
                    };
                    sum = sum.checked_add(value).ok_or(EvalError::Overflow)?;
                    Ok(())
                })?;
                Ok(sum)
            }
            tag::IF => {
                let condition = this.bool(node.child("condition")?)?;
                this.int(node.child(if condition { "then" } else { "else" })?)
            }
            tag::COUNTER => {
                let entity = this.entity(node.child("entity")?)?;
                let counter = this.symbol(node, "counter", "counter")?;
                this.context
                    .host
                    .counter(entity, counter)
                    .ok_or(EvalError::Unavailable("counter"))
            }
            tag::DERIVED_STAT => {
                let stat = this.symbol(node, "stat", "stat")?;
                let entity = this.entity(node.child("entity")?)?;
                this.derived_stat(entity, stat)
            }
            tag::PRINTED_STAT => {
                let stat = this.symbol(node, "stat", "stat")?;
                let entity = this.entity(node.child("entity")?)?;
                this.printed_stat(entity, stat)
            }
            tag::PLAYER_RESOURCE => {
                let resource = this.symbol(node, "resource", "resource")?;
                let player = this.player(node.child("player")?)?;
                let amount = this
                    .context
                    .host
                    .resource_amount(player, resource)
                    .ok_or(EvalError::Unavailable("player resource amount"))?;
                i32::try_from(amount).map_err(|_| EvalError::Overflow)
            }
            tag::PLAYER_METRIC => {
                let metric = this.symbol(node, "metric", "metric")?;
                let player = this.player(node.child("player")?)?;
                this.context
                    .host
                    .player_metric(player, metric)
                    .ok_or(EvalError::Unavailable("player metric"))
            }
            tag::OUTCOME_ACTUAL_COUNT => Ok(this.outcome(node)?.actual_count),
            tag::OUTCOME_EXCESS => Ok(this.outcome(node)?.excess),
            tag::OUTCOME_LKI_STAT => {
                let stat = this.symbol(node, "stat", "stat")?;
                this.lki(node)?
                    .stats
                    .get(stat as usize)
                    .copied()
                    .ok_or(EvalError::Unavailable("outcome LKI stat"))
            }
            tag::ADD
            | tag::SUBTRACT
            | tag::MULTIPLY
            | tag::DIVIDE
            | tag::REMAINDER
            | tag::MIN
            | tag::MAX => {
                let left = this.int(node.child("left")?)?;
                let right = this.int(node.child("right")?)?;
                let value = match node.tag {
                    tag::ADD => left.checked_add(right),
                    tag::SUBTRACT => left.checked_sub(right),
                    tag::MULTIPLY => left.checked_mul(right),
                    tag::DIVIDE | tag::REMAINDER if right == 0 => {
                        return Err(EvalError::DivisionByZero);
                    }
                    tag::DIVIDE => left.checked_div(right),
                    tag::REMAINDER => left.checked_rem(right),
                    tag::MIN => Some(left.min(right)),
                    tag::MAX => Some(left.max(right)),
                    _ => return Err(node.unknown("integer arithmetic")),
                };
                value.ok_or(EvalError::Overflow)
            }
            tag::NEGATE => this
                .int(node.child("value")?)?
                .checked_neg()
                .ok_or(EvalError::Overflow),
            _ => Err(node.unknown("an integer")),
        })
    }

    fn bool(&mut self, index: u32) -> Result<bool> {
        self.node(index, |this, node| match node.tag {
            tag::CONSTANT => match node.field("value")? {
                ArchivedCellValue::Bool(value) => Ok(*value),
                _ => Err(node.wrong_field("value")),
            },
            tag::REGISTER | tag::INPUT => match this.bound(node)? {
                (_, VmValue::Bool(value)) => Ok(*value),
                (name, _) => Err(wrong_binding(name, "a boolean")),
            },
            tag::NOT => Ok(!this.bool(node.child("value")?)?),
            tag::ALL | tag::ANY => {
                this.predicates(node, "conditions", node.tag == tag::ALL, Self::bool)
            }
            tag::COMPARE => this.compare(node),
            tag::IS_ACTIVE_PLAYER => {
                let player = this.player(node.child("player")?)?;
                let active = this
                    .context
                    .host
                    .active_player()
                    .ok_or(EvalError::Unavailable("active player"))?;
                Ok(player == active)
            }
            tag::ZONE_HAS_KIND => {
                let zone = this.zone(node.child("zone")?)?;
                let expected = this.symbol(node, "zone_kind", "zone")?;
                let actual = this
                    .context
                    .host
                    .zone_kind(zone)
                    .ok_or(EvalError::Unavailable("zone kind"))?;
                Ok(actual == expected)
            }
            tag::ZONE_EQUALS => {
                Ok(this.zone(node.child("left")?)? == this.zone(node.child("right")?)?)
            }
            tag::MATCHES => {
                let entity = this.entity(node.child("entity")?)?;
                this.filter_for(node.child("filter")?, entity)
            }
            tag::ENTITY_EVENT_THIS_TURN => {
                let entity = this.entity(node.child("entity")?)?;
                let event = this.symbol(node, "event", "event")?;
                this.context
                    .host
                    .entity_event_this_turn(entity, event)
                    .ok_or(EvalError::Unavailable("entity event history"))
            }
            tag::HAS_PLAYER_HISTORY => {
                let history = this.symbol(node, "history", "history")?;
                let player = this.player(node.child("player")?)?;
                let excluding = this.entity(node.child("excluding")?)?;
                this.context
                    .host
                    .has_player_history(player, history, excluding)
                    .ok_or(EvalError::Unavailable("player history"))
            }
            tag::OUTCOME_STATUS => {
                let status = this.outcome(node)?.status;
                this.node(node.child("status")?, |_, status_node| {
                    let expected = match status_node.tag {
                        tag::APPLIED => OutcomeStatus::Applied,
                        tag::REPLACED => OutcomeStatus::Replaced,
                        tag::FIZZLED => OutcomeStatus::Fizzled,
                        _ => return Err(status_node.unknown("an outcome status")),
                    };
                    Ok(status == expected)
                })
            }
            tag::HAS_OUTCOME_DESTINATION => Ok(this.outcome(node)?.destination.is_some()),
            tag::HAS_OUTCOME_LKI => Ok(this.outcome(node)?.lki.is_some()),
            _ => Err(node.unknown("a boolean")),
        })
    }

    #[inline]
    fn filter_for(&mut self, index: u32, entity: EntityRef) -> Result<bool> {
        if !self.context.host.is_live(entity) {
            return Ok(false);
        }
        self.filter_for_live(index, entity)
    }

    #[inline]
    fn filter_for_live(&mut self, index: u32, entity: EntityRef) -> Result<bool> {
        let previous = self.candidate.replace(entity);
        let previous_root = self.root_candidate;
        self.root_candidate.get_or_insert(entity);
        let result = self.filter(index);
        self.candidate = previous;
        self.root_candidate = previous_root;
        result
    }

    fn filter(&mut self, index: u32) -> Result<bool> {
        let entity = self
            .candidate
            .ok_or(EvalError::Unavailable("current candidate"))?;
        self.node(index, |this, node| {
            let host = this.context.host;
            let entity = match this.inherited_from {
                Some((provider, use_zone))
                    if entity == this.context.source
                        && (node.tag == tag::CARD_TYPE
                            || use_zone && matches!(node.tag, tag::IN_ZONE | tag::ZONE_KIND)) =>
                {
                    provider
                }
                _ => entity,
            };
            match node.tag {
                tag::ANY => Ok(true),
                tag::ENTITY => Ok(entity == this.entity(node.child("entity")?)?),
                tag::SAME_ALLOCATION => {
                    Ok(host.same_allocation(entity, this.entity(node.child("entity")?)?))
                }
                tag::SAME_DEFINITION | tag::SAME_PRINTED_NAME => {
                    let reference = this.entity(node.child("entity")?)?;
                    if !host.is_live(reference) {
                        return Ok(false);
                    }
                    let definition = |object| {
                        host.card_definition(object)
                            .ok_or(EvalError::Unavailable("card definition"))
                    };
                    let left = definition(entity)?;
                    let right = definition(reference)?;
                    if node.tag == tag::SAME_DEFINITION {
                        return Ok(left == right);
                    }
                    let name = |id: CardDefId| {
                        this.context
                            .pack
                            .cards
                            .get(id.0 as usize)
                            .map(|card| card.name_key.to_native())
                            .ok_or(EvalError::Unavailable("printed definition"))
                    };
                    Ok(name(left)? == name(right)?)
                }
                tag::PRINTED_LIST_CONTAINS => {
                    let definition = host
                        .card_definition(entity)
                        .ok_or(EvalError::Unavailable("card definition"))?;
                    let pack = this.context.pack;
                    let card = pack
                        .cards
                        .get(definition.0 as usize)
                        .ok_or(EvalError::Unavailable("printed definition"))?;
                    let field = &pack.strings[this.name(node, "field")? as usize];
                    let value = &pack.strings[this.name(node, "value")? as usize];
                    let item_field = node
                        .optional_field("item_field")
                        .map(|cell| this.name_cell(node, "item_field", cell))
                        .transpose()?
                        .map(|index| pack.strings[index as usize].as_str());
                    crate::card_payload::printed_list_contains(
                        pack,
                        card,
                        field.as_str(),
                        item_field,
                        value.as_str(),
                    )
                    .map_err(EvalError::PrintedPayload)
                }
                tag::IN_SET => this.set_contains(node.child("entities")?, entity),
                tag::IN_ZONE => match this.zone(node.child("zone")?) {
                    Ok(zone) => Ok(this.entity_zone(entity)? == zone),
                    Err(EvalError::MissingAssociatedZone { .. }) => Ok(false),
                    Err(error) => Err(error),
                },
                tag::ZONE_KIND => {
                    let zone = this.entity_zone(entity)?;
                    let expected = this.symbol(node, "zone", "zone")?;
                    let actual = host
                        .zone_kind(zone)
                        .ok_or(EvalError::Unavailable("zone kind"))?;
                    Ok(actual == expected)
                }
                tag::MOVED_THIS_TURN => host
                    .moved_this_turn(entity)
                    .ok_or(EvalError::Unavailable("current-turn movement history")),
                tag::IS_TOKEN => host
                    .is_token(entity)
                    .ok_or(EvalError::Unavailable("token identity")),
                tag::CARD_IDENTITY => {
                    let expected = this.symbol(node, "card", "card")?;
                    let actual = host
                        .card_definition(entity)
                        .ok_or(EvalError::Unavailable("card definition"))?;
                    Ok(actual.0 == expected)
                }
                tag::CARD_TYPE => host
                    .has_card_type(entity, this.symbol(node, "card_type", "card_type")?)
                    .ok_or(EvalError::Unavailable("card type membership")),
                tag::TRAIT => host
                    .has_trait(entity, this.symbol(node, "trait_name", "trait")?)
                    .ok_or(EvalError::Unavailable("trait membership")),
                tag::KEYWORD => host
                    .has_keyword(entity, this.symbol(node, "keyword", "keyword")?)
                    .ok_or(EvalError::Unavailable("keyword membership")),
                tag::ORIENTATION => {
                    let ArchivedCellValue::Unsigned(value) = node.field("orientation")? else {
                        return Err(node.wrong_field("orientation"));
                    };
                    let expected = decode_orientation(value.to_native())
                        .map_err(|_| node.wrong_field("orientation"))?;
                    host.orientation(entity)
                        .map(|orientation| orientation == expected)
                        .ok_or(EvalError::Unavailable("orientation"))
                }
                tag::CONTROLLED_BY | tag::OWNED_BY => {
                    let expected = this.player(node.child("player")?)?;
                    if node.tag == tag::CONTROLLED_BY {
                        host.controlled_by(entity, expected)
                    } else {
                        host.owner(entity).map(|actual| actual == expected)
                    }
                    .ok_or(EvalError::Unavailable("entity owner or controller"))
                }
                tag::RELATED_TO | tag::RELATED_FROM => {
                    let relation = this.symbol(node, "relation", "relation")?;
                    let other = this.entity(node.child("entity")?)?;
                    let (from, to) = if node.tag == tag::RELATED_TO {
                        (entity, other)
                    } else {
                        (other, entity)
                    };
                    host.related(relation, from, to)
                        .ok_or(EvalError::Unavailable("entity relation"))
                }
                tag::COMPARE => this.compare(node),
                tag::ALL | tag::ANY_OF => {
                    this.predicates(node, "filters", node.tag == tag::ALL, Self::filter)
                }
                tag::NOT => Ok(!this.filter(node.child("filter")?)?),
                tag::AT_DECLARATION => {
                    let filter = node.child("filter")?;
                    match this.declaration_conjunct_depth {
                        Some(depth) if depth == this.depth => Ok(true),
                        Some(_) => Err(node.unknown("a top-level target conjunct")),
                        None => this.filter(filter),
                    }
                }
                _ => Err(node.unknown("an entity filter")),
            }
        })
    }

    fn group(&mut self, index: u32, members: &[EntityRef]) -> Result<bool> {
        self.node(index, |this, node| match node.tag {
            tag::SAME_ZONE => {
                let Some((first, rest)) = members.split_first() else {
                    return Ok(true);
                };
                let zone = this.entity_zone(*first)?;
                for entity in rest {
                    if this.entity_zone(*entity)? != zone {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            tag::DISTINCT_CONTROLLERS => {
                let mut seen = [false; SeatId::MAX_SEATS as usize];
                for &member in members {
                    let controller = this
                        .context
                        .host
                        .controller(member)
                        .ok_or(EvalError::Unavailable("entity controller"))?;
                    if std::mem::replace(&mut seen[usize::from(controller.index())], true) {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            tag::DISTINCT_ZONES => {
                let mut zones = Vec::new();
                for &member in members {
                    let zone = this.entity_zone(member)?;
                    if zones.contains(&zone) {
                        return Ok(false);
                    }
                    zones.push(zone);
                }
                Ok(true)
            }
            tag::COUNT_AT_MOST_STAT => {
                let source = this.entity(node.child("source")?)?;
                let stat = this.symbol(node, "stat", "stat")?;
                let cap = this.derived_stat(source, stat)?.max(0) as usize;
                Ok(members.len() <= cap)
            }
            tag::SUM_STAT | tag::SUM_NONNEGATIVE_STAT => {
                let stat = this.symbol(node, "stat", "stat")?;
                let mut total = 0i64;
                for &entity in members {
                    let value = this.derived_stat(entity, stat)?;
                    let weight = if node.tag == tag::SUM_NONNEGATIVE_STAT {
                        value.max(0)
                    } else {
                        value
                    };
                    total = total
                        .checked_add(i64::from(weight))
                        .ok_or(EvalError::Overflow)?;
                }
                if node.tag == tag::SUM_STAT {
                    i32::try_from(total).map_err(|_| EvalError::Overflow)?;
                }
                let right = this.int(node.child("right")?)?;
                this.comparison(node.child("comparison")?, total, i64::from(right))
            }
            tag::ALL | tag::ANY => {
                this.predicates(node, "constraints", node.tag == tag::ALL, |this, child| {
                    this.group(child, members)
                })
            }
            tag::NOT => Ok(!this.group(node.child("constraint")?, members)?),
            _ => Err(node.unknown("a group constraint")),
        })
    }

    fn compare(&mut self, node: Node<'p>) -> Result<bool> {
        let left = self.int(node.child("left")?)?;
        let right = self.int(node.child("right")?)?;
        self.comparison(node.child("comparison")?, i64::from(left), i64::from(right))
    }

    fn comparison(&mut self, index: u32, left: i64, right: i64) -> Result<bool> {
        self.node(index, |_, node| {
            Ok(match node.tag {
                tag::EQUAL => left == right,
                tag::NOT_EQUAL => left != right,
                tag::LESS => left < right,
                tag::LESS_OR_EQUAL => left <= right,
                tag::GREATER => left > right,
                tag::GREATER_OR_EQUAL => left >= right,
                _ => return Err(node.unknown("an integer comparison")),
            })
        })
    }

    fn predicates(
        &mut self,
        node: Node<'p>,
        field: &'static str,
        all: bool,
        mut evaluate: impl FnMut(&mut Self, u32) -> Result<bool>,
    ) -> Result<bool> {
        for item in self.list(node, field)? {
            if evaluate(self, node.child_cell(&item.value, field)?)? != all {
                return Ok(!all);
            }
        }
        Ok(all)
    }

    #[inline(always)]
    fn list(&self, node: Node<'p>, field: &'static str) -> Result<&'p [ArchivedOperandCell]> {
        match node.field(field)? {
            ArchivedCellValue::List(span) => Ok(self.context.program.operands_in(span)?),
            _ => Err(node.wrong_field(field)),
        }
    }

    #[inline(always)]
    fn symbol(&self, node: Node<'p>, field: &'static str, kind: &'static str) -> Result<u32> {
        let ArchivedCellValue::Symbol(index) = node.field(field)? else {
            return Err(node.wrong_field(field));
        };
        let index = index.to_native();
        let pack = self.context.pack;
        pack.schema
            .symbols
            .get(index as usize)
            .filter(|symbol| {
                pack.strings
                    .get(symbol.kind.to_native() as usize)
                    .is_some_and(|name| name.as_str() == kind)
            })
            .map(|symbol| symbol.id.to_native())
            .ok_or(EvalError::InvalidSymbol {
                index,
                expected: kind,
            })
    }

    #[inline(always)]
    fn name(&self, node: Node<'p>, field: &'static str) -> Result<u32> {
        self.name_cell(node, field, node.field(field)?)
    }

    #[inline(always)]
    fn name_cell(
        &self,
        node: Node<'p>,
        field: &'static str,
        cell: &ArchivedCellValue,
    ) -> Result<u32> {
        let ArchivedCellValue::String(index) = cell else {
            return Err(node.wrong_field(field));
        };
        let index = index.to_native();
        self.context
            .pack
            .strings
            .get(index as usize)
            .ok_or(EvalError::InvalidString(index))?;
        Ok(index)
    }

    fn bound(&self, node: Node<'p>) -> Result<(u32, &'a VmValue)> {
        let name = self.name(node, "name")?;
        let (scope, values) = if node.tag == tag::INPUT {
            ("input", self.context.inputs)
        } else {
            ("register", self.context.registers)
        };
        values
            .get(&name)
            .map(|value| (name, value))
            .ok_or(EvalError::MissingBinding { scope, name })
    }

    fn target(&self, node: Node<'p>) -> Result<(u32, &'a [EntityRef])> {
        let name = self.name(node, "bind")?;
        self.context
            .targets
            .get(&name)
            .map(|members| (name, members.as_slice()))
            .ok_or(EvalError::MissingBinding {
                scope: "target",
                name,
            })
    }

    fn outcome(&self, node: Node<'p>) -> Result<&'a VmOutcome> {
        let name = self.name(node, "outcome")?;
        match self.context.registers.get(&name) {
            Some(VmValue::IntentOutcome(outcome)) => Ok(outcome),
            Some(_) => Err(wrong_binding(name, "an intent outcome")),
            None => Err(EvalError::MissingBinding {
                scope: "register",
                name,
            }),
        }
    }

    fn lki(&self, node: Node<'p>) -> Result<&'a OutcomeLki> {
        self.outcome(node)?
            .lki
            .as_ref()
            .ok_or(EvalError::Unavailable("outcome LKI"))
    }

    fn entity_zone(&self, entity: EntityRef) -> Result<ZoneId> {
        self.context
            .host
            .entity_zone(entity)
            .ok_or(EvalError::Unavailable("entity zone"))
    }

    fn printed_stat(&self, entity: EntityRef, stat: u32) -> Result<i32> {
        let definition = self
            .context
            .host
            .card_definition(entity)
            .and_then(|card| self.context.pack.cards.get(card.0 as usize))
            .ok_or(EvalError::Unavailable("printed definition"))?;
        crate::card_payload::printed_stat(definition, stat)
            .ok_or(EvalError::Unavailable("printed stat"))
    }

    fn derived_stat(&self, entity: EntityRef, stat: u32) -> Result<i32> {
        self.context
            .host
            .derived_stat(entity, stat)
            .ok_or(EvalError::Unavailable("derived stat"))
    }
}

fn wrong_binding(name: u32, expected: &'static str) -> EvalError {
    EvalError::WrongBindingType { name, expected }
}

#[derive(Clone, Copy)]
struct Node<'a> {
    index: u32,
    tag: u32,
    fields: &'a [ArchivedOperandCell],
}

impl<'a> Node<'a> {
    #[inline(always)]
    fn field(self, name: &'static str) -> Result<&'a ArchivedCellValue> {
        self.optional_field(name).ok_or(EvalError::MissingField {
            node: self.index,
            field: name,
        })
    }

    #[inline(always)]
    fn optional_field(self, name: &'static str) -> Option<&'a ArchivedCellValue> {
        let key = symbol_tag(name);
        self.fields
            .iter()
            .find(|field| field.key.to_native() == key)
            .map(|field| &field.value)
    }

    #[inline(always)]
    fn child(self, name: &'static str) -> Result<u32> {
        self.child_cell(self.field(name)?, name)
    }

    #[inline(always)]
    fn child_cell(self, cell: &ArchivedCellValue, name: &'static str) -> Result<u32> {
        match cell {
            ArchivedCellValue::Node(index) => Ok(index.to_native()),
            _ => Err(self.wrong_field(name)),
        }
    }

    fn unknown(self, expected: &'static str) -> EvalError {
        EvalError::UnknownNode {
            node: self.index,
            tag: self.tag,
            expected,
        }
    }

    fn wrong_field(self, field: &'static str) -> EvalError {
        EvalError::WrongFieldType {
            node: self.index,
            field,
        }
    }
}

mod tag {
    use super::symbol_tag;

    macro_rules! tags {
        ($($name:ident = $value:literal),* $(,)?) => { $(pub const $name: u32 = symbol_tag($value);)* };
    }

    tags! {
        SELF = "self", CURRENT_TARGET = "current_target", ROOT_CANDIDATE = "root_candidate",
        REGISTER = "register", INPUT = "input",
        TARGET = "target", ENTITIES = "entities", MATCHING = "matching", FILTERED = "filtered",
        ZONE_MEMBERS = "zone_members", ZONE_PREFIX = "zone_prefix", ACTOR = "actor",
        OPPONENT = "opponent", CONTROLLER = "controller", OWNER = "owner", ZONE_KIND = "zone_kind",
        OWNED = "owned", ENTITY_ZONE = "entity_zone", ASSOCIATED = "associated",
        OUTCOME_DESTINATION = "outcome_destination",
        OUTCOME_LKI_OWNER = "outcome_lki_owner", OUTCOME_LKI_CONTROLLER = "outcome_lki_controller",
        OUTCOME_LKI_ZONE = "outcome_lki_zone", OUTCOME_LKI_STAT = "outcome_lki_stat",
        OUTCOME_ACTUAL_COUNT = "outcome_actual_count", OUTCOME_EXCESS = "outcome_excess",
        CONSTANT = "constant", COUNT = "count", DERIVED_STAT = "derived_stat", PRINTED_STAT = "printed_stat",
        COUNTER = "counter",
        MAX_STAT = "max_stat", SUM_PRINTED_STAT = "sum_printed_stat", IF = "if",
        PLAYER_RESOURCE = "player_resource", PLAYER_METRIC = "player_metric", ADD = "add",
        SUBTRACT = "subtract", MULTIPLY = "multiply", DIVIDE = "divide", REMAINDER = "remainder",
        MIN = "min", MAX = "max", NEGATE = "negate", NOT = "not", ALL = "all", ANY = "any",
        COMPARE = "compare", ZONE_EQUALS = "zone_equals", ZONE_HAS_KIND = "zone_has_kind", MATCHES = "matches", ENTITY_EVENT_THIS_TURN = "entity_event_this_turn",
        HAS_PLAYER_HISTORY = "has_player_history", IS_ACTIVE_PLAYER = "is_active_player",
        OUTCOME_STATUS = "outcome_status", APPLIED = "applied", REPLACED = "replaced",
        FIZZLED = "fizzled", HAS_OUTCOME_DESTINATION = "has_outcome_destination",
        HAS_OUTCOME_LKI = "has_outcome_lki", ENTITY = "entity", SAME_ALLOCATION = "same_allocation",
        SAME_DEFINITION = "same_definition", SAME_PRINTED_NAME = "same_printed_name", PRINTED_LIST_CONTAINS = "printed_list_contains",
        IN_SET = "in_set", IN_ZONE = "in_zone", MOVED_THIS_TURN = "moved_this_turn", IS_TOKEN = "is_token",
        CARD_IDENTITY = "card_identity", CARD_TYPE = "card_type", TRAIT = "trait", KEYWORD = "keyword", ORIENTATION = "orientation",
        CONTROLLED_BY = "controlled_by",
        OWNED_BY = "owned_by", RELATED_TO = "related_to", RELATED_FROM = "related_from", ANY_OF = "any_of",
        AT_DECLARATION = "at_declaration",
        SAME_ZONE = "same_zone", DISTINCT_ZONES = "distinct_zones", COUNT_AT_MOST_STAT = "count_at_most_stat",
        DISTINCT_CONTROLLERS = "distinct_controllers",
        SUM_STAT = "sum_stat", SUM_NONNEGATIVE_STAT = "sum_nonnegative_stat",
        EQUAL = "equal", NOT_EQUAL = "not_equal",
        LESS = "less", LESS_OR_EQUAL = "less_or_equal", GREATER = "greater", GREATER_OR_EQUAL = "greater_or_equal",
    }
}

#[cfg(test)]
mod tests {
    use tcg_core::{EntityId, Incarnation};
    use tcg_pack::game_pack::{
        CellValue, ExprNode, GamePack, OperandCell, PackIdentity, SchemaSymbol, SlotDef, SlotKind,
        SlotStatus, Span, encode_pack, read_pack,
    };

    use super::*;

    const FIRST: EntityRef = EntityRef {
        entity: EntityId(1),
        incarnation: Incarnation(2),
    };
    const SECOND: EntityRef = EntityRef {
        entity: EntityId(2),
        incarnation: Incarnation(3),
    };

    struct Host;

    impl ExprHost for Host {
        fn entities(&self) -> Vec<EntityRef> {
            vec![FIRST, SECOND]
        }

        fn entity_zone(&self, entity: EntityRef) -> Option<ZoneId> {
            matches!(entity, FIRST | SECOND).then_some(ZoneId(4))
        }

        fn card_definition(&self, entity: EntityRef) -> Option<CardDefId> {
            matches!(entity, FIRST | SECOND).then_some(CardDefId(9))
        }

        fn zone_kind(&self, zone: ZoneId) -> Option<u32> {
            (zone == ZoneId(4)).then_some(9)
        }

        fn derived_stat(&self, entity: EntityRef, stat: u32) -> Option<i32> {
            if stat != 5 {
                return None;
            }
            match entity {
                FIRST => Some(2),
                SECOND => Some(5),
                _ => None,
            }
        }

        fn controller(&self, entity: EntityRef) -> Option<SeatId> {
            match entity {
                FIRST => SeatId::new(0),
                SECOND => SeatId::new(1),
                _ => None,
            }
        }

        fn resource_amount(&self, player: SeatId, resource: u32) -> Option<u32> {
            match (player.index(), resource) {
                (0, 7) => Some(0),
                (1, 7) => Some(3),
                (_, 9) => Some(u32::MAX),
                _ => None,
            }
        }
    }

    fn node(pack: &mut GamePack, name: &str, fields: &[(&str, CellValue)]) -> u32 {
        let start = pack.expressions.operands.len() as u32;
        pack.expressions
            .operands
            .extend(fields.iter().map(|(k, v)| OperandCell {
                key: symbol_tag(k),
                value: *v,
            }));
        let index = pack.expressions.nodes.len() as u32;
        pack.expressions.nodes.push(ExprNode {
            tag: symbol_tag(name),
            fields: Span {
                start,
                len: fields.len() as u32,
            },
        });
        index
    }

    fn list(pack: &mut GamePack, nodes: &[u32]) -> CellValue {
        let start = pack.expressions.operands.len() as u32;
        pack.expressions
            .operands
            .extend(nodes.iter().map(|&index| OperandCell {
                key: 0,
                value: CellValue::Node(index),
            }));
        CellValue::List(Span {
            start,
            len: nodes.len() as u32,
        })
    }

    fn evaluate(pack: &mut GamePack, check: impl FnOnce(EvalContext<'_, '_, Host>)) {
        pack.bytecode.slots.push(SlotDef {
            name: 0,
            kind: SlotKind::Effect,
            binding: None,
            status: SlotStatus::Executable,
            root: None,
            instructions: Span::default(),
            nodes: Span {
                start: 0,
                len: pack.expressions.nodes.len() as u32,
            },
            operands: Span {
                start: 0,
                len: pack.expressions.operands.len() as u32,
            },
        });
        let bytes = encode_pack(
            &PackIdentity {
                game_id: "fixture".into(),
                snapshot_id: "fixture-snapshot".into(),
                ir_abi_version: 1,
                dialect_abi_version: 1,
            },
            pack,
        )
        .unwrap();
        let pack = read_pack(&bytes).unwrap().body;
        let registers = Bindings::new();
        let inputs = Bindings::new();
        let targets = TargetBindings::from([(0, vec![FIRST, SECOND])]);
        check(EvalContext {
            program: RuleProgram::new(pack, 0).unwrap(),
            pack,
            host: &Host,
            registers: &registers,
            inputs: &inputs,
            targets: &targets,
            actor: SeatId::default(),
            source: FIRST,
        });
    }

    #[test]
    fn group_constraints_combine_zone_and_controller_checks() {
        let mut pack = GamePack {
            strings: vec!["entry".into()],
            ..GamePack::default()
        };
        let zone = node(&mut pack, "same_zone", &[]);
        let different = node(&mut pack, "distinct_controllers", &[]);
        let constraints = list(&mut pack, &[zone, different]);
        let group = node(&mut pack, "all", &[("constraints", constraints)]);
        evaluate(&mut pack, |context| {
            assert_eq!(context.group(group, &[FIRST, SECOND]), Ok(true));
            assert_eq!(context.group(group, &[FIRST, FIRST]), Ok(false));
            let missing = EntityRef {
                incarnation: Incarnation(0),
                ..FIRST
            };
            assert_eq!(
                context.group(different, &[FIRST, missing]),
                Err(EvalError::Unavailable("entity controller"))
            );
        });
    }

    #[test]
    fn resolution_skips_only_the_declaration_conjunct_and_still_checks_live_targets() {
        let mut pack = GamePack {
            strings: vec!["entry".into()],
            ..GamePack::default()
        };
        let source = node(&mut pack, "self", &[]);
        let same_source = node(&mut pack, "entity", &[("entity", CellValue::Node(source))]);
        let different_source = node(
            &mut pack,
            "not",
            &[("filter", CellValue::Node(same_source))],
        );
        let declaration = node(
            &mut pack,
            "at_declaration",
            &[("filter", CellValue::Node(different_source))],
        );
        let filters = list(&mut pack, &[same_source, declaration]);
        let target = node(&mut pack, "all", &[("filters", filters)]);
        let malformed = node(
            &mut pack,
            "not",
            &[("filter", CellValue::Node(declaration))],
        );

        evaluate(&mut pack, |context| {
            assert!(!context.filter(target, FIRST).unwrap());
            assert!(context.filter_at_resolution(target, FIRST).unwrap());
            assert!(!context.filter_at_resolution(target, SECOND).unwrap());
            let stale = EntityRef {
                incarnation: Incarnation(1),
                ..FIRST
            };
            assert!(!context.filter_at_resolution(target, stale).unwrap());
            assert!(matches!(
                context.filter_at_resolution(malformed, FIRST),
                Err(EvalError::UnknownNode { .. })
            ));
        });
    }

    #[test]
    fn same_allocation_filter_crosses_incarnations_but_rejects_reused_ids() {
        use tcg_core::{EntityState, IncarnationChange, Location, WorldState, ZoneSpec};

        struct AllocationHost(WorldState);

        impl ExprHost for AllocationHost {
            fn entities(&self) -> Vec<EntityRef> {
                self.0
                    .entities()
                    .map(|(entity, state)| EntityRef {
                        entity,
                        incarnation: state.incarnation,
                    })
                    .collect()
            }

            fn is_live(&self, entity: EntityRef) -> bool {
                self.0.resolve_entity(entity).is_some()
            }

            fn same_allocation(&self, candidate: EntityRef, earlier: EntityRef) -> bool {
                self.0.same_object(candidate, earlier)
            }
        }

        let mut pack = GamePack {
            strings: vec!["entry".into()],
            ..GamePack::default()
        };
        let source = node(&mut pack, "self", &[]);
        let filter = node(
            &mut pack,
            "same_allocation",
            &[("entity", CellValue::Node(source))],
        );
        evaluate(&mut pack, |fixture| {
            assert!(fixture.filter(filter, FIRST).unwrap());
            assert!(!fixture.filter(filter, SECOND).unwrap());

            let mut world = WorldState::new(2).unwrap();
            let first_zone = world.add_zone(ZoneSpec::default()).unwrap();
            let second_zone = world.add_zone(ZoneSpec::default()).unwrap();
            let location = Location {
                zone: first_zone,
                slot: 0,
            };
            let original = world.add_entity(EntityState::default(), location).unwrap();
            let captured = world.bind_entity(original).unwrap();
            world
                .move_entity(
                    original,
                    Location {
                        zone: second_zone,
                        slot: 0,
                    },
                    IncarnationChange::Advance,
                )
                .unwrap();
            let current = world.bind_entity(original).unwrap();
            let matches = |host: &AllocationHost, candidate| {
                EvalContext {
                    program: fixture.program,
                    pack: fixture.pack,
                    host,
                    registers: fixture.registers,
                    inputs: fixture.inputs,
                    targets: fixture.targets,
                    actor: fixture.actor,
                    source: captured,
                }
                .filter(filter, candidate)
                .unwrap()
            };
            let mut host = AllocationHost(world);
            assert_ne!(captured, current);
            assert!(matches(&host, current));
            assert!(!matches(&host, captured));
            host.0.retire_entity(current).unwrap();
            let reused = host.0.add_entity(EntityState::default(), location).unwrap();
            assert_eq!(reused, original);
            assert!(!matches(&host, host.0.bind_entity(reused).unwrap()));
        });
    }

    #[test]
    fn same_definition_checks_the_live_card_definition_across_distinct_objects() {
        let mut pack = GamePack {
            strings: vec!["entry".into()],
            ..GamePack::default()
        };
        let source = node(&mut pack, "self", &[]);
        let filter = node(
            &mut pack,
            "same_definition",
            &[("entity", CellValue::Node(source))],
        );
        evaluate(&mut pack, |context| {
            assert_ne!(FIRST, SECOND);
            assert!(context.filter(filter, SECOND).unwrap());
            let stale = EvalContext {
                source: EntityRef {
                    incarnation: Incarnation(FIRST.incarnation.0 + 1),
                    ..FIRST
                },
                ..context
            };
            assert!(!stale.filter(filter, SECOND).unwrap());
        });
    }

    #[test]
    fn checked_arithmetic_binding_and_recursion_failures_are_distinct() {
        let mut pack = GamePack {
            strings: vec!["entry".into()],
            ..GamePack::default()
        };
        let zero = node(&mut pack, "constant", &[("value", CellValue::Int(0))]);
        let one = node(&mut pack, "constant", &[("value", CellValue::Int(1))]);
        let max = node(
            &mut pack,
            "constant",
            &[("value", CellValue::Int(i64::from(i32::MAX)))],
        );
        let divide = node(
            &mut pack,
            "divide",
            &[
                ("left", CellValue::Node(one)),
                ("right", CellValue::Node(zero)),
            ],
        );
        let add = node(
            &mut pack,
            "add",
            &[
                ("left", CellValue::Node(one)),
                ("right", CellValue::Node(max)),
            ],
        );
        let missing = node(&mut pack, "input", &[("name", CellValue::String(0))]);
        let cycle = pack.expressions.nodes.len() as u32;
        node(&mut pack, "negate", &[("value", CellValue::Node(cycle))]);
        let bad = node(&mut pack, "negate", &[("value", CellValue::Node(u32::MAX))]);
        let mut deep = one;
        for _ in 0..MAX_DEPTH {
            deep = node(&mut pack, "negate", &[("value", CellValue::Node(deep))]);
        }

        evaluate(&mut pack, |context| {
            assert_eq!(context.int(divide), Err(EvalError::DivisionByZero));
            assert_eq!(context.int(add), Err(EvalError::Overflow));
            assert_eq!(
                context.int(missing),
                Err(EvalError::MissingBinding {
                    scope: "input",
                    name: 0
                })
            );
            assert_eq!(context.int(cycle), Err(EvalError::CyclicNode(cycle)));
            assert_eq!(context.int(deep), Err(EvalError::NestingLimit));
            assert!(matches!(
                context.int(bad),
                Err(EvalError::Program(ProgramError::IndexOutOfBounds { .. }))
            ));
        });
    }

    #[test]
    fn resource_reads_use_controller_and_validate_symbol_namespace() {
        let mut pack = GamePack {
            strings: ["effect", "resource", "balance", "limit", "absent", "stat"]
                .map(String::from)
                .to_vec(),
            ..GamePack::default()
        };
        for (kind, name, id) in [(1, 2, 7), (1, 3, 9), (1, 4, 10), (5, 2, 7)] {
            pack.schema.symbols.push(SchemaSymbol {
                kind,
                name,
                id,
                arg_kinds: Vec::new(),
            });
        }
        let actor = node(&mut pack, "actor", &[]);
        let read = |pack: &mut GamePack, player, resource| {
            node(
                pack,
                "player_resource",
                &[
                    ("player", CellValue::Node(player)),
                    ("resource", CellValue::Symbol(resource)),
                ],
            )
        };
        let current = node(&mut pack, "current_target", &[]);
        let controller = node(
            &mut pack,
            "controller",
            &[("entity", CellValue::Node(current))],
        );
        let count = read(&mut pack, controller, 0);
        let threshold = node(&mut pack, "constant", &[("value", CellValue::Int(3))]);
        let comparison = node(&mut pack, "greater_or_equal", &[]);
        let filter = node(
            &mut pack,
            "compare",
            &[
                ("left", CellValue::Node(count)),
                ("right", CellValue::Node(threshold)),
                ("comparison", CellValue::Node(comparison)),
            ],
        );
        let zero = read(&mut pack, actor, 0);
        let overflow = read(&mut pack, actor, 1);
        let missing = read(&mut pack, actor, 2);
        let wrong_kind = read(&mut pack, actor, 3);
        evaluate(&mut pack, |context| {
            assert_eq!(context.filter(filter, FIRST), Ok(false));
            assert_eq!(context.filter(filter, SECOND), Ok(true));
            assert_eq!(context.int(zero), Ok(0));
            assert_eq!(context.int(overflow), Err(EvalError::Overflow));
            assert_eq!(
                context.int(missing),
                Err(EvalError::Unavailable("player resource amount"))
            );
            assert_eq!(
                context.int(wrong_kind),
                Err(EvalError::InvalidSymbol {
                    index: 3,
                    expected: "resource",
                })
            );
        });
    }

    #[test]
    fn filters_use_scoped_candidates_and_namespace_local_ids() {
        let mut pack = GamePack {
            strings: ["target-binding", "zone", "zone-name", "stat", "stat-name"]
                .into_iter()
                .map(String::from)
                .collect(),
            ..GamePack::default()
        };
        pack.schema.symbols.extend([
            SchemaSymbol {
                kind: 1,
                name: 2,
                id: 9,
                arg_kinds: Vec::new(),
            },
            SchemaSymbol {
                kind: 3,
                name: 4,
                id: 5,
                arg_kinds: Vec::new(),
            },
        ]);
        let candidate = node(&mut pack, "current_target", &[]);
        let zone = node(&mut pack, "zone_kind", &[("zone", CellValue::Symbol(0))]);
        let stat = node(
            &mut pack,
            "derived_stat",
            &[
                ("entity", CellValue::Node(candidate)),
                ("stat", CellValue::Symbol(1)),
            ],
        );
        let threshold = node(&mut pack, "constant", &[("value", CellValue::Int(3))]);
        let greater = node(&mut pack, "greater", &[]);
        let compare = node(
            &mut pack,
            "compare",
            &[
                ("comparison", CellValue::Node(greater)),
                ("left", CellValue::Node(stat)),
                ("right", CellValue::Node(threshold)),
            ],
        );
        let filters = list(&mut pack, &[zone, compare]);
        let filter = node(&mut pack, "all", &[("filters", filters)]);
        let matching = node(
            &mut pack,
            "matching",
            &[("filter", CellValue::Node(filter))],
        );
        let target = node(&mut pack, "target", &[("bind", CellValue::String(0))]);
        let both = node(
            &mut pack,
            "sum_stat",
            &[
                ("stat", CellValue::Symbol(1)),
                ("right", CellValue::Node(threshold)),
                ("comparison", CellValue::Node(greater)),
            ],
        );
        let wrong_symbol = node(&mut pack, "zone_kind", &[("zone", CellValue::Symbol(1))]);
        let truth = node(&mut pack, "constant", &[("value", CellValue::Bool(true))]);
        let conditions = list(&mut pack, &[truth, u32::MAX]);
        let lazy = node(&mut pack, "any", &[("conditions", conditions)]);

        evaluate(&mut pack, |context| {
            assert_eq!(context.set(matching), Ok(vec![SECOND]));
            assert_eq!(context.set(target), Ok(vec![FIRST, SECOND]));
            assert_eq!(
                context.entity(target),
                Err(EvalError::TargetCount { name: 0, actual: 2 })
            );
            assert_eq!(context.group(both, &[FIRST, SECOND]), Ok(true));
            assert_eq!(context.group(both, &[FIRST]), Ok(false));
            assert_eq!(
                context.filter(
                    filter,
                    EntityRef {
                        incarnation: Incarnation(0),
                        ..SECOND
                    }
                ),
                Ok(false)
            );
            assert_eq!(
                context.filter(wrong_symbol, FIRST),
                Err(EvalError::InvalidSymbol {
                    index: 1,
                    expected: "zone"
                })
            );
            assert_eq!(context.bool(lazy), Ok(true));
            assert_eq!(
                context.entity(candidate),
                Err(EvalError::Unavailable("current candidate"))
            );
        });
    }

    #[test]
    fn nested_matching_preserves_the_root_candidate_for_each_modifier() {
        let mut pack = GamePack {
            strings: vec!["fixture".into()],
            ..GamePack::default()
        };
        let root = node(&mut pack, "root_candidate", &[]);
        let compare_object = node(&mut pack, "entity", &[("entity", CellValue::Node(root))]);
        let matching = node(
            &mut pack,
            "matching",
            &[("filter", CellValue::Node(compare_object))],
        );
        let count = node(
            &mut pack,
            "count",
            &[("entities", CellValue::Node(matching))],
        );
        let equality = node(&mut pack, "equal", &[]);
        let one = node(&mut pack, "constant", &[("value", CellValue::Int(1))]);
        let filter = node(
            &mut pack,
            "compare",
            &[
                ("comparison", CellValue::Node(equality)),
                ("left", CellValue::Node(count)),
                ("right", CellValue::Node(one)),
            ],
        );
        evaluate(&mut pack, |context| {
            assert_eq!(context.filter(filter, FIRST), Ok(true));
            assert_eq!(context.filter(filter, SECOND), Ok(true));
            assert_eq!(context.int_at(count, Some(SECOND)), Ok(1));
        });
    }

    #[test]
    fn archived_expressions_read_captured_outcomes_without_live_state() {
        let mut pack = GamePack {
            strings: ["receipt", "stat", "strength"]
                .into_iter()
                .map(String::from)
                .collect(),
            ..GamePack::default()
        };
        pack.schema.symbols.push(SchemaSymbol {
            kind: 1,
            name: 2,
            id: 5,
            arg_kinds: Vec::new(),
        });
        let receipt = ("outcome", CellValue::String(0));
        let stat = node(
            &mut pack,
            "outcome_lki_stat",
            &[receipt, ("stat", CellValue::Symbol(0))],
        );
        let owner = node(&mut pack, "outcome_lki_owner", &[receipt]);
        let destination = node(&mut pack, "outcome_destination", &[receipt]);
        let replaced = node(&mut pack, "replaced", &[]);
        let status = node(
            &mut pack,
            "outcome_status",
            &[receipt, ("status", CellValue::Node(replaced))],
        );
        let has_lki = node(&mut pack, "has_outcome_lki", &[receipt]);

        evaluate(&mut pack, |context| {
            let mut lki = OutcomeLki {
                owner: SeatId::new(1).unwrap(),
                controller: SeatId::default(),
                zone: ZoneId(10),
                stats: [0; tcg_core::derived::STAT_CAPACITY],
            };
            lki.stats[5] = 8;
            let registers = Bindings::from([(
                0,
                VmValue::IntentOutcome(VmOutcome {
                    status: OutcomeStatus::Replaced,
                    actual_count: 2,
                    excess: 3,
                    destination: None,
                    lki: Some(lki),
                }),
            )]);
            let context = EvalContext {
                registers: &registers,
                ..context
            };
            assert_eq!(context.int(stat), Ok(8));
            assert_eq!(context.player(owner), Ok(lki.owner));
            assert_eq!(context.bool(status), Ok(true));
            assert_eq!(context.bool(has_lki), Ok(true));
            assert_eq!(
                context.zone(destination),
                Err(EvalError::Unavailable("outcome destination"))
            );
        });
    }
}
