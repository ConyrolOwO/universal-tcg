//! Zero-allocation optional causal tracing and `Event.cause` propagation.

use std::sync::Arc;

use tcg_core::{
    CardDefId, EntityRef, SeatId,
    derived::LayerOp,
    events::{Event, EventCause, EventKind},
    random::RngSource,
};
use tcg_ir::{
    RuleProgram,
    eval::ExprHost,
    static_spec::StaticSpecRef,
    vm::{DeclarationRef, Origin, VmModifier},
};
use tcg_pack::{ArchivedGamePack, game_pack::ArchivedCellValue, symbol_tag};

use super::Duel;
use crate::triggers::{CapturedTrigger, Committed};

/// Observed runtime `(intent_kind, event_kind)` emission pair.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CausalIntentEventFact {
    pub turn: u32,
    pub intent_kind: &'static str,
    pub event_kind: EventKind,
}

/// Observed runtime `TRIGGERS` causal fact (`cause_card -> triggered_card`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CausalTriggerFact {
    pub turn: u32,
    pub event_kind: EventKind,
    pub cause: EventCause,
    pub cause_card: CardDefId,
    pub triggered_entity: EntityRef,
    pub triggered_card: CardDefId,
    pub triggered_controller: SeatId,
}

/// Observed runtime `ANSWERS` causal fact (`cause_card -> target_card` across seats).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CausalAnswerFact {
    pub turn: u32,
    pub kind: &'static str,
    pub cause: EventCause,
    pub cause_card: CardDefId,
    pub target_entity: EntityRef,
    pub target_card: CardDefId,
    pub target_controller: SeatId,
}

/// Observed runtime `MODIFIES` causal fact (`cause_card -> target_card`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CausalModifyFact {
    pub turn: u32,
    pub is_static: bool,
    pub cause_actor: SeatId,
    pub cause_entity: EntityRef,
    pub cause_card: CardDefId,
    pub target_entity: EntityRef,
    pub target_card: CardDefId,
    pub target_controller: SeatId,
}

/// Value-semantic `Copy` record emitted into an optional [`CausalLedger`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CausalRecord {
    IntentEvent(CausalIntentEventFact),
    Trigger(CausalTriggerFact),
    Answer(CausalAnswerFact),
    Modify(CausalModifyFact),
}

/// Read-only visitor trait for replaying or inspecting [`CausalLedger`] records.
pub trait CausalObserver: Send {
    fn on_intent_event(&mut self, intent_kind: &'static str, event_kind: &str, turn: u32);
    fn on_trigger(&mut self, fact: CausalTriggerFact);
    fn on_answer(&mut self, fact: CausalAnswerFact);
    fn on_modify(&mut self, fact: CausalModifyFact);
}

/// Copy-on-write causal ledger attached optionally to an authoritative [`Duel`].
///
/// Disabled (`None`) by default so normal rollouts incur zero heap allocation
/// and zero atomic operations on `Duel::clone()`. When enabled, copy-on-write
/// `Arc<CausalLedger>` semantics isolate speculative trial clones while
/// preserving transactional `*self = next` commits inside `Duel`.
#[derive(Clone, Debug, Default)]
pub struct CausalLedger {
    records: Vec<CausalRecord>,
}

impl CausalLedger {
    #[inline]
    pub fn records(&self) -> &[CausalRecord] {
        &self.records
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.records.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    #[inline]
    pub fn clear(&mut self) {
        self.records.clear();
    }

    pub fn replay_into<'a>(
        &self,
        event_name: impl Fn(EventKind) -> Option<&'a str>,
        observer: &mut dyn CausalObserver,
    ) {
        for &record in &self.records {
            match record {
                CausalRecord::IntentEvent(fact) => {
                    let name = event_name(fact.event_kind).unwrap_or("<unknown>");
                    observer.on_intent_event(fact.intent_kind, name, fact.turn);
                }
                CausalRecord::Trigger(fact) => observer.on_trigger(fact),
                CausalRecord::Answer(fact) => observer.on_answer(fact),
                CausalRecord::Modify(fact) => observer.on_modify(fact),
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct ActiveCause {
    pub(crate) cause: EventCause,
    pub(crate) cause_card: Option<CardDefId>,
    pub(crate) intent_name: Option<&'static str>,
}

#[derive(Clone, Default)]
pub(crate) struct CausalState {
    pub(crate) active: Option<ActiveCause>,
    pub(crate) pending_vm_intent: Option<ActiveCause>,
    pub(crate) pending_dialect: Option<ActiveCause>,
    pub(crate) last_chain_stat_cause: Option<(u32, ActiveCause)>,
    pub(crate) sweep_cause: Option<ActiveCause>,
    token_producers: [(u32, Option<ActiveCause>); 8],
    token_cursor: u8,
    chain_cards: [(u32, Option<CardDefId>); 16],
    chain_cursor: u8,
    buff_grants: [(Option<EntityRef>, Option<ActiveCause>); 16],
    buff_cursor: u8,
    ledger: Option<Arc<CausalLedger>>,
}

impl CausalState {
    #[inline]
    pub(crate) fn is_enabled(&self) -> bool {
        self.ledger.is_some()
    }

    #[inline]
    pub(crate) fn record_token_producer(&mut self, chain_id: u32, cause: Option<ActiveCause>) {
        let Some(cause) = cause else {
            return;
        };
        for slot in &mut self.token_producers {
            if slot.0 == chain_id && slot.1.is_some() {
                slot.1 = Some(cause);
                return;
            }
        }
        let idx = usize::from(self.token_cursor) % self.token_producers.len();
        self.token_producers[idx] = (chain_id, Some(cause));
        self.token_cursor = self.token_cursor.wrapping_add(1);
    }

    #[inline]
    pub(crate) fn lookup_token_producer(&self, chain_id: u32) -> Option<ActiveCause> {
        self.token_producers
            .iter()
            .find_map(|&(id, cause)| (id == chain_id).then_some(cause).flatten())
    }

    #[inline]
    pub(crate) fn record_chain_card(&mut self, chain_id: u32, card: CardDefId) {
        for slot in &mut self.chain_cards {
            if slot.0 == chain_id && slot.1.is_some() {
                slot.1 = Some(card);
                return;
            }
        }
        let idx = usize::from(self.chain_cursor) % self.chain_cards.len();
        self.chain_cards[idx] = (chain_id, Some(card));
        self.chain_cursor = self.chain_cursor.wrapping_add(1);
    }

    #[inline]
    pub(crate) fn lookup_chain_card(&self, chain_id: u32) -> Option<CardDefId> {
        self.chain_cards
            .iter()
            .find_map(|&(id, card)| (id == chain_id).then_some(card).flatten())
    }

    #[inline]
    pub(crate) fn record_buff_grant(&mut self, target: EntityRef, cause: Option<ActiveCause>) {
        let Some(cause) = cause else {
            return;
        };
        for slot in &mut self.buff_grants {
            if slot.0.is_some_and(|e| e.entity == target.entity) {
                *slot = (Some(target), Some(cause));
                return;
            }
        }
        let idx = usize::from(self.buff_cursor) % self.buff_grants.len();
        self.buff_grants[idx] = (Some(target), Some(cause));
        self.buff_cursor = self.buff_cursor.wrapping_add(1);
    }

    #[inline]
    pub(crate) fn take_buff_grant(&mut self, target: EntityRef) -> Option<ActiveCause> {
        for slot in &mut self.buff_grants {
            if slot.0.is_some_and(|e| e.entity == target.entity) {
                slot.0 = None;
                return slot.1.take();
            }
        }
        None
    }
}

pub(crate) fn is_positive_layer_op(op: &LayerOp) -> bool {
    match *op {
        LayerOp::SetStat { .. } | LayerOp::SwapStats { .. } => true,
        LayerOp::AddStat { amount, .. } => amount > 0,
        LayerOp::MultiplyStat { factor, .. } => factor > 1,
        LayerOp::ChangeTypes { add, .. } => add != 0,
        LayerOp::Keyword { present, .. } => present,
        _ => false,
    }
}

fn restriction_is_target_protection(pack: &ArchivedGamePack, decl: DeclarationRef) -> bool {
    let Ok(program) = RuleProgram::new(pack, decl.slot) else {
        return false;
    };
    let Ok(node) = program.node(decl.node) else {
        return false;
    };
    if node.tag.to_native() != symbol_tag("target") {
        let Ok(fields) = program.operands_in(&node.fields) else {
            return false;
        };
        for cell in fields {
            if cell.key.to_native() == symbol_tag("restriction")
                && let ArchivedCellValue::Node(inner) = cell.value
                && let Ok(inner_node) = program.node(inner.to_native())
            {
                return inner_node.tag.to_native() == symbol_tag("target");
            }
        }
        return false;
    }
    true
}

fn is_positive_vm_modifier(pack: &ArchivedGamePack, modifier: &VmModifier) -> bool {
    match modifier {
        VmModifier::SetStat { .. }
        | VmModifier::SwapStats { .. }
        | VmModifier::AddKeyword { .. }
        | VmModifier::AddTrait(_)
        | VmModifier::AddType(_)
        | VmModifier::SetTypes(_)
        | VmModifier::RestrictOpponentTargeting
        | VmModifier::GrantActivation { .. }
        | VmModifier::GrantPlay(_)
        | VmModifier::PlayCostDiscount { .. } => true,
        VmModifier::AddStat { amount, .. } => *amount > 0,
        VmModifier::MultiplyStat { amount, .. } => *amount > 1,
        VmModifier::Restriction(decl) => restriction_is_target_protection(pack, *decl),
        VmModifier::RemoveKeyword(_)
        | VmModifier::RemoveAllAbilities
        | VmModifier::RemoveTrait(_)
        | VmModifier::RemoveType(_)
        | VmModifier::SetController(_)
        | VmModifier::PlayCostIncrease { .. } => false,
    }
}

impl<R: RngSource + Clone> Duel<'_, R> {
    /// Enable optional causal recording on this match (copy-on-write across clones).
    pub fn enable_causal_ledger(&mut self) {
        if self.causal.ledger.is_none() {
            self.causal.ledger = Some(Arc::new(CausalLedger::default()));
            self.observe_live_static_modifiers();
        }
    }

    /// Disable causal recording and return to zero-allocation rollout mode.
    pub fn disable_causal_ledger(&mut self) {
        self.causal.ledger = None;
    }

    /// Borrow the active causal ledger if recording is enabled.
    #[inline]
    pub fn causal_ledger(&self) -> Option<&CausalLedger> {
        self.causal.ledger.as_deref()
    }

    /// Detach and return the accumulated causal ledger, leaving the match in zero-overhead mode.
    pub fn take_causal_ledger(&mut self) -> Option<CausalLedger> {
        self.causal.ledger.take().map(Arc::unwrap_or_clone)
    }

    /// Resolve a packed [`EventKind`] to its Riftbound dialect event name.
    #[inline]
    pub fn event_name(&self, kind: EventKind) -> Option<&str> {
        self.rules.event_names.get(&kind).copied()
    }

    #[inline]
    fn push_causal_record(&mut self, record: CausalRecord) {
        if let Some(ledger) = self.causal.ledger.as_mut() {
            if let CausalRecord::Modify(m) = record
                && m.is_static
                && ledger.records.iter().rev().take(64).any(|prev| {
                    matches!(
                        prev,
                        CausalRecord::Modify(p)
                            if p.is_static
                                && p.turn == m.turn
                                && p.cause_entity == m.cause_entity
                                && p.target_entity == m.target_entity
                    )
                })
            {
                return;
            }
            Arc::make_mut(ledger).records.push(record);
        }
    }

    #[inline]
    pub(super) fn entity_card_def(&self, entity: EntityRef) -> Option<CardDefId> {
        self.entry
            .world
            .entity(entity.entity)
            .filter(|state| state.incarnation == entity.incarnation)
            .map(|state| state.definition)
    }

    pub(super) fn live_chain_item_card_def(&self, chain_id: u32) -> Option<CardDefId> {
        if let Some(card) = self.causal.lookup_chain_card(chain_id) {
            return Some(card);
        }
        for entry in self.turn.priority().chain() {
            if entry.id.get() == chain_id {
                if let Some(finalized) = crate::spells::SpellChainItem::finalized(
                    &entry.payload,
                    entry.id,
                    entry.controller,
                ) {
                    return Some(finalized.card);
                }
                if let super::Item::Token(token) = &entry.payload {
                    return self
                        .causal
                        .lookup_token_producer(token.producer().get())
                        .and_then(|p| p.cause_card)
                        .or_else(|| self.entity_card_def(token.object));
                }
            }
        }
        None
    }

    #[inline]
    pub(super) fn make_active_cause(
        &self,
        origin: Origin,
        intent_name: Option<&'static str>,
    ) -> ActiveCause {
        let cause_card = origin
            .chain_item
            .and_then(|id| self.live_chain_item_card_def(id))
            .or_else(|| self.entity_card_def(origin.source));
        ActiveCause {
            cause: origin.to_event_cause(),
            cause_card,
            intent_name,
        }
    }

    #[inline]
    pub(super) fn make_entity_cause(
        &self,
        actor: SeatId,
        source: EntityRef,
        chain_item: Option<u32>,
    ) -> ActiveCause {
        let cause_card = chain_item
            .and_then(|id| self.live_chain_item_card_def(id))
            .or_else(|| self.entity_card_def(source));
        ActiveCause {
            cause: EventCause {
                actor,
                source,
                chain_item,
            },
            cause_card,
            intent_name: None,
        }
    }

    #[inline]
    pub(super) fn with_active_cause<T>(
        &mut self,
        next: Option<ActiveCause>,
        f: impl FnOnce(&mut Self) -> T,
    ) -> T {
        let previous = std::mem::replace(&mut self.causal.active, next);
        let out = f(self);
        self.causal.active = previous;
        out
    }

    #[inline]
    pub(super) fn current_event_cause(&self) -> Option<EventCause> {
        self.causal.active.map(|active| active.cause)
    }

    #[inline]
    pub(super) fn record_stat_change_cause(&mut self) {
        if let Some(active) = self.causal.active
            && let Some(item) = active.cause.chain_item
        {
            self.causal.last_chain_stat_cause = Some((item, active));
        }
    }

    #[inline]
    pub(super) fn record_sweep_cause(&mut self) {
        if let Some(active) = self.causal.active {
            self.causal.sweep_cause = Some(active);
        }
    }

    #[inline]
    pub(super) fn observe_intent_event_kind(&mut self, event_kind: EventKind) {
        if !self.causal.is_enabled() {
            return;
        }
        let turn = self.turn.turn();
        if let Some(intent_kind) = self.causal.active.and_then(|active| active.intent_name) {
            self.push_causal_record(CausalRecord::IntentEvent(CausalIntentEventFact {
                turn,
                intent_kind,
                event_kind,
            }));
        }
    }

    pub(super) fn observe_causal_trigger_capture(
        &mut self,
        event_kind: EventKind,
        cause: EventCause,
        cause_card: CardDefId,
        capture: &CapturedTrigger,
    ) {
        if !self.causal.is_enabled() {
            return;
        }
        let triggered_entity = if capture.is_reflexive() {
            capture.origin.source
        } else {
            capture.donor
        };
        if triggered_entity == cause.source {
            return;
        }
        let fact = CausalTriggerFact {
            turn: self.turn.turn(),
            event_kind,
            cause,
            cause_card,
            triggered_entity,
            triggered_card: capture.donor_definition,
            triggered_controller: capture.origin.actor,
        };
        self.push_causal_record(CausalRecord::Trigger(fact));
    }

    fn resolve_event_cause_card(
        &self,
        event: &Event<Committed<'_>>,
        cause: EventCause,
    ) -> Option<CardDefId> {
        self.causal
            .active
            .filter(|active| active.cause == cause)
            .and_then(|active| active.cause_card)
            .or_else(|| {
                cause
                    .chain_item
                    .and_then(|id| self.live_chain_item_card_def(id))
            })
            .or_else(|| self.entity_card_def(cause.source))
            .or_else(|| {
                event
                    .lki
                    .iter()
                    .find(|snap| snap.entity == cause.source)
                    .map(|snap| snap.card_definition())
            })
    }

    pub(super) fn observe_causal_event_and_triggers(
        &mut self,
        event: &Event<Committed<'_>>,
        captures: &[CapturedTrigger],
    ) {
        if !self.causal.is_enabled() {
            return;
        }
        self.observe_intent_event_kind(event.kind);
        let Some(cause) = event.cause.or_else(|| self.current_event_cause()) else {
            return;
        };
        let Some(cause_card) = self.resolve_event_cause_card(event, cause) else {
            return;
        };
        for capture in captures {
            self.observe_causal_trigger_capture(event.kind, cause, cause_card, capture);
        }
    }

    pub(super) fn observe_causal_from_pending(
        &mut self,
        event: &Event<Committed<'_>>,
        pending_start: usize,
    ) {
        if !self.causal.is_enabled() {
            return;
        }
        self.observe_intent_event_kind(event.kind);
        self.observe_causal_triggers_only(event, pending_start);
    }

    pub(super) fn observe_causal_triggers_only(
        &mut self,
        event: &Event<Committed<'_>>,
        pending_start: usize,
    ) {
        if !self.causal.is_enabled() {
            return;
        }
        let Some(cause) = event.cause.or_else(|| self.current_event_cause()) else {
            return;
        };
        let Some(cause_card) = self.resolve_event_cause_card(event, cause) else {
            return;
        };
        let end = self.pending_triggers.len();
        for idx in pending_start..end {
            let capture = self.pending_triggers[idx].clone();
            self.observe_causal_trigger_capture(event.kind, cause, cause_card, &capture);
        }
    }

    pub(super) fn observe_causal_answer(
        &mut self,
        kind: &'static str,
        cause_override: Option<EventCause>,
        target_entity: EntityRef,
        target_card: CardDefId,
        target_controller: SeatId,
    ) {
        if !self.causal.is_enabled() {
            return;
        }
        let Some(cause) = cause_override.or_else(|| self.current_event_cause()) else {
            return;
        };
        if target_controller == cause.actor || target_entity == cause.source {
            return;
        }
        let Some(cause_card) = self
            .causal
            .active
            .filter(|active| active.cause == cause)
            .and_then(|active| active.cause_card)
            .or_else(|| {
                cause
                    .chain_item
                    .and_then(|id| self.live_chain_item_card_def(id))
            })
            .or_else(|| self.entity_card_def(cause.source))
        else {
            return;
        };
        let turn = self.turn.turn();
        self.push_causal_record(CausalRecord::Answer(CausalAnswerFact {
            turn,
            kind,
            cause,
            cause_card,
            target_entity,
            target_card,
            target_controller,
        }));
    }

    pub(super) fn observe_causal_modify_explicit(
        &mut self,
        is_static: bool,
        cause_actor: SeatId,
        cause_entity: EntityRef,
        cause_card_hint: Option<CardDefId>,
        target_entity: EntityRef,
    ) {
        if !self.causal.is_enabled() || cause_entity.entity == target_entity.entity {
            return;
        }
        let Some(cause_card) = cause_card_hint.or_else(|| self.entity_card_def(cause_entity))
        else {
            return;
        };
        let Some(target_card) = self.entity_card_def(target_entity) else {
            return;
        };
        let target_controller = self
            .controller(target_entity)
            .or_else(|| self.owner(target_entity))
            .unwrap_or(cause_actor);
        let turn = self.turn.turn();
        self.push_causal_record(CausalRecord::Modify(CausalModifyFact {
            turn,
            is_static,
            cause_actor,
            cause_entity,
            cause_card,
            target_entity,
            target_card,
            target_controller,
        }));
    }

    pub(super) fn observe_causal_modify_targets(&mut self, targets: &[EntityRef]) {
        if !self.causal.is_enabled() {
            return;
        }
        let Some(active) = self.causal.active else {
            return;
        };
        for &target in targets {
            self.observe_causal_modify_explicit(
                false,
                active.cause.actor,
                active.cause.source,
                active.cause_card,
                target,
            );
        }
    }

    /// Evaluate live positive static abilities across current world entities.
    /// Runs only when a [`CausalLedger`] is enabled.
    pub(super) fn observe_live_static_modifiers(&mut self) {
        if !self.causal.is_enabled() {
            return;
        }
        let entities: Vec<EntityRef> = self
            .entry
            .world
            .entities()
            .filter_map(|(id, _)| self.entry.world.bind_entity(id))
            .collect();
        let mut hits: Vec<(SeatId, EntityRef, CardDefId, EntityRef, CardDefId, SeatId)> =
            Vec::new();
        {
            let view = self.view();
            let active_seat = self.turn.active();
            for &source in &entities {
                let Some(source_card) = view.card_definition(source) else {
                    continue;
                };
                let Some(specs) = self.rules.static_specs.get(&source_card) else {
                    continue;
                };
                let source_controller = view.controller(source);
                for entry in specs {
                    if !entry.has_positive {
                        continue;
                    }
                    let actor_fallback = source_controller.unwrap_or(active_seat);
                    for &candidate in &entities {
                        if candidate.entity == source.entity {
                            continue;
                        }
                        let matched = if entry.has_grant_or_copy {
                            if source_controller.is_some() {
                                entry
                                    .spec
                                    .applies_to(&view, source, candidate)
                                    .unwrap_or(false)
                            } else {
                                entry
                                    .spec
                                    .applies_to_actor(&view, source, candidate, actor_fallback)
                                    .unwrap_or(false)
                            }
                        } else {
                            let mods = if source_controller.is_some() {
                                entry.spec.modifiers_for(&view, source, candidate)
                            } else {
                                entry.spec.modifiers_for_actor(
                                    &view,
                                    source,
                                    candidate,
                                    actor_fallback,
                                )
                            };
                            mods.is_ok_and(|list| {
                                list.iter().any(|m| is_positive_vm_modifier(self.pack, m))
                            })
                        };
                        if matched && let Some(target_card) = view.card_definition(candidate) {
                            let target_controller = view
                                .controller(candidate)
                                .or_else(|| view.owner(candidate))
                                .unwrap_or(actor_fallback);
                            hits.push((
                                actor_fallback,
                                source,
                                source_card,
                                candidate,
                                target_card,
                                target_controller,
                            ));
                        }
                    }
                }
            }
        }
        let turn = self.turn.turn();
        for (
            cause_actor,
            cause_entity,
            cause_card,
            target_entity,
            target_card,
            target_controller,
        ) in hits
        {
            self.push_causal_record(CausalRecord::Modify(CausalModifyFact {
                turn,
                is_static: true,
                cause_actor,
                cause_entity,
                cause_card,
                target_entity,
                target_card,
                target_controller,
            }));
        }
    }

    /// Find an external live permanent whose positive static ability currently buffs `unit`'s might.
    pub(super) fn find_static_might_cause(&self, unit: EntityRef) -> Option<(SeatId, EntityRef)> {
        let view = self.view();
        let active_seat = self.turn.active();
        let might_stat = crate::pack_symbol(self.pack, "stat", "might");
        let combat_might_stat = crate::pack_symbol(self.pack, "stat", "combat_might");
        let assault_kw = crate::pack_symbol(self.pack, "keyword", "Assault");
        for (id, _) in self.entry.world.entities() {
            let Some(source) = self.entry.world.bind_entity(id) else {
                continue;
            };
            if source.entity == unit.entity {
                continue;
            }
            let Some(source_card) = view.card_definition(source) else {
                continue;
            };
            let Some(specs) = self.rules.static_specs.get(&source_card) else {
                continue;
            };
            let source_controller = view.controller(source);
            let actor_fallback = source_controller.unwrap_or(active_seat);
            for entry in specs {
                if !entry.has_positive {
                    continue;
                }
                let mods = if source_controller.is_some() {
                    entry.spec.modifiers_for(&view, source, unit)
                } else {
                    entry
                        .spec
                        .modifiers_for_actor(&view, source, unit, actor_fallback)
                };
                let boosts_might = mods.is_ok_and(|list| {
                    list.iter().any(|m| match *m {
                        VmModifier::AddStat { stat, amount } => {
                            amount > 0
                                && (Some(stat) == might_stat || Some(stat) == combat_might_stat)
                        }
                        VmModifier::SetStat { stat, .. } => {
                            Some(stat) == might_stat || Some(stat) == combat_might_stat
                        }
                        VmModifier::MultiplyStat { stat, amount } => {
                            amount > 1
                                && (Some(stat) == might_stat || Some(stat) == combat_might_stat)
                        }
                        VmModifier::AddKeyword { keyword, .. } => Some(keyword) == assault_kw,
                        _ => false,
                    })
                });
                if boosts_might {
                    return Some((actor_fallback, source));
                }
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use tcg_core::{EntityId, Incarnation};

    use super::*;

    fn sample_entity(raw: u16) -> EntityRef {
        EntityRef {
            entity: EntityId(raw),
            incarnation: Incarnation(1),
        }
    }

    #[test]
    fn causal_state_is_disabled_by_default_and_isolates_speculative_clones() {
        let seat0 = SeatId::new(0).unwrap();
        let seat1 = SeatId::new(1).unwrap();
        let mut state = CausalState::default();
        assert!(!state.is_enabled());
        assert!(state.ledger.is_none());

        state.ledger = Some(Arc::new(CausalLedger::default()));
        assert!(state.is_enabled());

        // Speculative trial clone must not pollute the authoritative ledger.
        let mut speculative = state.clone();
        Arc::make_mut(speculative.ledger.as_mut().unwrap())
            .records
            .push(CausalRecord::Answer(CausalAnswerFact {
                turn: 1,
                kind: "destroy",
                cause: EventCause {
                    actor: seat0,
                    source: sample_entity(1),
                    chain_item: Some(7),
                },
                cause_card: CardDefId(10),
                target_entity: sample_entity(2),
                target_card: CardDefId(20),
                target_controller: seat1,
            }));
        assert_eq!(speculative.ledger.as_ref().unwrap().len(), 1);
        assert_eq!(state.ledger.as_ref().unwrap().len(), 0);
        drop(speculative);
        assert_eq!(state.ledger.as_ref().unwrap().len(), 0);

        // Transactional `*state = committed` preserves the enabled ledger and committed records.
        let mut committed = state.clone();
        Arc::make_mut(committed.ledger.as_mut().unwrap())
            .records
            .push(CausalRecord::Trigger(CausalTriggerFact {
                turn: 2,
                event_kind: EventKind(3),
                cause: EventCause {
                    actor: seat0,
                    source: sample_entity(3),
                    chain_item: Some(9),
                },
                cause_card: CardDefId(30),
                triggered_entity: sample_entity(4),
                triggered_card: CardDefId(40),
                triggered_controller: seat0,
            }));
        state = committed;
        assert!(state.is_enabled());
        assert_eq!(state.ledger.as_ref().unwrap().len(), 1);
    }

    #[test]
    fn origin_and_event_cause_convert_one_to_one() {
        let origin = Origin {
            actor: SeatId::new(1).unwrap(),
            source: sample_entity(42),
            chain_item: Some(11),
        };
        let cause = origin.to_event_cause();
        assert_eq!(cause.actor, origin.actor);
        assert_eq!(cause.source, origin.source);
        assert_eq!(cause.chain_item, origin.chain_item);
        assert_eq!(Origin::from_event_cause(cause), origin);
    }
}

#[derive(Clone)]
pub(crate) struct CachedStaticSpec<'p> {
    pub(crate) spec: StaticSpecRef<'p>,
    pub(crate) has_positive: bool,
    pub(crate) has_grant_or_copy: bool,
}

impl<'p> CachedStaticSpec<'p> {
    pub(crate) fn from_spec(pack: &'p ArchivedGamePack, spec: StaticSpecRef<'p>) -> Self {
        let has_grant_or_copy = spec.copies_on_attach().unwrap_or(false)
            || spec
                .activation_grants()
                .is_ok_and(|grants| !grants.is_empty());
        let non_positive_only = matches!(
            spec.layer.name,
            "combat_restrictions" | "move_cost" | "additional_move_cost"
        );
        let _ = pack;
        Self {
            spec,
            has_positive: has_grant_or_copy || !non_positive_only,
            has_grant_or_copy,
        }
    }
}
