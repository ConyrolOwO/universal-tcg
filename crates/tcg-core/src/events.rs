//! 按替代、原子提交、事件与触发顺序处理有类型的意图。

use std::{
    collections::BTreeSet,
    error::Error,
    fmt,
    sync::atomic::{AtomicU64, Ordering},
};

use crate::{
    CardDefId, EntityId, EntityRef, EntityState, IncarnationChange, KeywordBitset, Location,
    Savepoint, SeatId, SeatMask, WorldError, WorldState, ZoneId, ZoneSpec, derived::DerivedEntity,
};

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct IntentKind(pub u16);

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct EventKind(pub u16);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct EventCause {
    pub actor: SeatId,
    pub source: EntityRef,
    pub chain_item: Option<u32>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Intent<P> {
    pub kind: IntentKind,
    pub actor: Option<SeatId>,
    pub cause: Option<EventCause>,
    pub payload: P,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct ReplacementId(pub u16);

/// 同一替代来源的多条规则共享一个比特位。
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ReplacementSource(u8);

impl ReplacementSource {
    pub const fn new(index: u8) -> Option<Self> {
        if index < u64::BITS as u8 {
            Some(Self(index))
        } else {
            None
        }
    }

    pub const fn mask(self) -> u64 {
        1 << self.0
    }
}

pub struct ReplacementContext<'a, P> {
    pub world: &'a WorldState,
    pub intent: &'a Intent<P>,
}

pub enum ReplacementEffect<P> {
    Continue(Intent<P>),
    Prevent,
}

/// 规则的身份和配置在规则表存续期间保持稳定，匹配与替换只读取提交前的世界。
pub trait ReplacementRule<P> {
    fn id(&self) -> ReplacementId;
    fn source(&self) -> ReplacementSource;
    fn intent_kind(&self) -> IntentKind;
    fn matches(&self, ctx: &ReplacementContext<'_, P>) -> bool;
    fn apply(&self, world: &WorldState, intent: Intent<P>) -> ReplacementEffect<P>;

    fn optional(&self) -> bool {
        false
    }

    fn affected_seat(&self, ctx: &ReplacementContext<'_, P>) -> Option<SeatId> {
        ctx.intent.actor
    }
}

struct RegisteredReplacement<'a, P> {
    id: ReplacementId,
    source: ReplacementSource,
    kind: IntentKind,
    optional: bool,
    rule: &'a dyn ReplacementRule<P>,
}

pub struct ReplacementRules<'a, P> {
    rules: Vec<RegisteredReplacement<'a, P>>,
}

impl<'a, P> ReplacementRules<'a, P> {
    pub fn new(rules: &[&'a dyn ReplacementRule<P>]) -> Result<Self, ReplacementError> {
        let mut ids = BTreeSet::new();
        let mut registered = Vec::with_capacity(rules.len());
        for &rule in rules {
            let id = rule.id();
            if !ids.insert(id) {
                return Err(ReplacementError::DuplicateRule(id));
            }
            registered.push(RegisteredReplacement {
                id,
                source: rule.source(),
                kind: rule.intent_kind(),
                optional: rule.optional(),
                rule,
            });
        }
        registered.sort_unstable_by_key(|rule| (rule.kind, rule.id));
        Ok(Self { rules: registered })
    }

    pub fn start(
        &self,
        world: &WorldState,
        intent: Intent<P>,
    ) -> Result<ReplacementProgress<'_, P>, ReplacementError> {
        advance_replacements(
            &self.rules,
            world,
            PendingIntent {
                world_key: world.cache_key(),
                intent,
                applied: 0,
                declined: Vec::new(),
            },
        )
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ReplacementTicket(u64);

static NEXT_TICKET: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ReplacementCandidate {
    pub rule: ReplacementId,
    pub source: ReplacementSource,
    pub affected_seat: Option<SeatId>,
    pub optional: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReplacementDecision {
    Apply(ReplacementId),
    Decline(ReplacementId),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReplacementError {
    DuplicateRule(ReplacementId),
    InvalidActor(SeatId),
    InvalidAffectedSeat(SeatId),
    StaleWorld,
    InvalidTicket,
    InvalidChoice(ReplacementId),
    RequiredRule(ReplacementId),
    TicketsExhausted,
}

impl fmt::Display for ReplacementError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicateRule(id) => write!(f, "duplicate replacement rule {}", id.0),
            Self::InvalidActor(seat) => write!(f, "no acting seat {} in this world", seat.index()),
            Self::InvalidAffectedSeat(seat) => {
                write!(f, "no affected seat {} in this world", seat.index())
            }
            Self::StaleWorld => f.write_str("world changed while the intent was pending"),
            Self::InvalidTicket => f.write_str("replacement ticket is stale or foreign"),
            Self::InvalidChoice(id) => write!(f, "rule {} is not a replacement candidate", id.0),
            Self::RequiredRule(id) => write!(f, "replacement rule {} is required", id.0),
            Self::TicketsExhausted => f.write_str("replacement tickets exhausted"),
        }
    }
}

impl Error for ReplacementError {}

struct PendingIntent<P> {
    world_key: (u64, u64),
    intent: Intent<P>,
    applied: u64,
    declined: Vec<ReplacementId>,
}

pub struct PreparedIntent<P> {
    world_key: (u64, u64),
    intent: Intent<P>,
    applied: u64,
}

impl<P> PreparedIntent<P> {
    pub const fn intent(&self) -> &Intent<P> {
        &self.intent
    }

    pub const fn replacement_mask(&self) -> u64 {
        self.applied
    }
}

pub struct ReplacementChoice<'a, P> {
    rules: &'a [RegisteredReplacement<'a, P>],
    pending: Option<PendingIntent<P>>,
    ticket: ReplacementTicket,
    candidates: Vec<ReplacementCandidate>,
}

impl<'a, P> ReplacementChoice<'a, P> {
    pub const fn ticket(&self) -> ReplacementTicket {
        self.ticket
    }

    pub fn candidates(&self) -> &[ReplacementCandidate] {
        &self.candidates
    }

    /// 校验选票、世界版本和候选后才消耗当前待选意图。
    pub fn choose(
        &mut self,
        world: &WorldState,
        ticket: ReplacementTicket,
        decision: ReplacementDecision,
    ) -> Result<ReplacementProgress<'a, P>, ReplacementError> {
        let pending = self
            .pending
            .as_ref()
            .filter(|_| ticket == self.ticket)
            .ok_or(ReplacementError::InvalidTicket)?;
        if pending.world_key != world.cache_key() {
            return Err(ReplacementError::StaleWorld);
        }
        let (id, decline) = match decision {
            ReplacementDecision::Apply(id) => (id, false),
            ReplacementDecision::Decline(id) => (id, true),
        };
        let candidate = self
            .candidates
            .iter()
            .find(|candidate| candidate.rule == id)
            .ok_or(ReplacementError::InvalidChoice(id))?;
        if decline && !candidate.optional {
            return Err(ReplacementError::RequiredRule(id));
        }
        let mut pending = self.pending.take().expect("open replacement choice");
        if decline {
            pending.declined.push(id);
        } else {
            let rule = self
                .rules
                .iter()
                .find(|rule| rule.id == id)
                .expect("candidate rule is registered");
            pending = match apply_replacement(rule, world, pending) {
                Ok(pending) => pending,
                Err(prevented) => return Ok(ReplacementProgress::Prevented(prevented)),
            };
        }
        advance_replacements(self.rules, world, pending)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Prevention {
    pub intent_kind: IntentKind,
    pub actor: Option<SeatId>,
    pub rule: ReplacementId,
    pub replacement_mask: u64,
}

pub enum ReplacementProgress<'a, P> {
    Ready(PreparedIntent<P>),
    Choose(ReplacementChoice<'a, P>),
    Prevented(Prevention),
}

fn advance_replacements<'a, P>(
    rules: &'a [RegisteredReplacement<'a, P>],
    world: &WorldState,
    mut pending: PendingIntent<P>,
) -> Result<ReplacementProgress<'a, P>, ReplacementError> {
    loop {
        let intent = &pending.intent;
        if let Some(seat) = intent
            .actor
            .filter(|seat| seat.index() >= world.seat_count())
        {
            return Err(ReplacementError::InvalidActor(seat));
        }
        let context = ReplacementContext { world, intent };
        let first = rules.partition_point(|rule| rule.kind < intent.kind);
        let end = rules.partition_point(|rule| rule.kind <= intent.kind);
        let mut matches = rules[first..end].iter().filter(|rule| {
            pending.applied & rule.source.mask() == 0
                && !pending.declined.contains(&rule.id)
                && rule.rule.matches(&context)
        });
        let Some(first) = matches.next() else {
            return Ok(ReplacementProgress::Ready(PreparedIntent {
                world_key: pending.world_key,
                intent: pending.intent,
                applied: pending.applied,
            }));
        };
        let second = matches.next();
        if first.optional || second.is_some() {
            let candidates = std::iter::once(first)
                .chain(second)
                .chain(matches)
                .map(|rule| {
                    let affected_seat = rule.rule.affected_seat(&context);
                    if let Some(seat) =
                        affected_seat.filter(|seat| seat.index() >= world.seat_count())
                    {
                        return Err(ReplacementError::InvalidAffectedSeat(seat));
                    }
                    Ok(ReplacementCandidate {
                        rule: rule.id,
                        source: rule.source,
                        affected_seat,
                        optional: rule.optional,
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;
            let ticket = NEXT_TICKET
                .try_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
                .map(ReplacementTicket)
                .map_err(|_| ReplacementError::TicketsExhausted)?;
            return Ok(ReplacementProgress::Choose(ReplacementChoice {
                rules,
                pending: Some(pending),
                ticket,
                candidates,
            }));
        }
        pending = match apply_replacement(first, world, pending) {
            Ok(pending) => pending,
            Err(prevented) => return Ok(ReplacementProgress::Prevented(prevented)),
        };
    }
}

fn apply_replacement<P>(
    rule: &RegisteredReplacement<'_, P>,
    world: &WorldState,
    mut pending: PendingIntent<P>,
) -> Result<PendingIntent<P>, Prevention> {
    pending.applied |= rule.source.mask();
    let kind = pending.intent.kind;
    let actor = pending.intent.actor;
    match rule.rule.apply(world, pending.intent) {
        ReplacementEffect::Continue(intent) => {
            pending.intent = intent;
            Ok(pending)
        }
        ReplacementEffect::Prevent => Err(Prevention {
            intent_kind: kind,
            actor,
            rule: rule.id,
            replacement_mask: pending.applied,
        }),
    }
}

/// 从生效意图中的精确对象引用捕获提交前数据，可附带已计算的派生属性。
#[derive(Clone, Copy, Debug)]
pub struct LkiRequest {
    pub entity: EntityRef,
    pub derived: Option<DerivedEntity>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LkiSnapshot {
    pub entity: EntityRef,
    pub state: EntityState,
    pub location: Location,
    pub derived: Option<DerivedEntity>,
}

impl LkiSnapshot {
    /// Return the observed definition just before this object left the zone.
    pub fn card_definition(&self) -> CardDefId {
        self.derived
            .map_or(self.state.definition, |entry| entry.definition)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TimingFlag {
    Last,
    NotLast,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EventDraft<E> {
    pub kind: EventKind,
    pub cause: Option<EventCause>,
    pub audience: SeatMask,
    pub timing: TimingFlag,
    pub payload: E,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Event<E> {
    pub kind: EventKind,
    pub intent_kind: IntentKind,
    pub actor: Option<SeatId>,
    pub cause: Option<EventCause>,
    pub audience: SeatMask,
    pub timing: TimingFlag,
    pub payload: E,
    pub lki: Vec<LkiSnapshot>,
}

pub trait LedgerSink<E> {
    /// 试算记录需要随外层保存点一起丢弃。默认只写入最终提交的事实。
    const ACCEPTS_TRIAL: bool = false;

    fn record(&mut self, event: &Event<E>);
}

#[derive(Clone, Copy, Debug, Default)]
pub struct NullLedger;

impl<E> LedgerSink<E> for NullLedger {
    const ACCEPTS_TRIAL: bool = true;

    #[inline]
    fn record(&mut self, _event: &Event<E>) {}
}

#[derive(Clone, Debug)]
pub struct FullLedger<E> {
    events: Vec<Event<E>>,
}

impl<E> Default for FullLedger<E> {
    fn default() -> Self {
        Self { events: Vec::new() }
    }
}

impl<E> FullLedger<E> {
    pub fn events(&self) -> &[Event<E>] {
        &self.events
    }

    /// 仅按整条事件的受众筛选。面向外部的观察仍需要投影载荷和对象快照字段。
    pub fn visible_to(&self, seat: SeatId) -> impl Iterator<Item = &Event<E>> {
        self.events
            .iter()
            .filter(move |event| event.audience.contains(seat))
    }
}

impl<E: Clone> LedgerSink<E> for FullLedger<E> {
    fn record(&mut self, event: &Event<E>) {
        self.events.push(event.clone());
    }
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct TriggerId(pub u16);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TriggerBinding {
    pub controller: SeatId,
    pub source: Option<EntityRef>,
}

pub trait TriggerRule<E> {
    fn id(&self) -> TriggerId;
    fn event_kind(&self) -> EventKind;
    fn capture(&self, world: &WorldState, event: &Event<E>) -> Option<TriggerBinding>;

    fn requires_last_timing(&self) -> bool {
        false
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TriggerCandidate {
    pub rule: TriggerId,
    pub binding: TriggerBinding,
    pub timing: TimingFlag,
}

pub struct TriggerCollector<'a, E> {
    rules: Vec<&'a dyn TriggerRule<E>>,
}

impl<'a, E> TriggerCollector<'a, E> {
    pub fn new(rules: &[&'a dyn TriggerRule<E>]) -> Self {
        let mut rules = rules.to_vec();
        rules.sort_by_key(|rule| (rule.event_kind(), rule.id()));
        Self { rules }
    }

    /// 返回按规则号、来源和席位排列的候选，方言决定实际入栈顺序。
    pub fn collect(&self, world: &WorldState, event: &Event<E>) -> Vec<TriggerCandidate> {
        let first = self
            .rules
            .partition_point(|rule| rule.event_kind() < event.kind);
        let end = self
            .rules
            .partition_point(|rule| rule.event_kind() <= event.kind);
        let mut candidates: Vec<_> = self.rules[first..end]
            .iter()
            .filter(|rule| event.timing == TimingFlag::Last || !rule.requires_last_timing())
            .filter_map(|rule| {
                Some(TriggerCandidate {
                    rule: rule.id(),
                    binding: rule.capture(world, event)?,
                    timing: event.timing,
                })
            })
            .collect();
        candidates.sort_by_key(|candidate| {
            let source = candidate
                .binding
                .source
                .map(|reference| (reference.entity, reference.incarnation));
            (candidate.rule, source, candidate.binding.controller)
        });
        candidates
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct IntentOutcome<E> {
    pub event: Event<E>,
    pub triggers: Vec<TriggerCandidate>,
    pub replacement_mask: u64,
}

#[derive(Debug, Eq, PartialEq)]
pub enum CommitError<T> {
    StaleWorld,
    StaleEntity(EntityRef),
    OpenSavepoint,
    World(WorldError),
    Apply(T),
}

impl<T: fmt::Display> fmt::Display for CommitError<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::StaleWorld => f.write_str("world changed before intent commit"),
            Self::StaleEntity(reference) => {
                write!(f, "stale entity in last known information {reference:?}")
            }
            Self::OpenSavepoint => f.write_str("cannot publish an event inside a world savepoint"),
            Self::World(error) => error.fmt(f),
            Self::Apply(error) => error.fmt(f),
        }
    }
}

impl<T: Error + 'static> Error for CommitError<T> {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::World(error) => Some(error),
            Self::Apply(error) => Some(error),
            _ => None,
        }
    }
}

/// 写操作记入管线拥有的保存点。回调读取的是同一世界的当前状态。
pub struct CommitContext<'a> {
    world: &'a mut WorldState,
    mark: Option<Savepoint>,
}

impl CommitContext<'_> {
    pub fn world(&self) -> &WorldState {
        self.world
    }

    pub fn add_zone(&mut self, zone: ZoneSpec) -> Result<ZoneId, WorldError> {
        self.world.add_zone(zone)
    }

    pub fn add_entity(
        &mut self,
        entity: EntityState,
        location: Location,
    ) -> Result<EntityId, WorldError> {
        self.world.add_entity(entity, location)
    }

    pub fn move_entity(
        &mut self,
        entity: EntityId,
        to: Location,
        incarnation_change: IncarnationChange,
    ) -> Result<(), WorldError> {
        self.world.move_entity(entity, to, incarnation_change)
    }

    pub fn set_controller(
        &mut self,
        entity: EntityId,
        controller: SeatId,
    ) -> Result<(), WorldError> {
        self.world.set_controller(entity, controller)
    }

    pub fn set_keywords(
        &mut self,
        entity: EntityId,
        keywords: KeywordBitset,
    ) -> Result<(), WorldError> {
        self.world.set_keywords(entity, keywords)
    }

    pub fn set_orientation(&mut self, entity: EntityId, orientation: u8) -> Result<(), WorldError> {
        self.world.set_orientation(entity, orientation)
    }

    fn finish(mut self) -> Result<(), WorldError> {
        self.world
            .commit(self.mark.expect("open intent savepoint"))?;
        self.mark = None;
        Ok(())
    }
}

impl Drop for CommitContext<'_> {
    fn drop(&mut self) {
        if let Some(mark) = self.mark.take() {
            let _ = self.world.rollback(mark);
        }
    }
}

/// 提交替代完成的意图。提交成功后使用同一个事件记录账本并匹配触发规则。
pub fn commit_intent<P, E, T, L: LedgerSink<E>>(
    world: &mut WorldState,
    prepared: PreparedIntent<P>,
    lki_requests: &[LkiRequest],
    apply: impl FnOnce(&mut CommitContext<'_>, Intent<P>) -> Result<EventDraft<E>, T>,
    ledger: &mut L,
    triggers: &TriggerCollector<'_, E>,
) -> Result<IntentOutcome<E>, CommitError<T>> {
    if prepared.world_key != world.cache_key() {
        return Err(CommitError::StaleWorld);
    }
    if world.has_savepoint() && !L::ACCEPTS_TRIAL {
        return Err(CommitError::OpenSavepoint);
    }
    let lki = lki_requests
        .iter()
        .map(|request| {
            let entity = request.entity;
            Ok(LkiSnapshot {
                entity,
                state: *world
                    .resolve_entity(entity)
                    .ok_or(CommitError::StaleEntity(entity))?,
                location: world
                    .locate(entity.entity)
                    .ok_or(CommitError::StaleEntity(entity))?,
                derived: request.derived,
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let actor = prepared.intent.actor;
    let intent_kind = prepared.intent.kind;
    let intent_cause = prepared.intent.cause;
    let mark = world.begin().map_err(CommitError::World)?;
    let mut context = CommitContext {
        world,
        mark: Some(mark),
    };
    let draft = apply(&mut context, prepared.intent).map_err(CommitError::Apply)?;
    let valid_audience = u8::MAX >> (8 - context.world.seat_count());
    if draft.audience.bits() & !valid_audience != 0 {
        return Err(CommitError::World(WorldError::VisibilityOutsideSession(
            draft.audience,
        )));
    }
    context.finish().map_err(CommitError::World)?;
    let event = Event {
        kind: draft.kind,
        intent_kind,
        actor,
        cause: draft.cause.or(intent_cause),
        audience: draft.audience,
        timing: draft.timing,
        payload: draft.payload,
        lki,
    };
    ledger.record(&event);
    let triggers = triggers.collect(world, &event);
    Ok(IntentOutcome {
        event,
        triggers,
        replacement_mask: prepared.applied,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TestReplacement {
        id: u16,
        source: u8,
        from: u16,
        to: u16,
        delta: u16,
        actor: Option<SeatId>,
        optional: bool,
        prevent: bool,
    }

    impl ReplacementRule<u16> for TestReplacement {
        fn id(&self) -> ReplacementId {
            ReplacementId(self.id)
        }

        fn source(&self) -> ReplacementSource {
            ReplacementSource::new(self.source).unwrap()
        }

        fn intent_kind(&self) -> IntentKind {
            IntentKind(self.from)
        }

        fn matches(&self, _ctx: &ReplacementContext<'_, u16>) -> bool {
            true
        }

        fn apply(&self, _world: &WorldState, mut intent: Intent<u16>) -> ReplacementEffect<u16> {
            if self.prevent {
                return ReplacementEffect::Prevent;
            }
            intent.kind = IntentKind(self.to);
            intent.actor = self.actor.or(intent.actor);
            intent.payload += self.delta;
            ReplacementEffect::Continue(intent)
        }

        fn optional(&self) -> bool {
            self.optional
        }
    }

    fn rule(id: u16, source: u8, from: u16, to: u16, delta: u16) -> TestReplacement {
        TestReplacement {
            id,
            source,
            from,
            to,
            delta,
            actor: None,
            optional: false,
            prevent: false,
        }
    }

    fn intent<P>(payload: P, actor: Option<SeatId>) -> Intent<P> {
        Intent {
            kind: IntentKind(1),
            actor,
            cause: None,
            payload,
        }
    }

    fn ready<P>(progress: ReplacementProgress<'_, P>) -> PreparedIntent<P> {
        let ReplacementProgress::Ready(prepared) = progress else {
            panic!("expected a prepared intent");
        };
        prepared
    }

    fn pending<P>(progress: ReplacementProgress<'_, P>) -> ReplacementChoice<'_, P> {
        let ReplacementProgress::Choose(choice) = progress else {
            panic!("expected a replacement decision");
        };
        choice
    }

    #[test]
    fn choice_orders_candidates_and_rechecks_new_kind_without_reusing_source() {
        let first = rule(3, 0, 1, 2, 2);
        let same_source = rule(1, 0, 2, 2, 100);
        let second = rule(9, 1, 1, 1, 5);
        let after_replacement = rule(8, 2, 2, 2, 7);
        let rules =
            ReplacementRules::new(&[&second, &same_source, &after_replacement, &first]).unwrap();
        let world = WorldState::new(2).unwrap();
        let source = intent(1, SeatId::new(0));
        let mut choice = pending(rules.start(&world, source.clone()).unwrap());
        let other = pending(rules.start(&world, source).unwrap());
        let ids: Vec<_> = choice
            .candidates()
            .iter()
            .map(|candidate| candidate.rule)
            .collect();
        assert_eq!(ids, [ReplacementId(3), ReplacementId(9)]);
        let ticket = choice.ticket();
        let decision = ReplacementDecision::Apply(ReplacementId(3));
        assert!(matches!(
            choice.choose(&world, other.ticket(), decision),
            Err(ReplacementError::InvalidTicket)
        ));
        assert!(matches!(
            choice.choose(&world.clone(), ticket, decision),
            Err(ReplacementError::StaleWorld)
        ));
        let prepared = ready(choice.choose(&world, ticket, decision).unwrap());
        assert_eq!(prepared.intent().kind, IntentKind(2));
        assert_eq!(prepared.intent().payload, 10);
        assert_eq!(prepared.replacement_mask(), 0b101);
        assert!(matches!(
            choice.choose(&world, ticket, decision),
            Err(ReplacementError::InvalidTicket)
        ));
    }

    #[test]
    fn prevents_or_declines_optional_rule_and_rejects_changed_world() {
        let prevent = TestReplacement {
            optional: true,
            prevent: true,
            ..rule(4, 3, 1, 1, 0)
        };
        let rules = ReplacementRules::new(&[&prevent]).unwrap();
        let mut world = WorldState::new(2).unwrap();
        let source = intent(4, None);
        let mut choice = pending(rules.start(&world, source.clone()).unwrap());
        let ticket = choice.ticket();
        let applied = choice
            .choose(&world, ticket, ReplacementDecision::Apply(ReplacementId(4)))
            .unwrap();
        assert!(matches!(
            applied,
            ReplacementProgress::Prevented(Prevention {
                rule: ReplacementId(4),
                replacement_mask: 8,
                ..
            })
        ));

        let mut choice = pending(rules.start(&world, source.clone()).unwrap());
        let ticket = choice.ticket();
        let declined = ready(
            choice
                .choose(
                    &world,
                    ticket,
                    ReplacementDecision::Decline(ReplacementId(4)),
                )
                .unwrap(),
        );
        assert_eq!(declined.intent(), &source);
        assert_eq!(declined.replacement_mask(), 0);

        let mut stale = pending(rules.start(&world, source).unwrap());
        let ticket = stale.ticket();
        world.add_zone(ZoneSpec::default()).unwrap();
        assert!(matches!(
            stale.choose(&world, ticket, ReplacementDecision::Apply(ReplacementId(4))),
            Err(ReplacementError::StaleWorld)
        ));
    }

    #[test]
    fn validates_acting_seat_before_and_after_replacement() {
        let world = WorldState::new(2).unwrap();
        let missing = SeatId::new(2).unwrap();
        let changing = TestReplacement {
            actor: Some(missing),
            ..rule(8, 5, 1, 1, 2)
        };
        let rules = ReplacementRules::new(&[&changing]).unwrap();
        assert!(
            matches!(rules.start(&world, intent(0, Some(missing))), Err(ReplacementError::InvalidActor(seat)) if seat == missing)
        );
        assert!(
            matches!(rules.start(&world, intent(0, SeatId::new(0))), Err(ReplacementError::InvalidActor(seat)) if seat == missing)
        );
    }

    struct Fixture {
        world: WorldState,
        entity: EntityRef,
        origin: Location,
        destination: Location,
        controller: SeatId,
    }

    fn fixture() -> Fixture {
        let mut world = WorldState::new(2).unwrap();
        let origin = Location {
            zone: world.add_zone(ZoneSpec::default()).unwrap(),
            slot: 0,
        };
        let destination = Location {
            zone: world.add_zone(ZoneSpec::default()).unwrap(),
            slot: 0,
        };
        let controller = SeatId::new(1).unwrap();
        let state = EntityState {
            controller,
            keywords: KeywordBitset::from_words([16, 0]),
            ..EntityState::default()
        };
        let entity = world.add_entity(state, origin).unwrap();
        let entity = world.bind_entity(entity).unwrap();
        Fixture {
            world,
            entity,
            origin,
            destination,
            controller,
        }
    }

    fn draft(audience: SeatMask, timing: TimingFlag) -> EventDraft<()> {
        EventDraft {
            kind: EventKind(7),
            cause: None,
            audience,
            timing,
            payload: (),
        }
    }

    #[test]
    fn failed_or_unpublishable_commits_leave_world_and_ledger_unchanged() {
        let Fixture {
            mut world,
            entity,
            origin,
            destination,
            controller,
        } = fixture();
        let rules = ReplacementRules::new(&[]).unwrap();
        let triggers = TriggerCollector::new(&[]);
        let mut ledger = FullLedger::default();
        let before = *world.resolve_entity(entity).unwrap();
        let prepared = ready(
            rules
                .start(&world, intent(entity, Some(controller)))
                .unwrap(),
        );
        let failed = commit_intent(
            &mut world,
            prepared,
            &[],
            |context, intent| {
                context.set_controller(intent.payload.entity, before.owner)?;
                context.move_entity(
                    intent.payload.entity,
                    destination,
                    IncarnationChange::Advance,
                )?;
                Err(WorldError::NoZone(ZoneId(99)))
            },
            &mut ledger,
            &triggers,
        );
        assert_eq!(
            failed,
            Err(CommitError::Apply(WorldError::NoZone(ZoneId(99))))
        );
        assert_eq!(world.resolve_entity(entity), Some(&before));
        assert_eq!(world.locate(entity.entity), Some(origin));
        assert!(ledger.events().is_empty());

        let mark = world.begin().unwrap();
        let prepared = ready(rules.start(&world, intent(entity, None)).unwrap());
        let nested = commit_intent(
            &mut world,
            prepared,
            &[],
            |_, _| Ok::<_, WorldError>(draft(SeatMask::EMPTY, TimingFlag::Last)),
            &mut ledger,
            &triggers,
        );
        assert_eq!(nested, Err(CommitError::OpenSavepoint));
        let prepared = ready(rules.start(&world, intent(entity, None)).unwrap());
        commit_intent(
            &mut world,
            prepared,
            &[],
            |context, intent| {
                context.move_entity(
                    intent.payload.entity,
                    destination,
                    IncarnationChange::Advance,
                )?;
                Ok::<_, WorldError>(draft(SeatMask::EMPTY, TimingFlag::Last))
            },
            &mut NullLedger,
            &triggers,
        )
        .unwrap();
        assert_eq!(world.locate(entity.entity), Some(destination));
        world.rollback(mark).unwrap();
        assert_eq!(world.locate(entity.entity), Some(origin));
        assert!(ledger.events().is_empty());
    }

    struct TestTrigger(u16, bool);

    impl TriggerRule<()> for TestTrigger {
        fn id(&self) -> TriggerId {
            TriggerId(self.0)
        }

        fn event_kind(&self) -> EventKind {
            EventKind(7)
        }

        fn capture(&self, world: &WorldState, event: &Event<()>) -> Option<TriggerBinding> {
            let before = event.lki.first()?;
            assert!(world.resolve_entity(before.entity).is_none());
            Some(TriggerBinding {
                controller: before.state.controller,
                source: Some(before.entity),
            })
        }

        fn requires_last_timing(&self) -> bool {
            self.1
        }
    }

    #[test]
    fn both_ledgers_capture_precommit_lki_and_postcommit_triggers() {
        let Fixture {
            mut world,
            entity,
            origin,
            destination,
            controller,
        } = fixture();
        let mut fork = world.clone();
        let mut early_world = world.clone();
        let before = *world.resolve_entity(entity).unwrap();
        let derived = DerivedEntity {
            definition: before.definition,
            controller,
            owner: before.owner,
            keywords: before.keywords,
            types: 1,
            stats: [8; crate::derived::STAT_CAPACITY],
            restrictions: 0,
        };
        let lki = [LkiRequest {
            entity,
            derived: Some(derived),
        }];
        let first = TestTrigger(2, true);
        let second = TestTrigger(9, false);
        let triggers = TriggerCollector::new(&[&second, &first]);
        let rules = ReplacementRules::new(&[]).unwrap();
        let mut ledger = FullLedger::default();
        let choose = |world: &WorldState| {
            ready(
                rules
                    .start(world, intent(entity, Some(controller)))
                    .unwrap(),
            )
        };
        let move_with_timing = |timing| {
            move |context: &mut CommitContext<'_>, intent: Intent<EntityRef>| {
                context.move_entity(
                    intent.payload.entity,
                    destination,
                    IncarnationChange::Advance,
                )?;
                Ok::<_, WorldError>(draft(SeatMask::one(controller), timing))
            }
        };
        let prepared = choose(&world);
        let recorded = commit_intent(
            &mut world,
            prepared,
            &lki,
            move_with_timing(TimingFlag::Last),
            &mut ledger,
            &triggers,
        )
        .unwrap();
        let prepared = choose(&fork);
        let suppressed = commit_intent(
            &mut fork,
            prepared,
            &lki,
            move_with_timing(TimingFlag::Last),
            &mut NullLedger,
            &triggers,
        )
        .unwrap();
        let prepared = choose(&early_world);
        let early = commit_intent(
            &mut early_world,
            prepared,
            &lki,
            move_with_timing(TimingFlag::NotLast),
            &mut NullLedger,
            &triggers,
        )
        .unwrap();

        assert_eq!(recorded, suppressed);
        assert_eq!(world.locate(entity.entity), Some(destination));
        assert_eq!(
            recorded.event.lki,
            [LkiSnapshot {
                entity,
                state: before,
                location: origin,
                derived: Some(derived)
            }]
        );
        assert_eq!(ledger.events(), std::slice::from_ref(&recorded.event));
        assert_eq!(ledger.visible_to(controller).count(), 1);
        assert_eq!(ledger.visible_to(before.owner).count(), 0);
        assert_eq!(
            recorded
                .triggers
                .iter()
                .map(|candidate| candidate.rule)
                .collect::<Vec<_>>(),
            [TriggerId(2), TriggerId(9)]
        );
        assert!(
            early
                .triggers
                .iter()
                .all(|candidate| candidate.timing == TimingFlag::NotLast)
        );
        assert_eq!(
            early
                .triggers
                .iter()
                .map(|candidate| candidate.rule)
                .collect::<Vec<_>>(),
            [TriggerId(9)]
        );
    }

    #[test]
    fn commit_intent_propagates_intent_cause_and_allows_draft_override() {
        let Fixture {
            mut world,
            entity,
            controller,
            ..
        } = fixture();
        let rules = ReplacementRules::new(&[]).unwrap();
        let triggers = TriggerCollector::new(&[]);
        let mut ledger = FullLedger::default();
        let cause = EventCause {
            actor: controller,
            source: entity,
            chain_item: Some(42),
        };
        let prepared = ready(
            rules
                .start(
                    &world,
                    Intent {
                        kind: IntentKind(3),
                        actor: Some(controller),
                        cause: Some(cause),
                        payload: (),
                    },
                )
                .unwrap(),
        );
        let inherited = commit_intent(
            &mut world,
            prepared,
            &[],
            |_, _| Ok::<_, WorldError>(draft(SeatMask::one(controller), TimingFlag::Last)),
            &mut ledger,
            &triggers,
        )
        .unwrap();
        assert_eq!(inherited.event.cause, Some(cause));

        let override_cause = EventCause {
            chain_item: None,
            ..cause
        };
        let prepared = ready(
            rules
                .start(
                    &world,
                    Intent {
                        kind: IntentKind(4),
                        actor: Some(controller),
                        cause: Some(cause),
                        payload: (),
                    },
                )
                .unwrap(),
        );
        let overridden = commit_intent(
            &mut world,
            prepared,
            &[],
            |_, _| {
                Ok::<_, WorldError>(EventDraft {
                    cause: Some(override_cause),
                    ..draft(SeatMask::one(controller), TimingFlag::Last)
                })
            },
            &mut ledger,
            &triggers,
        )
        .unwrap();
        assert_eq!(overridden.event.cause, Some(override_cause));
    }
}
