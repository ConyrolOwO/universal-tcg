//! Capture archived triggered abilities at committed Riftbound event boundaries.

pub mod target_ballot;
pub(crate) mod target_group;
pub mod zone_ballot;

#[cfg(test)]
mod tests;

pub mod opponent_ballot;

use std::{
    collections::{BTreeMap, VecDeque},
    fmt,
    sync::Arc,
};

use crate::combat_apply::UnitBeforeCombatEvent;

use tcg_core::{
    CardDefId, EntityRef, SeatId, WorldState, ZoneId,
    events::{Event, EventKind, LkiSnapshot, TimingFlag},
    play::{FizzlePolicy, PaymentReceipt},
    usage::UsageLimit,
};
use tcg_ir::{
    RuleProgram,
    eval::{EvalContext, EvalError, ExprHost},
    play_spec::{
        EventFilterRef, PlaySpecError,
        completed_play::{CompletedPlay, PlayFacts, ReceiptPlacement},
        trigger_spec::{
            PlayerTargetSpecRef, TriggerCapture, TriggerSpecError, TriggerSpecRef,
            read_trigger_spec,
        },
    },
    schedule::{ReadyTrigger, TriggerQueue},
    static_spec::{StaticSpecRef, read_static_spec},
    vm::{
        Bindings, Orientation, Origin, TargetBindings, TriggerRequest, TriggerSchedule, Vm,
        VmError, VmModifier, VmValue,
    },
};
use tcg_pack::{ArchivedGamePack, ArchivedSlotKind, ArchivedSlotStatus, symbol_tag};

use zone_ballot::{DeclaredField, ZoneTargetSelection};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TriggerSubject {
    pub object: EntityRef,
    /// Effective controller when the event was committed.
    pub controller: SeatId,
}

#[derive(Clone, Copy, Debug)]
pub struct Completed<'a> {
    pub play: CompletedPlay<'a>,
    pub placement: Option<ReceiptPlacement>,
    pub facts: PlayFacts,
    pub route_card_type: Option<u32>,
}

/// The core event carries its dictionary kind, actor, timing and pre-event LKI.
#[derive(Clone, Copy, Debug, Default)]
pub struct Committed<'a> {
    pub subject: Option<TriggerSubject>,
    pub from: Option<ZoneId>,
    pub to: Option<ZoneId>,
    pub completed: Option<Completed<'a>>,
    pub amount: Option<i32>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CapturedTrigger {
    pub(crate) text_instance: u16,
    // Distinguish separate events from the same object pending at once.
    pub(crate) modal_wave: Option<usize>,
    pub(crate) extra_disarm: i32,
    // Only members of this particular simultaneous group can be announced.
    pub(crate) event_group: Vec<EntityRef>,
    pub event: EventKind,
    pub donor: EntityRef,
    pub donor_definition: CardDefId,
    pub origin: Origin,
    pub chooser: SeatId,
    pub slot: u32,
    pub captures: Vec<VmValue>,
    pub(crate) scheduled_selection: Option<Box<TriggerTargetOffer>>,
    pub last_known: Option<Box<LkiSnapshot>>,
    pub optional: bool,
    pub usage: Option<UsageLimit>,
    pub payment_required: bool,
    pub ordinal: u16,
    pub total: u16,
    placement_event: Option<PlacementEvent>,
    completed_zone_lock: Option<ZoneId>,
    body: CaptureBody,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum CaptureBody {
    Archived,
    Reflexive { optional_fee: Option<(u32, u32)> },
    Hunt(crate::scoring::HuntTrigger),
    ActivateConquer(ZoneId),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PlacementEvent {
    Play(EntityRef),
    Score(crate::scoring::UnitScoringKind, ZoneId),
}

impl CapturedTrigger {
    // Reflexive invocations are emitted by a VM, rather than observed as a dictionary event.
    const REFLEXIVE: EventKind = EventKind(u16::MAX);

    pub(crate) fn from_reflexive(
        donor: EntityRef,
        definition: CardDefId,
        ready: ReadyTrigger,
    ) -> Self {
        Self {
            event: Self::REFLEXIVE,
            text_instance: 0,
            modal_wave: None,
            extra_disarm: 0,
            event_group: Vec::new(),
            donor,
            donor_definition: definition,
            origin: ready.origin,
            chooser: ready.origin.actor,
            slot: ready.body_slot,
            captures: ready.captures,
            scheduled_selection: None,
            last_known: None,
            optional: ready.optional,
            usage: None,
            payment_required: ready.optional_fee.is_some(),
            ordinal: 1,
            total: 1,
            placement_event: None,
            completed_zone_lock: None,
            body: CaptureBody::Reflexive {
                optional_fee: ready.optional_fee,
            },
        }
    }

    pub(crate) fn from_hunt(
        event: EventKind,
        definition: CardDefId,
        hunt: crate::scoring::HuntTrigger,
    ) -> Self {
        Self::score_trigger(
            event,
            definition,
            hunt.origin,
            hunt.dispatch.kind,
            hunt.dispatch.site,
            CaptureBody::Hunt(hunt),
        )
    }

    pub(crate) fn from_conquer_activation(
        event: EventKind,
        site: crate::setup::SelectedBattlefield,
        actor: SeatId,
    ) -> Self {
        Self::score_trigger(
            event,
            site.definition,
            Origin {
                actor,
                source: site.card,
                chain_item: None,
            },
            crate::scoring::UnitScoringKind::Hold,
            site.site,
            CaptureBody::ActivateConquer(site.site),
        )
    }

    pub(crate) fn conquer_activation(&self) -> Option<ZoneId> {
        match self.body {
            CaptureBody::ActivateConquer(site) => Some(site),
            _ => None,
        }
    }

    fn score_trigger(
        event: EventKind,
        definition: CardDefId,
        origin: Origin,
        kind: crate::scoring::UnitScoringKind,
        site: ZoneId,
        body: CaptureBody,
    ) -> Self {
        Self {
            event,
            donor: origin.source,
            text_instance: 0,
            modal_wave: None,
            extra_disarm: 0,
            event_group: Vec::new(),
            donor_definition: definition,
            origin,
            chooser: origin.actor,
            slot: u32::MAX,
            captures: Vec::new(),
            scheduled_selection: None,
            last_known: None,
            optional: false,
            usage: None,
            payment_required: false,
            ordinal: 1,
            total: 1,
            placement_event: Some(PlacementEvent::Score(kind, site)),
            completed_zone_lock: None,
            body,
        }
    }

    pub(crate) fn is_reflexive(&self) -> bool {
        matches!(self.body, CaptureBody::Reflexive { .. })
    }

    pub(crate) fn reflexive_fee(&self) -> Option<(u32, u32)> {
        match self.body {
            CaptureBody::Reflexive { optional_fee } => optional_fee,
            _ => None,
        }
    }

    pub(crate) fn has_declaration(&self) -> bool {
        matches!(self.body, CaptureBody::Archived)
    }

    pub(crate) fn hunt(&self) -> Option<crate::scoring::HuntTrigger> {
        match self.body {
            CaptureBody::Hunt(hunt) => Some(hunt),
            _ => None,
        }
    }

    pub(crate) fn group_score(&mut self, kind: crate::scoring::UnitScoringKind, site: ZoneId) {
        self.placement_event = Some(PlacementEvent::Score(kind, site));
    }

    pub(crate) const fn scoring_site(&self) -> Option<ZoneId> {
        match self.placement_event {
            Some(PlacementEvent::Score(_, site)) => Some(site),
            _ => None,
        }
    }

    fn same_placement_event(&self, other: &Self) -> bool {
        match (self.placement_event, other.placement_event) {
            (Some(PlacementEvent::Score(first, _)), Some(PlacementEvent::Score(second, _))) => {
                first == second
            }
            (Some(first), Some(second)) => first == second,
            (None, None) => self.event == other.event,
            _ => false,
        }
    }
    fn lki(&self) -> &[LkiSnapshot] {
        self.last_known
            .as_deref()
            .map_or(&[][..], std::slice::from_ref)
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Announcement {
    pub accepted: bool,
    pub targets: TargetBindings,
    /// The successful receipt from the host's payment transaction, if required.
    pub payment: Option<PaymentReceipt>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TriggerTargetOffer {
    pub bind: u32,
    pub count: [u16; 2],
    pub candidates: Vec<EntityRef>,
    pub group_constraint: Option<u32>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PreparedTrigger {
    pub capture: CapturedTrigger,
    pub targets: TargetBindings,
    pub payment: Option<PaymentReceipt>,
    player_target: Option<SeatId>,
    declared_field: Option<DeclaredField>,
    pub(crate) move_destination: Option<ZoneId>,
    locked_locations: Vec<(u32, EntityRef, ZoneId)>,
    selected_mode: Option<u16>,
}

impl PreparedTrigger {
    pub(crate) fn select_mode(&mut self, mode: u16) {
        self.selected_mode = Some(mode);
    }

    pub(crate) fn selected_mode(&self) -> Option<u16> {
        self.selected_mode
    }

    pub fn player_target(&self) -> Option<SeatId> {
        self.player_target
    }

    pub fn declared_field(&self) -> Option<DeclaredField> {
        self.declared_field
    }

    pub fn start(mut self, pack: &ArchivedGamePack, chain_item: u32) -> Result<Vm<'_>, VmError> {
        self.capture
            .captures
            .extend(self.declared_field.map(|field| VmValue::Zone(field.zone)));
        self.capture
            .captures
            .extend(self.player_target.map(VmValue::Player));
        Vm::new(
            pack,
            self.capture.donor_definition,
            self.capture.slot,
            Origin {
                chain_item: Some(chain_item),
                ..self.capture.origin
            },
            self.targets,
            self.capture.captures,
        )
    }

    fn request(&self) -> TriggerRequest {
        let mut captures = self.capture.captures.clone();
        captures.extend(self.declared_field.map(|field| VmValue::Zone(field.zone)));
        captures.extend(self.player_target.map(VmValue::Player));
        TriggerRequest {
            origin: self.capture.origin,
            body_slot: self.capture.slot,
            captures,
            schedule: TriggerSchedule::Reflexive,
        }
    }
}

/// Only finalized announcements enter the queue. Their separate target and
/// payment receipts stay in the same order as the core VM invocations.
#[derive(Clone, Default)]
pub struct TriggerPlacements {
    queue: TriggerQueue,
    announcements: VecDeque<PreparedTrigger>,
}

impl TriggerPlacements {
    pub fn push(&mut self, announcement: PreparedTrigger) {
        self.queue.register(announcement.request());
        self.announcements.push_back(announcement);
    }

    pub fn pop(&mut self) -> Option<(ReadyTrigger, PreparedTrigger)> {
        let ready = self.queue.pop_ready()?;
        let announcement = self
            .announcements
            .pop_front()
            .expect("queued with invocation");
        Some((ready, announcement))
    }
}

/// Place the earliest event's triggers before advancing to the next event.
/// A completed play may dispatch multiple dictionary events in the same group.
/// The active player places their triggers first within each group.
pub fn placement_options(
    captured: &[CapturedTrigger],
    active: SeatId,
) -> impl Iterator<Item = usize> + '_ {
    let first = captured.first();
    let wave = captured
        .iter()
        .take_while(move |item| first.is_some_and(|first| first.same_placement_event(item)));
    let actor = wave
        .clone()
        .find(|item| item.origin.actor == active)
        .or(first)
        .map(|item| item.origin.actor);
    wave.enumerate()
        .filter_map(move |(index, item)| (actor == Some(item.origin.actor)).then_some(index))
}

#[derive(Debug)]
pub enum TriggerError {
    Specification(TriggerSpecError),
    Play(PlaySpecError),
    Expression(EvalError),
    InvalidCapture,
    InvalidTargets,
    InvalidPlayerTarget,
    InvalidZoneTarget,
    Mandatory,
    PaymentReceipt,
}

impl fmt::Display for TriggerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Specification(error) => error.fmt(f),
            Self::Play(error) => error.fmt(f),
            Self::Expression(error) => error.fmt(f),
            Self::InvalidCapture => f.write_str("invalid captured trigger"),
            Self::InvalidTargets => f.write_str("invalid trigger target announcement"),
            Self::InvalidPlayerTarget => f.write_str("invalid trigger opponent declaration"),
            Self::InvalidZoneTarget => f.write_str("invalid trigger zone declaration"),
            Self::Mandatory => f.write_str("this trigger cannot be declined"),
            Self::PaymentReceipt => {
                f.write_str("trigger payment receipt does not match the declaration")
            }
        }
    }
}

impl std::error::Error for TriggerError {}

impl From<TriggerSpecError> for TriggerError {
    fn from(error: TriggerSpecError) -> Self {
        Self::Specification(error)
    }
}

impl From<PlaySpecError> for TriggerError {
    fn from(error: PlaySpecError) -> Self {
        Self::Play(error)
    }
}

impl From<EvalError> for TriggerError {
    fn from(error: EvalError) -> Self {
        Self::Expression(error)
    }
}

const CURRENT: u8 = 1 << 0;
const CURRENT_LAST: u8 = 1 << 1;
const LKI: u8 = 1 << 2;
const LKI_LAST: u8 = 1 << 3;

struct EventObservers {
    flags: u8,
    active_zone_mask: u128,
    cards: Box<[u8]>,
}

impl EventObservers {
    #[inline]
    fn card_flags(&self, card: CardDefId) -> u8 {
        self.cards.get(card.0 as usize).copied().unwrap_or_default()
    }
}

#[derive(Clone)]
pub struct Triggers<'p> {
    pack: &'p ArchivedGamePack,
    cards: Arc<[Vec<TriggerSpecRef<'p>>]>,
    death_events: [Option<EventKind>; 2],
    deathknell: Option<u32>,
    additional_deathknell: Option<u32>,
    buff_counter: Option<u32>,
    mirrored_scoring: Option<u32>,
    additional_conquer: Option<u32>,
    local_damage_bonus: Option<u32>,
    deflect_keyword: Option<u32>,
    battlefields_zone: Option<u32>,
    site_relation: Option<u32>,
    deathknell_rules: Arc<crate::symbols::CardRuleTable<StaticSpecRef<'p>>>,
    conquer_rules: Arc<crate::symbols::CardRuleTable<StaticSpecRef<'p>>>,
    observers: Arc<[Option<EventObservers>]>,
}

impl<'p> Triggers<'p> {
    pub fn from_archive(pack: &'p ArchivedGamePack) -> Result<Self, TriggerError> {
        let card_count = pack.cards.len();
        let mut deathknell_buckets = vec![Vec::new(); card_count];
        let mut conquer_buckets = vec![Vec::new(); card_count];
        let cards = pack
            .cards
            .iter()
            .enumerate()
            .map(|(index, card)| {
                let start = card.slots.start.to_native();
                let end = start
                    .checked_add(card.slots.len.to_native())
                    .ok_or(TriggerSpecError::InvalidSlot(start))?;
                let mut triggers = Vec::new();
                for index_slot in start..end {
                    let slot = pack
                        .bytecode
                        .slots
                        .get(index_slot as usize)
                        .ok_or(TriggerSpecError::InvalidSlot(index_slot))?;
                    if matches!(slot.kind, ArchivedSlotKind::StaticAbility)
                        && matches!(slot.status, ArchivedSlotStatus::Executable)
                    {
                        let card = CardDefId(index as u32);
                        let static_rule = read_static_spec(pack, card, index_slot)?;
                        if static_rule.layer.name == "deathknell_policy" {
                            deathknell_buckets[index].push(static_rule);
                        } else if static_rule.layer.name == "conquer_policy" {
                            conquer_buckets[index].push(static_rule);
                        }
                    }
                    if !matches!(slot.kind, ArchivedSlotKind::Effect)
                        || !matches!(slot.status, ArchivedSlotStatus::Executable)
                    {
                        continue;
                    }
                    let program =
                        RuleProgram::new(pack, index_slot).map_err(PlaySpecError::from)?;
                    if program
                        .root()
                        .is_some_and(|root| root.tag.to_native() == symbol_tag("triggered"))
                        && let Some(spec) =
                            read_trigger_spec(pack, CardDefId(index as u32), index_slot)?
                    {
                        triggers.push(spec);
                    }
                }
                Ok::<_, TriggerError>(triggers)
            })
            .collect::<Result<Arc<[_]>, _>>()?;
        let mut max_event = 0usize;
        let mut observers_map = BTreeMap::new();
        for (card, specs) in cards.iter().enumerate() {
            for spec in specs {
                let Ok(event) = u16::try_from(spec.event.event.id) else {
                    continue;
                };
                max_event = max_event.max(usize::from(event) + 1);
                let flag = match (
                    spec.capture.uses_last_known(),
                    spec.event.require_last_timing,
                ) {
                    (false, false) => CURRENT,
                    (false, true) => CURRENT_LAST,
                    (true, false) => LKI,
                    (true, true) => LKI_LAST,
                };
                let entry =
                    observers_map
                        .entry(EventKind(event))
                        .or_insert_with(|| EventObservers {
                            flags: 0,
                            active_zone_mask: 0,
                            cards: vec![0; cards.len()].into_boxed_slice(),
                        });
                entry.flags |= flag;
                if !spec.capture.uses_last_known() {
                    entry.active_zone_mask |= crate::symbols::zone_kind_mask(&spec.active_zones);
                }
                entry.cards[card] |= flag;
            }
        }
        let mut observers = Vec::with_capacity(max_event);
        observers.resize_with(max_event, || None);
        for (event, entry) in observers_map {
            observers[usize::from(event.0)] = Some(entry);
        }
        let death_events = ["unit_dies", "gear_dies"].map(|name| {
            crate::pack_symbol(pack, "event", name)
                .and_then(|id| u16::try_from(id).ok())
                .map(EventKind)
        });
        let deathknell_rules =
            crate::symbols::CardRuleTable::from_grouped(card_count, deathknell_buckets, |spec| {
                crate::symbols::zone_kind_mask(&spec.active_zones)
            });
        let conquer_rules =
            crate::symbols::CardRuleTable::from_grouped(card_count, conquer_buckets, |spec| {
                crate::symbols::zone_kind_mask(&spec.active_zones)
            });
        Ok(Self {
            pack,
            cards,
            death_events,
            deathknell: crate::pack_symbol(pack, "keyword", "Deathknell"),
            additional_deathknell: crate::pack_symbol(pack, "trait", "additional_deathknell"),
            buff_counter: crate::pack_symbol(pack, "counter", "buff"),
            mirrored_scoring: crate::pack_symbol(pack, "trait", "mirrored_scoring"),
            additional_conquer: crate::pack_symbol(pack, "trait", "additional_conquer"),
            local_damage_bonus: crate::pack_symbol(pack, "counter", "local_damage_bonus"),
            deflect_keyword: crate::pack_symbol(pack, "keyword", "Deflect"),
            battlefields_zone: crate::pack_symbol(pack, "zone", "battlefields"),
            site_relation: crate::pack_symbol(pack, "relation", "site"),
            deathknell_rules: Arc::new(deathknell_rules),
            conquer_rules: Arc::new(conquer_rules),
            observers: observers.into(),
        })
    }

    #[inline]
    fn event_observers(&self, event: EventKind) -> Option<&EventObservers> {
        self.observers.get(usize::from(event.0))?.as_ref()
    }

    pub(crate) fn card_current_event_masks(&self, public_zone_mask: u128) -> (Vec<u128>, u128) {
        let mut card_masks = vec![0u128; self.cards.len()];
        let mut non_public_events = 0u128;
        for (ev_idx, slot) in self.observers.iter().enumerate() {
            let Some(obs) = slot else {
                continue;
            };
            if (obs.flags & (CURRENT | CURRENT_LAST)) == 0 {
                continue;
            }
            if ev_idx >= 128 {
                continue;
            }
            let bit = 1u128 << ev_idx;
            if (obs.active_zone_mask & !public_zone_mask) != 0 {
                non_public_events |= bit;
            }
            for (card_idx, &flags) in obs.cards.iter().enumerate() {
                if (flags & (CURRENT | CURRENT_LAST)) != 0 {
                    card_masks[card_idx] |= bit;
                }
            }
        }
        (card_masks, non_public_events)
    }

    /// A local split uses one shared damage budget. Its target count is
    /// printed before bonuses; the VM recomputes the total after responses.
    pub(crate) fn local_split_bonus(&self, capture: &CapturedTrigger) -> Option<u32> {
        let program = self.declaration(capture).ok()?.program();
        if !program.contains_allocate_budget() {
            return None;
        }
        let bonus = self.local_damage_bonus?;
        program
            .references_counter_symbol(self.pack, bonus)
            .then_some(bonus)
    }

    fn announcement_count(
        &self,
        capture: &CapturedTrigger,
        host: &impl ExprHost,
        mut count: [u16; 2],
    ) -> Result<[u16; 2], TriggerError> {
        if let Some(counter) = self.local_split_bonus(capture) {
            let bonus = host
                .counter(capture.origin.source, counter)
                .and_then(|n| u16::try_from(n).ok())
                .ok_or(TriggerError::InvalidTargets)?;
            count[1] = count[1].saturating_add(bonus);
        }
        Ok(count)
    }

    pub fn declaration(
        &self,
        capture: &CapturedTrigger,
    ) -> Result<&TriggerSpecRef<'p>, TriggerError> {
        self.specs(capture.donor_definition)
            .iter()
            .find(|spec| spec.slot_index == capture.slot)
            .ok_or(TriggerError::InvalidCapture)
    }

    pub(crate) fn card_observes(&self, card: CardDefId, event: EventKind) -> bool {
        self.event_observers(event)
            .is_some_and(|observers| observers.card_flags(card) != 0)
    }

    pub(crate) fn has_event(&self, card: CardDefId, event: EventKind) -> bool {
        self.card_observes(card, event)
    }

    /// Capture using the state immediately after the event commits. The host
    /// provides extra keyword instances sampled from the pre-event state.
    /// Active-player placements precede all others, preserving capture order
    /// within each seat for the host's trigger-order choice.
    pub fn capture(
        &self,
        world: &WorldState,
        host: &impl ExprHost,
        event: &Event<Committed<'_>>,
        active: SeatId,
        extra: impl Fn(u32, &LkiSnapshot) -> u16,
    ) -> Result<Vec<CapturedTrigger>, TriggerError> {
        self.capture_filtered(world, host, event, active, extra, |_| true)
    }

    /// Some events are dispatched only to the rule source selected by the host.
    pub fn capture_filtered(
        &self,
        world: &WorldState,
        host: &impl ExprHost,
        event: &Event<Committed<'_>>,
        active: SeatId,
        extra: impl Fn(u32, &LkiSnapshot) -> u16,
        observes: impl Fn(EntityRef) -> bool,
    ) -> Result<Vec<CapturedTrigger>, TriggerError> {
        let view = SnapshotView {
            pack: self.pack,
            host,
            data: &[],
            subject_traits: None,
            subject_buff: None,
        };
        self.capture_in_view_opts(
            world,
            &view,
            event,
            active,
            extra,
            observes,
            None,
            true,
            u128::MAX,
        )
    }

    pub(crate) fn capture_board(
        &self,
        world: &WorldState,
        host: &crate::board_view::BoardView<'_, '_>,
        event: &Event<Committed<'_>>,
        active: SeatId,
        extra: impl Fn(u32, &LkiSnapshot) -> u16,
    ) -> Result<Vec<CapturedTrigger>, TriggerError> {
        self.capture_board_filtered(world, host, event, active, extra, |_| true)
    }

    pub(crate) fn capture_board_filtered(
        &self,
        world: &WorldState,
        host: &crate::board_view::BoardView<'_, '_>,
        event: &Event<Committed<'_>>,
        active: SeatId,
        extra: impl Fn(u32, &LkiSnapshot) -> u16,
        observes: impl Fn(EntityRef) -> bool,
    ) -> Result<Vec<CapturedTrigger>, TriggerError> {
        let view = SnapshotView {
            pack: self.pack,
            host,
            data: &[],
            subject_traits: None,
            subject_buff: None,
        };
        self.capture_in_view_opts(
            world,
            &view,
            event,
            active,
            extra,
            observes,
            None,
            host.has_copy_layer(),
            host.present_trigger_events(),
        )
    }

    pub(crate) fn capture_board_donor(
        &self,
        world: &WorldState,
        host: &crate::board_view::BoardView<'_, '_>,
        event: &Event<Committed<'_>>,
        active: SeatId,
        extra: impl Fn(u32, &LkiSnapshot) -> u16,
        donor: EntityRef,
    ) -> Result<Vec<CapturedTrigger>, TriggerError> {
        let view = SnapshotView {
            pack: self.pack,
            host,
            data: &[],
            subject_traits: None,
            subject_buff: None,
        };
        self.capture_in_view_opts(
            world,
            &view,
            event,
            active,
            extra,
            |e| e == donor,
            Some(donor),
            host.has_copy_layer(),
            host.present_trigger_events(),
        )
    }

    pub(crate) fn capture_death_board(
        &self,
        world: &WorldState,
        host: &crate::board_view::BoardView<'_, '_>,
        event: &Event<Committed<'_>>,
        before: UnitBeforeCombatEvent,
        active: SeatId,
    ) -> Result<Vec<CapturedTrigger>, TriggerError> {
        let view = SnapshotView::for_event(self.pack, host, event, Some(before), self.buff_counter);
        let additional = if self.death_events.contains(&Some(event.kind)) {
            self.additional_deathknells(world, &view, before.lki.entity)?
        } else {
            0
        };
        self.capture_in_view_opts(
            world,
            &view,
            event,
            active,
            |keyword, _| {
                if Some(keyword) == self.deathknell {
                    additional
                } else {
                    0
                }
            },
            |_| true,
            None,
            host.has_copy_layer(),
            host.present_trigger_events(),
        )
    }

    pub(crate) fn mirrors_score(
        &self,
        view: &crate::board_view::BoardView<'_, '_>,
        object: EntityRef,
    ) -> Result<bool, TriggerError> {
        let Some(grant) = self.mirrored_scoring else {
            return Ok(false);
        };
        if self.conquer_rules.is_empty() {
            return Ok(false);
        }
        for gear in view.attachments_for(object) {
            let Some(rules) = view
                .card_definition(gear)
                .and_then(|card| self.conquer_rules.get(card))
            else {
                continue;
            };
            for rule in rules {
                if rule
                    .modifiers_for(view, gear, object)
                    .map_err(|_| TriggerError::InvalidCapture)?
                    .iter()
                    .any(|change| matches!(change, VmModifier::AddTrait(id) if *id == grant))
                {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    pub(crate) fn additional_conquests(
        &self,
        view: &impl ExprHost,
        site: ZoneId,
        actor: SeatId,
    ) -> Result<usize, TriggerError> {
        let Some(grant) = self.additional_conquer else {
            return Ok(0);
        };
        if self.conquer_rules.is_empty() {
            return Ok(0);
        }
        let mut copies = 0;
        for source in view.zone_members(site).unwrap_or_default() {
            if view.controller(source) != Some(actor) {
                continue;
            }
            let Some(rules) = view
                .card_definition(source)
                .and_then(|id| self.conquer_rules.get(id))
            else {
                continue;
            };
            for rule in rules {
                for change in rule
                    .modifiers_for(view, source, source)
                    .map_err(|_| TriggerError::InvalidCapture)?
                {
                    if matches!(change,VmModifier::AddTrait(id) if id == grant) {
                        copies += 1;
                    }
                }
            }
        }
        Ok(copies)
    }

    fn additional_deathknells(
        &self,
        world: &WorldState,
        view: &SnapshotView<'_, impl ExprHost>,
        casualty: EntityRef,
    ) -> Result<u16, TriggerError> {
        let Some(grant) = self.additional_deathknell else {
            return Ok(0);
        };
        if self.deathknell_rules.is_empty() {
            return Ok(0);
        }
        let mask = self.deathknell_rules.active_zone_mask();
        let mut instances = 0u16;
        let mut check_source = |source: EntityRef| -> Result<(), TriggerError> {
            let Some(rules) = view
                .card_definition(source)
                .and_then(|card| self.deathknell_rules.get(card))
            else {
                return Ok(());
            };
            for rule in rules {
                let modifiers = rule
                    .modifiers_for(view, source, casualty)
                    .map_err(|_| TriggerError::InvalidCapture)?;
                for modifier in modifiers {
                    if matches!(modifier, VmModifier::AddTrait(id) if id == grant) {
                        instances = instances.saturating_add(1);
                    }
                }
            }
            Ok(())
        };
        for zone in (0..world.zone_count()).map(ZoneId) {
            let Some(z) = world.zone(zone) else {
                continue;
            };
            let kind = u32::from(z.kind);
            if mask != u128::MAX && (kind >= 128 || (mask & (1u128 << kind)) == 0) {
                continue;
            }
            for &id in world.members(zone).unwrap_or_default() {
                let Some(source) = world.bind_entity(id) else {
                    continue;
                };
                if view.covered(source) {
                    continue;
                }
                check_source(source)?;
            }
        }
        for snapshot in view.data {
            let Some(z) = world.zone(snapshot.location.zone) else {
                continue;
            };
            let kind = u32::from(z.kind);
            if mask != u128::MAX && (kind >= 128 || (mask & (1u128 << kind)) == 0) {
                continue;
            }
            check_source(snapshot.entity)?;
        }
        Ok(instances)
    }

    #[allow(clippy::too_many_arguments)]
    fn capture_in_view_opts(
        &self,
        world: &WorldState,
        view: &SnapshotView<'_, impl ExprHost>,
        event: &Event<Committed<'_>>,
        active: SeatId,
        extra: impl Fn(u32, &LkiSnapshot) -> u16,
        observes: impl Fn(EntityRef) -> bool,
        only_donor: Option<EntityRef>,
        has_copy_layer: bool,
        present_events: u128,
    ) -> Result<Vec<CapturedTrigger>, TriggerError> {
        let Some(event_observers) = self.event_observers(event.kind) else {
            return Ok(Vec::new());
        };
        let (current_mask, lki_mask) = match event.timing {
            TimingFlag::Last => (CURRENT | CURRENT_LAST, LKI | LKI_LAST),
            TimingFlag::NotLast => (CURRENT, LKI),
        };
        let has_present_current =
            event.kind.0 >= 128 || (present_events & (1u128 << event.kind.0)) != 0;
        if !has_present_current && event.lki.is_empty() {
            return Ok(Vec::new());
        }
        let host = view.host;
        let mut collected = Vec::new();
        let interested = event_observers.flags & current_mask != 0;
        let mut stack_donors = [(
            EntityRef {
                entity: tcg_core::EntityId(0),
                incarnation: tcg_core::Incarnation(0),
            },
            CardDefId(0),
        ); 8];
        let mut stack_len = 0usize;
        let mut heap_donors: Option<Vec<(EntityRef, CardDefId)>> = None;
        fn push_donor(
            stack_donors: &mut [(EntityRef, CardDefId); 8],
            stack_len: &mut usize,
            heap_donors: &mut Option<Vec<(EntityRef, CardDefId)>>,
            pair: (EntityRef, CardDefId),
        ) {
            if let Some(vec) = heap_donors {
                vec.push(pair);
            } else if *stack_len < stack_donors.len() {
                stack_donors[*stack_len] = pair;
                *stack_len += 1;
            } else {
                let mut vec = Vec::with_capacity(16);
                vec.extend_from_slice(stack_donors);
                vec.push(pair);
                *heap_donors = Some(vec);
            }
        }
        if interested && has_present_current && event_observers.active_zone_mask != 0 {
            let mask = event_observers.active_zone_mask;
            if let Some(donor) = only_donor {
                if let Some(state) = world.resolve_entity(donor)
                    && let Some(loc) = world.locate(donor.entity)
                    && let Some(z) = world.zone(loc.zone)
                {
                    let kind = u32::from(z.kind);
                    if (mask == u128::MAX || (kind < 128 && (mask & (1u128 << kind)) != 0))
                        && let Some(card) = if has_copy_layer {
                            host.card_definition(donor)
                        } else {
                            Some(state.definition)
                        }
                        && event_observers.card_flags(card) & current_mask != 0
                        && observes(donor)
                    {
                        push_donor(
                            &mut stack_donors,
                            &mut stack_len,
                            &mut heap_donors,
                            (donor, card),
                        );
                    }
                }
            } else {
                for zone in (0..world.zone_count()).map(ZoneId) {
                    let Some(z) = world.zone(zone) else {
                        continue;
                    };
                    let kind = u32::from(z.kind);
                    if mask != u128::MAX && (kind >= 128 || (mask & (1u128 << kind)) == 0) {
                        continue;
                    }
                    for &id in world.members(zone).unwrap_or_default() {
                        if !has_copy_layer {
                            let Some(state) = world.entity(id) else {
                                continue;
                            };
                            if event_observers.card_flags(state.definition) & current_mask == 0 {
                                continue;
                            }
                            let donor = EntityRef {
                                entity: id,
                                incarnation: state.incarnation,
                            };
                            if observes(donor) {
                                push_donor(
                                    &mut stack_donors,
                                    &mut stack_len,
                                    &mut heap_donors,
                                    (donor, state.definition),
                                );
                            }
                        } else {
                            let Some(donor) = world.bind_entity(id) else {
                                continue;
                            };
                            if !observes(donor) {
                                continue;
                            }
                            let Some(card) = host.card_definition(donor) else {
                                continue;
                            };
                            if event_observers.card_flags(card) & current_mask != 0 {
                                push_donor(
                                    &mut stack_donors,
                                    &mut stack_len,
                                    &mut heap_donors,
                                    (donor, card),
                                );
                            }
                        }
                    }
                }
                match &mut heap_donors {
                    Some(vec) => vec.sort_unstable_by_key(|(donor, _)| donor.entity.0),
                    None if stack_len > 1 => {
                        stack_donors[..stack_len].sort_unstable_by_key(|(donor, _)| donor.entity.0);
                    }
                    None => {}
                }
            }
        }
        // A simultaneous departure can remove a grant's donor as well as
        // its recipient. Only the granted death ability reads both snapshots.
        if interested && self.death_events[0] == Some(event.kind) {
            for prior in &event.lki {
                let donor = prior.entity;
                if host.is_live(donor) || !observes(donor) {
                    continue;
                }
                let card = prior.card_definition();
                if event_observers.card_flags(card) & current_mask != 0 {
                    push_donor(
                        &mut stack_donors,
                        &mut stack_len,
                        &mut heap_donors,
                        (donor, card),
                    );
                }
            }
        }
        let live_donors: &[(EntityRef, CardDefId)] = match &heap_donors {
            Some(vec) => vec.as_slice(),
            None => &stack_donors[..stack_len],
        };
        for &(donor, card) in live_donors {
            for spec in self
                .specs(card)
                .iter()
                .filter(|spec| !spec.capture.uses_last_known() && dispatches(spec, event))
            {
                let granted_death = self.death_events[0] == Some(event.kind)
                    && spec.capture == TriggerCapture::SubjectAsSourceWithDonor;
                let active_donor = if granted_death {
                    active_source(view, spec, donor)
                } else {
                    host.is_live(donor) && active_source(host, spec, donor)
                };
                if !active_donor {
                    continue;
                }
                let controller = if spec.capture.uses_event_actor() {
                    event.actor
                } else {
                    event
                        .payload
                        .subject
                        .filter(|subject| subject.object == donor)
                        .map(|subject| subject.controller)
                        .or_else(|| host.controller(donor))
                        .or_else(|| view.controller(donor))
                };
                let Some(controller) = controller else {
                    continue;
                };
                let origin = Origin {
                    actor: controller,
                    source: donor,
                    chain_item: None,
                };
                let index = collected.len();
                self.capture_current(world, spec, view, event, origin, &mut collected)?;
                if granted_death
                    && let Some(capture) = collected.get_mut(index)
                    && let Some(snapshot) = view.get(capture.origin.source)
                {
                    capture.last_known = Some(Box::new(*snapshot));
                    capture.total = self
                        .deathknell
                        .map_or(0, |keyword| extra(keyword, snapshot))
                        .saturating_add(1);
                    let original = capture.clone();
                    collected.extend((2..=original.total).map(|ordinal| CapturedTrigger {
                        ordinal,
                        ..original.clone()
                    }));
                }
            }
        }
        // Death events carry neighbouring snapshots for predicates. Only the
        // casualty named by this event contributes its own last-known ability.
        let dead_source = self
            .death_events
            .contains(&Some(event.kind))
            .then(|| {
                event
                    .payload
                    .subject
                    .map(|subject| subject.object)
                    .or_else(|| event.lki.first().map(|snapshot| snapshot.entity))
            })
            .flatten();
        for snapshot in event.lki.iter().filter(|snapshot| {
            event_observers.card_flags(snapshot.card_definition()) & lki_mask != 0
                && observes(snapshot.entity)
                && dead_source.is_none_or(|source| source == snapshot.entity)
        }) {
            for spec in self
                .specs(snapshot.card_definition())
                .iter()
                .filter(|spec| spec.capture.uses_last_known() && dispatches(spec, event))
            {
                let Some(captured) = spec.capture_last_known(
                    snapshot.entity,
                    event,
                    |zone| host.zone_kind(zone),
                    |keyword, prior| extra(keyword.id, prior),
                )?
                else {
                    continue;
                };
                let view = SnapshotView {
                    pack: self.pack,
                    host,
                    data: &event.lki,
                    subject_traits: view.subject_traits,
                    subject_buff: view.subject_buff,
                };
                let prior = snapshot
                    .derived
                    .map_or(snapshot.state.controller, |derived| derived.controller);
                let origin = Origin {
                    actor: prior,
                    source: snapshot.entity,
                    chain_item: None,
                };
                let mut inputs = Bindings::default();
                let mut arguments = Vec::new();
                if let Some(bind) = spec.capture_binding() {
                    let zone = VmValue::Zone(snapshot.location.zone);
                    inputs.insert(bind, zone.clone());
                    arguments.push(zone);
                }
                let context = context(self.pack, spec, &view, origin, &inputs);
                if !self.event_matches(world, spec, &context, event)?
                    || !condition_matches(spec, &context)?
                {
                    continue;
                }
                let chooser = choose(spec, &context)?;
                collected.extend(captured.instances().map(|instance| CapturedTrigger {
                    ordinal: instance.ordinal,
                    total: instance.total,
                    ..record(
                        spec,
                        event,
                        snapshot.entity,
                        origin,
                        chooser,
                        arguments.clone(),
                        Some(*snapshot),
                    )
                }));
            }
        }
        collected.sort_by_key(|capture| capture.origin.actor != active);
        Ok(collected)
    }

    /// A linked instruction belongs to the trigger already resolving.
    /// Its controller and definition were fixed on the chain, and do not
    /// depend on the donor still being on the board (CR 388–389).
    pub(crate) fn capture_linked(
        &self,
        world: &WorldState,
        host: &impl ExprHost,
        event: &Event<Committed<'_>>,
        parent: &CapturedTrigger,
    ) -> Result<Vec<CapturedTrigger>, TriggerError> {
        let mut captures = Vec::new();
        for spec in self
            .specs(parent.donor_definition)
            .iter()
            .filter(|spec| !spec.capture.uses_last_known() && dispatches(spec, event))
        {
            let origin = Origin {
                chain_item: None,
                ..parent.origin
            };
            self.capture_current(world, spec, host, event, origin, &mut captures)?;
        }
        Ok(captures)
    }

    fn capture_current(
        &self,
        world: &WorldState,
        spec: &TriggerSpecRef<'p>,
        host: &impl ExprHost,
        event: &Event<Committed<'_>>,
        donor: Origin,
        collected: &mut Vec<CapturedTrigger>,
    ) -> Result<(), TriggerError> {
        let captures = match spec.capture {
            TriggerCapture::EventOrigin => spec.capture_event_origin(event, |payload| payload.from),
            TriggerCapture::EventDestination => {
                spec.capture_event_destination(event, |payload| payload.to)
            }
            TriggerCapture::EventAmount => event.payload.amount.map(VmValue::Int),
            TriggerCapture::SubjectAsSourceWithDonor => Some(VmValue::Entity(donor.source)),
            TriggerCapture::EventSubject | TriggerCapture::EventActorSubject => spec
                .capture_event_subject(event, |payload| {
                    payload.subject.map(|subject| subject.object)
                }),
            _ => None,
        };
        if spec.capture_binding().is_some() && captures.is_none() {
            return Ok(());
        }
        let captures = match spec.capture {
            TriggerCapture::EventRoute => {
                let (Some(from), Some(to)) = (event.payload.from, event.payload.to) else {
                    return Ok(());
                };
                vec![VmValue::Zone(from), VmValue::Zone(to)]
            }
            TriggerCapture::EventDestinationSubject => {
                let (Some(subject), Some(to)) = (event.payload.subject, event.payload.to) else {
                    return Ok(());
                };
                vec![VmValue::Entity(subject.object), VmValue::Zone(to)]
            }
            _ => captures.into_iter().collect::<Vec<_>>(),
        };
        let inputs = bindings(spec, &captures);
        let donor_context = context(self.pack, spec, host, donor, &inputs);
        let origin = if spec.capture.uses_subject_source() {
            let Some(source) = spec.capture_subject_origin(&donor_context, event, |payload| {
                payload
                    .subject
                    .map(|subject| (subject.object, subject.controller))
            })?
            else {
                return Ok(());
            };
            source
        } else {
            donor
        };
        if !self.event_matches(world, spec, &donor_context, event)? {
            return Ok(());
        }
        let source_context = context(self.pack, spec, host, origin, &inputs);
        if condition_matches(spec, &source_context)? {
            // CR 819. Multiple grants of Quick-Draw on one card are redundant.
            if spec.capture.uses_subject_source()
                && spec
                    .keyword
                    .is_some_and(|keyword| keyword.name == "Quick-Draw")
                && collected.iter().any(|prior| {
                    prior.origin.source == origin.source && prior.slot == spec.slot_index
                })
            {
                return Ok(());
            }
            let chooser = choose(spec, &source_context)?;
            let mut capture = record(spec, event, donor.source, origin, chooser, captures, None);
            if let Some(lock) = spec
                .zone_target
                .as_ref()
                .and_then(|zone| zone.completed_play_lock.as_ref())
                && let Some(placement) = event.payload.completed.and_then(|play| play.placement)
                && host.zone_kind(placement.origin) == Some(lock.origin_kind.id)
            {
                capture.completed_zone_lock =
                    Some(event.payload.to.ok_or(TriggerError::InvalidCapture)?);
            }
            collected.push(capture);
        }
        Ok(())
    }

    fn event_matches(
        &self,
        world: &WorldState,
        spec: &TriggerSpecRef<'p>,
        context: &EvalContext<'_, 'p, impl ExprHost>,
        event: &Event<Committed<'_>>,
    ) -> Result<bool, TriggerError> {
        matches_event_filter(
            world,
            &spec.event,
            context,
            event,
            spec.capture.uses_subject_source(),
        )
    }

    /// Validate a controller's announcement. Usage claims and nonzero fees
    /// are committed by the host before it queues this receipt.
    pub fn prepare(
        &self,
        captured: CapturedTrigger,
        host: &impl ExprHost,
        announcement: Announcement,
    ) -> Result<Option<PreparedTrigger>, TriggerError> {
        self.prepare_with_player(captured, host, announcement, None)
    }

    pub fn opponent_target(
        &self,
        capture: &CapturedTrigger,
        host: &impl ExprHost,
    ) -> Result<Option<SeatId>, TriggerError> {
        let spec = self.declaration(capture)?;
        match spec.player_target {
            Some(_) => Ok(host
                .opponent(capture.origin.actor)
                .filter(|&opponent| opponent != capture.origin.actor)),
            None => Ok(None),
        }
    }

    /// Trusted hosts can supply the player from the authenticated ballot.
    pub fn prepare_with_player(
        &self,
        captured: CapturedTrigger,
        host: &impl ExprHost,
        announcement: Announcement,
        player_target: Option<SeatId>,
    ) -> Result<Option<PreparedTrigger>, TriggerError> {
        self.prepare_declaration(captured, host, announcement, player_target, None)
    }

    /// The caller has finalized any target tax required by the game.
    pub fn prepare_zone_selection(
        &self,
        captured: CapturedTrigger,
        host: &impl ExprHost,
        selection: ZoneTargetSelection,
    ) -> Result<Option<PreparedTrigger>, TriggerError> {
        if host.entity_zone(selection.target) != Some(selection.field.zone) {
            return Err(TriggerError::InvalidZoneTarget);
        }
        let role = self
            .declaration(&captured)?
            .zone_target
            .as_ref()
            .ok_or(TriggerError::InvalidZoneTarget)?
            .target
            .index;
        let announcement = Announcement {
            accepted: true,
            targets: TargetBindings::from([(role, vec![selection.target])]),
            payment: None,
        };
        self.prepare_declaration(captured, host, announcement, None, Some(selection.field))
    }

    fn prepare_declaration(
        &self,
        captured: CapturedTrigger,
        host: &impl ExprHost,
        announcement: Announcement,
        player_target: Option<SeatId>,
        declared_field: Option<DeclaredField>,
    ) -> Result<Option<PreparedTrigger>, TriggerError> {
        if !captured.has_declaration() {
            let mut move_destination = None;
            if let Some(selection) = &captured.scheduled_selection {
                let Some(chosen) = announcement.targets.get(&selection.bind) else {
                    return Err(TriggerError::InvalidTargets);
                };
                if announcement.targets.len() != 1
                    || chosen.len() > usize::from(selection.count[1])
                    || chosen
                        .iter()
                        .any(|target| !selection.candidates.contains(target))
                {
                    return Err(TriggerError::InvalidTargets);
                }
                if chosen.is_empty() && selection.count[0] == 0 {
                    return Ok(None);
                }
                if chosen.len() < usize::from(selection.count[0]) {
                    return Err(TriggerError::InvalidTargets);
                }
                if let [VmValue::Zone(zone)] = captured.captures.as_slice() {
                    move_destination = Some(*zone);
                }
            }
            if (captured.scheduled_selection.is_none() && !announcement.targets.is_empty())
                || player_target.is_some()
                || declared_field.is_some()
            {
                return Err(TriggerError::InvalidTargets);
            }
            if !announcement.accepted && !captured.optional {
                return Err(TriggerError::Mandatory);
            }
            if announcement.payment.is_some()
                != (announcement.accepted && captured.reflexive_fee().is_some())
            {
                return Err(TriggerError::PaymentReceipt);
            }
            return Ok(announcement.accepted.then_some(PreparedTrigger {
                capture: captured,
                targets: announcement.targets,
                payment: announcement.payment,
                player_target: None,
                declared_field: None,
                locked_locations: Vec::new(),
                selected_mode: None,
                move_destination,
            }));
        }
        let spec = self.declaration(&captured)?;
        if !announcement.accepted {
            if !spec.optional {
                return Err(TriggerError::Mandatory);
            }
            if !announcement.targets.is_empty() || announcement.payment.is_some() {
                return Err(TriggerError::InvalidTargets);
            }
            if player_target.is_some() {
                return Err(TriggerError::InvalidPlayerTarget);
            }
            if declared_field.is_some() {
                return Err(TriggerError::InvalidZoneTarget);
            }
            return Ok(None);
        }
        let self_target = matches!(
            spec.player_target,
            Some(PlayerTargetSpecRef::AnyPlayer { .. })
        ) && player_target == Some(captured.origin.actor);
        if spec.player_target.is_some() != player_target.is_some()
            || (!self_target && player_target != self.opponent_target(&captured, host)?)
        {
            return Err(TriggerError::InvalidPlayerTarget);
        }
        if spec.finalization_cost.is_some() != announcement.payment.is_some() {
            return Err(TriggerError::PaymentReceipt);
        }
        if spec.zone_target.is_some() != declared_field.is_some()
            || declared_field.is_some_and(|field| !self.field_matches(spec, &captured, host, field))
        {
            return Err(TriggerError::InvalidZoneTarget);
        }
        let inputs = announcement_bindings(spec, &captured, declared_field);
        let view = SnapshotView {
            pack: self.pack,
            host,
            data: captured.lki(),
            subject_traits: None,
            subject_buff: None,
        };
        let context = EvalContext {
            targets: &announcement.targets,
            ..context(self.pack, spec, &view, captured.origin, &inputs)
        };
        if announcement
            .targets
            .keys()
            .any(|name| !spec.targets.iter().any(|target| target.bind.index == *name))
        {
            return Err(TriggerError::InvalidTargets);
        }
        let mut locked_locations = Vec::new();
        for target in &spec.targets {
            let selected = announcement
                .targets
                .get(&target.bind.index)
                .map_or(&[][..], Vec::as_slice);
            let [min, max] = self.announcement_count(&captured, host, target.count)?;
            if !(usize::from(min)..=usize::from(max)).contains(&selected.len()) {
                return Err(TriggerError::InvalidTargets);
            }
            for (index, &entity) in selected.iter().enumerate() {
                if selected[..index].contains(&entity)
                    || !host.is_live(entity)
                    || (!captured.event_group.is_empty() && !captured.event_group.contains(&entity))
                    || !target.matches_announcement(&context, entity)?
                {
                    return Err(TriggerError::InvalidTargets);
                }
                if target
                    .distinct_zones
                    .is_some_and(|rule| rule.lock_at_announcement)
                {
                    let zone = host
                        .entity_zone(entity)
                        .ok_or(TriggerError::InvalidTargets)?;
                    locked_locations.push((target.bind.index, entity, zone));
                }
            }
            if let Some(group) = target.group_constraint
                && !context.group(group.index, selected)?
            {
                return Err(TriggerError::InvalidTargets);
            }
        }
        Ok(Some(PreparedTrigger {
            capture: captured,
            targets: announcement.targets,
            payment: announcement.payment,
            player_target,
            declared_field,
            locked_locations,
            selected_mode: None,
            move_destination: None,
        }))
    }

    /// Study only legal units in the exact physical zone's current order.
    pub fn zone_target_offers(
        &self,
        capture: &CapturedTrigger,
        host: &impl ExprHost,
        field: DeclaredField,
    ) -> Result<Vec<EntityRef>, TriggerError> {
        let spec = self.declaration(capture)?;
        let declaration = spec
            .zone_target
            .as_ref()
            .ok_or(TriggerError::InvalidZoneTarget)?;
        if !self.field_matches(spec, capture, host, field) {
            return Ok(Vec::new());
        }
        let [target] = spec.targets.as_slice() else {
            return Err(TriggerError::InvalidZoneTarget);
        };
        if target.bind.index != declaration.target.index
            || target.count != [1, 1]
            || target.group_constraint.is_some()
        {
            return Err(TriggerError::InvalidZoneTarget);
        }
        let inputs = announcement_bindings(spec, capture, Some(field));
        let view = SnapshotView {
            pack: self.pack,
            host,
            data: capture.lki(),
            subject_traits: None,
            subject_buff: None,
        };
        let context = context(self.pack, spec, &view, capture.origin, &inputs);
        let mut candidates = Vec::new();
        for entity in host
            .zone_members(field.zone)
            .ok_or(TriggerError::InvalidZoneTarget)?
        {
            if host.is_live(entity) && target.matches_announcement(&context, entity)? {
                candidates.push(entity);
            }
        }
        Ok(candidates)
    }

    /// The original site and captured source lineage are available before the
    /// target itself is revalidated for public invalidation facts.
    pub fn declared_field_valid(
        &self,
        prepared: &PreparedTrigger,
        host: &impl ExprHost,
    ) -> Result<bool, TriggerError> {
        let spec = self.declaration(&prepared.capture)?;
        Ok(prepared
            .declared_field
            .is_none_or(|field| self.field_matches(spec, &prepared.capture, host, field)))
    }

    fn field_matches(
        &self,
        spec: &TriggerSpecRef<'_>,
        capture: &CapturedTrigger,
        host: &impl ExprHost,
        field: DeclaredField,
    ) -> bool {
        let Some(declaration) = &spec.zone_target else {
            return false;
        };
        let current_site = host.is_live(field.anchor)
            && self.battlefields_zone.is_some_and(|kind| {
                host.entity_zone(field.anchor)
                    .and_then(|zone| host.zone_kind(zone))
                    == Some(kind)
            })
            && self.site_relation.is_some_and(|relation| {
                host.associated_zone(relation, field.anchor) == Some(field.zone)
            });
        if !current_site || host.zone_kind(field.zone) != Some(declaration.zone_kind.id) {
            return false;
        }
        let Some(locked) = capture.completed_zone_lock else {
            return true;
        };
        let Some(lock) = &declaration.completed_play_lock else {
            return false;
        };
        locked == field.zone
            && (!lock.require_live_source
                || (host.is_live(capture.origin.source)
                    && active_source(host, spec, capture.origin.source)
                    && lock.source_card_type.as_ref().is_none_or(|kind| {
                        host.has_card_type(capture.origin.source, kind.id) == Some(true)
                    })))
    }

    /// Return each declaration's legal individual targets. A ballot containing
    /// a group constraint must also be checked as a whole when submitted.
    pub fn target_offers(
        &self,
        capture: &CapturedTrigger,
        host: &impl ExprHost,
        selected: &TargetBindings,
    ) -> Result<Vec<TriggerTargetOffer>, TriggerError> {
        let spec = self.declaration(capture)?;
        if spec.zone_target.is_some() {
            return Err(TriggerError::InvalidZoneTarget);
        }
        let inputs = bindings(spec, &capture.captures);
        let view = SnapshotView {
            pack: self.pack,
            host,
            data: capture.lki(),
            subject_traits: None,
            subject_buff: None,
        };
        let context = EvalContext {
            targets: selected,
            ..context(self.pack, spec, &view, capture.origin, &inputs)
        };
        let entities = host.entities();
        spec.targets
            .iter()
            .map(|group| {
                let mut candidates = Vec::new();
                for &entity in &entities {
                    if host.is_live(entity)
                        && (capture.event_group.is_empty() || capture.event_group.contains(&entity))
                        && group.matches_announcement(&context, entity)?
                    {
                        candidates.push(entity);
                    }
                }
                Ok(TriggerTargetOffer {
                    bind: group.bind.index,
                    count: self.announcement_count(capture, host, group.count)?,
                    candidates,
                    group_constraint: group.group_constraint.map(|group| group.index),
                })
            })
            .collect()
    }

    /// Revalidate the originally announced entities after responses. Preserve
    /// role names and relative order. A group that fails its constraint is lost.
    pub fn revalidate(
        &self,
        mut prepared: PreparedTrigger,
        host: &impl ExprHost,
        fizzle: FizzlePolicy,
    ) -> Result<Option<PreparedTrigger>, TriggerError> {
        let capture = &prepared.capture;
        if !capture.has_declaration() {
            return Ok(Some(prepared));
        }
        let spec = self.declaration(capture)?;
        let invalid_field = !self.declared_field_valid(&prepared, host)?;
        let inputs = announcement_bindings(spec, capture, prepared.declared_field);
        let view = SnapshotView {
            pack: self.pack,
            host,
            data: capture.lki(),
            subject_traits: None,
            subject_buff: None,
        };
        let context = EvalContext {
            targets: &prepared.targets,
            ..context(self.pack, spec, &view, capture.origin, &inputs)
        };
        let had_targets = prepared.targets.values().any(|targets| !targets.is_empty());
        let mut surviving = TargetBindings::new();
        for group in &spec.targets {
            let mut members = Vec::new();
            for &entity in prepared
                .targets
                .get(&group.bind.index)
                .into_iter()
                .flatten()
            {
                if invalid_field
                    || !host.is_live(entity)
                    || prepared
                        .declared_field
                        .is_some_and(|field| host.entity_zone(entity) != Some(field.zone))
                    || prepared
                        .locked_locations
                        .iter()
                        .any(|&(role, locked, zone)| {
                            role == group.bind.index
                                && locked == entity
                                && host.entity_zone(entity) != Some(zone)
                        })
                {
                    continue;
                }
                match group.matches_resolution(&context, entity) {
                    Ok(true) => members.push(entity),
                    Ok(false) => {}
                    Err(EvalError::Unavailable("entity zone"))
                        if !view.is_live(capture.origin.source) => {}
                    Err(error) => return Err(error.into()),
                }
            }
            if let Some(constraint) = group.group_constraint
                && !members.is_empty()
                && !context.group(constraint.index, &members)?
            {
                members.clear();
            }
            surviving.insert(group.bind.index, members);
        }
        // Quick Draw's entire effect is attachment to its one declared host.
        let needs_host = (spec.id.value == "rules-quick-draw"
            || spec.keyword.is_some_and(|key| key.name == "Quick-Draw"))
            && matches!(spec.targets.as_slice(), [target] if target.count == [1, 1] && target.bind.value == "host");
        if had_targets
            && surviving.values().all(Vec::is_empty)
            && (needs_host || fizzle == FizzlePolicy::LoseItemIfAllTargetsFail)
        {
            return Ok(None);
        }
        prepared.targets = surviving;
        Ok(Some(prepared))
    }

    fn specs(&self, card: CardDefId) -> &[TriggerSpecRef<'p>] {
        self.cards.get(card.0 as usize).map_or(&[], Vec::as_slice)
    }
}

pub(crate) fn matches_event_filter(
    world: &WorldState,
    filter: &EventFilterRef<'_>,
    context: &EvalContext<'_, '_, impl ExprHost>,
    event: &Event<Committed<'_>>,
    subject_already_checked: bool,
) -> Result<bool, TriggerError> {
    if u32::from(event.kind.0) != filter.event.id
        || (filter.require_last_timing && event.timing != TimingFlag::Last)
    {
        return Ok(false);
    }
    let payload = &event.payload;
    if let Some(player) = filter.player
        && event.actor != Some(context.player(player.index)?)
    {
        return Ok(false);
    }
    for (expected, actual) in [(filter.from, payload.from), (filter.to, payload.to)] {
        if let Some(expected) = expected
            && actual != Some(context.zone(expected.index)?)
        {
            return Ok(false);
        }
    }
    if let Some(completed) = &filter.completed_play {
        let Some(played) = payload.completed else {
            return Ok(false);
        };
        if let (Some(expected), Some(route)) = (completed.card_type, played.route_card_type)
            && expected.id != route
        {
            return Ok(false);
        }
        if !completed.matches_with_facts(
            context.pack,
            world,
            context.source,
            &played.play,
            played.placement,
            played.facts,
        )? {
            return Ok(false);
        }
    }
    // CR 350.1、707–710。先匹配打出类型，只有单位才可按当前战力判断是否为强力单位。
    if !subject_already_checked && let Some(predicate) = filter.subject {
        let Some(subject) = payload.subject else {
            return Ok(false);
        };
        if !context.filter(predicate.index, subject.object)? {
            return Ok(false);
        }
    }
    Ok(filter
        .condition
        .map(|condition| context.bool(condition.index))
        .transpose()?
        .unwrap_or(true))
}

fn record(
    spec: &TriggerSpecRef<'_>,
    event: &Event<Committed<'_>>,
    donor: EntityRef,
    origin: Origin,
    chooser: SeatId,
    captures: Vec<VmValue>,
    last_known: Option<LkiSnapshot>,
) -> CapturedTrigger {
    CapturedTrigger {
        event: event.kind,
        text_instance: 0,
        modal_wave: (spec.capture == TriggerCapture::Modal).then_some(0),
        extra_disarm: 0,
        event_group: Vec::new(),
        donor,
        donor_definition: spec.card,
        origin,
        chooser,
        slot: spec.slot_index,
        captures,
        last_known: last_known.map(Box::new),
        scheduled_selection: None,
        optional: spec.optional,
        usage: spec.usage_limit,
        payment_required: spec.finalization_cost.is_some(),
        ordinal: 1,
        total: 1,
        placement_event: event
            .payload
            .completed
            .map(|receipt| PlacementEvent::Play(receipt.play.object)),
        completed_zone_lock: None,
        body: CaptureBody::Archived,
    }
}

fn dispatches(spec: &TriggerSpecRef<'_>, event: &Event<Committed<'_>>) -> bool {
    u32::from(event.kind.0) == spec.event.event.id
        && (!spec.event.require_last_timing || event.timing == TimingFlag::Last)
}

fn active_source(host: &impl ExprHost, spec: &TriggerSpecRef<'_>, donor: EntityRef) -> bool {
    spec.active_zones.is_empty()
        || host
            .entity_zone(donor)
            .and_then(|zone| host.zone_kind(zone))
            .is_some_and(|kind| spec.active_zones.iter().any(|zone| zone.id == kind))
}

fn bindings(spec: &TriggerSpecRef<'_>, captures: &[VmValue]) -> Bindings {
    if let Some(names) = spec.pair_bindings() {
        return names.into_iter().zip(captures.iter().cloned()).collect();
    }
    spec.capture_binding()
        .zip(captures.first().cloned())
        .into_iter()
        .collect()
}

fn announcement_bindings(
    spec: &TriggerSpecRef<'_>,
    capture: &CapturedTrigger,
    field: Option<DeclaredField>,
) -> Bindings {
    let mut inputs = bindings(spec, &capture.captures);
    if let Some((declaration, field)) = spec.zone_target.as_ref().zip(field) {
        inputs.insert(declaration.bind.index, VmValue::Zone(field.zone));
    }
    inputs
}

fn context<'a, 'p, H: ExprHost>(
    pack: &'p ArchivedGamePack,
    spec: &TriggerSpecRef<'p>,
    host: &'a H,
    origin: Origin,
    inputs: &'a Bindings,
) -> EvalContext<'a, 'p, H> {
    EvalContext {
        program: spec.program(),
        pack,
        host,
        registers: &EMPTY_BINDINGS,
        inputs,
        targets: &EMPTY_TARGETS,
        actor: origin.actor,
        source: origin.source,
    }
}

static EMPTY_BINDINGS: Bindings = Bindings::new();
static EMPTY_TARGETS: TargetBindings = TargetBindings::new();

fn choose(
    spec: &TriggerSpecRef<'_>,
    ctx: &EvalContext<'_, '_, impl ExprHost>,
) -> Result<SeatId, EvalError> {
    Ok(spec
        .chooser
        .map(|chooser| ctx.player(chooser.index))
        .transpose()?
        .unwrap_or(ctx.actor))
}

fn condition_matches(
    spec: &TriggerSpecRef<'_>,
    ctx: &EvalContext<'_, '_, impl ExprHost>,
) -> Result<bool, EvalError> {
    Ok(spec
        .condition
        .map(|condition| ctx.bool(condition.index))
        .transpose()?
        .unwrap_or(true))
}

pub(crate) struct SnapshotView<'a, H> {
    pack: &'a ArchivedGamePack,
    host: &'a H,
    data: &'a [LkiSnapshot],
    subject_traits: Option<(EntityRef, u128, bool)>,
    subject_buff: Option<(EntityRef, u32, i32)>,
}

impl<'a, H> SnapshotView<'a, H> {
    pub(crate) fn for_event(
        pack: &'a ArchivedGamePack,
        host: &'a H,
        event: &'a Event<Committed<'_>>,
        casualty: Option<UnitBeforeCombatEvent>,
        buff_counter: Option<u32>,
    ) -> Self {
        Self {
            pack,
            host,
            data: &event.lki,
            subject_traits: casualty.map(|before| (before.lki.entity, before.traits, before.token)),
            subject_buff: casualty
                .zip(buff_counter)
                .map(|(before, counter)| (before.lki.entity, counter, before.buffs)),
        }
    }

    fn get(&self, entity: EntityRef) -> Option<&LkiSnapshot> {
        self.data.iter().find(|snapshot| snapshot.entity == entity)
    }

    fn covered(&self, entity: EntityRef) -> bool {
        self.data
            .iter()
            .any(|snapshot| snapshot.entity.entity == entity.entity)
    }
}

impl<H: ExprHost> ExprHost for SnapshotView<'_, H> {
    fn entities(&self) -> Vec<EntityRef> {
        let mut entities = self.host.entities();
        entities.retain(|&entity| !self.covered(entity));
        entities.extend(self.data.iter().map(|snapshot| snapshot.entity));
        entities
    }

    fn is_live(&self, entity: EntityRef) -> bool {
        self.get(entity).is_some() || self.host.is_live(entity)
    }

    fn same_allocation(&self, candidate: EntityRef, earlier: EntityRef) -> bool {
        candidate == earlier && self.get(candidate).is_some()
            || self.host.same_allocation(candidate, earlier)
    }

    fn card_definition(&self, entity: EntityRef) -> Option<CardDefId> {
        self.get(entity)
            .map(|prior| {
                prior
                    .derived
                    .map_or(prior.state.definition, |derived| derived.definition)
            })
            .or_else(|| self.host.card_definition(entity))
    }

    fn entity_zone(&self, entity: EntityRef) -> Option<ZoneId> {
        self.get(entity)
            .map(|prior| prior.location.zone)
            .or_else(|| self.host.entity_zone(entity))
    }

    fn zone(&self, kind: u32, owner: Option<SeatId>) -> Option<ZoneId> {
        self.host.zone(kind, owner)
    }

    fn zone_kind(&self, zone: ZoneId) -> Option<u32> {
        self.host.zone_kind(zone)
    }

    fn associated_zone(&self, relation: u32, entity: EntityRef) -> Option<ZoneId> {
        self.host.associated_zone(relation, entity)
    }

    fn orientation(&self, entity: EntityRef) -> Option<Orientation> {
        self.get(entity).map_or_else(
            || self.host.orientation(entity),
            |prior| match prior.state.orientation {
                crate::setup::READY => Some(Orientation::Ready),
                crate::turn::EXHAUSTED => Some(Orientation::Exhausted),
                crate::hidden::FACE_DOWN => Some(Orientation::FaceDown),
                crate::hidden::FACE_UP => Some(Orientation::FaceUp),
                _ => None,
            },
        )
    }

    fn zone_members(&self, zone: ZoneId) -> Option<Vec<EntityRef>> {
        let mut members = self.host.zone_members(zone)?;
        members.retain(|&entity| !self.covered(entity));
        let mut previous: Vec<_> = self
            .data
            .iter()
            .filter(|item| item.location.zone == zone)
            .collect();
        previous.sort_by_key(|item| item.location.slot);
        for item in previous {
            members.insert(
                usize::from(item.location.slot).min(members.len()),
                item.entity,
            );
        }
        Some(members)
    }

    fn owner(&self, entity: EntityRef) -> Option<SeatId> {
        self.get(entity)
            .map(|prior| prior.state.owner)
            .or_else(|| self.host.owner(entity))
    }

    fn controller(&self, entity: EntityRef) -> Option<SeatId> {
        self.get(entity)
            .map(|prior| {
                prior
                    .derived
                    .map_or(prior.state.controller, |derived| derived.controller)
            })
            .or_else(|| self.host.controller(entity))
    }

    fn controlled_by(&self, entity: EntityRef, player: SeatId) -> Option<bool> {
        if self.get(entity).is_some() {
            return self
                .controller(entity)
                .map(|controller| controller == player);
        }
        self.host.controlled_by(entity, player)
    }

    fn opponent(&self, player: SeatId) -> Option<SeatId> {
        self.host.opponent(player)
    }

    fn active_player(&self) -> Option<SeatId> {
        self.host.active_player()
    }

    fn moved_this_turn(&self, entity: EntityRef) -> Option<bool> {
        self.host.moved_this_turn(entity)
    }

    fn derived_stat(&self, entity: EntityRef, stat: u32) -> Option<i32> {
        self.get(entity)
            .and_then(|prior| prior.derived?.stats.get(stat as usize).copied())
            .or_else(|| self.host.derived_stat(entity, stat))
    }

    fn counter(&self, entity: EntityRef, counter: u32) -> Option<i32> {
        if let Some((subject, buff, amount)) = self.subject_buff
            && subject == entity
            && buff == counter
        {
            return Some(amount);
        }
        match self.get(entity) {
            Some(snapshot) => self.host.counter_at_snapshot(snapshot, counter),
            None => self.host.counter(entity, counter),
        }
    }

    fn resource_amount(&self, player: SeatId, resource: u32) -> Option<u32> {
        self.host.resource_amount(player, resource)
    }

    fn entity_event_this_turn(&self, entity: EntityRef, event: u32) -> Option<bool> {
        self.host.entity_event_this_turn(entity, event)
    }

    fn player_metric(&self, player: SeatId, metric: u32) -> Option<i32> {
        self.host.player_metric(player, metric)
    }

    fn has_player_history(
        &self,
        player: SeatId,
        history: u32,
        excluding: EntityRef,
    ) -> Option<bool> {
        self.host.has_player_history(player, history, excluding)
    }

    fn has_card_type(&self, entity: EntityRef, card_type: u32) -> Option<bool> {
        self.get(entity)
            .and_then(|prior| match prior.derived {
                Some(derived) => Some(derived.types & (1u128.checked_shl(card_type)?) != 0),
                None => self
                    .pack
                    .cards
                    .get(prior.state.definition.0 as usize)
                    .map(|card| crate::has_type(card, card_type)),
            })
            .or_else(|| self.host.has_card_type(entity, card_type))
    }

    fn is_token(&self, entity: EntityRef) -> Option<bool> {
        match self.subject_traits {
            Some((subject, _, token)) if entity == subject => Some(token),
            _ => self.host.is_token(entity),
        }
    }

    fn has_trait(&self, entity: EntityRef, trait_id: u32) -> Option<bool> {
        match self.subject_traits {
            Some((subject, traits, _)) if entity == subject => {
                Some(traits & (1_u128.checked_shl(trait_id)?) != 0)
            }
            _ => self.host.has_trait(entity, trait_id),
        }
    }

    fn has_keyword(&self, entity: EntityRef, keyword: u32) -> Option<bool> {
        self.get(entity)
            .and_then(|prior| {
                let keyword = u8::try_from(keyword).ok()?;
                Some(
                    prior
                        .derived
                        .map_or(prior.state.keywords, |derived| derived.keywords)
                        .contains(keyword),
                )
            })
            .or_else(|| self.host.has_keyword(entity, keyword))
    }

    fn related(&self, relation: u32, from: EntityRef, to: EntityRef) -> Option<bool> {
        self.host.related(relation, from, to)
    }
}
