//! Checked trigger declarations and independent invocations captured from committed event LKI.

use std::fmt;

use tcg_core::{
    EntityRef, SeatId, ZoneId,
    events::{Event, LkiSnapshot, TimingFlag},
    usage::UsageLimit,
};
use tcg_pack::{ArchivedSlotKind, ArchivedSlotStatus, CardDefId, symbol_tag};

use super::{
    CostBundleRef, EventFilterRef, ExprKind, ExprRef, PlaySpecError, Reader, SymbolRef,
    TargetSpecRef, TextRef,
};
use crate::{
    ArchivedGamePack, RuleProgram,
    eval::{EvalContext, EvalError, ExprHost},
    is_resolve_tag,
    usage_spec::{UsageSpecError, read_usage_rule},
    vm::{Origin, VmValue},
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TriggerSpecError {
    InvalidSlot(u32),
    Declaration(PlaySpecError),
    Usage(UsageSpecError),
    InvalidSourceLki,
    UnknownSourceZone(ZoneId),
    InstanceOverflow,
}

impl From<PlaySpecError> for TriggerSpecError {
    fn from(error: PlaySpecError) -> Self {
        Self::Declaration(error)
    }
}

impl From<UsageSpecError> for TriggerSpecError {
    fn from(error: UsageSpecError) -> Self {
        Self::Usage(error)
    }
}

impl fmt::Display for TriggerSpecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSlot(slot) => {
                write!(f, "slot {slot} is not an executable effect of this card")
            }
            Self::Declaration(error) => error.fmt(f),
            Self::Usage(error) => error.fmt(f),
            Self::InvalidSourceLki => {
                f.write_str("ambiguous or inconsistent last-known trigger source")
            }
            Self::UnknownSourceZone(zone) => {
                write!(f, "unknown last-known trigger source zone {zone:?}")
            }
            Self::InstanceOverflow => f.write_str("trigger instance count exceeds u16"),
        }
    }
}

impl std::error::Error for TriggerSpecError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Declaration(error) => Some(error),
            Self::Usage(error) => Some(error),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TriggerCapture {
    Current,
    Modal,
    SourceLastKnown,
    SourceLastKnownOrigin,
    EventOrigin,
    EventDestination,
    EventAmount,
    EventRoute,
    EventSubject,
    EventDestinationSubject,
    EventActor,
    EventActorSubject,
    SubjectAsSource,
    SubjectAsSourceWithDonor,
}

pub(crate) fn event_pair_bindings(pack: &ArchivedGamePack, names: [&str; 2]) -> Option<[u32; 2]> {
    let id = |name| {
        pack.strings
            .iter()
            .position(|text| text.as_str() == name)?
            .try_into()
            .ok()
    };
    Some([id(names[0])?, id(names[1])?])
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PlayerTargetSpecRef<'a> {
    Opponent { bind: TextRef<'a> },
    AnyPlayer { bind: TextRef<'a> },
}

impl<'a> PlayerTargetSpecRef<'a> {
    pub fn bind(self) -> TextRef<'a> {
        match self {
            Self::Opponent { bind } | Self::AnyPlayer { bind } => bind,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CompletedPlayZoneLockRef<'a> {
    pub origin_kind: SymbolRef<'a>,
    pub require_live_source: bool,
    pub source_card_type: Option<SymbolRef<'a>>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TriggerZoneTargetSpecRef<'a> {
    pub bind: TextRef<'a>,
    pub zone_kind: SymbolRef<'a>,
    pub target: TextRef<'a>,
    pub completed_play_lock: Option<CompletedPlayZoneLockRef<'a>>,
}

#[derive(Clone)]
pub struct TriggerSpecRef<'a> {
    pub card: CardDefId,
    pub slot_index: u32,
    pub id: TextRef<'a>,
    pub active_zones: Vec<SymbolRef<'a>>,
    pub event: EventFilterRef<'a>,
    pub capture: TriggerCapture,
    pub keyword: Option<SymbolRef<'a>>,
    pub optional: bool,
    pub chooser: Option<ExprRef>,
    /// The host quotes these costs before offering payment and commits them
    /// before the trigger enters the queue. Passing priority cannot occur between them.
    pub finalization_cost: Option<CostBundleRef<'a>>,
    pub player_target: Option<PlayerTargetSpecRef<'a>>,
    pub zone_target: Option<TriggerZoneTargetSpecRef<'a>>,
    pub targets: Vec<TargetSpecRef<'a>>,
    pub condition: Option<ExprRef>,
    pub usage_limit: Option<UsageLimit>,
    pub usage_on_capture: bool,
    pub body: Vec<u32>,
    capture_binding: Option<u32>,
    pair_bindings: Option<[u32; 2]>,
    program: RuleProgram<'a>,
}

impl fmt::Debug for TriggerSpecRef<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TriggerSpecRef")
            .field("card", &self.card)
            .field("slot_index", &self.slot_index)
            .field("id", &self.id)
            .field("capture", &self.capture)
            .field("keyword", &self.keyword)
            .finish_non_exhaustive()
    }
}

impl TriggerCapture {
    pub const fn uses_last_known(self) -> bool {
        matches!(self, Self::SourceLastKnown | Self::SourceLastKnownOrigin)
    }

    pub const fn uses_subject_source(self) -> bool {
        matches!(self, Self::SubjectAsSource | Self::SubjectAsSourceWithDonor)
    }

    pub const fn uses_event_actor(self) -> bool {
        matches!(self, Self::EventActor | Self::EventActorSubject)
    }
}

impl<'a> TriggerSpecRef<'a> {
    pub fn program(&self) -> RuleProgram<'a> {
        self.program
    }

    /// After the other event predicates match, bind the origin from the
    /// committed payload. The new invocation keeps this input across responses.
    pub fn capture_event_origin<E>(
        &self,
        event: &Event<E>,
        origin: impl FnOnce(&E) -> Option<ZoneId>,
    ) -> Option<VmValue> {
        self.capture_event_zone(TriggerCapture::EventOrigin, event, origin)
    }

    pub fn capture_event_destination<E>(
        &self,
        event: &Event<E>,
        destination: impl FnOnce(&E) -> Option<ZoneId>,
    ) -> Option<VmValue> {
        self.capture_event_zone(TriggerCapture::EventDestination, event, destination)
    }

    /// Check the active donor and project the committed subject into the origin.
    /// Pass the subject's controller from the event boundary. The context's
    /// source is still the donor when evaluating the subject filter.
    pub fn capture_subject_origin<E, H: ExprHost + ?Sized>(
        &self,
        donor: &EvalContext<'_, 'a, H>,
        event: &Event<E>,
        subject: impl FnOnce(&E) -> Option<(EntityRef, SeatId)>,
    ) -> Result<Option<Origin>, EvalError> {
        if !self.capture.uses_subject_source() || !self.matches_dispatch(event) {
            return Ok(None);
        }
        let Some((source, actor)) = subject(&event.payload) else {
            return Ok(None);
        };
        let host = donor.host;
        if !host.is_live(donor.source)
            || host.card_definition(donor.source) != Some(self.card)
            || !self.active_zones.is_empty()
                && host
                    .entity_zone(donor.source)
                    .and_then(|zone| host.zone_kind(zone))
                    .is_none_or(|kind| !self.active_zones.iter().any(|zone| zone.id == kind))
        {
            return Ok(None);
        }
        let Some(filter) = self.event.subject else {
            return Ok(None);
        };
        let context = EvalContext {
            program: self.program,
            actor,
            ..*donor
        };
        if !context.filter(filter.index, source)? {
            return Ok(None);
        }
        Ok(Some(Origin {
            actor,
            source,
            chain_item: None,
        }))
    }

    /// The captured input is available during declaration and body evaluation.
    pub fn capture_binding(&self) -> Option<u32> {
        self.capture_binding
    }

    pub fn pair_bindings(&self) -> Option<[u32; 2]> {
        self.pair_bindings
    }

    pub fn capture_event_subject<E>(
        &self,
        event: &Event<E>,
        subject: impl FnOnce(&E) -> Option<EntityRef>,
    ) -> Option<VmValue> {
        if !matches!(
            self.capture,
            TriggerCapture::EventSubject | TriggerCapture::EventActorSubject
        ) || !self.matches_dispatch(event)
        {
            return None;
        }
        subject(&event.payload).map(VmValue::Entity)
    }

    fn capture_event_zone<E>(
        &self,
        capture: TriggerCapture,
        event: &Event<E>,
        zone: impl FnOnce(&E) -> Option<ZoneId>,
    ) -> Option<VmValue> {
        if self.capture != capture || !self.matches_dispatch(event) {
            return None;
        }
        zone(&event.payload).map(VmValue::Zone)
    }

    fn matches_dispatch<E>(&self, event: &Event<E>) -> bool {
        u32::from(event.kind.0) == self.event.event.id
            && (!self.event.require_last_timing || event.timing == TimingFlag::Last)
    }

    /// Use the committed event's dictionary ID and the source snapshot.
    /// The caller evaluates remaining event predicates against that snapshot and
    /// supplies any keyword repetitions sampled before the entire batch changed the board.
    pub fn capture_last_known<E>(
        &self,
        source: EntityRef,
        event: &Event<E>,
        zone_kind: impl FnOnce(ZoneId) -> Option<u32>,
        additional_instances: impl FnOnce(SymbolRef<'a>, &LkiSnapshot) -> u16,
    ) -> Result<Option<LastKnownTrigger>, TriggerSpecError> {
        if !self.capture.uses_last_known() || !self.matches_dispatch(event) {
            return Ok(None);
        }
        let mut matches = event.lki.iter().filter(|entry| entry.entity == source);
        let Some(snapshot) = matches.next() else {
            return Ok(None);
        };
        if matches.next().is_some()
            || snapshot.card_definition() != self.card
            || snapshot.state.incarnation != source.incarnation
        {
            return Err(TriggerSpecError::InvalidSourceLki);
        }
        if !self.active_zones.is_empty() {
            let zone = snapshot.location.zone;
            let kind = zone_kind(zone).ok_or(TriggerSpecError::UnknownSourceZone(zone))?;
            if !self.active_zones.iter().any(|zone| zone.id == kind) {
                return Ok(None);
            }
        }
        let extra = self
            .keyword
            .map_or(0, |keyword| additional_instances(keyword, snapshot));
        let total = 1_u16
            .checked_add(extra)
            .ok_or(TriggerSpecError::InstanceOverflow)?;
        Ok(Some(LastKnownTrigger {
            source: *snapshot,
            body_slot: self.slot_index,
            total,
        }))
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LastKnownTrigger {
    pub source: LkiSnapshot,
    pub body_slot: u32,
    total: u16,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TriggerInstance {
    pub origin: Origin,
    pub body_slot: u32,
    pub ordinal: u16,
    pub total: u16,
}

impl LastKnownTrigger {
    /// Each element is a separate chain placement and resolution frame.
    pub fn instances(self) -> impl Iterator<Item = TriggerInstance> {
        (1..=self.total).map(move |ordinal| TriggerInstance {
            origin: Origin {
                actor: self.source.state.controller,
                source: self.source.entity,
                chain_item: None,
            },
            body_slot: self.body_slot,
            ordinal,
            total: self.total,
        })
    }
}

/// Read a trigger owned by the card. Other executable effect kinds return `None`.
pub fn read_trigger_spec(
    pack: &ArchivedGamePack,
    card: CardDefId,
    slot_index: u32,
) -> Result<Option<TriggerSpecRef<'_>>, TriggerSpecError> {
    let definition = pack
        .cards
        .get(card.0 as usize)
        .ok_or(PlaySpecError::UnknownCard(card))?;
    let start = definition.slots.start.to_native();
    let end = start
        .checked_add(definition.slots.len.to_native())
        .filter(|&end| end as usize <= pack.bytecode.slots.len())
        .ok_or(TriggerSpecError::InvalidSlot(slot_index))?;
    if !(start..end).contains(&slot_index) {
        return Err(TriggerSpecError::InvalidSlot(slot_index));
    }
    let program = RuleProgram::new(pack, slot_index).map_err(PlaySpecError::from)?;
    let slot = program.slot();
    if !matches!(slot.kind, ArchivedSlotKind::Effect)
        || !matches!(slot.status, ArchivedSlotStatus::Executable)
    {
        return Err(TriggerSpecError::InvalidSlot(slot_index));
    }
    let root = program
        .root()
        .ok_or(TriggerSpecError::InvalidSlot(slot_index))?;
    let tag = root.tag.to_native();
    if is_resolve_tag(tag) || tag == symbol_tag("activated") {
        return Ok(None);
    }
    let reader = Reader { pack, program };
    let fields = reader.fields(root)?.expect_tag("triggered")?.shape(&[
        "id",
        "active_zones",
        "event",
        "capture",
        "keyword",
        "optional",
        "chooser",
        "finalization_cost",
        "player_target",
        "zone_target",
        "targets",
        "condition",
        "usage_limit",
        "body",
    ])?;
    let (capture, capture_binding) = match fields.text("capture") {
        Ok(value) if value.value == "source_last_known" => (TriggerCapture::SourceLastKnown, None),
        Ok(value) if value.value == "source_last_known_origin" => {
            (TriggerCapture::SourceLastKnownOrigin, Some(value.index))
        }
        Ok(value) if value.value == "event_origin" => {
            (TriggerCapture::EventOrigin, Some(value.index))
        }
        Ok(value) if value.value == "event_destination" => {
            (TriggerCapture::EventDestination, Some(value.index))
        }
        Ok(value) if value.value == "event_amount" => {
            (TriggerCapture::EventAmount, Some(value.index))
        }
        Ok(value) if value.value == "event_route" => (TriggerCapture::EventRoute, None),
        Ok(value) if value.value == "event_subject" => {
            (TriggerCapture::EventSubject, Some(value.index))
        }
        Ok(value) if value.value == "event_destination_subject" => {
            (TriggerCapture::EventDestinationSubject, None)
        }
        Ok(value) if value.value == "event_actor" => (TriggerCapture::EventActor, None),
        Ok(value) if value.value == "event_actor_subject" => {
            (TriggerCapture::EventActorSubject, Some(value.index))
        }
        Ok(value) if value.value == "subject_as_source" => (TriggerCapture::SubjectAsSource, None),
        Ok(value) if value.value == "subject_as_source_with_donor" => {
            (TriggerCapture::SubjectAsSourceWithDonor, Some(value.index))
        }
        Ok(value) if value.value == "current" => (TriggerCapture::Current, None),
        Ok(value) if value.value == "modal" => (TriggerCapture::Modal, None),
        Err(PlaySpecError::MissingField("capture")) => (TriggerCapture::Current, None),
        Ok(_) => return Err(PlaySpecError::InvalidField("capture").into()),
        Err(error) => return Err(error.into()),
    };
    let pair_bindings = match capture {
        TriggerCapture::EventRoute => Some(["event_origin", "event_destination"]),
        TriggerCapture::EventDestinationSubject => Some(["event_subject", "event_destination"]),
        _ => None,
    }
    .map(|names| event_pair_bindings(pack, names).ok_or(PlaySpecError::InvalidField("capture")))
    .transpose()?;
    let shadows_capture = |binding| {
        Some(binding) == capture_binding
            || pair_bindings.is_some_and(|pair| pair.contains(&binding))
    };
    let keyword = match fields.optional("keyword", |value| reader.symbol(value, "keyword")) {
        Ok(keyword) => keyword,
        Err(PlaySpecError::MissingField("keyword")) => None,
        Err(error) => return Err(error.into()),
    };
    let event = reader.event(fields.value("event")?)?;
    if capture.uses_subject_source() && event.subject.is_none() {
        return Err(PlaySpecError::InvalidField("event.subject").into());
    }
    let player_target = read_player_target(pack, program)?;
    if player_target.is_some_and(|player| shadows_capture(player.bind().index)) {
        return Err(PlaySpecError::InvalidField("player_target.bind").into());
    }
    let zone_target = read_trigger_zone_target(pack, program)?;
    let targets = fields.targets()?;
    if zone_target.is_some_and(|selection| {
        shadows_capture(selection.bind.index)
            || player_target.is_some_and(|player| selection.bind.index == player.bind().index)
            || targets.iter().any(|target| target.bind == selection.bind)
            || !targets
                .iter()
                .any(|target| target.bind == selection.target && target.count == [1, 1])
            || (selection.completed_play_lock.is_some() && event.completed_play.is_none())
    }) {
        return Err(PlaySpecError::InvalidField("zone_target").into());
    }
    let usage = read_usage_rule(pack, slot_index)?;
    let usage_on_capture = usage.as_ref().is_some_and(|rule| rule.on_capture);
    if usage_on_capture && (capture.uses_last_known() || capture.uses_subject_source()) {
        return Err(PlaySpecError::InvalidField("usage_limit").into());
    }
    Ok(Some(TriggerSpecRef {
        card,
        slot_index,
        id: fields.text("id")?,
        active_zones: fields.list("active_zones", |value| reader.symbol(value, "zone"))?,
        event,
        capture,
        capture_binding,
        pair_bindings,
        keyword,
        optional: fields.boolean("optional")?,
        chooser: fields.optional_expr("chooser", ExprKind::Player)?,
        finalization_cost: fields.optional_extension("finalization_cost", |value| {
            reader.cost(value, "finalization_cost")
        })?,
        player_target,
        zone_target,
        targets,
        condition: fields.optional_expr("condition", ExprKind::Boolean)?,
        usage_limit: usage.map(|rule| rule.limit),
        usage_on_capture,
        body: fields.body()?,
        program,
    }))
}

pub fn read_player_target<'a>(
    pack: &'a ArchivedGamePack,
    program: RuleProgram<'a>,
) -> Result<Option<PlayerTargetSpecRef<'a>>, PlaySpecError> {
    let Some(root) = program.root().filter(|root| {
        let tag = root.tag.to_native();
        tag == symbol_tag("triggered") || is_resolve_tag(tag)
    }) else {
        return Ok(None);
    };
    let reader = Reader { pack, program };
    reader
        .fields(root)?
        .optional_extension("player_target", |value| {
            let fields = reader.node(value, "player_target")?.shape(&["bind"])?;
            let bind = fields.text("bind")?;
            if root.tag.to_native() == symbol_tag("triggered")
                && fields.tag == symbol_tag("any_player")
            {
                Ok(PlayerTargetSpecRef::AnyPlayer { bind })
            } else {
                fields.expect_tag("opponent")?;
                Ok(PlayerTargetSpecRef::Opponent { bind })
            }
        })
}

pub(crate) fn read_trigger_zone_target<'a>(
    pack: &'a ArchivedGamePack,
    program: RuleProgram<'a>,
) -> Result<Option<TriggerZoneTargetSpecRef<'a>>, PlaySpecError> {
    let Some(root) = program
        .root()
        .filter(|root| root.tag.to_native() == symbol_tag("triggered"))
    else {
        return Ok(None);
    };
    let reader = Reader { pack, program };
    reader
        .fields(root)?
        .optional_extension("zone_target", |value| {
            let fields = reader.node(value, "zone_target")?.shape(&[
                "bind",
                "zone_kind",
                "target",
                "completed_play_lock",
            ])?;
            let completed_play_lock =
                fields.optional_extension("completed_play_lock", |value| {
                    let lock = reader.node(value, "completed_play_lock")?.shape(&[
                        "origin_kind",
                        "require_live_source",
                        "source_card_type",
                    ])?;
                    let require_live_source = lock.boolean("require_live_source")?;
                    let source_type = lock.optional_extension("source_card_type", |value| {
                        reader.symbol(value, "card_type")
                    })?;
                    if source_type.is_some() && !require_live_source {
                        return Err(PlaySpecError::InvalidField("completed_play_lock"));
                    }
                    Ok(CompletedPlayZoneLockRef {
                        origin_kind: lock.symbol("origin_kind", "zone")?,
                        require_live_source,
                        source_card_type: source_type,
                    })
                })?;
            Ok(TriggerZoneTargetSpecRef {
                bind: fields.text("bind")?,
                zone_kind: fields.symbol("zone_kind", "zone")?,
                target: fields.text("target")?,
                completed_play_lock,
            })
        })
}
