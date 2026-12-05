use tcg_core::CardDefId;
use tcg_ir::{
    replacement_spec::{IntentSubject, ReplacementSpecRef, TurnReplacement, read_replacement_spec},
    vm::Origin,
};
use tcg_pack::{ArchivedSlotKind, ArchivedSlotStatus, game_pack::Opcode};

use super::*;
use crate::turn::EXHAUSTED;

const HOURGLASS: &str = "riftbound:zhonya-s-hourglass";
const SMITE: &str = "riftbound:smite";

#[derive(Clone, Copy, Debug)]
pub enum DeathBatch<'a> {
    /// One explicit VM Destroy, before the caller supplies its VM outcome.
    Destroy {
        actor: SeatId,
        source: Option<EntityRef>,
        cards: &'a [EntityRef],
    },
    /// One lethal wave. The host rechecks Cleanup after this wave commits.
    Cleanup { actor: SeatId },
}

#[derive(Clone, Copy, Debug)]
pub struct DeathTurn<'a> {
    pub active: SeatId,
    pub turn: u64,
    pub registrations: &'a [TurnReplacement],
    /// Board entries in their actual interceptor registration order. Required
    /// if more than one live Hourglass can protect the same casualty.
    pub hourglass_order: &'a [EntityRef],
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReplacementKind {
    Hourglass,
    Banish,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DeathChoice {
    pub kind: ReplacementKind,
    pub target: EntityRef,
    pub source: EntityRef,
    pub source_card: CardDefId,
    source_controller: SeatId,
    registration: Option<TurnReplacement>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum DeathOrigin {
    Destroy {
        actor: SeatId,
        source: Option<EntityRef>,
        cards: Vec<EntityRef>,
    },
    Cleanup {
        actor: SeatId,
    },
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PendingDeaths {
    origin: DeathOrigin,
    turn: u64,
    active: SeatId,
    drafts: Vec<DepartureDraft>,
    chosen: Vec<DeathChoice>,
    chooser: SeatId,
    options: Vec<DeathChoice>,
}

impl PendingDeaths {
    pub const fn chooser(&self) -> SeatId {
        self.chooser
    }

    /// The chooser must select one of these pairs. V136's two mechanisms in
    /// this reducer are mandatory, so the ballot has no skip option.
    pub fn options_for(&self, viewer: SeatId) -> &[DeathChoice] {
        if viewer == self.chooser {
            &self.options
        } else {
            &[]
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DeathProgress {
    Awaiting(PendingDeaths),
    Applied(DeathReceipt),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AppliedDeathReplacement {
    pub choice: DeathChoice,
    pub before: UnitBeforeCombatEvent,
    pub destination: ZoneId,
    pub arrived: Option<EntityRef>,
    /// Hourglass rule order after DeathReplaced is Gear death, exhaustion
    /// when orientation changes, and recall when the Unit changes zones.
    pub gear_death: Option<BoardDeparture>,
    pub exhausted: bool,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DeathReceipt {
    pub original: BoardEffectReceipt,
    /// Replacements in active-player-first execution order.
    pub replacements: Vec<AppliedDeathReplacement>,
    /// Remove these turn registrations once the receipt is committed.
    pub consumed_registrations: Vec<TurnReplacement>,
}

impl DeathReceipt {
    /// A consumed Gear is a separate death. Hidden Blade counts only the
    /// original target killed by its own instruction.
    pub fn vm_outcome(&self) -> VmOutcome {
        let mut outcome = self.original.vm_outcome();
        if outcome.actual_count == 0 && !self.replacements.is_empty() {
            outcome.status = OutcomeStatus::Replaced;
        }
        outcome
    }
}

impl BattlefieldEffects<'_> {
    /// Discover the exact signed replacements and commit only once every
    /// required selection is known. The supplied policy administers other
    /// mechanics and the ordinary destinations.
    pub fn begin_deaths(
        &self,
        state: &mut CombatState<'_, '_>,
        batch: DeathBatch<'_>,
        turn: DeathTurn<'_>,
        policy: &impl BattlefieldPolicy,
    ) -> Result<DeathProgress, BattlefieldEffectError> {
        self.board.check_seat(state.world, turn.active)?;
        let origin = match batch {
            DeathBatch::Destroy {
                actor,
                source,
                cards,
            } => DeathOrigin::Destroy {
                actor,
                source,
                cards: cards.into(),
            },
            DeathBatch::Cleanup { actor } => DeathOrigin::Cleanup { actor },
        };
        let drafts = self.death_drafts(state, &origin, policy)?;
        let pending = PendingDeaths {
            origin,
            turn: turn.turn,
            active: turn.active,
            drafts,
            chosen: Vec::new(),
            chooser: turn.active,
            options: Vec::new(),
        };
        self.advance_deaths(state, turn, policy, pending)
    }

    pub fn resume_deaths(
        &self,
        state: &mut CombatState<'_, '_>,
        turn: DeathTurn<'_>,
        policy: &impl BattlefieldPolicy,
        pending: &PendingDeaths,
        seat: SeatId,
        choice: DeathChoice,
    ) -> Result<DeathProgress, BattlefieldEffectError> {
        if !pending.options_for(seat).contains(&choice) {
            return Err(BattlefieldEffectError::InvalidDeathChoice);
        }
        if (turn.active, turn.turn) != (pending.active, pending.turn)
            || self.death_drafts(state, &pending.origin, policy)? != pending.drafts
        {
            return Err(BattlefieldEffectError::StaleDeathChoice);
        }

        let candidates = self.replacement_candidates(state, turn, pending)?;
        if pending.chosen.iter().any(|locked| {
            !candidates
                .iter()
                .any(|(_, available)| available.contains(locked))
        }) || next_options(turn.active, &candidates, &pending.chosen)
            != Some((pending.chooser, pending.options.clone()))
        {
            return Err(BattlefieldEffectError::StaleDeathChoice);
        }

        let mut next = pending.clone();
        next.chosen.push(choice);
        self.advance_deaths(state, turn, policy, next)
    }

    fn death_drafts(
        &self,
        state: &CombatState<'_, '_>,
        origin: &DeathOrigin,
        policy: &impl BattlefieldPolicy,
    ) -> Result<Vec<DepartureDraft>, BattlefieldEffectError> {
        match origin {
            DeathOrigin::Destroy { actor, cards, .. } => {
                self.board.check_seat(state.world, *actor)?;
                self.departure_drafts(state, *actor, cards, DepartureKind::Destroy)
            }
            DeathOrigin::Cleanup { actor } => self.lethal_drafts(state, *actor, policy),
        }
    }

    fn advance_deaths(
        &self,
        state: &mut CombatState<'_, '_>,
        turn: DeathTurn<'_>,
        policy: &impl BattlefieldPolicy,
        mut pending: PendingDeaths,
    ) -> Result<DeathProgress, BattlefieldEffectError> {
        let candidates = self.replacement_candidates(state, turn, &pending)?;
        while let Some((chooser, options)) = next_options(turn.active, &candidates, &pending.chosen)
        {
            if let [only] = options.as_slice() {
                pending.chosen.push(*only);
            } else {
                pending.chooser = chooser;
                pending.options = options;
                return Ok(DeathProgress::Awaiting(pending));
            }
        }
        let receipt = self.commit_deaths(state, turn, policy, pending)?;
        Ok(DeathProgress::Applied(receipt))
    }

    fn replacement_candidates(
        &self,
        state: &CombatState<'_, '_>,
        turn: DeathTurn<'_>,
        pending: &PendingDeaths,
    ) -> Result<Vec<(SeatId, Vec<DeathChoice>)>, BattlefieldEffectError> {
        if !pending
            .drafts
            .iter()
            .any(|draft| draft.kind == PermanentKind::Unit)
        {
            return Ok(Vec::new());
        }
        let destroy = pack_symbol(self.pack, "intent", "destroy")
            .and_then(|id| u16::try_from(id).ok())
            .map(IntentKind)
            .ok_or(BattlefieldEffectError::MissingSymbol("destroy"))?;
        let source = match pending.origin {
            DeathOrigin::Destroy { source, .. } => source,
            DeathOrigin::Cleanup { .. } => None,
        };
        let glass = self.hourglass_sources(state)?;
        pending
            .drafts
            .iter()
            .filter(|draft| draft.kind == PermanentKind::Unit)
            .map(|draft| {
                let target = draft.before.lki.entity;
                let subject = IntentSubject {
                    kind: destroy,
                    actor: Some(draft.actor),
                    object: Some(target),
                    source,
                    from: Some(draft.before.lki.location.zone),
                    to: Some(draft.destination),
                };
                let controller = draft.before.controller();
                let mut available = self.banish_choices(state, turn, target, subject)?;
                let mut hourglasses = self.hourglass_choices(state, &glass, target, subject)?;
                if hourglasses.len() > 1 {
                    let registration_order = |source| {
                        turn.hourglass_order
                            .iter()
                            .position(|&entry| entry == source)
                    };
                    if hourglasses
                        .iter()
                        .any(|option| registration_order(option.source).is_none())
                    {
                        return Err(BattlefieldEffectError::MissingHourglassOrder);
                    }
                    hourglasses.sort_by_key(|option| registration_order(option.source));
                }
                available.extend(hourglasses);
                Ok((controller, available))
            })
            .collect()
    }

    fn hourglass_sources(
        &self,
        state: &CombatState<'_, '_>,
    ) -> Result<Vec<(EntityRef, CardDefId, SeatId)>, BattlefieldEffectError> {
        let mut sources = Vec::new();
        for site in self.board_sites(state)? {
            for &id in state
                .world
                .members(site)
                .ok_or(CombatApplyError::StaleRoster)?
            {
                let source = state
                    .world
                    .bind_entity(id)
                    .ok_or(CombatApplyError::StaleRoster)?;
                if self.kind(state, source) != Some(PermanentKind::Gear) {
                    continue;
                }
                let entity = state
                    .world
                    .resolve_entity(source)
                    .ok_or(CombatApplyError::StaleRoster)?;
                let card = entity.definition;
                if self.card_is(card, HOURGLASS) {
                    let controller = state
                        .view()
                        .controller(source)
                        .ok_or(CombatApplyError::StaleRoster)?;
                    sources.push((source, card, controller));
                }
            }
        }
        Ok(sources)
    }

    fn hourglass_choices(
        &self,
        state: &CombatState<'_, '_>,
        sources: &[(EntityRef, CardDefId, SeatId)],
        target: EntityRef,
        subject: IntentSubject,
    ) -> Result<Vec<DeathChoice>, BattlefieldEffectError> {
        let mut choices = Vec::new();
        for &(source, card, controller) in sources {
            let Some(rule) = self.hourglass_rule(card)? else {
                continue;
            };
            let origin = Origin {
                source,
                actor: controller,
                chain_item: None,
            };
            let alternative = rule
                .qualify(&state.view(), origin, subject)
                .map_err(|_| BattlefieldEffectError::InvalidReplacement(HOURGLASS))?;
            if let Some(alternative) = alternative {
                if alternative.chooser != Some(controller) {
                    return Err(BattlefieldEffectError::InvalidReplacement(HOURGLASS));
                }
                choices.push(DeathChoice {
                    kind: ReplacementKind::Hourglass,
                    target,
                    source,
                    source_card: card,
                    source_controller: controller,
                    registration: None,
                });
            }
        }
        Ok(choices)
    }

    fn banish_choices(
        &self,
        state: &CombatState<'_, '_>,
        turn: DeathTurn<'_>,
        target: EntityRef,
        subject: IntentSubject,
    ) -> Result<Vec<DeathChoice>, BattlefieldEffectError> {
        let mut choices = Vec::new();
        for &entry in turn.registrations {
            let registration = entry.registration;
            if entry.turn != turn.turn
                || registration.subject != target
                || !self.card_is(registration.card, SMITE)
            {
                continue;
            }
            let rule = read_replacement_spec(self.pack, registration.card, registration.slot)
                .map_err(|_| BattlefieldEffectError::InvalidReplacement(SMITE))?;
            check_rule(&rule, SMITE, "redirect-destruction", true, SMITE_BODY)?;
            let alternative = entry
                .qualify(&rule, &state.view(), turn.turn, subject)
                .map_err(|_| BattlefieldEffectError::InvalidReplacement(SMITE))?;
            if let Some(alternative) = alternative {
                if alternative.chooser != state.view().controller(target) {
                    return Err(BattlefieldEffectError::InvalidReplacement(SMITE));
                }
                choices.push(DeathChoice {
                    kind: ReplacementKind::Banish,
                    target,
                    source: entry.origin.source,
                    source_card: registration.card,
                    source_controller: entry.origin.actor,
                    registration: Some(entry),
                });
            }
        }
        Ok(choices)
    }

    fn card_is(&self, card: CardDefId, key: &str) -> bool {
        self.pack.cards.get(card.0 as usize).is_some_and(|card| {
            self.pack.strings[card.card_id.to_native() as usize].as_str() == key
        })
    }

    fn hourglass_rule(
        &self,
        card: CardDefId,
    ) -> Result<Option<ReplacementSpecRef<'_>>, BattlefieldEffectError> {
        let slots = &self.pack.cards[card.0 as usize].slots;
        let start = slots.start.to_native();
        for slot in start..start + slots.len.to_native() {
            let archived = &self.pack.bytecode.slots[slot as usize];
            if matches!(archived.kind, ArchivedSlotKind::Replacement)
                && matches!(archived.status, ArchivedSlotStatus::Executable)
            {
                let rule = read_replacement_spec(self.pack, card, slot)
                    .map_err(|_| BattlefieldEffectError::InvalidReplacement(HOURGLASS))?;
                check_rule(&rule, HOURGLASS, "rules", false, HOURGLASS_BODY)?;
                return Ok(Some(rule));
            }
        }
        Ok(None)
    }

    fn commit_deaths(
        &self,
        state: &mut CombatState<'_, '_>,
        turn: DeathTurn<'_>,
        policy: &impl BattlefieldPolicy,
        mut pending: PendingDeaths,
    ) -> Result<DeathReceipt, BattlefieldEffectError> {
        pending
            .chosen
            .sort_by_key(|choice| choice.source_controller != turn.active);
        let chosen = pending
            .chosen
            .into_iter()
            .map(|choice| {
                let gear = if choice.kind == ReplacementKind::Hourglass {
                    Some(self.departure(
                        choice.source_controller,
                        DepartureKind::Destroy,
                        PermanentKind::Gear,
                        self.board.snapshot(state, choice.source)?,
                    )?)
                } else {
                    None
                };
                Ok((choice, gear))
            })
            .collect::<Result<Vec<_>, BattlefieldEffectError>>()?;
        let receipt: DeathReceipt =
            board_transaction(state, self.board.damage_counter(), true, |state, undo| {
                let mut replacements = Vec::new();
                let mut consumed_registrations = Vec::new();
                for (choice, gear) in chosen {
                    let before = pending
                        .drafts
                        .iter()
                        .find(|draft| draft.before.lki.entity == choice.target)
                        .ok_or(BattlefieldEffectError::StaleDeathChoice)?
                        .before;
                    let replaced = match gear {
                        Some(gear) => self.consume_hourglass(state, undo, choice, before, gear)?,
                        None => {
                            consumed_registrations.extend(
                                turn.registrations
                                    .iter()
                                    .copied()
                                    .filter(|entry| entry.registration.subject == choice.target),
                            );
                            self.banish_instead(state, undo, policy, choice, before)?
                        }
                    };
                    replacements.push(replaced);
                }
                pending.drafts.retain(|draft| {
                    !replacements.iter().any(|replacement| {
                        replacement.choice.target == draft.before.lki.entity
                            || replacement.gear_death.is_some_and(|gear| {
                                gear.draft.before.lki.entity == draft.before.lki.entity
                            })
                    })
                });
                let original = self.exit_batch(state, undo, pending.drafts, policy)?;
                Ok::<_, BattlefieldEffectError>(DeathReceipt {
                    original,
                    replacements,
                    consumed_registrations,
                })
            })?;
        if !receipt.original.departures.is_empty() || !receipt.replacements.is_empty() {
            state.facts.retain_live(state.world);
        }
        Ok(receipt)
    }

    fn consume_hourglass(
        &self,
        state: &mut CombatState<'_, '_>,
        undo: &mut Vec<(EntityRef, i32)>,
        choice: DeathChoice,
        before: UnitBeforeCombatEvent,
        gear: DepartureDraft,
    ) -> Result<AppliedDeathReplacement, BattlefieldEffectError> {
        let gear_death = self
            .exit_batch(state, undo, vec![gear], &OrdinaryBattlefieldEffects)?
            .departures
            .into_iter()
            .next()
            .ok_or(BattlefieldEffectError::StaleDeathChoice)?;
        self.board.write_damage(state, undo, before, 0)?;
        let exhausted = before.lki.state.orientation != EXHAUSTED;
        if exhausted {
            state
                .world
                .set_orientation(choice.target.entity, EXHAUSTED)?;
        }
        let controller = before.controller();
        let destination = self
            .zones
            .owned(controller, SeatZone::Base)
            .ok_or(CombatApplyError::InvalidSeat(controller))?;
        let arrived = if before.lki.location.zone == destination {
            choice.target
        } else {
            move_to(
                state.world,
                choice.target,
                destination,
                IncarnationChange::Preserve,
            )?
        };
        Ok(AppliedDeathReplacement {
            choice,
            before,
            destination,
            arrived: Some(arrived),
            gear_death: Some(gear_death),
            exhausted,
        })
    }

    fn banish_instead(
        &self,
        state: &mut CombatState<'_, '_>,
        undo: &mut Vec<(EntityRef, i32)>,
        policy: &impl BattlefieldPolicy,
        choice: DeathChoice,
        before: UnitBeforeCombatEvent,
    ) -> Result<AppliedDeathReplacement, BattlefieldEffectError> {
        let owner = before.lki.state.owner;
        let destination = self
            .zones
            .owned(owner, SeatZone::Banish)
            .ok_or(CombatApplyError::InvalidSeat(owner))?;
        let draft = DepartureDraft {
            actor: choice.source_controller,
            cause: DepartureKind::Destroy,
            kind: PermanentKind::Unit,
            before,
            destination,
        };
        let token = policy.ceases_on_exit(
            &draft,
            self.board.is_printed_token(before.lki.state.definition)?,
        );
        let arrived = move_to(
            state.world,
            choice.target,
            destination,
            IncarnationChange::Advance,
        )?;
        self.board.write_damage(state, undo, before, 0)?;
        state.world.set_controller(arrived.entity, owner)?;
        state.world.set_orientation(arrived.entity, READY)?;
        if token {
            state.world.retire_entity(arrived)?;
        }
        Ok(AppliedDeathReplacement {
            choice,
            before,
            destination,
            arrived: (!token).then_some(arrived),
            gear_death: None,
            exhausted: false,
        })
    }
}

const SMITE_BODY: &[Opcode] = &[Opcode::ReplaceOriginal, Opcode::EmitIntent];
const HOURGLASS_BODY: &[Opcode] = &[
    Opcode::ReplaceOriginal,
    Opcode::EmitIntent,
    Opcode::EmitIntent,
    Opcode::EmitIntent,
    Opcode::Branch,
];

fn check_rule(
    rule: &ReplacementSpecRef<'_>,
    card: &'static str,
    id: &str,
    registered: bool,
    body: &[Opcode],
) -> Result<(), BattlefieldEffectError> {
    if rule.id.value != id
        || rule.filter.intent.name != "destroy"
        || rule.requires_registration != registered
        || rule.optional
        || rule
            .bind_subject
            .is_none_or(|bind| bind.value != "protected_unit")
        || rule.body.len() != body.len()
        || rule.body.iter().zip(body).any(|(&index, &opcode)| {
            !rule
                .program()
                .instruction(index)
                .is_ok_and(|word| word.opcode.to_native() == opcode as u16)
        })
    {
        return Err(BattlefieldEffectError::InvalidReplacement(card));
    }
    Ok(())
}

fn next_options(
    active: SeatId,
    candidates: &[(SeatId, Vec<DeathChoice>)],
    chosen: &[DeathChoice],
) -> Option<(SeatId, Vec<DeathChoice>)> {
    let mut by_seat: Vec<(SeatId, Vec<DeathChoice>)> = Vec::new();
    for &(seat, ref options) in candidates {
        let available = options.iter().copied().filter(|option| {
            !chosen.iter().any(|locked| {
                locked.target == option.target
                    || (locked.kind == ReplacementKind::Hourglass && locked.source == option.source)
            })
        });
        for option in available {
            if let Some((_, group)) = by_seat
                .iter_mut()
                .find(|(controller, _)| *controller == seat)
            {
                group.push(option);
            } else {
                by_seat.push((seat, vec![option]));
            }
        }
    }
    let index = by_seat
        .iter()
        .position(|(seat, _)| *seat == active)
        .unwrap_or(0);
    (index < by_seat.len()).then(|| by_seat.swap_remove(index))
}
