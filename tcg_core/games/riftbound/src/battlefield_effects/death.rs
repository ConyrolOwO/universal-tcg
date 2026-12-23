use std::collections::BTreeMap;

use tcg_core::{CardDefId, play::ResourcePools};
use tcg_ir::{
    ArchivedCellValue,
    replacement_spec::{IntentSubject, ReplacementSpecRef, TurnReplacement, read_replacement_spec},
    vm::Origin,
};
use tcg_pack::{ArchivedSlotKind, ArchivedSlotStatus, game_pack::Opcode, symbol_tag};

use super::*;
use crate::{
    resources::{BoxCost, PowerRequirement, RuneDomain, RuneRules},
    setup::READY,
    turn::EXHAUSTED,
};

const HOURGLASS: &str = "riftbound:zhonya-s-hourglass";
const ATTACHED_RECALL: &str = "rules-attached-recall";
const SMITE: &str = "riftbound:smite";
pub(super) const LOCAL_RECALL: &str = "local-heal-exhaust-recall";
pub(super) const PAID_RECALL: &str = "paid-heal-exhaust-recall";
const REGISTERED_RECALL: &str = "turn-heal-exhaust-recall";
const REGISTERED_PAID_RECALL: &str = "turn-paid-heal-exhaust-recall";
pub(super) const LEGEND_RECALL: &str = "rules-legend-paid-recall";
const LEGEND_RECALL_OPERATION: &str = "replace_death_with_paid_legend_recall";

pub(super) fn replacement_slots(
    pack: &ArchivedGamePack,
    binding: &str,
) -> BTreeMap<CardDefId, u32> {
    pack.cards
        .iter()
        .enumerate()
        .filter_map(|(definition, card)| {
            let start = card.slots.start.to_native();
            (start..start + card.slots.len.to_native())
                .find(|&index| {
                    let slot = &pack.bytecode.slots[index as usize];
                    matches!(slot.kind, ArchivedSlotKind::Replacement)
                        && matches!(slot.status, ArchivedSlotStatus::Executable)
                        && slot
                            .binding
                            .as_ref()
                            .and_then(|id| pack.strings.get(id.to_native() as usize))
                            .is_some_and(|id| id.as_str() == binding)
                })
                .map(|slot| (CardDefId(definition as u32), slot))
        })
        .collect()
}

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
    AttachedRecall,
    Banish,
    OrderLegendRecall,
    LegendRecall,
    DeclineLegendRecall,
    RegisteredRecall,
    SacrificeRecall,
    DeclineSacrificeRecall,
    LocalRecall,
    PaidRecall,
    DeclinePaidRecall,
}

impl ReplacementKind {
    fn consumes_gear(self) -> bool {
        matches!(self, Self::Hourglass | Self::AttachedRecall)
    }

    fn reserves_source(self) -> bool {
        self.consumes_gear() || self == Self::LegendRecall
    }

    fn is_election(self) -> bool {
        matches!(
            self,
            Self::OrderLegendRecall
                | Self::DeclineLegendRecall
                | Self::DeclineSacrificeRecall
                | Self::DeclinePaidRecall
        )
    }
}

struct GearRecall<'p> {
    source: EntityRef,
    controller: SeatId,
    kind: ReplacementKind,
    rule: ReplacementSpecRef<'p>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DeathChoice {
    pub kind: ReplacementKind,
    pub target: EntityRef,
    pub source: EntityRef,
    pub source_card: CardDefId,
    pub sacrifice: Option<EntityRef>,
    pub(super) source_controller: SeatId,
    pub(super) registration: Option<TurnReplacement>,
}

impl DeathChoice {
    pub(crate) const fn replacement_controller(self) -> SeatId {
        self.source_controller
    }

    fn blocks(&self, next: &Self) -> bool {
        if self.target == next.target {
            return match self.kind {
                ReplacementKind::OrderLegendRecall => false,
                ReplacementKind::DeclineLegendRecall => {
                    self.source == next.source && next.kind == ReplacementKind::LegendRecall
                }
                ReplacementKind::DeclinePaidRecall => {
                    self.source == next.source && next.kind == ReplacementKind::PaidRecall
                }
                ReplacementKind::DeclineSacrificeRecall => {
                    next.kind == ReplacementKind::SacrificeRecall
                }
                _ => true,
            };
        }
        // A prior kill or banish removes a potential payment. A prior recall
        // leaves that unit on the board for a later substitution in this wave.
        self.sacrifice == Some(next.target)
            || next.sacrifice.is_some_and(|ally| {
                self.sacrifice == Some(ally)
                    || (self.kind == ReplacementKind::Banish && self.target == ally)
            })
            || (self.kind.reserves_source() && self.source == next.source)
    }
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
    pub(crate) fn destruction_source(&self) -> Option<EntityRef> {
        match &self.origin {
            DeathOrigin::Destroy { source, .. } => *source,
            _ => None,
        }
    }

    pub const fn chooser(&self) -> SeatId {
        self.chooser
    }

    /// Replacement order and elective costs are visible only to their chooser.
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

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AppliedDeathReplacement {
    pub choice: DeathChoice,
    pub before: UnitBeforeCombatEvent,
    pub destination: ZoneId,
    pub arrived: Option<EntityRef>,
    /// Hourglass rule order after DeathReplaced is Gear death, exhaustion
    /// when orientation changes, and recall when the Unit changes zones.
    pub gear_death: Option<BoardDeparture>,
    /// A replacement cost is its own kill event with separate last-known state.
    pub(crate) sacrifice: Option<Box<BoardEffectReceipt>>,
    pub exhausted: bool,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DeathReceipt {
    pub original: BoardEffectReceipt,
    /// Replacements in active-player-first execution order.
    pub replacements: Vec<AppliedDeathReplacement>,
    /// Remove these turn registrations once the receipt is committed.
    pub consumed_registrations: Vec<TurnReplacement>,
    pub(crate) pools_after: Option<Box<ResourcePools>>,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct CombatReplacements {
    pub(crate) applied: Vec<AppliedDeathReplacement>,
    pub(crate) consumed_registrations: Vec<TurnReplacement>,
    pub(crate) pools_after: Option<Box<ResourcePools>>,
}

pub(crate) enum CombatReplacementProgress {
    Applied(CombatReplacements),
    Awaiting(PendingDeaths),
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
        if self.choose_replacements(state, turn, &mut pending)? {
            return Ok(DeathProgress::Awaiting(pending));
        }
        let receipt = self.commit_deaths(state, turn, policy, pending)?;
        Ok(DeathProgress::Applied(receipt))
    }

    fn choose_replacements(
        &self,
        state: &CombatState<'_, '_>,
        turn: DeathTurn<'_>,
        pending: &mut PendingDeaths,
    ) -> Result<bool, BattlefieldEffectError> {
        let candidates = self.replacement_candidates(state, turn, pending)?;
        if pending.chosen.iter().any(|locked| {
            !candidates
                .iter()
                .any(|(_, available)| available.contains(locked))
        }) {
            return Err(BattlefieldEffectError::StaleDeathChoice);
        }
        let mut candidates = candidates;
        loop {
            // Reserve the chosen payments against the same pre-death board.
            // Further saves (including the legend) must be jointly affordable.
            for (controller, options) in &mut candidates {
                let mut staged_pools = state.pools.cloned();
                if let (Some(rules), Some(pools)) =
                    (self.legend_recall_runes.as_deref(), staged_pools.as_mut())
                {
                    let mut staged_world = state.world.clone();
                    for choice in pending.chosen.iter().filter(|c| {
                        c.source_controller == *controller
                            && matches!(
                                c.kind,
                                ReplacementKind::PaidRecall | ReplacementKind::LegendRecall
                            )
                    }) {
                        let price = self.recall_cost(state, *choice)?;
                        let costs = rules
                            .quote_box(&staged_world, pools, *controller, &price)
                            .ok_or(BattlefieldEffectError::StaleDeathChoice)?;
                        *pools = rules
                            .stage_trigger_cost(
                                &mut staged_world,
                                pools,
                                *controller,
                                choice.source,
                                &costs,
                            )
                            .map_err(|_| BattlefieldEffectError::StaleDeathChoice)?;
                    }
                }
                options.retain(|choice| {
                    if !matches!(
                        choice.kind,
                        ReplacementKind::PaidRecall | ReplacementKind::LegendRecall
                    ) {
                        return true;
                    }
                    let Ok(price) = self.recall_cost(state, *choice) else {
                        return false;
                    };
                    self.legend_recall_runes
                        .as_ref()
                        .zip(staged_pools.as_ref())
                        .is_some_and(|(rules, pools)| {
                            rules
                                .quote_box(state.world, pools, *controller, &price)
                                .is_some()
                        })
                });
            }
            let Some((chooser, options)) = next_options(turn.active, &candidates, &pending.chosen)
            else {
                break;
            };
            if let [only] = options.as_slice() {
                pending.chosen.push(*only);
            } else {
                pending.chooser = chooser;
                pending.options = options;
                return Ok(true);
            }
        }
        Ok(false)
    }

    pub(crate) fn replace_combat_deaths(
        &self,
        state: &mut CombatState<'_, '_>,
        undo: &mut Vec<(EntityRef, i32)>,
        actor: SeatId,
        deaths: &[(UnitBeforeCombatEvent, bool)],
        turn: DeathTurn<'_>,
        choices: &[DeathChoice],
    ) -> Result<CombatReplacementProgress, BattlefieldEffectError> {
        let drafts = deaths
            .iter()
            .map(|&(before, _)| {
                self.departure(
                    actor,
                    DepartureKind::LethalDamage,
                    PermanentKind::Unit,
                    before,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut pending = PendingDeaths {
            origin: DeathOrigin::Cleanup { actor },
            turn: turn.turn,
            active: turn.active,
            drafts,
            chosen: choices.to_vec(),
            chooser: turn.active,
            options: Vec::new(),
        };
        if self.choose_replacements(state, turn, &mut pending)? {
            return Ok(CombatReplacementProgress::Awaiting(pending));
        }
        self.commit_replacements(state, undo, turn, &OrdinaryBattlefieldEffects, &mut pending)
            .map(CombatReplacementProgress::Applied)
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
        let gear = self.gear_recall_sources(state)?;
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
                let mut available = self.registered_choices(state, turn, target, subject)?;
                let mut recall =
                    self.gear_recall_choices(state, &gear, target, controller, subject)?;
                if recall.len() > 1 {
                    let registration_order = |source| {
                        turn.hourglass_order
                            .iter()
                            .position(|&entry| entry == source)
                    };
                    if recall
                        .iter()
                        .any(|option| registration_order(option.source).is_none())
                    {
                        return Err(BattlefieldEffectError::MissingHourglassOrder);
                    }
                    recall.sort_by_key(|option| registration_order(option.source));
                }
                available.extend(recall);
                self.local_recall_choices(state, subject, target, controller, &mut available)?;
                self.sacrifice_recall_choices(state, draft, subject, &mut available)?;
                if let Some(choice) =
                    self.legend_recall_choice(state, target, controller, subject)?
                {
                    available.extend(
                        [
                            ReplacementKind::LegendRecall,
                            ReplacementKind::OrderLegendRecall,
                            ReplacementKind::DeclineLegendRecall,
                        ]
                        .map(|kind| DeathChoice { kind, ..choice }),
                    );
                }
                Ok((controller, available))
            })
            .collect()
    }

    pub(crate) fn has_local_recall(&self, card: CardDefId) -> bool {
        self.local_recall.contains_key(&card) || self.paid_recall.contains_key(&card)
    }

    fn recall_cost(
        &self,
        state: &CombatState<'_, '_>,
        choice: DeathChoice,
    ) -> Result<BoxCost, BattlefieldEffectError> {
        if choice.kind == ReplacementKind::LegendRecall {
            return Ok(recall_price(1));
        }
        if choice.kind != ReplacementKind::PaidRecall {
            return Ok(BoxCost {
                energy: 0,
                power: PowerRequirement::None,
            });
        }
        let invalid = || BattlefieldEffectError::InvalidReplacement(PAID_RECALL);
        let (card, slot) = if let Some(entry) = choice.registration {
            (entry.registration.card, entry.registration.slot)
        } else {
            let slot = self
                .paid_recall
                .get(&choice.source_card)
                .ok_or_else(invalid)?;
            (choice.source_card, *slot)
        };
        let rule = read_replacement_spec(self.pack, card, slot).map_err(|_| invalid())?;
        let runes = self.legend_recall_runes.as_ref().ok_or_else(invalid)?;
        let eval = tcg_ir::eval::EvalContext {
            program: rule.program(),
            pack: self.pack,
            host: &state.view(),
            actor: choice.source_controller,
            source: choice.source,
            registers: &Default::default(),
            inputs: &Default::default(),
            targets: &rule
                .subject_targets(Some(choice.target))
                .map_err(|_| invalid())?,
        };
        match rule.payment_at(1).map_err(|_| invalid())? {
            tcg_ir::play_spec::PaymentRef::AnyResource {
                payer: None,
                resources,
                amount,
            } => {
                let domains: Vec<_> = RuneDomain::ALL
                    .into_iter()
                    .filter(|&domain| {
                        resources
                            .iter()
                            .any(|r| r.id == u32::from(runes.power(domain).0))
                    })
                    .collect();
                if domains.is_empty() || domains.len() != resources.len() {
                    return Err(invalid());
                }
                let amount = u32::try_from(eval.int(amount.index).map_err(|_| invalid())?)
                    .map_err(|_| invalid())?;
                Ok(BoxCost {
                    energy: 0,
                    power: PowerRequirement::OneOf { amount, domains },
                })
            }
            tcg_ir::play_spec::PaymentRef::Resource {
                payer: None,
                resource,
                amount,
            } => {
                let amount = u32::try_from(eval.int(amount.index).map_err(|_| invalid())?)
                    .map_err(|_| invalid())?;
                if resource.id == u32::from(runes.energy().0) {
                    return Ok(BoxCost {
                        energy: amount,
                        power: PowerRequirement::None,
                    });
                }
                let domain = RuneDomain::ALL
                    .into_iter()
                    .find(|&domain| resource.id == u32::from(runes.power(domain).0))
                    .ok_or_else(invalid)?;
                Ok(BoxCost {
                    energy: 0,
                    power: PowerRequirement::OneOf {
                        amount,
                        domains: vec![domain],
                    },
                })
            }
            _ => Err(invalid()),
        }
    }

    fn local_recall_choices(
        &self,
        state: &CombatState<'_, '_>,
        subject: IntentSubject,
        target: EntityRef,
        controller: SeatId,
        available: &mut Vec<DeathChoice>,
    ) -> Result<(), BattlefieldEffectError> {
        let view = state.view();
        for zone in subject
            .from
            .into_iter()
            .chain([self.zones.battlefield_cards])
        {
            for &id in state.world.members(zone).unwrap_or_default() {
                let Some(source) = state.world.bind_entity(id) else {
                    continue;
                };
                let Some(card) = view.card_definition(source) else {
                    continue;
                };
                let (kind, slot, actor) = if let Some(&slot) = self.local_recall.get(&card) {
                    (
                        ReplacementKind::LocalRecall,
                        slot,
                        view.controller(source)
                            .ok_or(BattlefieldEffectError::StaleDeathChoice)?,
                    )
                } else if let Some(&slot) = self.paid_recall.get(&card) {
                    (ReplacementKind::PaidRecall, slot, controller)
                } else {
                    continue;
                };
                let invalid = || BattlefieldEffectError::InvalidReplacement("local recall");
                let rule = read_replacement_spec(self.pack, card, slot).map_err(|_| invalid())?;
                if kind == ReplacementKind::LocalRecall {
                    check_rule(
                        &rule,
                        LOCAL_RECALL,
                        LOCAL_RECALL,
                        false,
                        REGISTERED_RECALL_BODY,
                    )?;
                } else if !rule.optional
                    || rule.body.len() != 5
                    || rule.program().opcode(rule.body[0]).ok() != Some(Opcode::ReplaceOriginal)
                {
                    return Err(invalid());
                }
                let origin = Origin {
                    actor,
                    source,
                    chain_item: None,
                };
                if rule
                    .qualify(&view, origin, subject)
                    .map_err(|_| invalid())?
                    .is_some_and(|policy| policy.chooser == Some(controller))
                {
                    let option = DeathChoice {
                        kind,
                        target,
                        source,
                        source_card: card,
                        source_controller: actor,
                        registration: None,
                        sacrifice: None,
                    };
                    self.recall_cost(state, option)?;
                    available.push(option);
                }
            }
        }
        Ok(())
    }

    pub(crate) fn has_legend_recall(&self, card: CardDefId) -> bool {
        self.legend_recall.contains_key(&card)
    }

    fn legend_recall_choice(
        &self,
        state: &CombatState<'_, '_>,
        target: EntityRef,
        controller: SeatId,
        subject: IntentSubject,
    ) -> Result<Option<DeathChoice>, BattlefieldEffectError> {
        if self.legend_recall.is_empty() {
            return Ok(None);
        }
        let (Some(legend), Some(runes), Some(pools)) = (
            self.zones.owned(controller, SeatZone::Legend),
            self.legend_recall_runes.as_deref(),
            state.pools,
        ) else {
            return Ok(None);
        };
        for &id in state.world.members(legend).unwrap_or_default() {
            let Some(source) = state.world.bind_entity(id) else {
                continue;
            };
            let Some(entry) = state.world.resolve_entity(source) else {
                continue;
            };
            let card = entry.definition;
            let Some(&slot) = self.legend_recall.get(&card) else {
                continue;
            };
            if entry.orientation != READY || state.view().controller(source) != Some(controller) {
                continue;
            }
            let rule = read_replacement_spec(self.pack, card, slot)
                .map_err(|_| BattlefieldEffectError::InvalidReplacement(LEGEND_RECALL))?;
            check_paid_recall(self.pack, &rule)?;
            let origin = Origin {
                actor: controller,
                source,
                chain_item: None,
            };
            if rule
                .qualify(&state.view(), origin, subject)
                .map_err(|_| BattlefieldEffectError::InvalidReplacement(LEGEND_RECALL))?
                .is_some_and(|policy| policy.chooser == Some(controller))
                && runes
                    .quote_box(state.world, pools, controller, &legend_recall_price())
                    .is_some()
            {
                return Ok(Some(DeathChoice {
                    kind: ReplacementKind::LegendRecall,
                    target,
                    source,
                    source_card: card,
                    sacrifice: None,
                    source_controller: controller,
                    registration: None,
                }));
            }
        }
        Ok(None)
    }

    fn gear_recall_sources(
        &self,
        state: &CombatState<'_, '_>,
    ) -> Result<Vec<GearRecall<'_>>, BattlefieldEffectError> {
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
                if let Some((kind, rule)) = self.gear_recall_rule(card)? {
                    let controller = state
                        .view()
                        .controller(source)
                        .ok_or(CombatApplyError::StaleRoster)?;
                    sources.push(GearRecall {
                        source,
                        controller,
                        kind,
                        rule,
                    });
                }
            }
        }
        Ok(sources)
    }

    fn gear_recall_choices(
        &self,
        state: &CombatState<'_, '_>,
        sources: &[GearRecall<'_>],
        target: EntityRef,
        target_controller: SeatId,
        subject: IntentSubject,
    ) -> Result<Vec<DeathChoice>, BattlefieldEffectError> {
        let mut choices = Vec::new();
        for &GearRecall {
            source,
            controller,
            kind,
            ref rule,
        } in sources
        {
            let origin = Origin {
                source,
                actor: controller,
                chain_item: None,
            };
            let alternative = rule
                .qualify(&state.view(), origin, subject)
                .map_err(|_| BattlefieldEffectError::InvalidReplacement("gear recall"))?;
            if let Some(alternative) = alternative {
                if alternative.chooser != Some(target_controller) {
                    return Err(BattlefieldEffectError::InvalidReplacement(
                        "gear recall chooser",
                    ));
                }
                choices.push(DeathChoice {
                    kind,
                    target,
                    source,
                    source_card: rule.card,
                    sacrifice: None,
                    source_controller: controller,
                    registration: None,
                });
            }
        }
        Ok(choices)
    }

    fn registered_choices(
        &self,
        state: &CombatState<'_, '_>,
        turn: DeathTurn<'_>,
        target: EntityRef,
        subject: IntentSubject,
    ) -> Result<Vec<DeathChoice>, BattlefieldEffectError> {
        let mut choices = Vec::new();
        for &entry in turn.registrations {
            let registration = entry.registration;
            if entry.turn != turn.turn || registration.subject != target {
                continue;
            }
            let invalid =
                BattlefieldEffectError::InvalidReplacement("registered death replacement");
            let rule = read_replacement_spec(self.pack, registration.card, registration.slot)
                .map_err(|_| {
                    BattlefieldEffectError::InvalidReplacement("registered death replacement")
                })?;
            let kind = if rule.id.value == REGISTERED_RECALL {
                check_rule(
                    &rule,
                    REGISTERED_RECALL,
                    REGISTERED_RECALL,
                    true,
                    REGISTERED_RECALL_BODY,
                )?;
                ReplacementKind::RegisteredRecall
            } else if rule.id.value == REGISTERED_PAID_RECALL {
                if !rule.requires_registration
                    || !rule.optional
                    || rule.filter.intent.name != "destroy"
                    || rule.body.len() != 5
                    || rule.program().opcode(rule.body[0]).ok() != Some(Opcode::ReplaceOriginal)
                {
                    return Err(invalid);
                }
                ReplacementKind::PaidRecall
            } else if self.card_is(registration.card, SMITE) {
                check_rule(&rule, SMITE, "redirect-destruction", true, SMITE_BODY)?;
                ReplacementKind::Banish
            } else {
                continue;
            };
            let alternative = entry
                .qualify(&rule, &state.view(), turn.turn, subject)
                .map_err(|_| {
                    BattlefieldEffectError::InvalidReplacement("registered death replacement")
                })?;
            if let Some(alternative) = alternative {
                let target_controller = state.view().controller(target);
                if alternative.chooser != target_controller {
                    return Err(invalid);
                }
                let source_controller = if kind == ReplacementKind::PaidRecall {
                    target_controller.ok_or(invalid)?
                } else {
                    entry.origin.actor
                };
                let option = DeathChoice {
                    kind,
                    target,
                    source: entry.origin.source,
                    source_card: registration.card,
                    sacrifice: None,
                    source_controller,
                    registration: Some(entry),
                };
                if kind == ReplacementKind::PaidRecall {
                    self.recall_cost(state, option)?;
                }
                choices.push(option);
            }
        }
        Ok(choices)
    }

    fn card_is(&self, card: CardDefId, key: &str) -> bool {
        self.pack.cards.get(card.0 as usize).is_some_and(|card| {
            self.pack.strings[card.card_id.to_native() as usize].as_str() == key
        })
    }

    pub(crate) fn has_gear_recall(&self, card: CardDefId) -> bool {
        self.gear_recall_slot(card).is_some()
    }

    fn gear_recall_slot(&self, card: CardDefId) -> Option<(u32, ReplacementKind)> {
        let slots = &self.pack.cards.get(card.0 as usize)?.slots;
        let start = slots.start.to_native();
        (start..start + slots.len.to_native()).find_map(|index| {
            let slot = &self.pack.bytecode.slots[index as usize];
            if !matches!(slot.kind, ArchivedSlotKind::Replacement)
                || !matches!(slot.status, ArchivedSlotStatus::Executable)
            {
                return None;
            }
            if self.card_is(card, HOURGLASS) {
                return Some((index, ReplacementKind::Hourglass));
            }
            let binding = slot
                .binding
                .as_ref()
                .and_then(|id| self.pack.strings.get(id.to_native() as usize))?;
            (binding.as_str() == ATTACHED_RECALL)
                .then_some((index, ReplacementKind::AttachedRecall))
        })
    }

    fn gear_recall_rule(
        &self,
        card: CardDefId,
    ) -> Result<Option<(ReplacementKind, ReplacementSpecRef<'_>)>, BattlefieldEffectError> {
        let Some((slot, kind)) = self.gear_recall_slot(card) else {
            return Ok(None);
        };
        let id = if kind == ReplacementKind::AttachedRecall {
            ATTACHED_RECALL
        } else {
            "rules"
        };
        let rule = read_replacement_spec(self.pack, card, slot)
            .map_err(|_| BattlefieldEffectError::InvalidReplacement("gear recall"))?;
        check_rule(&rule, "gear recall", id, false, HOURGLASS_BODY)?;
        Ok(Some((kind, rule)))
    }

    fn commit_deaths(
        &self,
        state: &mut CombatState<'_, '_>,
        turn: DeathTurn<'_>,
        policy: &impl BattlefieldPolicy,
        mut pending: PendingDeaths,
    ) -> Result<DeathReceipt, BattlefieldEffectError> {
        let receipt: DeathReceipt =
            board_transaction(state, self.board.damage_counter(), true, |state, undo| {
                let CombatReplacements {
                    applied: replacements,
                    consumed_registrations,
                    pools_after,
                } = self.commit_replacements(state, undo, turn, policy, &mut pending)?;
                pending.drafts.retain(|draft| {
                    !replacements.iter().any(|replacement| {
                        replacement.choice.target == draft.before.lki.entity
                            || replacement.choice.sacrifice == Some(draft.before.lki.entity)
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
                    pools_after,
                })
            })?;
        if !receipt.original.departures.is_empty() || !receipt.replacements.is_empty() {
            record_sacrifice_recalls(state, &receipt.replacements);
            state.facts.retain_live(state.world);
        }
        Ok(receipt)
    }

    fn commit_replacements(
        &self,
        state: &mut CombatState<'_, '_>,
        undo: &mut Vec<(EntityRef, i32)>,
        turn: DeathTurn<'_>,
        policy: &impl BattlefieldPolicy,
        pending: &mut PendingDeaths,
    ) -> Result<CombatReplacements, BattlefieldEffectError> {
        pending
            .chosen
            .sort_by_key(|choice| choice.source_controller != turn.active);
        let chosen = pending
            .chosen
            .iter()
            .copied()
            .filter(|choice| !choice.kind.is_election())
            .map(|choice| {
                let gear = if choice.kind.consumes_gear() {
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
        let mut result = CombatReplacements::default();
        for choice in &pending.chosen {
            if choice.kind == ReplacementKind::DeclinePaidRecall
                && let Some(reg) = choice.registration
                && !result.consumed_registrations.contains(&reg)
            {
                result.consumed_registrations.push(reg);
            }
        }
        for (choice, gear) in chosen {
            let before = pending
                .drafts
                .iter()
                .find(|draft| draft.before.lki.entity == choice.target)
                .ok_or(BattlefieldEffectError::StaleDeathChoice)?
                .before;
            let replaced = if let Some(gear) = gear {
                self.consume_recall_gear(state, undo, choice, before, gear)?
            } else if let Some(ally) = choice.sacrifice {
                let payment = self.departure(
                    choice.source_controller,
                    DepartureKind::Destroy,
                    PermanentKind::Unit,
                    self.board.snapshot(state, ally)?,
                )?;
                let receipt = self.exit_batch(state, undo, vec![payment], policy)?;
                let mut saved = self.heal_exhaust_recall(state, undo, choice, before, None)?;
                saved.sacrifice = Some(Box::new(receipt));
                saved
            } else if choice.kind == ReplacementKind::LocalRecall {
                self.heal_exhaust_recall(state, undo, choice, before, None)?
            } else if choice.kind == ReplacementKind::PaidRecall {
                if let Some(reg) = choice.registration
                    && !result.consumed_registrations.contains(&reg)
                {
                    result.consumed_registrations.push(reg);
                }
                let rules = self
                    .legend_recall_runes
                    .as_deref()
                    .ok_or(BattlefieldEffectError::StaleDeathChoice)?;
                let pools = result
                    .pools_after
                    .as_deref()
                    .or(state.pools)
                    .ok_or(BattlefieldEffectError::StaleDeathChoice)?;
                let price = self.recall_cost(state, choice)?;
                let costs = rules
                    .quote_box(state.world, pools, choice.source_controller, &price)
                    .ok_or(BattlefieldEffectError::StaleDeathChoice)?;
                result.pools_after = Some(Box::new(
                    rules
                        .stage_trigger_cost(
                            state.world,
                            pools,
                            choice.source_controller,
                            choice.source,
                            &costs,
                        )
                        .map_err(|_| BattlefieldEffectError::StaleDeathChoice)?,
                ));
                self.heal_exhaust_recall(state, undo, choice, before, None)?
            } else if choice.kind == ReplacementKind::LegendRecall {
                let rules = self
                    .legend_recall_runes
                    .as_deref()
                    .ok_or(BattlefieldEffectError::StaleDeathChoice)?;
                let pools = result
                    .pools_after
                    .as_deref()
                    .or(state.pools)
                    .ok_or(BattlefieldEffectError::StaleDeathChoice)?;
                result.pools_after = Some(Box::new(
                    self.pay_legend_recall(state, choice, rules, pools)?,
                ));
                self.heal_exhaust_recall(state, undo, choice, before, None)?
            } else if choice.kind == ReplacementKind::RegisteredRecall {
                result.consumed_registrations.push(
                    choice
                        .registration
                        .ok_or(BattlefieldEffectError::StaleDeathChoice)?,
                );
                self.heal_exhaust_recall(state, undo, choice, before, None)?
            } else {
                result.consumed_registrations.extend(
                    turn.registrations
                        .iter()
                        .copied()
                        .filter(|entry| entry.registration.subject == choice.target),
                );
                self.banish_instead(state, undo, policy, choice, before)?
            };
            result.applied.push(replaced);
        }
        Ok(result)
    }

    fn consume_recall_gear(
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
        self.heal_exhaust_recall(state, undo, choice, before, Some(gear_death))
    }

    fn pay_legend_recall(
        &self,
        state: &mut CombatState<'_, '_>,
        choice: DeathChoice,
        runes: &RuneRules,
        pools: &ResourcePools,
    ) -> Result<ResourcePools, BattlefieldEffectError> {
        let actor = choice.source_controller;
        let costs = runes
            .quote_box(state.world, pools, actor, &legend_recall_price())
            .ok_or(BattlefieldEffectError::StaleDeathChoice)?;
        if state
            .world
            .resolve_entity(choice.source)
            .is_none_or(|state| state.orientation != READY)
        {
            return Err(BattlefieldEffectError::StaleDeathChoice);
        }
        let staged = runes
            .stage_trigger_cost(state.world, pools, actor, choice.source, &costs)
            .map_err(|_| BattlefieldEffectError::StaleDeathChoice)?;
        state
            .world
            .set_orientation(choice.source.entity, EXHAUSTED)?;
        Ok(staged)
    }

    fn heal_exhaust_recall(
        &self,
        state: &mut CombatState<'_, '_>,
        undo: &mut Vec<(EntityRef, i32)>,
        choice: DeathChoice,
        before: UnitBeforeCombatEvent,
        gear_death: Option<BoardDeparture>,
    ) -> Result<AppliedDeathReplacement, BattlefieldEffectError> {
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
            gear_death,
            sacrifice: None,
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
        let token =
            policy.ceases_on_exit(&draft, self.board.is_live_token(state.facts, &before.lki)?);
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
            sacrifice: None,
            exhausted: false,
        })
    }
}

const SMITE_BODY: &[Opcode] = &[Opcode::ReplaceOriginal, Opcode::EmitIntent];
const REGISTERED_RECALL_BODY: &[Opcode] = &[
    Opcode::ReplaceOriginal,
    Opcode::EmitIntent,
    Opcode::EmitIntent,
    Opcode::Branch,
];
const HOURGLASS_BODY: &[Opcode] = &[
    Opcode::ReplaceOriginal,
    Opcode::EmitIntent,
    Opcode::EmitIntent,
    Opcode::EmitIntent,
    Opcode::Branch,
];

fn legend_recall_price() -> BoxCost {
    recall_price(1)
}

fn recall_price(amount: u32) -> BoxCost {
    BoxCost {
        energy: 0,
        power: PowerRequirement::OneOf {
            amount,
            domains: RuneDomain::ALL.to_vec(),
        },
    }
}

fn check_paid_recall(
    pack: &ArchivedGamePack,
    rule: &ReplacementSpecRef<'_>,
) -> Result<(), BattlefieldEffectError> {
    let invalid = || BattlefieldEffectError::InvalidReplacement(LEGEND_RECALL);
    let [replace, operation] = *rule.body.as_slice() else {
        return Err(invalid());
    };
    let program = rule.program();
    let fields = program
        .instruction_fields(operation)
        .map_err(|_| invalid())?;
    let op = fields.iter().find_map(|field| {
        if field.key.to_native() == symbol_tag("op_id")
            && let ArchivedCellValue::Unsigned(value) = &field.value
        {
            u32::try_from(value.to_native()).ok()
        } else {
            None
        }
    });
    if !rule.optional
        || rule.requires_registration
        || rule.filter.intent.name != "destroy"
        || program.opcode(replace).ok() != Some(Opcode::ReplaceOriginal)
        || program.opcode(operation).ok() != Some(Opcode::DialectOp)
        || op.is_none()
        || op != pack_symbol(pack, "dialect_op", LEGEND_RECALL_OPERATION)
    {
        return Err(invalid());
    }
    Ok(())
}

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
    if let Some(order) = chosen
        .last()
        .filter(|choice| choice.kind == ReplacementKind::OrderLegendRecall)
    {
        return Some((
            order.source_controller,
            [
                ReplacementKind::LegendRecall,
                ReplacementKind::DeclineLegendRecall,
            ]
            .map(|kind| DeathChoice { kind, ..*order })
            .to_vec(),
        ));
    }
    let mut by_seat: Vec<(SeatId, Vec<DeathChoice>)> = Vec::new();
    for &(seat, ref options) in candidates {
        let available = options
            .iter()
            .copied()
            .filter(|option| !option.kind.is_election())
            .filter(|option| !chosen.iter().any(|locked| locked.blocks(option)));
        for option in available {
            let group = if let Some((_, group)) = by_seat
                .iter_mut()
                .find(|(controller, _)| *controller == seat)
            {
                group
            } else {
                by_seat.push((seat, Vec::new()));
                &mut by_seat.last_mut().unwrap().1
            };
            if option.kind == ReplacementKind::PaidRecall {
                group.push(DeathChoice {
                    kind: ReplacementKind::DeclinePaidRecall,
                    ..option
                });
            }
            if option.sacrifice.is_some()
                && !group.iter().any(|other| {
                    other.kind == ReplacementKind::DeclineSacrificeRecall
                        && other.target == option.target
                })
            {
                group.push(DeathChoice {
                    kind: ReplacementKind::DeclineSacrificeRecall,
                    sacrifice: None,
                    ..option
                });
            }
            group.push(option);
        }
    }
    let index = by_seat
        .iter()
        .position(|(seat, _)| *seat == active)
        .unwrap_or(0);
    (index < by_seat.len()).then(|| {
        let (seat, mut options) = by_seat.swap_remove(index);
        if let [choice] = options.as_slice() {
            if choice.kind == ReplacementKind::LegendRecall {
                options.push(DeathChoice {
                    kind: ReplacementKind::DeclineLegendRecall,
                    ..*choice
                });
            }
        } else {
            for choice in &mut options {
                if choice.kind == ReplacementKind::LegendRecall {
                    choice.kind = ReplacementKind::OrderLegendRecall;
                }
            }
        }
        (seat, options)
    })
}
