//! Stage a committed unit play authorized by a resolving archived ability.

use tcg_core::observation::ActionSpec;
use tcg_ir::vm::{ChoiceKind, ChoiceRequest, Immediate, SelectionVisibility};

use super::*;
use crate::{
    deployment::{
        DeploymentAcceleration, InstructedLocation, InstructedPayment, UnitPlayInstruction,
    },
    has_type,
    resources::{RuneAction, RuneActionKind, RuneDomain, printed_box},
};

mod banish;
mod deck_plays;
mod revealed;

const OFFER_UNIT: &str = "offer_instructed_unit";
pub(super) const BANISH_AND_REPLAY: &str = "banish_and_replay_declared_unit";
const OFFER_OPPONENT_UNIT: &str = "offer_opponent_trash_unit";
const PLAY_TRASH_SOURCE: &str = "play_trash_source";
pub const SELECT_INSTRUCTED_UNIT: u16 = 0x290;
pub const SELECT_INSTRUCTED_UNIT_DESTINATION: u16 = 0x291;
pub const DECLINE_INSTRUCTED_UNIT: u16 = 0x2b2;
pub(super) const SELECT_UNIT: ResumePayload = ResumePayload([b'U'; 64]);

#[derive(Clone, Copy)]
pub(super) struct InstructedUnitRules {
    offer: Option<u16>,
    banish: Option<u16>,
    opponent_trash: Option<u16>,
    trash_source: Option<u16>,
    hand: u32,
    trash: u32,
    banish_zone: u32,
    unit_type: u32,
}

impl InstructedUnitRules {
    pub(super) fn read(pack: &ArchivedGamePack) -> Result<Self> {
        let op = |name| {
            pack_symbol(pack, "dialect_op", name)
                .map(u16::try_from)
                .transpose()
        };
        let required =
            |kind, name| pack_symbol(pack, kind, name).ok_or(MatchError::MissingSymbol(name));
        Ok(Self {
            offer: op(OFFER_UNIT)?,
            banish: op(BANISH_AND_REPLAY)?,
            opponent_trash: op(OFFER_OPPONENT_UNIT)?,
            trash_source: op(PLAY_TRASH_SOURCE)?,
            hand: required("zone", "hand")?,
            trash: required("zone", "trash")?,
            banish_zone: required("zone", "banish")?,
            unit_type: required("card_type", "unit")?,
        })
    }

    pub(super) fn handles(self, op: u16) -> bool {
        [
            self.offer,
            self.banish,
            self.opponent_trash,
            self.trash_source,
        ]
        .contains(&Some(op))
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum InstructedUnitStep {
    Card,
    Destination,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum InstructedUnitSubmission {
    PaymentDecision,
    Effect(ChainProgress),
    ShowOff(NonZeroU32),
    Object(NonZeroU32),
    Queued(ChainId),
}

#[derive(Clone, Copy)]
struct DirectedUnit {
    parent: ChainId,
    player: SeatId,
    instruction: UnitPlayInstruction,
}

#[derive(Clone)]
struct UnitSelection {
    rules: DirectedUnit,
    unit_site_override: Option<Option<ZoneId>>,
    allow_spells: bool,
    origin: Origin,
    revealed: Vec<EntityRef>,
    actions: Vec<ActionSpec>,
    ballot: Option<(NonZeroU32, u64)>,
}

#[derive(Clone)]
struct StagedUnit {
    rules: DirectedUnit,
    source: EntityRef,
    ballot: Option<(NonZeroU32, Vec<ActionSpec>)>,
}

pub(super) struct InstructedDestination {
    pub zone: ZoneId,
    pub cost: ActionCost,
    pub acceleration: DeploymentAcceleration,
    pub discount_mask: u16,
}

#[derive(Clone, Default)]
pub(super) struct InstructedUnits {
    selected: Option<UnitSelection>,
    staged: Option<StagedUnit>,
    staged_queue: std::collections::VecDeque<StagedUnit>,
    bound: Vec<(ChainId, SeatId, EntityRef)>,
    pending: Vec<deck_plays::PendingPlay>,
    payment: Option<(NonZeroU32, deck_plays::PendingPlay, Vec<ActionSpec>)>,
}

impl InstructedUnits {
    pub(super) fn staged_source(&self) -> Option<EntityRef> {
        self.staged.as_ref().map(|choice| choice.source)
    }

    pub(super) fn last_pending_source(&self, parent: ChainId) -> Option<EntityRef> {
        self.pending
            .iter()
            .rev()
            .find(|play| play.rules.parent == parent)
            .map(|play| play.source)
    }

    pub(super) fn choosing_source(&self) -> bool {
        self.selected.is_some()
    }

    pub(super) fn prompt(&self) -> Option<(NonZeroU32, SeatId, InstructedUnitStep)> {
        if let Some((request, play, _)) = &self.payment {
            return Some((*request, play.rules.player, InstructedUnitStep::Card));
        }
        self.selected
            .as_ref()
            .and_then(|choice| {
                let request = choice.ballot?.0;
                Some((request, choice.origin.actor, InstructedUnitStep::Card))
            })
            .or_else(|| {
                let choice = self.staged.as_ref()?;
                let request = choice.ballot.as_ref()?.0;
                Some((
                    request,
                    choice.rules.player,
                    InstructedUnitStep::Destination,
                ))
            })
    }
}

impl DuelObservation<'_> {
    pub const fn instructed_unit_request(&self) -> Option<(NonZeroU32, InstructedUnitStep)> {
        self.instructed_unit_request
    }
}

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn start_instructed_unit(
        &mut self,
        origin: Origin,
        op: u16,
        arguments: &[Immediate],
    ) -> std::result::Result<HostStep<()>, VmError> {
        let Window::Resolving(parent) = self.turn.priority().window() else {
            return Err(VmError::InvalidChoice);
        };
        if origin.chain_item != Some(parent.get()) || self.instructed_units.selected.is_some() {
            return Err(VmError::InvalidChoice);
        }
        if self.rules.instructed_units.offer == Some(op) {
            if self.instructed_units.staged.is_some() {
                return Err(VmError::InvalidChoice);
            }
            self.offer_owned_unit(origin, parent, arguments)
                .map_err(host_error)
        } else if self.rules.instructed_units.banish == Some(op) {
            self.banish_replay_target(origin, parent, arguments)
                .map(HostStep::Complete)
                .map_err(host_error)
        } else if self.rules.instructed_units.opponent_trash == Some(op) && arguments.is_empty() {
            self.offer_opponent_unit(origin, parent).map_err(host_error)
        } else if self.rules.instructed_units.trash_source == Some(op) {
            self.replay_trash_source(origin, parent, arguments)
                .map(HostStep::Complete)
                .map_err(host_error)
        } else {
            Err(VmError::InvalidChoice)
        }
    }

    fn offer_owned_unit(
        &mut self,
        origin: Origin,
        parent: ChainId,
        arguments: &[Immediate],
    ) -> Result<HostStep<()>> {
        let [
            Immediate::Zone(zone),
            Immediate::Text(location),
            Immediate::Text(payment),
            Immediate::Int(energy),
            Immediate::Int(power),
        ] = arguments
        else {
            return Err(VmError::Malformed("instructed unit arguments").into());
        };
        if Some(*zone) == self.rules.symbols.zone_deck
            && self.instruction_word(*location)? == "normal"
            && self.instruction_word(*payment)? == "banish_then_play"
            && *power == -1
        {
            return self.inspect_for_dialect(
                origin,
                usize::try_from(*energy)?,
                inspection_replacements::Continuation::OfferFromDeck(parent),
            );
        }
        let source_zone = match *zone {
            id if id == self.rules.instructed_units.hand => SeatZone::Hand,
            id if id == self.rules.instructed_units.trash => SeatZone::Trash,
            _ => return Err(VmError::Malformed("instructed unit origin").into()),
        };
        let location = match self.instruction_word(*location)? {
            "normal" => InstructedLocation::Normal,
            "base" => InstructedLocation::Base,
            _ => return Err(VmError::Malformed("instructed unit destination").into()),
        };
        let optional = self.instruction_word(*payment)? == "optional_free";
        let (payment, declared_target) = match self.instruction_word(*payment)? {
            "printed" => (InstructedPayment::Printed, false),
            "waive_energy" => (InstructedPayment::WaiveEnergy, false),
            "free" | "optional_free" => (InstructedPayment::Free, false),
            "declared_free" => (InstructedPayment::Free, true),
            _ => return Err(VmError::Malformed("instructed unit payment").into()),
        };
        let player = origin.actor;
        let source = self
            .zones()
            .owned(player, source_zone)
            .ok_or(VmError::InvalidChoice)?;
        let rules = DirectedUnit {
            parent,
            player,
            instruction: UnitPlayInstruction {
                source,
                location,
                payment,
            },
        };
        if declared_target {
            let Some(Item::Trigger { declared, .. }) = self
                .turn
                .priority()
                .chain()
                .last()
                .filter(|entry| entry.id == parent && entry.controller == origin.actor)
                .map(|entry| &entry.payload)
            else {
                return Err(VmError::InvalidChoice.into());
            };
            let [target] = declared.as_slice() else {
                return Err(VmError::InvalidChoice.into());
            };
            let target = *target;
            if !self
                .instructed_destinations(rules, target, false)?
                .is_empty()
            {
                self.stage_instructed_unit(rules, target)?;
            }
            Ok(HostStep::Complete(()))
        } else {
            self.offer_unit(origin, rules, *energy, *power, optional)
        }
    }

    fn offer_opponent_unit(&mut self, origin: Origin, parent: ChainId) -> Result<HostStep<()>> {
        let Some(Item::Trigger { prepared, .. }) = self
            .turn
            .priority()
            .chain()
            .last()
            .filter(|entry| entry.id == parent && entry.controller == origin.actor)
            .map(|entry| &entry.payload)
        else {
            return Err(VmError::InvalidChoice.into());
        };
        let owner = prepared
            .player_target()
            .filter(|&seat| seat != origin.actor)
            .ok_or(VmError::InvalidChoice)?;
        let source = self
            .zones()
            .owned(owner, SeatZone::Trash)
            .ok_or(VmError::InvalidChoice)?;
        self.offer_unit(
            origin,
            DirectedUnit {
                parent,
                player: origin.actor,
                instruction: UnitPlayInstruction {
                    source,
                    location: InstructedLocation::Normal,
                    payment: InstructedPayment::Free,
                },
            },
            -1,
            -1,
            true,
        )
    }

    fn replay_trash_source(
        &mut self,
        origin: Origin,
        parent: ChainId,
        arguments: &[Immediate],
    ) -> Result<()> {
        let [Immediate::Resource(resource)] = arguments else {
            return Err(VmError::Malformed("trash source alternate cost").into());
        };
        let domain = RuneDomain::ALL
            .into_iter()
            .find(|&domain| *resource == u32::from(self.rules.runes.power(domain).0))
            .ok_or(VmError::Malformed("trash source Power domain"))?;
        let source = self
            .zones()
            .owned(origin.actor, SeatZone::Trash)
            .ok_or(VmError::InvalidChoice)?;
        let rules = DirectedUnit {
            parent,
            player: origin.actor,
            instruction: UnitPlayInstruction {
                source,
                location: InstructedLocation::Normal,
                payment: InstructedPayment::SinglePower(domain),
            },
        };
        if self
            .instructed_destinations(rules, origin.source, false)?
            .is_empty()
        {
            return Ok(());
        }
        self.stage_instructed_unit(rules, origin.source)
    }

    pub(super) fn offer_filtered_unit(
        &mut self,
        request: tcg_ir::vm::OfferPlayRequest,
        grant: tcg_ir::play_spec::PlayGrantRef<'_>,
        registers: &tcg_ir::vm::Bindings,
        inputs: &tcg_ir::vm::Bindings,
        targets: &tcg_ir::vm::TargetBindings,
    ) -> Result<HostStep<VmOutcome>> {
        use tcg_ir::play_spec::{CostOverrideRef, GrantDurationRef, TimingRef};
        let Window::Resolving(parent) = self.turn.priority().window() else {
            return Err(VmError::InvalidChoice.into());
        };
        let actor = request.player;
        let chooser = request.origin.actor;
        let forced = grant
            .id
            .is_some_and(|id| id.value == "declared_site_ignore_all");
        let zone = match grant.origin_zones.as_slice() {
            [zone] if zone.name == "hand" => SeatZone::Hand,
            [zone] if zone.name == "trash" => SeatZone::Trash,
            [zone] if zone.name == "deck" => SeatZone::Deck,
            [zone] if zone.name == "banish" => SeatZone::Banish,
            _ => return Err(VmError::InvalidChoice.into()),
        };
        let source = self
            .zones()
            .owned(actor, zone)
            .ok_or(VmError::InvalidChoice)?;
        let entry = self
            .turn
            .priority()
            .chain()
            .last()
            .filter(|e| e.id == parent && e.controller == chooser)
            .ok_or(VmError::InvalidChoice)?;
        if request.origin.chain_item != Some(parent.get())
            || (chooser != actor && !forced)
            || !matches!(grant.timing, TimingRef::Immediate)
            || !matches!(grant.duration, GrantDurationRef::Static)
            || grant.condition.is_some()
            || grant.exit_replacement.is_some()
            || self.instructed_units.selected.is_some()
            || self.instructed_units.staged.is_some()
        {
            return Err(VmError::InvalidChoice.into());
        }
        let filter = grant
            .target_filter
            .ok_or(VmError::Malformed("missing unit play filter"))?;
        let view = self.view();
        let eval = tcg_ir::eval::EvalContext {
            actor,
            source: request.origin.source,
            host: &view,
            pack: self.pack,
            program: tcg_ir::RuleProgram::new(self.pack, request.grant.slot)?,
            registers,
            inputs,
            targets,
        };
        // A replaced return keeps the same object. The next comparison uses
        // its live value, falling back to the bound last value after a move.
        let refreshed;
        let eval = if let Some((binding, target)) = self
            .rules
            .gear_activations
            .retained_return_binding(request.grant.slot)
            && let Some([unit]) = targets.get(&target).map(Vec::as_slice)
            && view
                .entity_zone(*unit)
                .is_some_and(|z| self.is_board_zone(z))
        {
            let (name, value) =
                tcg_ir::vm::evaluate_binding(&eval, binding, request.origin.chain_item)?;
            let mut current = registers.clone();
            current.insert(name, value);
            refreshed = current;
            tcg_ir::eval::EvalContext {
                registers: &refreshed,
                ..eval
            }
        } else {
            eval
        };
        let payment = match grant.cost_override {
            CostOverrideRef::Free if forced => InstructedPayment::IgnoreAll,
            CostOverrideRef::Free => InstructedPayment::Free,
            CostOverrideRef::Discount(costs) => {
                let [cost] = costs.as_slice() else {
                    return Err(VmError::InvalidChoice.into());
                };
                if cost.resource.id != u32::from(self.rules.runes.energy().0)
                    || cost.floor.unwrap_or_default() != 0
                {
                    return Err(VmError::InvalidChoice.into());
                }
                InstructedPayment::ReduceEnergy(u32::try_from(eval.int(cost.amount.index)?)?)
            }
            _ => return Err(VmError::InvalidChoice.into()),
        };
        let mut unit_site_override = None;
        let mut allow_spells = false;
        let location = match grant.id.map(|id| id.value) {
            None => InstructedLocation::Normal,
            Some("source_site_for_units") => {
                if forced || zone != SeatZone::Hand || payment != InstructedPayment::Free {
                    return Err(VmError::InvalidChoice.into());
                }
                let ava_site = view
                    .entity_zone(request.origin.source)
                    .filter(|&site| self.zones().is_battlefield(self.world(), site));
                unit_site_override = Some(ava_site);
                allow_spells = true;
                InstructedLocation::Normal
            }
            Some("declared_site_ignore_all") => {
                if chooser == actor
                    || zone != SeatZone::Hand
                    || payment != InstructedPayment::IgnoreAll
                    || self
                        .information
                        .publicly_revealed_hand(self.world(), parent, actor)
                        .is_none()
                {
                    return Err(VmError::InvalidChoice.into());
                }
                let Item::Spell(spell) = &entry.payload else {
                    return Err(VmError::InvalidChoice.into());
                };
                let [selection] = spell.paid.targets.as_slice() else {
                    return Err(VmError::InvalidChoice.into());
                };
                let [field] = selection.objects.as_slice() else {
                    return Err(VmError::InvalidChoice.into());
                };
                let relation = self.rules.symbols.rel_site.ok_or(VmError::InvalidChoice)?;
                let Some(site) = view.associated_zone(relation, *field) else {
                    return Ok(HostStep::Complete(applied(0, None)));
                };
                if !self.zones().is_battlefield(self.world(), site) {
                    return Ok(HostStep::Complete(applied(0, None)));
                }
                InstructedLocation::Fixed(site)
            }
            Some("controlled_battlefields") => {
                let locked = match &entry.payload {
                    Item::Spell(spell) => match spell.origin() {
                        crate::spells::SpellOrigin::Concealed { site, .. } => Some(site),
                        _ => None,
                    },
                    _ => None,
                };
                InstructedLocation::ControlledSites(locked)
            }
            _ => return Err(VmError::InvalidChoice.into()),
        };
        let rules = DirectedUnit {
            parent,
            player: actor,
            instruction: UnitPlayInstruction {
                source,
                location,
                payment,
            },
        };
        let spell_type = self.rules.symbols.card_type_spell;
        let gear_type = self.rules.deployment.play_card_type(DeploymentKind::Gear);
        let mut eligible = Vec::new();
        let mut eligible_spells = Vec::new();
        for &id in self.world().members(source).unwrap_or_default() {
            let card = self.world().bind_entity(id).ok_or(VmError::InvalidChoice)?;
            if !eval.filter(filter.index, card)? {
                continue;
            }
            if view.has_card_type(card, self.rules.instructed_units.unit_type) == Some(true)
                || (!forced
                    && matches!(zone, SeatZone::Hand | SeatZone::Deck | SeatZone::Banish)
                    && view.has_card_type(card, gear_type) == Some(true))
            {
                eligible.push(card);
            } else if allow_spells
                && spell_type.is_some_and(|kind| view.has_card_type(card, kind) == Some(true))
            {
                eligible_spells.push(card);
            }
        }
        let mut actions = Vec::new();
        if forced {
            eligible.sort_by_key(|&card| view.card_definition(card).map(|id| id.0));
        }
        for card in eligible {
            let card_rules = if self.has_card_type(card, self.rules.instructed_units.unit_type)
                == Some(true)
                && let Some(site_override) = unit_site_override
            {
                let Some(site) = site_override else {
                    continue;
                };
                DirectedUnit {
                    instruction: UnitPlayInstruction {
                        location: InstructedLocation::Fixed(site),
                        ..rules.instruction
                    },
                    ..rules
                }
            } else {
                rules
            };
            if let Some(choice) = self
                .instructed_destinations(card_rules, card, false)?
                .first()
            {
                actions.push(ActionSpec {
                    kind: SELECT_INSTRUCTED_UNIT,
                    subject: Some(card),
                    cost_ref: u16::try_from(choice.cost.power)?,
                    ..ActionSpec::default()
                });
            }
        }
        if allow_spells && !eligible_spells.is_empty() {
            let actor_trash = self
                .zones()
                .owned(actor, SeatZone::Trash)
                .ok_or(VmError::InvalidChoice)?;
            for card in eligible_spells {
                let permission = crate::spells::InstructedSpellPermission {
                    parent,
                    actor,
                    origin: crate::spells::SpellOrigin::InstructedHand,
                    source: card,
                    exit: actor_trash,
                    energy_reduction: 0,
                    waive_energy: true,
                    waive_power: true,
                    total_discount: 0,
                    staged: false,
                };
                if let Some(option) = self.preview_scoped_spell(permission)? {
                    actions.push(ActionSpec {
                        kind: SELECT_INSTRUCTED_UNIT,
                        subject: Some(card),
                        cost_ref: u16::try_from(option.power)?,
                        ..ActionSpec::default()
                    });
                }
            }
        }
        Ok(
            match self.offer_candidates_ext(
                request.origin,
                rules,
                unit_site_override,
                allow_spells,
                actions,
                request.optional,
                Vec::new(),
            )? {
                HostStep::Complete(()) => HostStep::Complete(applied(0, None)),
                HostStep::NeedChoice { request, payload } => {
                    HostStep::NeedChoice { request, payload }
                }
            },
        )
    }

    fn offer_unit(
        &mut self,
        origin: Origin,
        rules: DirectedUnit,
        energy: i64,
        power: i64,
        optional: bool,
    ) -> Result<HostStep<()>> {
        let source = rules.instruction.source;
        let candidates = self
            .world()
            .members(source)
            .unwrap_or_default()
            .iter()
            .filter_map(|&card| {
                let reference = self.world().bind_entity(card)?;
                let entity = self.world().resolve_entity(reference)?;
                has_type(
                    &self.pack.cards[entity.definition.0 as usize],
                    self.rules.instructed_units.unit_type,
                )
                .then_some((reference, entity.definition))
            })
            .collect::<Vec<_>>();
        let mut actions = Vec::new();
        for (card, definition) in candidates {
            let printed = printed_box(self.pack, definition)?;
            let printed_power = i64::from(printed.power.printed().0);
            if energy >= 0 && i64::from(printed.energy) > energy
                || power >= 0 && printed_power > power
            {
                continue;
            }
            if let Some(choice) = self.instructed_destinations(rules, card, false)?.first() {
                actions.push(ActionSpec {
                    kind: SELECT_INSTRUCTED_UNIT,
                    subject: Some(card),
                    cost_ref: u16::try_from(choice.cost.power)?,
                    ..ActionSpec::default()
                });
            }
        }
        self.offer_candidates(origin, rules, actions, optional, Vec::new())
    }

    fn offer_candidates(
        &mut self,
        origin: Origin,
        rules: DirectedUnit,
        actions: Vec<ActionSpec>,
        optional: bool,
        revealed: Vec<EntityRef>,
    ) -> Result<HostStep<()>> {
        self.offer_candidates_ext(origin, rules, None, false, actions, optional, revealed)
    }

    #[allow(clippy::too_many_arguments)]
    fn offer_candidates_ext(
        &mut self,
        origin: Origin,
        rules: DirectedUnit,
        unit_site_override: Option<Option<ZoneId>>,
        allow_spells: bool,
        mut actions: Vec<ActionSpec>,
        optional: bool,
        revealed: Vec<EntityRef>,
    ) -> Result<HostStep<()>> {
        if actions.is_empty() {
            if !revealed.is_empty() {
                self.recycle_revealed(origin, revealed)?;
            }
            return Ok(HostStep::Complete(()));
        }
        let candidates = actions.iter().filter_map(|action| action.subject).collect();
        let kind = if optional {
            actions.push(ActionSpec {
                kind: DECLINE_INSTRUCTED_UNIT,
                ..ActionSpec::default()
            });
            ChoiceKind::Entities {
                candidates,
                min: 0,
                max: 1,
                visibility: SelectionVisibility::PrivateSearch,
            }
        } else {
            ChoiceKind::Entity {
                candidates,
                visibility: SelectionVisibility::PrivateSearch,
            }
        };
        let request = ChoiceRequest {
            player: origin.actor,
            kind,
        };
        self.instructed_units.selected = Some(UnitSelection {
            rules,
            unit_site_override,
            allow_spells,
            origin,
            revealed,
            actions,
            ballot: None,
        });
        Ok(HostStep::NeedChoice {
            request,
            payload: SELECT_UNIT,
        })
    }

    fn instruction_word(&self, word: u32) -> Result<&str> {
        self.pack
            .strings
            .get(word as usize)
            .map(|value| value.as_str())
            .ok_or_else(|| VmError::Malformed("instructed play text").into())
    }

    pub(super) fn banish_activation_source(
        &mut self,
        actor: SeatId,
        gear: EntityRef,
    ) -> Result<()> {
        let banish = self
            .rules
            .symbols
            .zone_banish
            .ok_or(MatchError::MissingSymbol("banish"))?;
        if self.return_to_owners(actor, &[gear], banish)?.actual_count != 1 {
            return Err(BallotError::InvalidOption.into());
        }
        self.refresh_witness_layers()
    }

    /// Only the paid source's incarnation can reach its links. The grant is
    /// evaluated once, then each surviving card takes the ordinary destination,
    /// optional additional costs and response path of an instructed unit.
    pub(super) fn offer_bound_units(
        &mut self,
        request: tcg_ir::vm::OfferPlayRequest,
        grant: tcg_ir::play_spec::PlayGrantRef<'_>,
        registers: &tcg_ir::vm::Bindings,
        inputs: &tcg_ir::vm::Bindings,
        targets: &tcg_ir::vm::TargetBindings,
    ) -> Result<HostStep<VmOutcome>> {
        use tcg_ir::play_spec::{GrantDurationRef, TimingRef};
        let Window::Resolving(parent) = self.turn.priority().window() else {
            return Err(VmError::InvalidChoice.into());
        };
        let actor = request.player;
        if request.origin.chain_item != Some(parent.get())
            || request.origin.actor != actor
            || request.optional
            || !matches!(grant.timing, TimingRef::Immediate)
            || !matches!(grant.duration, GrantDurationRef::Static)
            || grant.condition.is_some()
            || grant.exit_replacement.is_some()
        {
            return Err(VmError::InvalidChoice.into());
        }
        let filter = grant.target_filter.ok_or(VmError::InvalidChoice)?;
        let source = request.origin.source;
        let view = self.view().with_link_snapshot(source);
        let eval = tcg_ir::eval::EvalContext {
            actor,
            source,
            host: &view,
            pack: self.pack,
            program: tcg_ir::RuleProgram::new(self.pack, request.grant.slot)?,
            registers,
            inputs,
            targets,
        };
        let mut linked = Vec::new();
        for card in view.entities() {
            if view.entity_zone(card).and_then(|zone| view.zone_kind(zone))
                == Some(grant.origin_zones[0].id)
                && view.has_card_type(card, self.rules.instructed_units.unit_type) == Some(true)
                && eval.filter(filter.index, card).map_err(VmError::from)?
            {
                linked.push((parent, actor, card));
            }
        }
        let count = i32::try_from(linked.len())?;
        self.instructed_units.bound.extend(linked);
        Ok(HostStep::Complete(applied(count, None)))
    }

    pub(super) fn stage_linked_play(
        &mut self,
        parent: ChainId,
        player: SeatId,
        source: EntityRef,
    ) -> Result<()> {
        let Some(entry) = self.world().resolve_entity(source) else {
            return Ok(());
        };
        let banish = self
            .zones()
            .owned(entry.owner, SeatZone::Banish)
            .ok_or(VmError::InvalidChoice)?;
        if self.entity_zone(source) != Some(banish) {
            return Ok(());
        }
        self.stage_instructed_unit(
            DirectedUnit {
                parent,
                player,
                instruction: UnitPlayInstruction {
                    source: banish,
                    location: InstructedLocation::Normal,
                    payment: InstructedPayment::Free,
                },
            },
            source,
        )
    }

    fn stage_instructed_unit(&mut self, rules: DirectedUnit, source: EntityRef) -> Result<()> {
        let old = source;
        let chain = self
            .zones()
            .owned(rules.player, SeatZone::Chain)
            .ok_or(VmError::InvalidChoice)?;
        let source = move_unit(&mut self.entry.world, source, chain, rules.player)?;
        self.rebind_after_entry_source(old, source);
        let unit = StagedUnit {
            rules,
            source,
            ballot: None,
        };
        if self.instructed_units.staged.is_none() {
            self.instructed_units.staged = Some(unit);
        } else {
            self.instructed_units.staged_queue.push_back(unit);
        }
        Ok(())
    }

    pub(super) fn resume_instructed_unit(
        &mut self,
        origin: Origin,
        payload: ResumePayload,
        answer: &ChoiceAnswer,
    ) -> std::result::Result<HostStep<()>, VmError> {
        let Some(selection) = &self.instructed_units.selected else {
            return Err(VmError::InvalidChoice);
        };
        let ChoiceAnswer::Entities(cards) = answer else {
            return Err(VmError::InvalidChoice);
        };
        if payload != SELECT_UNIT || selection.origin != origin {
            return Err(VmError::InvalidChoice);
        }
        if cards.is_empty()
            && selection
                .actions
                .iter()
                .any(|action| action.kind == DECLINE_INSTRUCTED_UNIT)
        {
            let selection = self
                .instructed_units
                .selected
                .take()
                .expect("validated selection");
            if !selection.revealed.is_empty() {
                self.recycle_revealed(origin, selection.revealed)
                    .map_err(host_error)?;
            }
            self.rebuild_observers(None).map_err(host_error)?;
            return Ok(HostStep::Complete(()));
        }
        let [source] = cards.as_slice() else {
            return Err(VmError::InvalidChoice);
        };
        if !selection
            .actions
            .iter()
            .any(|action| action.subject == Some(*source))
        {
            return Err(VmError::InvalidChoice);
        }
        let mut rules = selection.rules;
        let unit_site_override = selection.unit_site_override;
        let allow_spells = selection.allow_spells;
        if !selection.revealed.is_empty() {
            let revealed = selection.revealed.clone();
            self.commit_revealed_play(origin, rules, *source, revealed)
                .map_err(host_error)?;
            self.instructed_units.selected = None;
            self.rebuild_observers(None).map_err(host_error)?;
            return Ok(HostStep::Complete(()));
        }
        if allow_spells
            && self
                .rules
                .symbols
                .card_type_spell
                .is_some_and(|kind| self.has_card_type(*source, kind) == Some(true))
        {
            if self.facts.instructed_spell.is_some() {
                return Err(VmError::InvalidChoice);
            }
            let actor = rules.player;
            let chain = self
                .zones()
                .owned(actor, SeatZone::Chain)
                .ok_or(VmError::InvalidChoice)?;
            let exit = self
                .owner(*source)
                .and_then(|owner| self.zones().owned(owner, SeatZone::Trash))
                .ok_or(VmError::InvalidChoice)?;
            let preview = crate::spells::InstructedSpellPermission {
                parent: rules.parent,
                actor,
                origin: crate::spells::SpellOrigin::InstructedHand,
                source: *source,
                exit,
                energy_reduction: 0,
                waive_energy: true,
                waive_power: true,
                total_discount: 0,
                staged: false,
            };
            if self
                .preview_scoped_spell(preview)
                .map_err(host_error)?
                .is_none()
            {
                return Err(VmError::InvalidChoice);
            }
            let moved =
                move_unit(&mut self.entry.world, *source, chain, actor).map_err(host_error)?;
            self.facts.instructed_spell = Some(crate::spells::InstructedSpellPermission {
                source: moved,
                staged: true,
                ..preview
            });
            self.instructed_units.selected = None;
            self.rebuild_observers(None).map_err(host_error)?;
            return Ok(HostStep::Complete(()));
        }
        if self.has_card_type(*source, self.rules.instructed_units.unit_type) == Some(true)
            && let Some(site_override) = unit_site_override
        {
            let Some(site) = site_override else {
                return Err(VmError::InvalidChoice);
            };
            rules.instruction.location = InstructedLocation::Fixed(site);
        }
        if self
            .instructed_destinations(rules, *source, false)
            .map_err(host_error)?
            .is_empty()
        {
            return Err(VmError::InvalidChoice);
        }
        self.stage_instructed_unit(rules, *source)
            .map_err(host_error)?;
        self.instructed_units.selected = None;
        self.rebuild_observers(None).map_err(host_error)?;
        Ok(HostStep::Complete(()))
    }

    pub(super) fn sync_instructed_unit(&mut self, progress: &Progress) -> Result<()> {
        let (Some(choice), Progress::NeedChoice(ballot)) =
            (&self.instructed_units.selected, progress)
        else {
            return Ok(());
        };
        if choice
            .ballot
            .is_some_and(|(_, ticket)| ballot.ticket == ticket)
        {
            return Ok(());
        }
        let (active, actions) = (choice.origin.actor, choice.actions.clone());
        let request = self.next_priority_request()?;
        self.rebuild_observers(Some(ProjectionBallot {
            active,
            schema: ChoiceSchema::Option,
            actions: &actions,
        }))?;
        self.priority_sequence = request.get();
        self.instructed_units
            .selected
            .as_mut()
            .expect("selection still pending")
            .ballot = Some((request, ballot.ticket));
        Ok(())
    }

    pub(super) fn open_instructed_unit_destination(&mut self, parent: ChainId) -> Result<bool> {
        if self.instructed_units.staged.is_none()
            && let Some(index) = self
                .instructed_units
                .staged_queue
                .iter()
                .position(|child| child.rules.parent == parent)
        {
            self.instructed_units.staged = self.instructed_units.staged_queue.remove(index);
        }
        while self.instructed_units.staged.is_none()
            && let Some(index) = self
                .instructed_units
                .bound
                .iter()
                .position(|&(id, _, _)| id == parent)
        {
            let (_, actor, card) = self.instructed_units.bound.remove(index);
            self.stage_linked_play(parent, actor, card)?;
        }
        let Some(child) = self.instructed_units.staged.clone() else {
            return Ok(false);
        };
        if child.rules.parent != parent {
            return Ok(false);
        }
        if self.show_off_ballot().is_some() {
            return Ok(true);
        }
        let active = child.rules.player;
        if child.ballot.is_some()
            && self.entry.observers[usize::from(active.index())].is_current(self.world())
        {
            return Ok(true);
        }
        let mut actions: Vec<_> = self
            .instructed_destinations(child.rules, child.source, true)?
            .into_iter()
            .map(|choice| ActionSpec {
                kind: SELECT_INSTRUCTED_UNIT_DESTINATION,
                subject: Some(child.source),
                aux: u16::from(choice.zone.0),
                flags: if choice.discount_mask == 0 {
                    choice.acceleration as u16
                } else {
                    0x8000 | choice.discount_mask
                },
                ..ActionSpec::default()
            })
            .collect();
        // CR 164.2.b, 357.1.a. Keep existing destination indices. A player
        // paying one wildcard may choose which physical rune to recycle.
        // A funded pool would require a separate allocation decision.
        if matches!(child.rules.instruction.payment, InstructedPayment::AnyPower)
            && !self.rules.compat.prior_wave_four()
            && RuneDomain::ALL
                .into_iter()
                .map(|d| self.rules.runes.power(d))
                .chain([self.rules.runes.wild()])
                .all(|res| self.resources.amount(active, res) == Some(0))
        {
            let base = actions.len();
            let mut has_rune = false;
            for rune in self.rules.runes.available_actions(self.world(), active) {
                if rune.kind == RuneActionKind::Recycle {
                    has_rune = true;
                    for i in 0..base {
                        if actions[i].flags == 0 {
                            actions.push(ActionSpec {
                                target: Some(rune.source),
                                ..actions[i]
                            });
                        }
                    }
                }
            }
            if !self.rules.compat.prior_wave_five() {
                for gear in self.instructed_power_activations(active, child.source)? {
                    for i in 0..base {
                        if actions[i].flags == 0 {
                            actions.push(ActionSpec {
                                target: Some(gear.source),
                                ..actions[i]
                            });
                        }
                    }
                }
                if !has_rune {
                    actions.retain(|action| action.flags != 0 || action.target.is_some());
                }
            }
            u16::try_from(actions.len()).map_err(|_| BallotError::TooManyChoices)?;
        }
        if actions.is_empty() {
            if self.is_live(child.source) {
                let owner = self
                    .world()
                    .resolve_entity(child.source)
                    .ok_or(VmError::InvalidChoice)?
                    .owner;
                move_unit(
                    &mut self.entry.world,
                    child.source,
                    child.rules.instruction.source,
                    owner,
                )?;
            }
            self.instructed_units.staged = None;
            self.rebuild_observers(None)?;
            return self.open_instructed_unit_destination(parent);
        }
        let request = self.next_priority_request()?;
        self.rebuild_observers(Some(ProjectionBallot {
            active,
            schema: ChoiceSchema::Option,
            actions: &actions,
        }))?;
        self.priority_sequence = request.get();
        self.instructed_units
            .staged
            .as_mut()
            .expect("staged unit still pending")
            .ballot = Some((request, actions));
        Ok(true)
    }

    fn instructed_destinations(
        &mut self,
        rule: DirectedUnit,
        source: EntityRef,
        staged: bool,
    ) -> Result<Vec<InstructedDestination>> {
        let actor = rule.player;
        self.permanent_destinations(actor, source, rule.instruction, staged)
    }

    pub(super) fn permanent_destinations(
        &mut self,
        actor: SeatId,
        source: EntityRef,
        instruction: UnitPlayInstruction,
        staged: bool,
    ) -> Result<Vec<InstructedDestination>> {
        let mut result = self.priced_destinations(actor, source, instruction, staged)?;
        if self.has_card_type(
            source,
            self.rules.deployment.play_card_type(DeploymentKind::Gear),
        ) == Some(true)
        {
            for mask in self.gear_discount_masks(actor)? {
                self.select_gear_discounts(actor, mask)?;
                let discounted = self.priced_destinations(actor, source, instruction, staged);
                self.facts.selected_gear_discounts.clear();
                result.extend(discounted?.into_iter().map(|mut option| {
                    option.discount_mask = mask;
                    option
                }));
            }
        }
        Ok(result)
    }

    fn priced_destinations(
        &mut self,
        actor: SeatId,
        source: EntityRef,
        instruction: UnitPlayInstruction,
        staged: bool,
    ) -> Result<Vec<InstructedDestination>> {
        let zones = self.zones();
        let base = zones
            .owned(actor, SeatZone::Base)
            .ok_or(VmError::InvalidChoice)?;
        let destinations = std::iter::once(base)
            .chain(zones.active_battlefields(self.world()))
            .collect::<Vec<_>>();
        let board = DeploymentBoard {
            board: &self.board,
            fields: &self.fields[..2 + usize::from(self.additional_battlefield.is_some())],
            services: BoardServices {
                history: self.turn.history(),
                resources: None,
                facts: &self.facts,
            },
        };
        let context = DeploymentContext {
            world: &mut self.entry.world,
            pools: &mut self.resources,
            runes: &self.rules.runes,
            board: &board,
        };
        let mut result = Vec::new();
        for &destination in &destinations {
            let choice = DeploymentChoice {
                actor,
                source,
                destination,
                accelerate: false,
            };
            if let Some((energy, power)) = self.rules.deployment.quote_instructed_unit(
                &context,
                self.turn.priority(),
                choice,
                instruction,
                staged,
            )? {
                result.push(InstructedDestination {
                    zone: destination,
                    cost: ActionCost { energy, power },
                    acceleration: DeploymentAcceleration::Declined,
                    discount_mask: 0,
                });
            }
        }
        if staged {
            let rebates = board.optional_cost_rebates(context.world, actor);
            let card = context
                .world
                .resolve_entity(source)
                .ok_or(VmError::InvalidChoice)?
                .definition;
            for destination in destinations {
                let experience = self
                    .rules
                    .deployment
                    .offers_experience(card)
                    .then_some(DeploymentAcceleration::Experience);
                for acceleration in self
                    .rules
                    .deployment
                    .entry_choices(card, rebates)
                    .iter()
                    .copied()
                    .chain(experience)
                {
                    let choice = DeploymentChoice {
                        actor,
                        source,
                        destination,
                        accelerate: acceleration.elected(),
                    };
                    if let Some((energy, power)) =
                        self.rules.deployment.quote_instructed_acceleration(
                            &context,
                            self.turn.priority(),
                            choice,
                            instruction,
                            acceleration,
                        )?
                    {
                        result.push(InstructedDestination {
                            zone: destination,
                            cost: ActionCost { energy, power },
                            acceleration,
                            discount_mask: 0,
                        });
                    }
                }
            }
        }
        Ok(result)
    }

    pub fn submit_instructed_unit(
        &mut self,
        actor: SeatId,
        response: PriorityResponse,
    ) -> Result<InstructedUnitSubmission> {
        let (request, owner, step) = self
            .instructed_units
            .prompt()
            .ok_or(BallotError::StaleRequest)?;
        if actor != owner {
            return Err(BallotError::WrongSeat.into());
        }
        if request != response.request {
            return Err(BallotError::StaleRequest.into());
        }
        let (actions, ticket) = if let Some((_, _, actions)) = &self.instructed_units.payment {
            (actions, None)
        } else {
            match step {
                InstructedUnitStep::Card => {
                    let selection = self
                        .instructed_units
                        .selected
                        .as_ref()
                        .ok_or(BallotError::StaleRequest)?;
                    (
                        &selection.actions,
                        selection.ballot.map(|(_, ticket)| ticket),
                    )
                }
                InstructedUnitStep::Destination => {
                    let child = self
                        .instructed_units
                        .staged
                        .as_ref()
                        .ok_or(BallotError::StaleRequest)?;
                    (
                        &child.ballot.as_ref().ok_or(BallotError::StaleRequest)?.1,
                        None,
                    )
                }
            }
        };
        let index = usize::from(response.option);
        let expected = *actions.get(index).ok_or(BallotError::InvalidOption)?;
        let observer = &self.entry.observers[usize::from(actor.index())];
        let projected = observer
            .observe_view()
            .candidates
            .and_then(|actions| actions.get(index))
            .filter(|action| {
                action.kind == expected.kind
                    && action.aux == expected.aux
                    && action.flags == expected.flags
                    && action.cost_ref == expected.cost_ref
            })
            .ok_or(BallotError::StaleProjection)?;
        let source = projected
            .subject
            .and_then(|handle| observer.resolve_handle(self.world(), handle));
        if !observer.is_current(self.world())
            || source != expected.subject
            || projected.target.is_some() != expected.target.is_some()
            || projected
                .target
                .and_then(|h| observer.resolve_handle(self.world(), h))
                != expected.target
            || projected.subject.is_some() != source.is_some()
        {
            return Err(BallotError::StaleProjection.into());
        }
        if let Some((_, play, _)) = self.instructed_units.payment.take() {
            if let Some(source) = source {
                let play = if matches!(
                    play.rules.instruction.location,
                    InstructedLocation::OriginalOrBase(_)
                ) {
                    let index = self
                        .instructed_units
                        .pending
                        .iter()
                        .position(|entry| {
                            entry.source == source
                                && entry.rules.parent == play.rules.parent
                                && entry.rules.player == actor
                        })
                        .ok_or(BallotError::StaleRequest)?;
                    self.instructed_units.pending.remove(index)
                } else {
                    play
                };
                self.stage_pending_play(play)?;
            }
            self.rebuild_observers(None)?;
            return Ok(InstructedUnitSubmission::PaymentDecision);
        }
        if let Some(ticket) = ticket {
            return self
                .run_effect(|vm, host| {
                    vm.resume(
                        host,
                        ticket,
                        actor,
                        &ChoiceAnswer::Entities(source.into_iter().collect()),
                    )
                })
                .map(InstructedUnitSubmission::Effect);
        }
        let source = source.ok_or(BallotError::StaleProjection)?;
        let destination = ZoneId(u8::try_from(expected.aux)?);
        let acceleration = if expected.flags & 0x8000 != 0 {
            self.select_gear_discounts(actor, expected.flags & 0x7fff)?;
            DeploymentAcceleration::Declined
        } else {
            DeploymentAcceleration::from_flags(expected.flags).ok_or(BallotError::InvalidOption)?
        };
        if let Some(PrioritySubmission::ShowOff(request)) =
            self.offer_instructed_show_off(actor, source, destination, acceleration)?
        {
            self.instructed_units
                .staged
                .as_mut()
                .expect("Show Off keeps the staged unit")
                .ballot = None;
            return Ok(InstructedUnitSubmission::ShowOff(request));
        }
        let submission = if let Some(payment_source) = expected.target {
            // Produce the selected power and finalize the ordinary play as
            // one transaction. A rejected declaration cannot consume a rune or gear.
            let mut next = self.clone();
            if next.zones().owned(actor, SeatZone::Runes) == next.entity_zone(payment_source) {
                next.rules.runes.pay_trigger_cost(
                    &mut next.entry.world,
                    &mut next.resources,
                    actor,
                    source,
                    &tcg_core::play::CostBundle {
                        stages: vec![vec![
                            RuneAction {
                                source: payment_source,
                                kind: RuneActionKind::Recycle,
                            }
                            .as_payment(),
                        ]],
                    },
                )?;
                let result = next.commit_instructed_unit_destination(destination, acceleration)?;
                *self = next;
                result
            } else {
                if next.rules.compat.prior_wave_five() {
                    return Err(BallotError::InvalidOption.into());
                }
                let activation = next
                    .instructed_power_activations(actor, source)?
                    .into_iter()
                    .find(|action| action.source == payment_source)
                    .ok_or(BallotError::StaleRequest)?;
                let prior = next.pre_resource_snapshot(activation.source);
                let start = next.pending_triggers.len();
                let added = {
                    let board = DeploymentBoard {
                        board: &next.board,
                        fields: &next.fields
                            [..2 + usize::from(next.additional_battlefield.is_some())],
                        services: BoardServices {
                            history: next.turn.history(),
                            resources: None,
                            facts: &next.facts,
                        },
                    };
                    next.rules.deployment.legend_resources().commit_activation(
                        &mut next.entry.world,
                        &mut next.resources,
                        actor,
                        activation,
                        &board,
                        next.turn.priority().showdown().is_some(),
                    )?
                };
                next.capture_resource_activation(&added, prior)?;
                let deferred: Vec<_> = next.pending_triggers.drain(start..).collect();
                let result = next.commit_instructed_unit_destination(destination, acceleration)?;
                next.pending_triggers.extend(deferred);
                *self = next;
                result
            }
        } else {
            self.commit_instructed_unit_destination(destination, acceleration)?
        };
        match submission {
            PrioritySubmission::Deployment(id) => Ok(InstructedUnitSubmission::Queued(id)),
            PrioritySubmission::DeploymentObject(request) => {
                Ok(InstructedUnitSubmission::Object(request))
            }
            _ => Err(BallotError::StaleRequest.into()),
        }
    }

    pub(super) fn commit_instructed_unit_destination(
        &mut self,
        destination: ZoneId,
        acceleration: DeploymentAcceleration,
    ) -> Result<PrioritySubmission> {
        let child = self
            .instructed_units
            .staged
            .clone()
            .ok_or(BallotError::StaleRequest)?;
        let submission = self.commit_instructed_permanent(
            child.rules.parent,
            DeploymentChoice {
                actor: child.rules.player,
                source: child.source,
                destination,
                accelerate: acceleration.elected(),
            },
            child.rules.instruction,
            acceleration,
        )?;
        self.instructed_units.staged = None;
        Ok(submission)
    }

    pub(super) fn commit_instructed_permanent(
        &mut self,
        parent: ChainId,
        choice: DeploymentChoice,
        instruction: UnitPlayInstruction,
        acceleration: DeploymentAcceleration,
    ) -> Result<PrioritySubmission> {
        use crate::deployment::InstructedCommit;
        let actor = choice.actor;
        let request = self.next_priority_request()?;
        let ordinal = self.next_ordinal(actor)?;
        let (history, priority) = self.turn.history_and_priority();
        priority.check_instructed_announcement(parent, actor)?;
        let board = DeploymentBoard {
            board: &self.board,
            fields: &self.fields[..2 + usize::from(self.additional_battlefield.is_some())],
            services: BoardServices {
                history,
                resources: None,
                facts: &self.facts,
            },
        };
        let item = self.rules.deployment.commit_instructed_unit(
            &mut DeploymentContext {
                world: &mut self.entry.world,
                pools: &mut self.resources,
                runes: &self.rules.runes,
                board: &board,
            },
            priority,
            choice,
            instruction,
            acceleration,
            request,
        )?;
        let id = match item {
            InstructedCommit::Paid(id) => id,
            InstructedCommit::Object(ballot) => {
                self.rebuild_observers(Some(ballot.projection()))?;
                self.projected_choice = ProjectedChoice::DeploymentObject(ballot);
                self.priority_sequence = request.get();
                return Ok(PrioritySubmission::DeploymentObject(request));
            }
        };
        self.continue_after_deployment(Window::CleaningUp(parent), id);
        self.record_announced(actor, id, ordinal)?;
        self.invalidate_priority_ballot();
        self.rebuild_observers(None)?;
        Ok(PrioritySubmission::Deployment(id))
    }

    fn instructed_power_activations(
        &self,
        actor: SeatId,
        source: EntityRef,
    ) -> Result<Vec<crate::legend_resources::LegendResourceAction>> {
        use crate::legend_resources::{
            ActivationCredit, LegendResourceAction, SpendContext, SpendPurpose,
        };
        let is_gear = self.has_card_type(
            source,
            self.rules.deployment.play_card_type(DeploymentKind::Gear),
        ) == Some(true);
        let purpose = if is_gear {
            SpendPurpose::GearPlay
        } else {
            SpendPurpose::UnitPlay
        };
        let spending = SpendContext::from_priority(purpose, self.turn.priority());
        let board = DeploymentBoard {
            board: &self.board,
            fields: &self.fields[..2 + usize::from(self.additional_battlefield.is_some())],
            services: BoardServices {
                history: self.turn.history(),
                resources: None,
                facts: &self.facts,
            },
        };
        let legends = self.rules.deployment.legend_resources();
        let price = crate::resources::BoxCost {
            energy: 0,
            power: crate::resources::PowerRequirement::OneOf {
                amount: 1,
                domains: crate::resources::DomainList::ALL,
            },
        };
        let mut unique: Vec<LegendResourceAction> = Vec::new();
        for action in legends.payment_options(self.world(), actor, &board, Some(spending))? {
            if action.banish.is_none()
                && matches!(action.value(), ActivationCredit::Fixed(1))
                && legends.useful(self.world(), action, false, true)
                && !unique
                    .iter()
                    .any(|existing| existing.source == action.source)
                && legends
                    .preview_credits(self.world(), &self.resources, actor, &[action])?
                    .is_some_and(|pools| {
                        legends
                            .quote_box_for(
                                &self.rules.runes,
                                self.world(),
                                &pools,
                                actor,
                                &price,
                                spending,
                                Some(source),
                            )
                            .is_some()
                    })
            {
                unique.push(action);
            }
        }
        Ok(unique)
    }

    // The committed permanent replaces its parent in the cleanup window. Carry
    // later plays of the same instruction across all object-payment branches.
    pub(super) fn continue_after_deployment(&mut self, window: Window, id: ChainId) {
        let Window::CleaningUp(parent) = window else {
            return;
        };
        for play in &mut self.instructed_units.pending {
            if play.rules.parent == parent {
                play.rules.parent = id;
            }
        }
        for (waiting, _, _) in &mut self.instructed_units.bound {
            if *waiting == parent {
                *waiting = id;
            }
        }
        for child in &mut self.instructed_units.staged_queue {
            if child.rules.parent == parent {
                child.rules.parent = id;
            }
        }
    }
}

fn move_unit(
    world: &mut WorldState,
    source: EntityRef,
    destination: ZoneId,
    controller: SeatId,
) -> Result<EntityRef> {
    let slot = u16::try_from(
        world
            .members(destination)
            .ok_or(WorldError::NoZone(destination))?
            .len(),
    )?;
    let mark = world.begin()?;
    if let Err(error) = world
        .move_entity(
            source.entity,
            Location {
                zone: destination,
                slot,
            },
            IncarnationChange::Advance,
        )
        .and_then(|()| world.set_controller(source.entity, controller))
    {
        world.rollback(mark)?;
        return Err(error.into());
    }
    world.commit(mark)?;
    world
        .bind_entity(source.entity)
        .ok_or_else(|| WorldError::NoEntity(source.entity).into())
}

fn host_error(error: impl std::fmt::Display) -> VmError {
    VmError::HostFailure(error.to_string())
}
