//! Authenticated optional disclosure and its paid play receipt.

#[path = "show_off/predict_many.rs"]
mod predict_many;

use std::collections::BTreeMap;

use tcg_core::observation::ActionSpec;
use tcg_ir::{
    play_spec::{DisclosureSecondaryRef, ObjectDisclosureRef, read_play_spec},
    vm::Immediate,
};

use super::*;
use crate::{
    resources::printed_box,
    spells::{PreparedRepeatedSpell, PreparedSpell, SpellTargetResponse},
};

pub const CHOOSE_SHOW_OFF: u16 = 0x289;
pub const SKIP_SHOW_OFF: u16 = 0x28a;
pub const CHOOSE_SHOW_OFF_SECONDARY: u16 = 0x28b;
pub use predict_many::{ORDER_SHOWN_DECK_CARD, RECYCLE_SHOWN_DECK_CARD};
pub(super) const READY_SECONDARY: &str = "ready_disclosed_selection";
pub(super) const PREDICT_POWER: &str = "predict_disclosed_power";
pub(super) const PREDICT_PREFIX: &str = "predict_deck_prefix";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ShowOffStep {
    Donor,
    Target,
    Secondary,
}

#[derive(Clone, Copy)]
pub struct ShowOffResponse<'a> {
    pub request: NonZeroU32,
    pub options: &'a [u16],
}

#[derive(Clone)]
pub(super) struct Selection {
    actor: SeatId,
    request: NonZeroU32,
    window: Window,
    actions: Vec<ActionSpec>,
    schema: ChoiceSchema,
}

impl Selection {
    fn projection(&self) -> ProjectionBallot<'_> {
        ProjectionBallot {
            active: self.actor,
            schema: self.schema,
            actions: &self.actions,
        }
    }

    fn bind(
        &self,
        world: &WorldState,
        window: Window,
        cache: &ObservationCache,
        actor: SeatId,
        response: ShowOffResponse<'_>,
    ) -> Result<Vec<Option<EntityRef>>> {
        let view = cache.observe_view();
        if self.actor != actor || view.viewer != actor {
            return Err(BallotError::WrongSeat.into());
        }
        if self.window != window
            || self.request != response.request
            || view.choice_schema != Some(self.schema)
            || !cache.is_current(world)
        {
            return Err(BallotError::StaleRequest.into());
        }
        let length = response.options.len();
        let valid_length = match self.schema {
            ChoiceSchema::Option => length == 1,
            ChoiceSchema::Set { min, max } => {
                (usize::from(min)..=usize::from(max)).contains(&length)
            }
            _ => false,
        };
        if !valid_length {
            return Err(BallotError::StaleRequest.into());
        }
        let observed = view.candidates.ok_or(BallotError::StaleRequest)?;
        let mut bound = Vec::with_capacity(length);
        for (position, &index) in response.options.iter().enumerate() {
            if response.options[..position].contains(&index) {
                return Err(BallotError::StaleRequest.into());
            }
            let expected = self
                .actions
                .get(usize::from(index))
                .ok_or(BallotError::StaleRequest)?;
            let candidate = observed
                .get(usize::from(index))
                .ok_or(BallotError::StaleRequest)?;
            let object = candidate
                .subject
                .and_then(|handle| cache.resolve_handle(world, handle));
            if (expected.kind, expected.subject) != (candidate.kind, object) {
                return Err(BallotError::StaleRequest.into());
            }
            bound.push(object);
        }
        Ok(bound)
    }
}

#[derive(Clone)]
pub(super) enum DisclosureSpell {
    Single(PreparedSpell),
    Repeated(PreparedRepeatedSpell),
}

#[derive(Clone)]
pub(super) enum ShowOffBallot {
    Donor {
        selection: Selection,
        play: DisclosurePlay,
    },
    Target(SpellTargetBallot),
    Secondary {
        selection: Selection,
        spell: DisclosureSpell,
        completed: Vec<Vec<EntityRef>>,
    },
}

#[derive(Clone, Copy)]
pub(super) enum DisclosurePlay {
    Priority(PriorityAction),
    Instructed {
        actor: SeatId,
        source: EntityRef,
        destination: ZoneId,
        acceleration: crate::deployment::DeploymentAcceleration,
    },
}

impl DisclosurePlay {
    fn source(self) -> Option<(SeatId, EntityRef)> {
        match self {
            Self::Priority(action) => disclosure_play(action),
            Self::Instructed { actor, source, .. } => Some((actor, source)),
        }
    }
}

impl ShowOffBallot {
    pub(super) fn source(&self) -> Option<EntityRef> {
        match self {
            Self::Donor { play, .. } => play.source().map(|(_, source)| source),
            Self::Target(ballot) => Some(ballot.option().source),
            Self::Secondary { spell, .. } => Some(match spell {
                DisclosureSpell::Single(spell) => spell.option().source,
                DisclosureSpell::Repeated(spell) => spell.option().source,
            }),
        }
    }

    pub(super) fn destination(&self) -> Option<ZoneId> {
        match self {
            Self::Donor {
                play: DisclosurePlay::Priority(PriorityAction::Deploy(option)),
                ..
            } => Some(option.choice.destination),
            Self::Donor {
                play: DisclosurePlay::Priority(PriorityAction::RevealUnit(option)),
                ..
            } => Some(option.choice.destination),
            Self::Donor {
                play: DisclosurePlay::Instructed { destination, .. },
                ..
            } => Some(*destination),
            _ => None,
        }
    }

    pub(super) fn selected_targets(&self) -> impl Iterator<Item = EntityRef> + '_ {
        let (targets, secondary) = match self {
            Self::Secondary {
                spell, completed, ..
            } => {
                let primary = match spell {
                    DisclosureSpell::Single(spell) => spell.choice().targets,
                    DisclosureSpell::Repeated(spell) => spell.groups(),
                };
                (primary, completed.as_slice())
            }
            Self::Donor { .. } | Self::Target(_) => (&[][..], &[][..]),
        };
        targets.iter().chain(secondary).flatten().copied()
    }

    pub(super) fn prompt(&self) -> (NonZeroU32, SeatId, ShowOffStep) {
        match self {
            Self::Donor { selection, .. } => {
                (selection.request, selection.actor, ShowOffStep::Donor)
            }
            Self::Target(ballot) => (ballot.request(), ballot.option().actor, ShowOffStep::Target),
            Self::Secondary { selection, .. } => {
                (selection.request, selection.actor, ShowOffStep::Secondary)
            }
        }
    }

    fn projection(&self) -> ProjectionBallot<'_> {
        match self {
            Self::Donor { selection, .. } | Self::Secondary { selection, .. } => {
                selection.projection()
            }
            Self::Target(ballot) => ballot.projection(),
        }
    }
}

#[derive(Clone)]
struct Disclosure {
    actor: SeatId,
    source: EntityRef,
    donor: EntityRef,
    power: u32,
    might: i32,
    secondary: Vec<Vec<EntityRef>>,
}

#[derive(Clone, Default)]
pub(super) struct ShowOff {
    draft: Option<Disclosure>,
    paid: BTreeMap<ChainId, Disclosure>,
    completed: BTreeMap<EntityRef, u32>,
    prediction: Option<predict_many::PrivatePrediction>,
}

impl ShowOff {
    /// Replacing secondary targets leaves the original disclosure intact.
    pub(super) fn remake_secondary(
        &mut self,
        id: ChainId,
        targets: Vec<Vec<EntityRef>>,
    ) -> std::result::Result<(), VmError> {
        if !targets.is_empty() {
            self.paid
                .get_mut(&id)
                .ok_or(VmError::InvalidChoice)?
                .secondary = targets;
        }
        Ok(())
    }

    pub(super) fn disclosed_might(&self, id: ChainId) -> Option<i32> {
        self.paid.get(&id).map(|receipt| receipt.might)
    }

    pub(super) fn disclosed_on(&self, id: ChainId) -> bool {
        self.paid.contains_key(&id)
    }

    pub(super) fn selected_donor(&self, source: EntityRef) -> Option<EntityRef> {
        self.draft
            .as_ref()
            .filter(|draft| draft.source == source)
            .map(|draft| draft.donor)
    }

    pub(super) fn has_private_prediction(&self) -> bool {
        self.prediction.is_some()
    }

    pub(super) fn attach_paid(
        &mut self,
        world: &WorldState,
        id: ChainId,
        source: EntityRef,
        actor: SeatId,
    ) {
        if self
            .draft
            .as_ref()
            .is_some_and(|draft| draft.actor == actor && world.same_object(source, draft.source))
            && let Some(draft) = self.draft.take()
        {
            self.paid.insert(id, draft);
        }
    }

    pub(super) fn cleanup(&mut self, chain: &[crate::priority::ChainEntry<Item>]) {
        self.paid
            .retain(|id, _| chain.iter().any(|item| item.id == *id));
    }

    pub(super) fn begin_turn(&mut self) {
        self.completed.clear();
    }
}

impl<'p, R: RngSource + Clone> Duel<'p, R> {
    pub(super) fn show_off_ballot(&self) -> Option<&ShowOffBallot> {
        match &self.projected_choice {
            ProjectedChoice::ShowOff(ballot) => Some(ballot.as_ref()),
            _ => None,
        }
    }

    pub(super) fn show_off_revealed_source(&self) -> Option<EntityRef> {
        match self.show_off_ballot() {
            Some(ShowOffBallot::Donor {
                play: DisclosurePlay::Priority(PriorityAction::RevealUnit(option)),
                ..
            }) => Some(option.choice.source),
            _ => None,
        }
    }

    pub(super) fn offer_show_off(
        &mut self,
        action: PriorityAction,
    ) -> Result<Option<PrioritySubmission>> {
        self.offer_disclosure(DisclosurePlay::Priority(action))
    }

    pub(super) fn offer_instructed_show_off(
        &mut self,
        actor: SeatId,
        source: EntityRef,
        destination: ZoneId,
        acceleration: crate::deployment::DeploymentAcceleration,
    ) -> Result<Option<PrioritySubmission>> {
        self.offer_disclosure(DisclosurePlay::Instructed {
            actor,
            source,
            destination,
            acceleration,
        })
    }

    fn offer_disclosure(&mut self, play: DisclosurePlay) -> Result<Option<PrioritySubmission>> {
        let Some((actor, source)) = play.source() else {
            return Ok(None);
        };
        let Some(rule) = self.disclosure_rule(source)? else {
            return Ok(None);
        };
        let mut actions = self
            .disclosure_donors(actor, source, rule)
            .into_iter()
            .map(|subject| ActionSpec {
                kind: CHOOSE_SHOW_OFF,
                subject: Some(subject),
                ..ActionSpec::default()
            })
            .collect::<Vec<_>>();
        if actions.is_empty() {
            return Ok(None);
        }
        actions.push(ActionSpec {
            kind: SKIP_SHOW_OFF,
            ..ActionSpec::default()
        });
        let selection = Selection {
            actor,
            request: self.next_priority_request()?,
            window: self.turn.priority().window(),
            actions,
            schema: ChoiceSchema::Option,
        };
        self.publish_show_off(ShowOffBallot::Donor { selection, play })
            .map(Some)
    }

    fn disclosure_rule(&self, source: EntityRef) -> Result<Option<ObjectDisclosureRef<'p>>> {
        let Some(definition) = self
            .entry
            .world
            .resolve_entity(source)
            .map(|entity| entity.definition)
        else {
            return Ok(None);
        };
        Ok(self
            .rules
            .disclosure_cards
            .get(definition.0 as usize)
            .copied()
            .flatten())
    }

    fn disclosure_donors(
        &self,
        actor: SeatId,
        source: EntityRef,
        rule: ObjectDisclosureRef<'_>,
    ) -> Vec<EntityRef> {
        let zones = self.zones();
        let hand = zones.owned(actor, SeatZone::Hand);
        let board = self.view();
        let program = self
            .card_definition(source)
            .and_then(|definition| read_play_spec(self.pack, definition).ok().flatten())
            .map(|play| play.program());
        let empty = tcg_ir::vm::Bindings::new();
        let targets = tcg_ir::vm::TargetBindings::new();
        let filter = &|candidate| {
            rule.filter.is_none_or(|expr| {
                program.is_some_and(|program| {
                    tcg_ir::eval::EvalContext {
                        pack: self.pack,
                        program,
                        host: &board,
                        actor,
                        source,
                        registers: &empty,
                        inputs: &empty,
                        targets: &targets,
                    }
                    .filter(expr.index, candidate)
                    .unwrap_or(false)
                })
            })
        };
        let allowed_types = [
            self.rules.symbols.card_type_unit,
            self.rules.symbols.card_type_gear,
            self.rules.symbols.card_type_spell,
        ];
        (0..self.world().zone_count())
            .map(ZoneId)
            .filter_map(|zone| {
                let owned_hand = Some(zone) == hand;
                let on_board = self.is_board_zone(zone);
                let face_down = zones.concealed.contains(&zone);
                (owned_hand || on_board || (face_down && rule.allow_face_down))
                    .then_some((zone, face_down, owned_hand))
            })
            .flat_map(|(zone, face_down, owned_hand)| {
                self.world()
                    .members(zone)
                    .into_iter()
                    .flatten()
                    .filter_map(move |&id| {
                        let candidate = self.world().bind_entity(id)?;
                        if candidate == source
                            || (!owned_hand && board.controller(candidate) != Some(actor))
                        {
                            return None;
                        }
                        if face_down {
                            return Some(candidate);
                        }
                        let definition = board.card_definition(candidate)?;
                        let card = &self.pack.cards[definition.0 as usize];
                        if !filter(candidate)
                            || !allowed_types[..if owned_hand { 3 } else { 2 }]
                                .iter()
                                .flatten()
                                .any(|&kind| crate::has_type(card, kind))
                            || rule
                                .card_type
                                .is_some_and(|kind| !crate::has_type(card, kind.id))
                            || rule.keyword.is_some_and(|keyword| {
                                board.has_keyword(candidate, keyword.id) != Some(true)
                            })
                            || rule
                                .trait_id
                                .is_some_and(|tag| board.has_trait(candidate, tag.id) != Some(true))
                            || rule.non_token
                                && crate::board_view::printed_list(self.pack, card, "super_types")
                                    .is_some_and(|labels| {
                                        labels
                                            .iter()
                                            .any(|label| label.eq_ignore_ascii_case("token"))
                                    })
                        {
                            return None;
                        }
                        Some(candidate)
                    })
            })
            .collect()
    }

    fn publish_show_off(&mut self, ballot: ShowOffBallot) -> Result<PrioritySubmission> {
        let (request, _, _) = ballot.prompt();
        let previous = std::mem::replace(
            &mut self.projected_choice,
            ProjectedChoice::ShowOff(Box::new(ballot.clone())),
        );
        if let Err(error) = self.rebuild_observers(Some(ballot.projection())) {
            self.projected_choice = previous;
            return Err(error);
        }
        self.priority_sequence = request.get();
        Ok(PrioritySubmission::ShowOff(request))
    }

    pub(super) fn validate_show_off_selection(
        &mut self,
        actor: SeatId,
        response: ShowOffResponse<'_>,
    ) -> Result<()> {
        self.require_no_pending_triggers()?;
        match self.show_off_ballot().ok_or(BallotError::StaleRequest)? {
            ShowOffBallot::Target(ballot) => {
                self.prepare_spell_target(
                    &ballot.clone(),
                    actor,
                    SpellTargetResponse {
                        request: response.request,
                        options: response.options,
                    },
                )?;
            }
            ShowOffBallot::Secondary { selection, .. } => {
                let cache = self
                    .entry
                    .observers
                    .get(usize::from(actor.index()))
                    .ok_or(BallotError::WrongSeat)?;
                selection.bind(
                    self.world(),
                    self.turn.priority().window(),
                    cache,
                    actor,
                    response,
                )?;
            }
            ShowOffBallot::Donor { .. } => return Err(BallotError::InvalidOption.into()),
        }
        Ok(())
    }

    pub fn submit_show_off(
        &mut self,
        actor: SeatId,
        response: ShowOffResponse<'_>,
    ) -> Result<PrioritySubmission> {
        let ballot = self
            .show_off_ballot()
            .cloned()
            .ok_or(BallotError::StaleRequest)?;
        if !matches!(
            ballot,
            ShowOffBallot::Donor {
                play: DisclosurePlay::Instructed { .. },
                ..
            }
        ) {
            self.require_no_pending_triggers()?;
        } else if self.board_resolution.waiting_card_cost() {
            return Err(MatchError::PendingDeathReplacement.into());
        }
        let cache = self
            .entry
            .observers
            .get(usize::from(actor.index()))
            .ok_or(BallotError::WrongSeat)?;
        let window = self.turn.priority().window();
        match ballot {
            ShowOffBallot::Donor { selection, play } => {
                let bound = selection.bind(self.world(), window, cache, actor, response)?;
                let [chosen] = bound.as_slice() else {
                    return Err(BallotError::StaleRequest.into());
                };
                let Some((_, source)) = play.source() else {
                    return Err(BallotError::StaleRequest.into());
                };
                let rule = self
                    .disclosure_rule(source)?
                    .ok_or(BallotError::StaleRequest)?;
                if let Some(donor) = *chosen {
                    if !self.disclosure_donors(actor, source, rule).contains(&donor) {
                        return Err(BallotError::StaleRequest.into());
                    }
                    let zone = self
                        .entry
                        .world
                        .locate(donor.entity)
                        .ok_or(BallotError::StaleRequest)?
                        .zone;
                    let power = if self.zones().concealed.contains(&zone) {
                        0
                    } else {
                        let definition = self
                            .entry
                            .world
                            .resolve_entity(donor)
                            .ok_or(BallotError::StaleRequest)?
                            .definition;
                        printed_box(self.pack, definition)
                            .map_err(crate::spells::SpellError::Resource)?
                            .power
                            .printed()
                            .0
                    };
                    if self.zones().owned(actor, SeatZone::Hand) == Some(zone) {
                        self.information.remember_public_hand_card(donor, zone);
                    }
                    // Snapshot the characteristic before the item enters the chain.
                    // A disclosed hand card has its printed value, not battlefield bonuses.
                    let might = self
                        .rules
                        .symbols
                        .stat_might
                        .and_then(|stat| {
                            if self.is_board_zone(zone) {
                                self.derived_stat(donor, stat)
                            } else if self.zones().owned(actor, SeatZone::Hand) == Some(zone) {
                                self.view().printed_stat(donor, stat)
                            } else {
                                None
                            }
                        })
                        .unwrap_or_default()
                        .max(0);
                    self.show_off.draft = Some(Disclosure {
                        might,
                        actor,
                        source,
                        donor,
                        power,
                        secondary: Vec::new(),
                    });
                }
                let result = match play {
                    DisclosurePlay::Priority(PriorityAction::Deploy(option)) => {
                        self.select_deployment(option.choice, Some(option.acceleration))
                    }
                    DisclosurePlay::Priority(PriorityAction::RevealUnit(option)) => {
                        self.reveal_unit(option).map(PrioritySubmission::RevealUnit)
                    }
                    DisclosurePlay::Priority(PriorityAction::Spell(option)) => {
                        self.select_spell(option)
                    }
                    DisclosurePlay::Instructed {
                        destination,
                        acceleration,
                        ..
                    } => self.commit_instructed_unit_destination(destination, acceleration),
                    _ => unreachable!("a disclosure belongs to a play"),
                };
                if result.is_err() {
                    self.show_off.draft = None;
                }
                result
            }
            ShowOffBallot::Target(ballot) => {
                let spell = self.prepare_spell_target(
                    &ballot,
                    actor,
                    SpellTargetResponse {
                        request: response.request,
                        options: response.options,
                    },
                )?;
                let rule = self
                    .disclosure_rule(spell.option().source)?
                    .and_then(|rule| rule.secondary)
                    .ok_or(BallotError::StaleRequest)?;
                if let Some(selection) = self.secondary_selection(actor, rule)? {
                    self.publish_show_off(ShowOffBallot::Secondary {
                        selection,
                        spell: DisclosureSpell::Single(spell),
                        completed: Vec::new(),
                    })
                } else {
                    self.cast_prepared_spell(&spell)
                        .map(PrioritySubmission::Spell)
                }
            }
            ShowOffBallot::Secondary {
                mut selection,
                spell,
                mut completed,
            } => {
                let targets = selection.bind(self.world(), window, cache, actor, response)?;
                completed.push(targets.into_iter().flatten().collect());
                if let DisclosureSpell::Repeated(repeated) = &spell
                    && completed.len() < repeated.groups().len()
                {
                    selection.request = self.next_priority_request()?;
                    return self.publish_show_off(ShowOffBallot::Secondary {
                        selection,
                        spell,
                        completed,
                    });
                }
                let draft = self
                    .show_off
                    .draft
                    .as_mut()
                    .ok_or(BallotError::StaleRequest)?;
                draft.secondary = completed;
                match spell {
                    DisclosureSpell::Single(spell) => self.cast_prepared_spell(&spell),
                    DisclosureSpell::Repeated(spell) => self.cast_repeated_spell(&spell),
                }
                .map(PrioritySubmission::Spell)
            }
        }
    }

    pub(super) fn keep_show_off_target(
        &mut self,
        ballot: SpellTargetBallot,
    ) -> Result<PrioritySubmission> {
        let source = ballot.option().source;
        if self
            .show_off
            .draft
            .as_ref()
            .is_some_and(|draft| draft.source == source)
            && self
                .disclosure_rule(source)?
                .is_some_and(|rule| rule.secondary.is_some())
        {
            return self.publish_show_off(ShowOffBallot::Target(ballot));
        }
        let request = ballot.request();
        self.publish_spell_target(ballot)?;
        Ok(PrioritySubmission::SpellTarget(request))
    }

    pub(super) fn finish_repeated_targets(
        &mut self,
        spell: PreparedRepeatedSpell,
    ) -> Result<SpellRepeatSubmission> {
        let option = spell.option();
        if self.show_off.selected_donor(option.source).is_some()
            && let Some(rule) = self
                .disclosure_rule(option.source)?
                .and_then(|rule| rule.secondary)
            && let Some(selection) = self.secondary_selection(option.actor, rule)?
        {
            let request = selection.request;
            self.publish_show_off(ShowOffBallot::Secondary {
                selection,
                spell: DisclosureSpell::Repeated(spell),
                completed: Vec::new(),
            })?;
            return Ok(SpellRepeatSubmission::ShowOff(request));
        }
        self.cast_repeated_spell(&spell)
            .map(SpellRepeatSubmission::Spell)
    }

    fn secondary_selection(
        &self,
        actor: SeatId,
        rule: DisclosureSecondaryRef<'_>,
    ) -> Result<Option<Selection>> {
        let actions: Vec<_> = (0..self.world().zone_count())
            .map(ZoneId)
            .filter(|&zone| self.view().zone_kind(zone) == Some(rule.zone.id))
            .flat_map(|zone| self.world().members(zone).into_iter().flatten())
            .filter_map(|&id| {
                let subject = self.world().bind_entity(id)?;
                (self.has_card_type(subject, rule.card_type.id) == Some(true)).then_some(
                    ActionSpec {
                        kind: CHOOSE_SHOW_OFF_SECONDARY,
                        subject: Some(subject),
                        ..ActionSpec::default()
                    },
                )
            })
            .collect();
        if actions.is_empty() {
            return Ok(None);
        }
        let selection = Selection {
            actor,
            request: self.next_priority_request()?,
            window: self.turn.priority().window(),
            schema: ChoiceSchema::Set {
                min: 0,
                max: rule
                    .maximum
                    .min(actions.len().try_into().unwrap_or(u16::MAX)),
            },
            actions,
        };
        Ok(Some(selection))
    }

    pub(super) fn complete_show_off_deployment(
        &mut self,
        id: ChainId,
        entry: EnteredDeployment,
    ) -> bool {
        let Some(receipt) = self.show_off.paid.remove(&id) else {
            return false;
        };
        self.show_off.completed.insert(entry.object, receipt.power);
        true
    }

    pub(super) fn ready_disclosed_selection(
        &mut self,
        origin: Origin,
        arguments: &[Immediate],
    ) -> std::result::Result<HostStep<()>, VmError> {
        let invalid = || VmError::HostFailure("invalid disclosed secondary selection".into());
        let Window::Resolving(id) = self.turn.priority().window() else {
            return Err(invalid());
        };
        if !arguments.is_empty() || origin.chain_item != Some(id.get()) {
            return Err(invalid());
        }
        let Some(receipt) = self.show_off.paid.get(&id) else {
            return Ok(HostStep::Complete(()));
        };
        let Some(rule) = self
            .disclosure_rule(origin.source)
            .map_err(|_| invalid())?
            .and_then(|rule| rule.secondary)
        else {
            return Err(invalid());
        };
        // Index by the active execution even if an earlier group fizzled.
        let index = self
            .repeat_execution
            .map_or(0, |execution| usize::from(execution.next - 1));
        let targets: Vec<_> = receipt
            .secondary
            .get(index)
            .into_iter()
            .flatten()
            .copied()
            .filter(|&target| {
                self.entity_zone(target)
                    .and_then(|zone| self.view().zone_kind(zone))
                    == Some(rule.zone.id)
                    && self.has_card_type(target, rule.card_type.id) == Some(true)
            })
            .collect();
        self.set_orientations(origin.actor, &targets, tcg_ir::vm::Orientation::Ready)
            .map_err(|error| VmError::HostFailure(error.to_string()))?;
        Ok(HostStep::Complete(()))
    }
}

fn disclosure_play(action: PriorityAction) -> Option<(SeatId, EntityRef)> {
    match action {
        PriorityAction::Deploy(option) => Some((option.choice.actor, option.choice.source)),
        PriorityAction::RevealUnit(option) => Some((option.choice.actor, option.choice.source)),
        PriorityAction::Spell(option) => Some((option.actor, option.source)),
        _ => None,
    }
}
