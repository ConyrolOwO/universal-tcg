//! Seat-local context for the session's current ballot.

use tcg_core::observation::OpaqueHandle;
use tcg_ir::vm::VmValue;

use super::{super::zone_trigger_actions::ZoneTriggerChoice, *};

/// The source and selections already fixed for a seat's current request.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct PublicPromptContext {
    /// Current observation handle for the source, when visible to the chooser.
    pub source_handle: Option<OpaqueHandle>,
    /// Chain item that originated the request or whose declaration is being repaired.
    pub source_chain_id: Option<ChainId>,
    /// Source definition when visible, publicly announced, or captured in a public zone.
    pub source_card_def: Option<CardDefId>,
    /// The destination or battlefield associated with the current stage, when fixed.
    pub target_zone: Option<ZoneId>,
    /// Visible, previously committed targets in selection order, with repeats retained.
    pub already_selected_handles: Vec<OpaqueHandle>,
    /// Whether this ballot places, orders, or declares a trigger.
    pub is_trigger_choice: bool,
    /// Whether this ballot continues an effect, combat, or a replacement.
    pub is_effect_resolution: bool,
}

impl PublicPromptContext {
    fn set_source(&mut self, view: &DuelObservation<'_>, entity: EntityRef) {
        (self.source_handle, self.source_card_def) = view.public_source(entity);
    }

    fn set_trigger(&mut self, view: &DuelObservation<'_>, capture: &CapturedTrigger) {
        (self.source_handle, self.source_card_def) = view.public_trigger_source(capture);
        self.target_zone = capture.scoring_site();
        self.is_trigger_choice = true;
    }

    fn set_deployment(&mut self, view: &DuelObservation<'_>, choice: DeploymentChoice) {
        self.set_source(view, choice.source);
        self.target_zone = Some(choice.destination);
    }

    fn set_selection(
        &mut self,
        view: &DuelObservation<'_>,
        entities: impl IntoIterator<Item = EntityRef>,
    ) {
        self.already_selected_handles = entities
            .into_iter()
            .filter_map(|entity| view.public_handle(entity))
            .collect();
    }

    fn set_chain(&mut self, view: &DuelObservation<'_>, id: ChainId) {
        self.source_chain_id = Some(id);
        if let Some(item) = view.public_chain_item(id) {
            self.source_handle = item.source_handle.or(item.physical_handle);
            self.source_card_def = item.declared_card_def;
            self.target_zone = item.target_zone;
            self.already_selected_handles = item.target_handles;
        }
    }
}

impl<R: RngSource + Clone> RiftboundSession<'_, R> {
    /// Project the current request for its actor using that seat's observation.
    pub fn public_prompt_context(&self, viewer: SeatId) -> Option<PublicPromptContext> {
        let (request, decision) = self.pending.as_ref()?;
        if request.actor != viewer {
            return None;
        }
        let view = self.observe(viewer)?;
        let mut context = PublicPromptContext::default();
        match decision {
            Decision::Priority(prompt) => {
                self.project_priority_context(&view, *prompt, &mut context)
            }
            Decision::Move(movement) => context.target_zone = Some(movement.command().destination),
            Decision::TriggerOrder(_) => context.is_trigger_choice = true,
            Decision::TriggerOptional(index) => {
                context.is_trigger_choice = true;
                if let Some(capture) = self.duel.pending_triggers().get(*index) {
                    context.set_trigger(&view, capture);
                }
            }
            Decision::Combat(request) => {
                context.is_effect_resolution = true;
                context.target_zone = self
                    .duel
                    .turn()
                    .priority()
                    .showdown()
                    .map(|showdown| showdown.battlefield);
                if let AssignmentChoice::Priority { target, .. }
                | AssignmentChoice::OverflowAmount { target, .. } = request.choice
                {
                    context.set_selection(&view, [target]);
                }
            }
            Decision::AnnounceTag(id) => {
                context.set_chain(&view, *id);
            }
            Decision::NameTag(id) => {
                context.is_effect_resolution = true;
                context.set_chain(&view, *id);
            }
            Decision::Effect(_) => {
                context.is_effect_resolution = true;
                if let Some((id, _)) = &self.duel.resolving {
                    context.set_chain(&view, *id);
                }
            }
        }
        Some(context)
    }

    fn project_priority_context(
        &self,
        view: &DuelObservation<'_>,
        prompt: PriorityPrompt,
        context: &mut PublicPromptContext,
    ) {
        use PriorityPrompt as Prompt;

        let duel = &self.duel;
        if matches!(prompt, Prompt::Choice { .. } | Prompt::Wait(_)) {
            return;
        }
        if let Some((id, _)) = &duel.resolving {
            context.set_chain(view, *id);
            context.is_effect_resolution = true;
        }

        match prompt {
            Prompt::Choice { .. } | Prompt::Wait(_) => {}
            Prompt::SpellBuff { .. } => {
                if let Some(ballot) = duel.spell_buff_ballot() {
                    context.set_source(view, ballot.source());
                }
            }
            Prompt::SpellResources { .. } => {
                if let Some(ballot) = duel.spell_resources() {
                    context.set_source(view, ballot.option().source);
                }
            }
            Prompt::SpellTarget { .. } => {
                if let Some(ballot) = duel.spell_target() {
                    context.set_source(view, ballot.option().source);
                }
            }
            Prompt::SpellModal { .. } => {
                if let Some(ballot) = duel.spell_modal() {
                    context.set_source(view, ballot.option().source);
                    context.set_selection(view, ballot.selected_targets());
                }
            }
            Prompt::SpellZoneFirst { selected_zone, .. } => {
                context.target_zone = selected_zone;
                if let Some(ballot) = duel.spell_zone_first() {
                    context.set_source(view, ballot.option().source);
                }
            }
            Prompt::ChainSpell { .. } => {
                if let Some(ballot) = duel.chain_spell_choice() {
                    context.set_source(view, ballot.option().source);
                    context.set_selection(view, ballot.preceding_target());
                    context.already_selected_handles.extend(
                        ballot.selected_chain_targets().iter().filter_map(|target| {
                            let id = ChainId::from_declaration(target.item());
                            view.public_chain_item(id)
                                .and_then(|item| item.physical_handle.or(item.source_handle))
                        }),
                    );
                }
            }
            Prompt::SpellOpponent { .. } => {
                if let Some(ballot) = duel.spell_opponent() {
                    context.set_source(view, ballot.option().source);
                }
            }
            Prompt::SpellObject { .. } => {
                if let Some(ballot) = duel.spell_object() {
                    context.set_source(view, ballot.option().source);
                }
            }
            Prompt::SpellRepeat { .. } => {
                if let Some(ballot) = duel.spell_repeat() {
                    context.set_source(view, ballot.option().source);
                }
            }
            Prompt::SpellRepeatTarget { .. } => {
                if let Some(ballot) = duel.spell_repeat_target() {
                    context.set_source(view, ballot.option().source);
                    context.set_selection(view, ballot.selected_targets());
                }
            }
            Prompt::OrderedStrike { .. } | Prompt::OptionalSpellCost { .. } => {
                let ballot = if matches!(prompt, Prompt::OrderedStrike { .. }) {
                    duel.ordered_strike()
                } else {
                    duel.optional_spell_cost().map(|cost| cost.strike())
                };
                if let Some(ballot) = ballot {
                    context.set_source(view, ballot.option().source);
                    context.set_selection(view, ballot.selected_targets());
                }
            }
            Prompt::SpellTargetRepair { .. } => {
                context.is_effect_resolution = true;
                if let Some(ballot) = duel.spell_target_repair() {
                    context.set_chain(view, ballot.chain_id());
                    // The old declaration is being repaired. The pending answer
                    // still determines which of those targets remain committed.
                    context.already_selected_handles.clear();
                }
            }
            Prompt::TriggerTarget(_) => {
                context.is_trigger_choice = true;
                if let Some(ballot) = duel.targeted_trigger() {
                    if let Some(capture) = duel.pending_triggers().get(ballot.request().index) {
                        context.set_trigger(view, capture);
                    }
                    context.set_selection(view, ballot.selected_targets());
                } else if let Some(ballot) = duel.targeted_trigger_group() {
                    if let Some(capture) = duel.pending_triggers().get(ballot.request.index) {
                        context.set_trigger(view, capture);
                    }
                    let (zone, targets) = ballot.locked_targets();
                    context.target_zone = zone.or(context.target_zone);
                    context.set_selection(view, targets.iter().copied());
                }
            }
            Prompt::TriggerOpponent { .. } => {
                context.is_trigger_choice = true;
                if let Some(capture) = duel
                    .opponent_trigger()
                    .and_then(|ballot| duel.pending_triggers().get(ballot.request().index))
                {
                    context.set_trigger(view, capture);
                }
            }
            Prompt::TriggerZone(_) => {
                context.is_trigger_choice = true;
                match duel.zone_trigger_choice() {
                    Some(ZoneTriggerChoice::Declare(ballot)) => {
                        if let Some(capture) = duel.pending_triggers().get(ballot.request().index) {
                            context.set_trigger(view, capture);
                        }
                        if let Some(field) = ballot.selected_field() {
                            context.target_zone = Some(field.zone);
                            context.set_selection(view, [field.anchor]);
                        }
                    }
                    Some(ZoneTriggerChoice::Deflect(ballot)) => {
                        if let Some(capture) = duel.pending_triggers().get(ballot.request().index) {
                            context.set_trigger(view, capture);
                        }
                        let chosen = ballot.selection();
                        context.target_zone = Some(chosen.field.zone);
                        context.set_selection(view, [chosen.field.anchor, chosen.target]);
                    }
                    Some(ZoneTriggerChoice::Return(_)) => {
                        context.is_effect_resolution = true;
                    }
                    None => {}
                }
            }
            Prompt::TriggerFee { .. } => {
                context.is_trigger_choice = true;
                if let Some(ballot) = duel.trigger_fee_ballot() {
                    context.set_trigger(view, ballot.capture());
                }
            }
            Prompt::TriggerObjectFee { .. } => {
                context.is_trigger_choice = true;
                if let Some(ballot) = duel.trigger_object_fee_ballot() {
                    context.set_trigger(view, ballot.capture());
                    context.set_selection(view, ballot.selected_targets());
                }
            }
            Prompt::EquipmentHost { .. } | Prompt::EquipmentCost { .. } => {
                if let Some(ballot) = duel.equipment_ballot() {
                    context.set_source(view, ballot.source());
                    context.set_selection(view, ballot.selected_host());
                }
            }
            Prompt::EquipmentDetach { .. } => {
                context.is_effect_resolution = true;
                if let Some(detach) = duel.equipment_detach {
                    let (gear, host) = detach.source_and_host();
                    context.set_source(view, gear);
                    context.set_selection(view, [host]);
                }
            }
            Prompt::EmpowerCost { .. } => {
                if let Some(ballot) = duel.empower_cost_ballot() {
                    context.set_source(view, ballot.source());
                }
            }
            Prompt::GrantedAttachment { .. } => {
                if let Some(ballot) = duel.granted_attachment_ballot() {
                    context.set_source(view, ballot.choice.source);
                    context.set_selection(view, ballot.selected_host());
                }
            }
            Prompt::BattlefieldExchangeElection { .. } => {
                context.is_trigger_choice = true;
                if let Some(ballot) = duel.exchange_election() {
                    let capture = ballot.capture();
                    context.set_trigger(view, capture);
                    if context.source_card_def.is_some() {
                        context.target_zone = exchange_site(duel, capture).or(context.target_zone);
                    }
                }
            }
            Prompt::BattlefieldExchangeRestore { .. } => {
                context.is_effect_resolution = true;
                if context.source_card_def.is_some()
                    && let Some(entry) = view
                        .chain
                        .iter()
                        .find(|entry| Some(entry.id) == context.source_chain_id)
                    && let Item::Trigger { prepared, .. } = &entry.payload
                {
                    context.target_zone =
                        exchange_site(duel, &prepared.capture).or(context.target_zone);
                }
            }
            Prompt::DeploymentPayment { .. } => {
                if let Some((_, pending)) = duel.deployment_payment() {
                    context.set_deployment(view, pending.choice());
                }
            }
            Prompt::DeploymentObject { .. } => {
                if let Some(ballot) = duel.deployment_object() {
                    context.set_deployment(view, ballot.choice());
                }
            }
            Prompt::DeploymentResources { .. } => {
                if let Some(ballot) = duel.deployment_resources() {
                    let (source, destination) = ballot.source_and_destination();
                    context.set_source(view, source);
                    context.target_zone = Some(destination);
                }
            }
            Prompt::DamagePrevention { .. } => {
                context.is_effect_resolution = true;
                if let Some(pending) = &duel.damage_effects.pending {
                    let (source, target) = pending.source_and_target();
                    if context.source_chain_id.is_none() {
                        context.set_source(view, source);
                    }
                    context.set_selection(view, [target]);
                }
            }
            Prompt::SplitDamage { .. } => {
                context.is_effect_resolution = true;
                let targets = duel.split_damage.committed_targets();
                if !targets.is_empty() {
                    context.set_selection(view, targets.iter().copied());
                }
            }
            Prompt::DeploymentCostReplacement { .. } | Prompt::SpellCostReplacement { .. } => {
                context.is_effect_resolution = true;
                if let Some((source, target)) = duel.board_resolution.pending_card_cost() {
                    context.set_source(view, source);
                    context.set_selection(view, [target]);
                }
            }
            Prompt::TriggerCostReplacement { .. } => {
                context.is_effect_resolution = true;
                if let Some(prepared) = duel.board_resolution.pending_trigger_cost() {
                    context.set_trigger(view, &prepared.capture);
                    context.target_zone = prepared
                        .declared_field()
                        .map(|field| field.zone)
                        .or(context.target_zone);
                    context.set_selection(view, prepared.targets.values().flatten().copied());
                }
            }
            Prompt::DeathReplacement { .. } => {
                context.is_effect_resolution = true;
                if context.source_chain_id.is_none()
                    && let Some(source) = duel
                        .death_prompt()
                        .and_then(|(_, pending)| pending.destruction_source())
                {
                    context.set_source(view, source);
                }
            }
            Prompt::CombatDeathReplacement { .. } => {
                context.is_effect_resolution = true;
                context.target_zone = duel
                    .turn()
                    .priority()
                    .showdown()
                    .map(|showdown| showdown.battlefield);
            }
            Prompt::HandSelection { actor, .. } => {
                context.is_effect_resolution = true;
                context.target_zone = duel.zones().owned(actor, SeatZone::Hand);
            }
            Prompt::RevealedHand { actor, .. } => {
                context.is_effect_resolution = true;
                context.target_zone = SeatId::new(1 - actor.index())
                    .and_then(|opponent| duel.zones().owned(opponent, SeatZone::Hand));
            }
            Prompt::InstructedUnit { .. } => {
                context.is_effect_resolution = true;
                if let Some(source) = duel.instructed_units.staged_source() {
                    context.set_selection(view, [source]);
                }
            }
            Prompt::InstructedSpellTarget { .. } => {
                context.is_effect_resolution = true;
                if let Some((parent, source)) = duel.replay_prompt_source() {
                    context.source_chain_id = Some(parent);
                    context.set_source(view, source);
                }
            }
            Prompt::LinkedReplay { .. } => {
                context.is_effect_resolution = true;
                if let Some(card) = duel
                    .linked_replay_ballot()
                    .and_then(|ballot| ballot.selected_card())
                {
                    context.set_selection(view, [card]);
                }
            }
            Prompt::TokenDestination { .. } => {
                context.is_effect_resolution = true;
                if let Some(ballot) = duel.token_destination() {
                    context.set_chain(view, ballot.producer());
                    if context.source_handle.is_none() && context.source_card_def.is_none() {
                        // The producer normally has left the Chain by token cleanup.
                        context.set_source(view, ballot.token());
                    }
                }
            }
            Prompt::TokenProducer { paying, .. } => {
                context.is_trigger_choice = true;
                if paying {
                    context.is_effect_resolution = true;
                } else if let Some(ballot) = duel.producer_election() {
                    context.set_trigger(view, ballot.capture());
                }
            }
            Prompt::ShowOff { .. } => {
                if let Some(ballot) = duel.show_off_ballot() {
                    context.target_zone = ballot.destination().or(context.target_zone);
                    if let Some(source) = ballot.source() {
                        context.set_source(view, source);
                        context.set_selection(
                            view,
                            duel.show_off
                                .selected_donor(source)
                                .into_iter()
                                .chain(ballot.selected_targets()),
                        );
                    }
                }
            }
            Prompt::OptionalZoneMove { .. } => {
                context.is_effect_resolution = true;
                if let Some(choice) = duel.optional_move {
                    let (destination, target) = choice.destination_and_target();
                    context.target_zone = Some(destination);
                    context.set_selection(view, [target]);
                }
            }
            Prompt::Predict { actor, .. } => {
                context.is_effect_resolution = true;
                context.target_zone = duel.zones().owned(actor, SeatZone::Deck);
            }
            Prompt::ShownPrediction { .. } => {
                context.is_effect_resolution = true;
                context.target_zone = duel.shown_prediction_zone();
            }
            Prompt::DeckInspection { .. } => {
                context.is_effect_resolution = true;
                context.target_zone = duel.deck_inspection.as_ref().map(DeckInspection::zone);
            }
            Prompt::ControlledUnit { .. }
            | Prompt::CounterEnergy { .. }
            | Prompt::InstructedSpellPlay { .. }
            | Prompt::ReadyRunes { .. }
            | Prompt::RuneRecycle { .. }
            | Prompt::Weaponmaster { .. } => {
                context.is_effect_resolution = true;
            }
        }
    }
}

fn exchange_site<R: RngSource + Clone>(
    duel: &Duel<'_, R>,
    capture: &CapturedTrigger,
) -> Option<ZoneId> {
    let [VmValue::Zone(site)] = capture.captures.as_slice() else {
        return None;
    };
    duel.zones()
        .is_battlefield(duel.world(), *site)
        .then_some(*site)
}
