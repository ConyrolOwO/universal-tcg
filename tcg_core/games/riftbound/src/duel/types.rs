//! 对局对外核心类型、错误枚举、优先级提示与观测视图。

use super::*;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Item {
    Spell(CastSpell),
    Deployment(AnnouncedDeployment),
    Activation(ActivatedGear),
    Token(QueuedTokenPlay),
    Trigger {
        prepared: PreparedTrigger,
        declared: Vec<EntityRef>,
    },
}

impl From<CastSpell> for Item {
    fn from(value: CastSpell) -> Self {
        Self::Spell(value)
    }
}

impl From<AnnouncedDeployment> for Item {
    fn from(value: AnnouncedDeployment) -> Self {
        Self::Deployment(value)
    }
}

impl SpellChainItem for Item {
    fn finalized(&self, id: ChainId, controller: SeatId) -> Option<FinalizedChainItem<'_>> {
        match self {
            Self::Spell(spell) => spell.finalized(id, controller),
            Self::Deployment(deployment) => Some(FinalizedChainItem {
                id: id.get(),
                controller,
                card: deployment.definition,
                kind: ChainEntryKind::Card,
                declared_objects: &[],
            }),
            Self::Trigger { prepared, declared } => Some(FinalizedChainItem {
                id: id.get(),
                controller,
                card: prepared.capture.donor_definition,
                kind: ChainEntryKind::Triggered,
                declared_objects: declared,
            }),
            Self::Activation(activation) => Some(FinalizedChainItem {
                id: id.get(),
                controller,
                card: activation.definition,
                kind: ChainEntryKind::Activated,
                declared_objects: &activation.declared,
            }),
            Self::Token(_) => None,
        }
    }

    fn physical_card(&self) -> Option<EntityRef> {
        match self {
            Self::Spell(spell) => spell.physical_card(),
            Self::Deployment(placement) => Some(placement.paid.source),
            Self::Trigger { .. } | Self::Token(_) | Self::Activation(_) => None,
        }
    }

    fn exit_replacement(&self) -> Option<ZoneId> {
        match self {
            Self::Spell(spell) => spell.exit_replacement(),
            _ => None,
        }
    }
}

#[derive(Debug)]
pub(super) enum MatchError {
    Window(Window),
    PendingResolution,
    NoResolution,
    OrdinalOverflow,
    MissingSymbol(&'static str),
    PendingTriggers,
    InvalidTriggerChoice,
    PrioritySequenceExhausted,
    PendingDeathReplacement,
    PendingTokenPlay,
    IncompatiblePreparedRules,
}

impl fmt::Display for MatchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Window(window) => write!(f, "match action is unavailable in {window:?}"),
            Self::PendingResolution => f.write_str("a resolving effect has not finished"),
            Self::NoResolution => f.write_str("there is no resolving effect"),
            Self::OrdinalOverflow => f.write_str("play count exceeds the recorded turn capacity"),
            Self::MissingSymbol(name) => write!(f, "missing frozen Riftbound symbol {name}"),
            Self::PendingTriggers => {
                f.write_str("captured triggers need placement before play can continue")
            }
            Self::InvalidTriggerChoice => {
                f.write_str("the trigger is outside the current placement ballot")
            }
            Self::PrioritySequenceExhausted => f.write_str("priority request IDs exhausted"),
            Self::PendingDeathReplacement => f.write_str("death replacement requires a choice"),
            Self::PendingTokenPlay => {
                f.write_str("queued token plays must finish before trigger placement")
            }
            Self::IncompatiblePreparedRules => {
                f.write_str("prepared rules do not match the frozen pack and opening zones")
            }
        }
    }
}
impl Error for MatchError {}

/// The resolution outcome is reported before the caller runs rule cleanup
/// and places any newly captured triggers.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ChainProgress {
    Effect(Progress),
    Announced(ChainId),
    RepairTargets {
        id: ChainId,
        request: NonZeroU32,
        actor: SeatId,
    },
    CleaningUp {
        id: ChainId,
        entered: Option<EnteredDeployment>,
    },
    Finished(SeatId),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PriorityPrompt {
    Weaponmaster {
        request: NonZeroU32,
        actor: SeatId,
    },
    DamagePrevention {
        request: NonZeroU32,
        actor: SeatId,
    },
    SpellBuff {
        request: NonZeroU32,
        actor: SeatId,
    },
    TokenProducer {
        request: NonZeroU32,
        actor: SeatId,
        paying: bool,
    },
    SpellZoneFirst {
        request: NonZeroU32,
        actor: SeatId,
        selected_zone: Option<ZoneId>,
    },
    CounterEnergy {
        request: NonZeroU32,
        actor: SeatId,
    },
    ChainSpell {
        request: NonZeroU32,
        actor: SeatId,
        stage: crate::spells::ChainSpellStage,
    },
    Wait(Window),
    ShowOff {
        request: NonZeroU32,
        actor: SeatId,
        step: ShowOffStep,
    },
    ShownPrediction {
        request: NonZeroU32,
        actor: SeatId,
    },
    OptionalZoneMove {
        request: NonZeroU32,
        actor: SeatId,
    },
    GrantedAttachment {
        request: NonZeroU32,
        actor: SeatId,
        choosing_equipment: bool,
    },
    Choice {
        request: NonZeroU32,
        actor: SeatId,
    },
    DeploymentResources {
        request: NonZeroU32,
        actor: SeatId,
    },
    DeploymentPayment {
        request: NonZeroU32,
        actor: SeatId,
    },
    DeploymentObject {
        request: NonZeroU32,
        actor: SeatId,
    },
    DeploymentCostReplacement {
        request: NonZeroU32,
        actor: SeatId,
    },
    SpellResources {
        request: NonZeroU32,
        actor: SeatId,
    },
    SpellTarget {
        request: NonZeroU32,
        actor: SeatId,
    },
    SpellTargetRepair {
        request: NonZeroU32,
        actor: SeatId,
    },
    SpellModal {
        request: NonZeroU32,
        actor: SeatId,
        stage: crate::spells::SpellModalStage,
    },
    SpellOpponent {
        request: NonZeroU32,
        actor: SeatId,
    },
    RevealedHand {
        request: NonZeroU32,
        actor: SeatId,
    },
    HandSelection {
        request: NonZeroU32,
        actor: SeatId,
    },
    SpellObject {
        request: NonZeroU32,
        actor: SeatId,
    },
    SpellCostReplacement {
        request: NonZeroU32,
        actor: SeatId,
    },
    BattlefieldExchangeElection {
        request: NonZeroU32,
        actor: SeatId,
    },
    BattlefieldExchangeRestore {
        request: NonZeroU32,
        actor: SeatId,
    },
    TriggerTarget(TriggerTargetPrompt),
    TriggerOpponent {
        request: NonZeroU32,
        actor: SeatId,
    },
    TriggerZone(ZoneTriggerPrompt),
    TriggerFee {
        request: NonZeroU32,
        actor: SeatId,
    },
    TriggerObjectFee {
        request: NonZeroU32,
        actor: SeatId,
    },
    EquipmentDetach {
        request: NonZeroU32,
        actor: SeatId,
    },
    EquipmentHost {
        request: NonZeroU32,
        actor: SeatId,
    },
    EquipmentCost {
        request: NonZeroU32,
        actor: SeatId,
    },
    EmpowerCost {
        request: NonZeroU32,
        actor: SeatId,
    },
    InstructedUnit {
        request: NonZeroU32,
        actor: SeatId,
        step: InstructedUnitStep,
    },
    InstructedSpellPlay {
        request: NonZeroU32,
        actor: SeatId,
    },
    SplitDamage {
        request: NonZeroU32,
        actor: SeatId,
    },
    ControlledUnit {
        request: NonZeroU32,
        actor: SeatId,
    },
    RuneRecycle {
        request: NonZeroU32,
        actor: SeatId,
    },
    ReadyRunes {
        request: NonZeroU32,
        actor: SeatId,
    },
    InstructedSpellTarget {
        request: NonZeroU32,
        actor: SeatId,
    },
    LinkedReplay {
        request: NonZeroU32,
        actor: SeatId,
        step: LinkedReplayStep,
    },
    TokenDestination {
        request: NonZeroU32,
        actor: SeatId,
    },
    OrderedStrike {
        request: NonZeroU32,
        actor: SeatId,
    },
    SpellRepeat {
        request: NonZeroU32,
        actor: SeatId,
    },
    OptionalSpellCost {
        request: NonZeroU32,
        actor: SeatId,
    },
    SpellRepeatTarget {
        request: NonZeroU32,
        actor: SeatId,
    },
    DeathReplacement {
        request: NonZeroU32,
        actor: SeatId,
    },
    TriggerCostReplacement {
        request: NonZeroU32,
        actor: SeatId,
    },
    CombatDeathReplacement {
        request: NonZeroU32,
        actor: SeatId,
    },
    DeckInspection {
        request: NonZeroU32,
        actor: SeatId,
    },
    Predict {
        request: NonZeroU32,
        actor: SeatId,
    },
}

/// Completion or the next trusted continuation for a submitted priority option.
pub enum PrioritySubmission {
    SpellBuff(NonZeroU32),
    ChainSpell(NonZeroU32),
    ShowOff(NonZeroU32),
    Deployment(ChainId),
    Activation(ChainId),
    EquipmentHost(NonZeroU32),
    GrantedAttachment(NonZeroU32),
    EquipmentCost(NonZeroU32),
    EmpowerCost(NonZeroU32),
    DeploymentResources(NonZeroU32),
    DeploymentPayment(NonZeroU32),
    DeploymentObject(NonZeroU32),
    DeploymentCostReplacement(NonZeroU32),
    Spell(ChainId),
    SpellResources(NonZeroU32),
    SpellTarget(NonZeroU32),
    SpellModal(NonZeroU32),
    SpellZoneFirst(NonZeroU32),
    SpellOpponent(NonZeroU32),
    SpellObject(NonZeroU32),
    SpellCostReplacement(NonZeroU32),
    OrderedStrike(NonZeroU32),
    SpellRepeat(NonZeroU32),
    OptionalSpellCost(NonZeroU32),
    Move(PreparedMove),
    Rune(PaymentReceipt),
    LegendResource(AddedLegendResource),
    ResourceAmount(NonZeroU32),
    Hide(HideReceipt),
    RevealUnit(crate::hidden::RevealedUnit),
    RevealGear(crate::hidden::RevealedPermanent),
    EndTurn,
    Passed(Window),
    Unsupported(DeferredAction),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SpellRepeatSubmission {
    Target(NonZeroU32),
    ShowOff(NonZeroU32),
    Spell(ChainId),
}

#[derive(Clone)]
pub(super) enum ProjectedChoice {
    None,
    SpellBuff(spell_buff::SpellBuffBallot),
    ProducerElection(token_producer::ProducerElection),
    ChainSpell(crate::spells::ChainSpellBallot),
    ShowOff(Box<show_off::ShowOffBallot>),
    External,
    ExchangeElection(battlefield_exchange::ExchangeElection),
    ExchangeRestore(battlefield_exchange::RestoreBallot),
    TriggerTarget(TriggerTargetBallot),
    TriggerOpponent(crate::triggers::opponent_ballot::OpponentBallot),
    TriggerZone(Box<zone_trigger_actions::ZoneTriggerChoice>),
    TriggerFee(Box<trigger_fee::TriggerFeeBallot>),
    TriggerObjectFee(Box<trigger_fee::TriggerObjectFeeBallot>),
    SpellOpponent(crate::spells::SpellOpponentBallot),
    SpellZoneFirst(Box<crate::spells::ZoneFirstBallot>),
    ControlledUnit(controlled_unit_choice::ControlledUnitBallot),
    HandSelection(hand_selection::HandSelection),
    EquipmentHost(equipment::EquipmentBallot),
    GrantedAttachment(granted_equipment::GrantedAttachment),
    EmpowerCost(equipment::EmpowerCostBallot),
    TriggerGroup(crate::triggers::target_group::TriggerTargetGroup),
    InstructedSpell(reflexive_play::ReplayBallot),
    LinkedReplay(Box<LinkedReplayBallot>),
    TokenDestination(TokenDestinationBallot),
    Priority {
        turn: u32,
        ballot: PriorityBallot,
        spell_gaps: Vec<SpellGap>,
        standard: bool,
    },
    ExhaustedPriority {
        turn: u32,
        ballot: PriorityBallot,
        spell_gaps: Vec<SpellGap>,
    },
    DeploymentPayment {
        request: NonZeroU32,
        pending: PendingDeploymentPayment,
    },
    DeploymentResources(DeploymentResourceBallot),
    DeploymentObject(crate::deployment::DeploymentObjectBallot),
    SpellResources {
        window: Window,
        ballot: SpellResourceBallot,
    },
    SpellTargetRepair(spell_target_repair::SpellTargetRepairBallot),
    SpellTarget {
        window: Window,
        ballot: SpellTargetBallot,
    },
    SpellModal(Box<crate::spells::SpellModalBallot>),
    SpellObject {
        window: Window,
        ballot: crate::spells::SpellObjectBallot,
    },
    OrderedStrike {
        window: Window,
        ballot: OrderedStrikeBallot,
    },
    OptionalSpellCost(Box<optional_spell_cost::OptionalSpellCost>),
    SpellRepeat {
        window: Window,
        ballot: SpellRepeatBallot,
    },
    SpellRepeatTargets {
        window: Window,
        pending: SpellRepeatTargets,
    },
}

pub struct DuelObservation<'a> {
    pub(super) token_producer_request: Option<(NonZeroU32, bool)>,
    pub(super) counter_energy_request: Option<NonZeroU32>,
    pub(super) chain_spell: Option<&'a crate::spells::ChainSpellBallot>,
    pub(super) board: ObservationView<'a>,
    pub(super) visibility: ObserverVisibility<'a, 'a>,
    pub(super) information_events: &'a [InformationEvent],
    pub(super) declared_chain_players: Vec<(ChainId, SeatId)>,
    pub(super) chain: &'a [crate::priority::ChainEntry<Item>],
    pub(super) exchange_election_request: Option<NonZeroU32>,
    pub(super) exchange_restore_request: Option<NonZeroU32>,
    pub(super) opponent_request: Option<NonZeroU32>,
    pub(super) zone_trigger: Option<ZoneTriggerPrompt>,
    pub(super) trigger_fee_request: Option<NonZeroU32>,
    pub(super) detach_equipment_request: Option<NonZeroU32>,
    pub(super) equipment_host_request: Option<NonZeroU32>,
    pub(super) weaponmaster_request: Option<NonZeroU32>,
    pub(super) granted_attachment_request: Option<(NonZeroU32, bool)>,
    pub(super) equipment_cost_request: Option<NonZeroU32>,
    pub(super) empower_cost_request: Option<NonZeroU32>,
    pub(super) split_damage_request: Option<NonZeroU32>,
    pub(super) show_off_request: Option<(NonZeroU32, ShowOffStep)>,
    pub(super) shown_prediction_request: Option<NonZeroU32>,
    pub(super) optional_zone_move_request: Option<NonZeroU32>,
    pub(super) instructed_unit_request: Option<(NonZeroU32, InstructedUnitStep)>,
    pub(super) instructed_spell_play_request: Option<NonZeroU32>,
    pub(super) spell_opponent_request: Option<NonZeroU32>,
    pub(super) spell_buff_request: Option<NonZeroU32>,
    pub(super) damage_prevention_request: Option<NonZeroU32>,
    pub(super) spell_zone_first_request: Option<(NonZeroU32, Option<ZoneId>)>,
    pub(super) revealed_hand_request: Option<NonZeroU32>,
    pub(super) hand_selection_request: Option<NonZeroU32>,
    pub(super) controlled_unit_request:
        Option<(NonZeroU32, controlled_unit_choice::CardChoiceKind)>,
    pub(super) instructed_spell_request: Option<NonZeroU32>,
    pub(super) linked_replay: Option<(NonZeroU32, LinkedReplayStep)>,
    pub(super) token_destination: Option<(NonZeroU32, &'a [ZoneId])>,
    pub(super) hidden_reserve: ZoneId,
    pub(super) candidates: Option<&'a [CandidateAction]>,
    pub(super) ballot: Option<&'a PriorityBallot>,
    pub(super) deployment_resources: Option<NonZeroU32>,
    pub(super) deployment_payment: Option<(NonZeroU32, &'a [OptionalDeploymentOption])>,
    pub(super) deployment_object: Option<NonZeroU32>,
    pub(super) spell_resources: Option<NonZeroU32>,
    pub(super) spell_target: Option<NonZeroU32>,
    pub(super) spell_target_budget: Option<crate::spells::SpellTargetBudget>,
    pub(super) spell_target_deflect_cap: Option<u32>,
    pub(super) spell_target_repair: Option<(NonZeroU32, Option<u32>)>,
    pub(super) spell_modal: Option<&'a crate::spells::SpellModalBallot>,
    pub(super) spell_object: Option<NonZeroU32>,
    pub(super) trigger_target: Option<(NonZeroU32, TriggerTargetStage)>,
    pub(super) ordered_strike: Option<&'a OrderedStrikeBallot>,
    pub(super) spell_repeat: Option<(NonZeroU32, &'a [RepeatDecision])>,
    pub(super) spell_repeat_target: Option<NonZeroU32>,
    pub(super) optional_spell_cost_request: Option<NonZeroU32>,
    pub(super) death_replacement: Option<(NonZeroU32, &'a [DeathChoice])>,
    pub(super) deck_inspection: Option<NonZeroU32>,
    pub(super) inspection_choice: Option<InspectionChoice>,
    pub(super) prediction: Option<NonZeroU32>,
    pub(super) world: &'a WorldState,
    pub(super) observer: &'a ObservationCache,
    pub(super) facts: &'a BoardFacts,
    pub(super) hidden: &'a HiddenCards<'a>,
    pub turn: u32,
    pub phase: TurnPhase,
    pub active: SeatId,
    pub priority: Option<SeatId>,
    pub points: [u32; 2],
}
impl<'a> DuelObservation<'a> {
    pub fn spell_zone_first_request(&self) -> Option<(NonZeroU32, Option<ZoneId>)> {
        self.spell_zone_first_request
    }
    pub fn show_off_request(&self) -> Option<(NonZeroU32, ShowOffStep)> {
        self.show_off_request
    }

    pub fn shown_prediction_request(&self) -> Option<NonZeroU32> {
        self.shown_prediction_request
    }

    pub fn optional_zone_move_request(&self) -> Option<NonZeroU32> {
        self.optional_zone_move_request
    }

    pub fn granted_attachment_request(&self) -> Option<(NonZeroU32, bool)> {
        self.granted_attachment_request
    }

    pub fn battlefield_exchange_election_request(&self) -> Option<NonZeroU32> {
        self.exchange_election_request
    }

    pub fn battlefield_exchange_restore_request(&self) -> Option<NonZeroU32> {
        self.exchange_restore_request
    }

    pub fn cards_in(&self, zone: ZoneId) -> Option<&'a [ObservedCard]> {
        (zone != self.hidden_reserve).then(|| self.board.cards_in(zone))?
    }
    pub fn hidden_backs(&self) -> impl Iterator<Item = HiddenBack> + '_ {
        self.hidden.observed_backs(self.world, self.board.viewer)
    }
    pub fn zone_total(&self, zone: ZoneId) -> Option<u16> {
        (zone != self.hidden_reserve).then(|| {
            self.board
                .zones
                .get(usize::from(zone.0))
                .map(|entry| entry.total)
        })?
    }
    pub fn candidates(&self) -> Option<&'a [CandidateAction]> {
        self.candidates
    }
    pub fn priority_request(&self) -> Option<NonZeroU32> {
        self.ballot.map(PriorityBallot::request)
    }
    pub fn priority_cost(&self, id: u16) -> Option<ActionCost> {
        self.ballot?.cost(id)
    }
    pub fn deployment_resources_request(&self) -> Option<NonZeroU32> {
        self.deployment_resources
    }
    pub fn deployment_payment(&self) -> Option<(NonZeroU32, &'a [OptionalDeploymentOption])> {
        self.deployment_payment
    }
    pub fn spell_resources_request(&self) -> Option<NonZeroU32> {
        self.spell_resources
    }
    pub fn deployment_object_request(&self) -> Option<NonZeroU32> {
        self.deployment_object
    }
    pub fn spell_target_request(&self) -> Option<NonZeroU32> {
        self.spell_target
    }
    pub fn spell_target_budget(&self) -> Option<crate::spells::SpellTargetBudget> {
        self.spell_target_budget
    }
    pub fn spell_target_deflect_cap(&self) -> Option<u32> {
        self.spell_target_deflect_cap
    }
    /// An open repair and its maximum total stat. Every accepted subset must be maximal.
    pub fn spell_target_repair(&self) -> Option<(NonZeroU32, u32)> {
        let (request, limit) = self.spell_target_repair?;
        Some((request, limit?))
    }
    /// An open repair requiring a maximal set of original targets in one zone.
    pub fn spell_same_zone_repair_request(&self) -> Option<NonZeroU32> {
        self.spell_target_repair
            .and_then(|(request, limit)| limit.is_none().then_some(request))
    }
    pub fn spell_modal(
        &self,
    ) -> Option<(NonZeroU32, crate::spells::SpellModalStage, &'a [String])> {
        self.spell_modal
            .map(|ballot| (ballot.request(), ballot.stage(), ballot.mode_names()))
    }
    pub fn spell_object_request(&self) -> Option<NonZeroU32> {
        self.spell_object
    }
    pub fn trigger_target(&self) -> Option<(NonZeroU32, TriggerTargetStage)> {
        self.trigger_target
    }
    pub fn ordered_strike(&self) -> Option<(NonZeroU32, &'a str, &'a [OrderedStrikeOption])> {
        let ballot = self.ordered_strike?;
        Some((
            ballot.request(),
            ballot.role(),
            ballot.options_for(self.board.viewer),
        ))
    }
    pub fn spell_repeat(&self) -> Option<(NonZeroU32, &'a [RepeatDecision])> {
        self.spell_repeat
    }
    pub fn spell_repeat_target_request(&self) -> Option<NonZeroU32> {
        self.spell_repeat_target
    }
    pub fn choice_schema(&self) -> Option<ChoiceSchema> {
        self.candidates.and(self.board.choice_schema)
    }
    pub fn death_replacement(&self) -> Option<(NonZeroU32, &'a [DeathChoice])> {
        self.death_replacement
    }
    pub fn predict_request(&self) -> Option<NonZeroU32> {
        self.prediction
    }
    pub fn inspection_choice(&self) -> Option<InspectionChoice> {
        self.inspection_choice
    }
    pub fn deck_inspection_request(&self) -> Option<NonZeroU32> {
        self.deck_inspection
    }
    pub fn known_deck_positions(&self) -> Vec<KnownDeckPosition> {
        self.visibility
            .predict
            .known_positions(self.world, self.observer)
    }
    pub fn predict_events(&self) -> impl Iterator<Item = &PredictEvent> {
        self.visibility.predict.events_for(self.board.viewer)
    }
}

pub(super) struct ObserverVisibility<'a, 'p> {
    pub(super) show_off: &'a show_off::ShowOff,
    pub(super) inspection: Option<&'a DeckInspection>,
    pub(super) information: crate::information::InformationView<'a, 'p>,
    pub(super) predict: &'a Predict,
}

impl ObserverVisibility<'_, '_> {
    pub(super) fn override_zone_mask(&self) -> u128 {
        if self.show_off.has_private_prediction() {
            return u128::MAX;
        }
        let mut mask = self.information.override_zone_mask() | self.predict.override_zone_mask();
        if let Some(inspection) = self.inspection {
            mask |= 1u128 << inspection.zone().0;
        }
        mask
    }

    pub(super) fn for_entity(
        &self,
        seat: SeatId,
        entity: EntityRef,
        location: Location,
        zone: ZoneSpec,
    ) -> Option<bool> {
        if self
            .show_off
            .prediction_visible(seat, entity, location.zone)
        {
            return Some(true);
        }
        self.inspection
            .and_then(|inspection| inspection.visibility(seat, entity, location.zone))
            .or_else(|| self.information.visibility(seat, entity, location, zone))
            .or_else(|| self.predict.visibility(seat, entity, location, zone))
    }
}
