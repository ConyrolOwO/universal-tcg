//! Authoritative match state and native Chain resolution.

mod action_observers;
mod activation_receipts;
mod archived_packs;
mod battlefield_exchange;
mod board_grants;
mod board_resolution;
pub mod causal;
pub use causal::{
    CausalAnswerFact, CausalIntentEventFact, CausalLedger, CausalModifyFact, CausalObserver,
    CausalRecord, CausalTriggerFact,
};
mod chain_control;
mod chain_spells;
mod combat_consequences;
mod completed_play;
mod controlled_unit_choice;
mod counter_energy;
mod counters;
mod damage_choice;
mod damage_rules;
mod death_watch;
mod deck_inspection;
mod deck_summary;
mod delayed_triggers;
#[cfg(test)]
mod deploy_gear_tests;
mod deployment_cost;
mod determinize;
pub(crate) mod dynamic_battlefield;
mod equipment;
mod equipment_copy;
mod equipment_followups;
mod gear_activations;
mod granted_equipment;
mod hand_selection;
mod hand_spell;
mod hidden_actions;
mod inspection_replacements;
mod instructed_spells;
mod instructed_units;
mod layers;
mod legend_actions;
mod legend_combat;
mod linked_banish;
mod mighty;
mod move_receipts;
mod named_play;
mod named_tag;
mod next_card_discount;
mod resolution_payment;
mod rune_recycle;
pub use next_card_discount::{PublicCostModifier, PublicCostRoute, PublicPlayDiscounts};
mod optional_move;
mod optional_spell_cost;
mod ordered_spells;
#[cfg(test)]
mod performance;
#[cfg(test)]
#[allow(non_snake_case)]
mod phaseB_wave1_tests;
#[cfg(test)]
#[allow(non_snake_case)]
mod phaseB_wave2_tests;
#[cfg(test)]
#[allow(non_snake_case)]
mod phaseB_wave3_tests;
#[cfg(test)]
#[allow(non_snake_case)]
mod phaseB_wave4_tests;
mod play_modifiers;
mod player_information;
mod prediction;
#[cfg(test)]
mod priority_tests;
mod public_chain;
mod reflection;
mod reflexive_play;
mod rule_receipts;
mod session;
mod show_off;
mod showdown;
mod spell_buff;
mod spell_choice;
mod spell_modal;
mod spell_target_repair;
mod spell_turn_lock;
mod spell_zone_first;
mod split_damage;
mod temporary_flow;
mod turn_effects;
pub use spell_target_repair::REPAIR_SPELL_TARGET_ACTION;
mod temporary_control;
#[cfg(test)]
mod tests;
mod token_play;
#[cfg(test)]
pub(crate) use token_play::birth_trace as token_birth_trace;
mod token_producer;
mod trigger_actions;
mod trigger_group;
pub use counter_energy::{ADD_COUNTER_ENERGY, DECLINE_COUNTER_ENERGY, PAY_COUNTER_ENERGY};
pub use token_producer::{CHOOSE_DRAW, CHOOSE_TOKEN, PAY_DRAW_FEE, SKIP_DRAW_FEE};
pub use trigger_group::TriggerTargetGroupResponse;
mod trigger_fee;
#[cfg(test)]
mod unit_destinations_tests;
mod zone_trigger_actions;

use std::{
    collections::VecDeque,
    error::Error,
    fmt,
    num::{NonZeroU16, NonZeroU32},
    sync::Arc,
};

use tcg_core::{
    CardDefId, EntityRef, IncarnationChange, Location, SeatId, WorldError, WorldState, ZoneId,
    ZoneSpec,
    choice::ChoiceSchema,
    derived::LayerRule,
    events::{Event, EventCause, EventKind, IntentKind, LkiSnapshot, TimingFlag},
    observation::{
        Ballot as ProjectionBallot, CandidateAction, ObservationCache, ObservationView,
        ObservedCard,
    },
    play::{FizzlePolicy, PaymentReceipt, ResourceId, ResourcePools},
    random::RngSource,
    usage::{UsageAttempt, UsageClock, UsageTracker},
};
use tcg_ir::{
    eval::ExprHost,
    play_spec::{
        chain_target::{ChainEntryKind, FinalizedChainItem},
        completed_play::{CompletedPlay, CompletedPlayKind},
    },
    vm::{
        ChoiceAnswer, HostStep, MoveReason, Origin, OutcomeStatus, PrefixRemainder,
        PrefixSelection, Progress, ResumePayload, TopInspection, Vm, VmError, VmIntent,
        VmMoveRoute, VmOutcome,
    },
};
use tcg_pack::{ArchivedGamePack, PackView};

use action_observers::ActionObservers;
pub use action_observers::{DETACH_EQUIPMENT, KEEP_EQUIPMENT};
use battlefield_exchange::BattlefieldExchange;
pub use battlefield_exchange::{
    ACCEPT_BATTLEFIELD_EXCHANGE, BattlefieldExchangeEvent, BattlefieldExchangeKind,
    DECLINE_BATTLEFIELD_EXCHANGE, RESTORE_BATTLEFIELD_SOURCE,
};
use deck_inspection::DeckInspection;
pub use deck_inspection::{DeckInspectionResponse, INSPECT_DECK_CARD};
pub use determinize::{
    AssignmentLayout, DeterminizationDeck, DeterminizationError, HiddenAssignment, HiddenPlacement,
    OpenZone,
};
#[cfg(test)]
pub(crate) use equipment::{SELECT_ACTIVATION_EXHAUST_COST, SELECT_ACTIVATION_TARGET};
pub use equipment::{SELECT_EMPOWER_COST, SELECT_EQUIPMENT_HOST};
pub use gear_activations::ActivatedGear;
use gear_activations::GearActivations;
pub use granted_equipment::{CHOOSE_GRANTED_ATTACHMENT_GEAR, CHOOSE_GRANTED_ATTACHMENT_HOST};
pub use hand_selection::SELECT_OWN_HAND_CARD;
use hand_spell::RevealedHandChoice;
pub use hand_spell::RevealedHandResponse;
pub use inspection_replacements::InspectionChoice;
pub use instructed_spells::SELECT_INSTRUCTED_SPELL;
pub use instructed_units::{
    InstructedUnitStep, InstructedUnitSubmission, SELECT_INSTRUCTED_UNIT,
    SELECT_INSTRUCTED_UNIT_DESTINATION,
};
pub use legend_actions::CONTINUE_DEPLOYMENT_PAYMENT;
use legend_actions::DeploymentResourceBallot;
pub use linked_banish::LinkedReplayStep;
use linked_banish::{LinkedBanish, LinkedBanishRules, LinkedReplayBallot};
pub use optional_move::{PERFORM_OPTIONAL_MOVE, SKIP_OPTIONAL_MOVE};
pub use optional_spell_cost::{PAY_OPTIONAL_SPELL_COST, SKIP_OPTIONAL_SPELL_COST};
pub use player_information::InformationEvent;
pub use public_chain::{PublicChainItemKind, PublicChainItemView};
pub use reflexive_play::INSTRUCTED_SPELL_TARGET;
use reflexive_play::ReflexivePlay;
pub use session::{
    PublicPromptContext, RiftboundSession, SessionInput, SessionPhase, SessionProgress,
    SessionRequest, checkpoint, vm_selection_prefix_legality,
};
pub use show_off::{
    CHOOSE_SHOW_OFF, CHOOSE_SHOW_OFF_SECONDARY, ORDER_SHOWN_DECK_CARD, RECYCLE_SHOWN_DECK_CARD,
    SKIP_SHOW_OFF, ShowOffResponse, ShowOffStep,
};
pub use split_damage::{ASSIGN_SPLIT_AMOUNT, KEEP_SPLIT_TARGET};
pub use token_play::TokenDestinationResponse;
use token_play::{QueuedTokenPlay, TokenDestinationBallot, TokenPlays};
pub use trigger_actions::{TriggerTargetPrompt, TriggerTargetSubmission};
pub use trigger_fee::{
    DESTROY_TRIGGER_FEE, DISCARD_TRIGGER_FEE, PAY_TRIGGER_FEE, REMOVE_BUFF_TRIGGER_FEE,
    SKIP_TRIGGER_FEE,
};
pub use zone_trigger_actions::{ZoneTriggerPrompt, ZoneTriggerStep};

use crate::{
    ballots::{
        ActionCost, BallotError, DeferredAction, GearActivationOption, PriorityAction,
        PriorityBallot, PriorityBallotBuffers, PriorityChoices, PriorityPrivateOptions,
        PriorityResponse,
    },
    battlefield_effects::{BattlefieldEffects, DeathChoice},
    board_view::{BoardCatalog, BoardFacts, BoardModel, BoardServices, BoardView},
    combat_apply::{
        CombatApplication, CombatControl, CombatInput, CombatPolicy, CombatReceipt, CombatState,
        CombatVictory,
    },
    deployment::{
        AnnouncedDeployment, DeploymentChoice, DeploymentContext, DeploymentError, DeploymentKind,
        DeploymentState, Deployments, EnteredDeployment, OptionalDeploymentOption,
        PendingDeploymentPayment,
    },
    hidden::{HiddenBack, HiddenCards, HideReceipt},
    legend_resources::AddedLegendResource,
    local_play_costs::PlayCostDestination,
    main_deck::{self, DeckAction, DeckOutcome, DeckRequest},
    movement::{
        BattlefieldControl, MoveCommand, MoveCommit, MoveReceipt, MoveRoute, MoveState, Movement,
        PreparedMove, RouteRule, ShowdownStart,
    },
    pack_symbol,
    points::{BattlefieldAward, BattlefieldOutcome, BattlefieldScore, PointOutcome, ScorePolicy},
    predict::{KnownDeckPosition, Predict, PredictEvent},
    priority::{ChainId, Window},
    resources::{PaymentVersion, RuneAction, RuneRules},
    scoring::{HuntError, HuntRules, UnitScoringDispatch, UnitScoringKind},
    setup::{DuelEntry, READY, SeatZone, Zones},
    showdown_members::{ShowdownMemberRules, ShowdownMembers},
    spells::{
        CastSpell, CounterResult, OrderedStrikeBallot, OrderedStrikeOption, RepeatDecision,
        SpellChainItem, SpellChoice, SpellContext, SpellGap, SpellRepeatBallot, SpellRepeatTargets,
        SpellResourceBallot, SpellTargetBallot, Spells,
    },
    triggers::{
        Announcement, CapturedTrigger, Committed, PreparedTrigger, TriggerSubject, Triggers,
        placement_options,
        target_ballot::{TriggerTargetBallot, TriggerTargetStage},
    },
    turn::{RuneChannel, TurnFlow, TurnPhase},
};

use crate::points::VICTORY_SCORE as THRESHOLD;
type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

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
enum MatchError {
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
enum ProjectedChoice {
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
    token_producer_request: Option<(NonZeroU32, bool)>,
    counter_energy_request: Option<NonZeroU32>,
    chain_spell: Option<&'a crate::spells::ChainSpellBallot>,
    board: ObservationView<'a>,
    visibility: ObserverVisibility<'a, 'a>,
    information_events: &'a [InformationEvent],
    declared_chain_players: Vec<(ChainId, SeatId)>,
    chain: &'a [crate::priority::ChainEntry<Item>],
    exchange_election_request: Option<NonZeroU32>,
    exchange_restore_request: Option<NonZeroU32>,
    opponent_request: Option<NonZeroU32>,
    zone_trigger: Option<ZoneTriggerPrompt>,
    trigger_fee_request: Option<NonZeroU32>,
    detach_equipment_request: Option<NonZeroU32>,
    equipment_host_request: Option<NonZeroU32>,
    weaponmaster_request: Option<NonZeroU32>,
    granted_attachment_request: Option<(NonZeroU32, bool)>,
    equipment_cost_request: Option<NonZeroU32>,
    empower_cost_request: Option<NonZeroU32>,
    split_damage_request: Option<NonZeroU32>,
    show_off_request: Option<(NonZeroU32, ShowOffStep)>,
    shown_prediction_request: Option<NonZeroU32>,
    optional_zone_move_request: Option<NonZeroU32>,
    instructed_unit_request: Option<(NonZeroU32, InstructedUnitStep)>,
    instructed_spell_play_request: Option<NonZeroU32>,
    spell_opponent_request: Option<NonZeroU32>,
    spell_buff_request: Option<NonZeroU32>,
    damage_prevention_request: Option<NonZeroU32>,
    spell_zone_first_request: Option<(NonZeroU32, Option<ZoneId>)>,
    revealed_hand_request: Option<NonZeroU32>,
    hand_selection_request: Option<NonZeroU32>,
    controlled_unit_request: Option<(NonZeroU32, controlled_unit_choice::CardChoiceKind)>,
    instructed_spell_request: Option<NonZeroU32>,
    linked_replay: Option<(NonZeroU32, LinkedReplayStep)>,
    token_destination: Option<(NonZeroU32, &'a [ZoneId])>,
    hidden_reserve: ZoneId,
    candidates: Option<&'a [CandidateAction]>,
    ballot: Option<&'a PriorityBallot>,
    deployment_resources: Option<NonZeroU32>,
    deployment_payment: Option<(NonZeroU32, &'a [OptionalDeploymentOption])>,
    deployment_object: Option<NonZeroU32>,
    spell_resources: Option<NonZeroU32>,
    spell_target: Option<NonZeroU32>,
    spell_target_budget: Option<crate::spells::SpellTargetBudget>,
    spell_target_deflect_cap: Option<u32>,
    spell_target_repair: Option<(NonZeroU32, Option<u32>)>,
    spell_modal: Option<&'a crate::spells::SpellModalBallot>,
    spell_object: Option<NonZeroU32>,
    trigger_target: Option<(NonZeroU32, TriggerTargetStage)>,
    ordered_strike: Option<&'a OrderedStrikeBallot>,
    spell_repeat: Option<(NonZeroU32, &'a [RepeatDecision])>,
    spell_repeat_target: Option<NonZeroU32>,
    optional_spell_cost_request: Option<NonZeroU32>,
    death_replacement: Option<(NonZeroU32, &'a [DeathChoice])>,
    deck_inspection: Option<NonZeroU32>,
    inspection_choice: Option<InspectionChoice>,
    prediction: Option<NonZeroU32>,
    world: &'a WorldState,
    observer: &'a ObservationCache,
    facts: &'a BoardFacts,
    hidden: &'a HiddenCards<'a>,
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

/// Immutable verified rules reused by matches of a frozen pack.
pub struct DuelRules<'p> {
    pub(super) explicit_deflect: bool,
    // Only archived journals may use the former eager Hold projection.
    legacy_scoring: bool,
    // Authenticated pre-952 replay only. Never enabled when constructing a new game.
    prior_merge_replay: bool,
    prior_wave_four_replay: bool,
    prior_wave_five_replay: bool,
    prior_wave_six_replay: bool,
    pack_sha256: [u8; 32],
    zones: Zones,
    events: std::collections::BTreeMap<&'p str, EventKind>,
    event_names: std::collections::BTreeMap<EventKind, &'p str>,
    redirects: Arc<[tcg_core::ZoneRedirect]>,
    static_specs: std::collections::BTreeMap<CardDefId, Vec<causal::CachedStaticSpec<'p>>>,
    board_catalog: Arc<BoardCatalog<'p>>,
    site_relation: u32,
    battlefield_exchange_op: Option<u16>,
    battlefield_departure_event: Option<EventKind>,
    temporary_control_op: Option<u16>,
    dynamic_battlefield: dynamic_battlefield::DynamicBattlefield<'p>,
    linked_banish: LinkedBanishRules,
    turn_operations: turn_effects::TurnOperations,
    action_observers: ActionObservers,
    draw_from_origin_op: Option<u16>,
    hidden_capacity_bonus: Option<u32>,
    disclosed_secondary_op: Option<u16>,
    disclosed_predict_op: Option<u16>,
    signed_prefix_predict_op: Option<u16>,
    optional_zone_move_op: Option<u16>,
    play_unit_copy_op: Option<u16>,
    apply_unit_copy_op: Option<u16>,
    split_damage_op: Option<u16>,
    apply_paid_stat_op: Option<u16>,
    instructed_units: instructed_units::InstructedUnitRules,
    next_card_discount_op: Option<u16>,
    counter_energy_op: Option<u16>,
    temporary_flow_op: Option<u16>,
    token_producer_op: Option<u16>,
    showdown_recall_op: Option<u16>,
    combat_might_bonus_op: Option<u16>,
    spell_turn_lock_op: Option<u16>,
    battlefield_gear_token_op: Option<u16>,
    watch_declared_death_op: Option<u16>,
    weaponmaster_op: Option<u16>,
    borrow_gear_op: Option<u16>,
    gear_activations: GearActivations<'p>,
    granted_equipment: granted_equipment::GrantedEquipment<'p>,
    move_restriction: u128,
    movement: Movement<'p>,
    runes: RuneRules,
    spells: Spells<'p>,
    deployment: Deployments<'p>,
    combat: CombatApplication<'p>,
    battlefield_effects: BattlefieldEffects<'p>,
    damage: damage_rules::DamageRules<'p>,
    hunt: Option<HuntRules>,
    showdown_members: ShowdownMemberRules<'p>,
    triggers: Triggers<'p>,
}

impl<'p> DuelRules<'p> {
    pub fn prepare(pack: &PackView<'p>, zones: Zones) -> Result<Arc<Self>> {
        Self::prepare_with_payment(pack, zones, PaymentVersion::Legacy)
    }

    pub fn payment_version(&self) -> PaymentVersion {
        self.runes.payment_version()
    }

    pub fn zones(&self) -> Zones {
        self.zones
    }

    /// Bind payment to the immutable rules shared by a game and all its search forks.
    pub fn prepare_with_payment(
        pack: &PackView<'p>,
        zones: Zones,
        version: PaymentVersion,
    ) -> Result<Arc<Self>> {
        let site_relation =
            pack_symbol(pack.body, "relation", "site").ok_or(MatchError::MissingSymbol("site"))?;
        let mut events = std::collections::BTreeMap::new();
        for symbol in pack.body.schema.symbols.iter() {
            let Some(kind) = pack.body.strings.get(symbol.kind.to_native() as usize) else {
                continue;
            };
            if kind.as_str() != "event" {
                continue;
            }
            if let Some(name) = pack.body.strings.get(symbol.name.to_native() as usize) {
                events.entry(name.as_str()).or_insert(symbol.id.to_native());
            }
        }
        let events: std::collections::BTreeMap<&'p str, EventKind> = events
            .into_iter()
            .filter_map(|(name, id)| Some((name, EventKind(u16::try_from(id).ok()?))))
            .collect();
        let event_names: std::collections::BTreeMap<EventKind, &'p str> =
            events.iter().map(|(&name, &kind)| (kind, name)).collect();
        let mut redirects = Vec::new();
        let mut static_specs: std::collections::BTreeMap<
            CardDefId,
            Vec<causal::CachedStaticSpec<'p>>,
        > = std::collections::BTreeMap::new();
        for (index, card) in pack.body.cards.iter().enumerate() {
            let definition = CardDefId(index as u32);
            let start = card.slots.start.to_native();
            for slot in start..start + card.slots.len.to_native() {
                let entry = &pack.body.bytecode.slots[slot as usize];
                if matches!(entry.kind, tcg_pack::ArchivedSlotKind::StaticAbility)
                    && matches!(entry.status, tcg_pack::ArchivedSlotStatus::Executable)
                    && let Ok(spec) =
                        tcg_ir::static_spec::read_static_spec(pack.body, definition, slot)
                {
                    if spec.layer.name == "traits"
                        && spec.condition.is_none()
                        && spec.trait_grants().is_ok_and(|traits| {
                            traits.iter().any(|t| t.name == "banish_non_deck_trash")
                        })
                    {
                        for actor in [0, 1].map(|i| SeatId::new(i).unwrap()) {
                            redirects.push(tcg_core::ZoneRedirect {
                                provider: definition,
                                active_kinds: spec
                                    .active_zones
                                    .iter()
                                    .map(|zone| zone.id as u8)
                                    .collect(),
                                destination: zones
                                    .owned(actor, SeatZone::Trash)
                                    .ok_or(MatchError::MissingSymbol("trash"))?,
                                except_from: zones
                                    .owned(actor, SeatZone::Deck)
                                    .ok_or(MatchError::MissingSymbol("deck"))?,
                                redirect_to: zones
                                    .owned(actor, SeatZone::Banish)
                                    .ok_or(MatchError::MissingSymbol("banish"))?,
                            });
                        }
                    }
                    static_specs
                        .entry(definition)
                        .or_default()
                        .push(causal::CachedStaticSpec::from_spec(pack.body, spec));
                }
            }
        }
        Ok(Arc::new(Self {
            explicit_deflect: false,
            legacy_scoring: false,
            prior_merge_replay: false,
            prior_wave_four_replay: false,
            prior_wave_five_replay: false,
            prior_wave_six_replay: false,
            pack_sha256: pack.header.content_sha256,
            zones,
            events,
            event_names,
            static_specs,
            redirects: redirects.into(),
            board_catalog: BoardCatalog::from_archive(pack.body)?,
            hunt: pack_symbol(pack.body, "keyword", "Hunt")
                .map(|_| HuntRules::from_pack(pack.body))
                .transpose()?,
            site_relation,
            temporary_control_op: pack_symbol(
                pack.body,
                "dialect_op",
                temporary_control::OPERATION,
            )
            .and_then(|op| u16::try_from(op).ok()),
            battlefield_exchange_op: pack_symbol(
                pack.body,
                "dialect_op",
                battlefield_exchange::OPERATION,
            )
            .map(u16::try_from)
            .transpose()?,
            dynamic_battlefield: dynamic_battlefield::DynamicBattlefield::read(pack.body)?,
            gear_activations: GearActivations::read(pack.body)?,
            granted_equipment: granted_equipment::GrantedEquipment::read(pack.body)?,
            battlefield_departure_event: pack_symbol(
                pack.body,
                "event",
                "battlefield_unit_departed",
            )
            .map(u16::try_from)
            .transpose()?
            .map(EventKind),
            linked_banish: LinkedBanishRules::read(pack.body)?,
            instructed_units: instructed_units::InstructedUnitRules::read(pack.body)?,
            turn_operations: turn_effects::TurnOperations::read(pack.body)?,
            action_observers: ActionObservers::read(pack.body)?,
            draw_from_origin_op: pack_symbol(
                pack.body,
                "dialect_op",
                hidden_actions::DRAW_FROM_ORIGIN,
            )
            .map(u16::try_from)
            .transpose()?,
            hidden_capacity_bonus: pack_symbol(
                pack.body,
                "stat",
                hidden_actions::HIDDEN_CAPACITY_BONUS,
            ),
            disclosed_secondary_op: pack_symbol(pack.body, "dialect_op", show_off::READY_SECONDARY)
                .map(u16::try_from)
                .transpose()?,
            disclosed_predict_op: pack_symbol(pack.body, "dialect_op", show_off::PREDICT_POWER)
                .map(u16::try_from)
                .transpose()?,
            signed_prefix_predict_op: pack_symbol(
                pack.body,
                "dialect_op",
                show_off::PREDICT_PREFIX,
            )
            .map(u16::try_from)
            .transpose()?,
            optional_zone_move_op: pack_symbol(pack.body, "dialect_op", optional_move::OP)
                .map(u16::try_from)
                .transpose()?,
            play_unit_copy_op: pack_symbol(pack.body, "dialect_op", reflection::PLAY_COPY_TOKEN)
                .map(u16::try_from)
                .transpose()?,
            apply_unit_copy_op: pack_symbol(pack.body, "dialect_op", reflection::APPLY_COPY_TOKEN)
                .map(u16::try_from)
                .transpose()?,
            split_damage_op: pack_symbol(pack.body, "dialect_op", split_damage::OPERATION)
                .map(u16::try_from)
                .transpose()?,
            apply_paid_stat_op: pack_symbol(
                pack.body,
                "dialect_op",
                optional_spell_cost::APPLY_PAID_STAT,
            )
            .map(u16::try_from)
            .transpose()?,
            next_card_discount_op: pack_symbol(
                pack.body,
                "dialect_op",
                next_card_discount::OPERATION,
            )
            .map(u16::try_from)
            .transpose()?,
            counter_energy_op: pack_symbol(pack.body, "dialect_op", counter_energy::OPERATION)
                .map(u16::try_from)
                .transpose()?,
            temporary_flow_op: pack_symbol(
                pack.body,
                "dialect_op",
                temporary_flow::GRANT_TEMPORARY_FLOW,
            )
            .map(u16::try_from)
            .transpose()?,
            token_producer_op: pack_symbol(pack.body, "dialect_op", token_producer::OPERATION)
                .map(u16::try_from)
                .transpose()?,
            showdown_recall_op: pack_symbol(
                pack.body,
                "dialect_op",
                legend_combat::RECALL_OPERATION,
            )
            .map(u16::try_from)
            .transpose()?,
            combat_might_bonus_op: pack_symbol(
                pack.body,
                "dialect_op",
                combat_consequences::MIGHT_BONUS,
            )
            .map(u16::try_from)
            .transpose()?,
            spell_turn_lock_op: pack_symbol(pack.body, "dialect_op", spell_turn_lock::OPERATION)
                .map(u16::try_from)
                .transpose()?,
            battlefield_gear_token_op: pack_symbol(
                pack.body,
                "dialect_op",
                token_play::BATTLEFIELD_GEAR_OPERATION,
            )
            .map(u16::try_from)
            .transpose()?,
            watch_declared_death_op: pack_symbol(pack.body, "dialect_op", death_watch::OPERATION)
                .map(u16::try_from)
                .transpose()?,
            weaponmaster_op: pack_symbol(
                pack.body,
                "dialect_op",
                equipment_followups::WEAPONMASTER,
            )
            .map(u16::try_from)
            .transpose()?,
            borrow_gear_op: pack_symbol(pack.body, "dialect_op", equipment_followups::BORROW_GEAR)
                .map(u16::try_from)
                .transpose()?,
            move_restriction: pack_symbol(pack.body, "action", "move")
                .and_then(|action| 1u128.checked_shl(action))
                .unwrap_or_default(),
            movement: Movement::from_archive(pack.body, zones)?,
            runes: RuneRules::read(pack, zones)?.configured(pack.body, zones, version),
            spells: Spells::from_pack(pack.body, zones)?,
            deployment: Deployments::from_pack(pack.body, zones)?,
            combat: CombatApplication::from_archive(pack.body, zones)?,
            battlefield_effects: BattlefieldEffects::from_archive_with_payment(
                pack.body, zones, version,
            )?,
            damage: damage_rules::DamageRules::read(pack.body)?,
            showdown_members: ShowdownMemberRules::from_archive(pack.body, zones)?,
            triggers: Triggers::from_archive(pack.body)?,
        }))
    }
}

/// Holds one frozen pack and the real physical and random state from opening.
/// Methods accepting raw entity references are for the authoritative host.
/// A native Riftbound match. Cloning copies its current control flow and
/// private decisions, preserving existing ballot and observation handles.
#[derive(Clone)]
pub struct Duel<'p, R> {
    pack: &'p ArchivedGamePack,
    rules: Arc<DuelRules<'p>>,
    entry: DuelEntry<R>,
    registered_main: Option<Arc<deck_summary::RegisteredMain>>,
    turn: TurnFlow<Item>,
    resources: ResourcePools,
    board: BoardModel<'p>,
    hidden: HiddenCards<'p>,
    runtime_layers: Vec<LayerRule>,
    added_legends: Vec<(EntityRef, EntityRef)>,
    layer_sequence: u64,
    move_contests: VecDeque<(SeatId, ZoneId)>,
    facts: BoardFacts,
    mighty: Option<mighty::Mighty>,
    watched_runes: Vec<(SeatId, EntityRef)>,
    fields: [BattlefieldControl; 3],
    additional_battlefield: Option<crate::setup::SelectedBattlefield>,
    board_resolution: board_resolution::Resolution,
    damage_effects: damage_rules::DamageEffects,
    reflexive_play: ReflexivePlay,
    linked_banish: LinkedBanish,
    turn_effects: turn_effects::TurnEffects,
    battlefield_exchange: BattlefieldExchange,
    borrowed_units: Vec<temporary_control::BorrowedUnit>,
    token_plays: TokenPlays,
    predict: Predict,
    prediction_request: Option<prediction::PredictionRequest>,
    equipment_detach: Option<action_observers::EquipmentDetach>,
    equipment_copies: equipment_copy::EquipmentCopies,
    equipment_followups: equipment_followups::EquipmentFollowups,
    split_damage: split_damage::SplitDamage,
    counter_energy: Option<counter_energy::CounterEnergy>,
    producer_fee: Option<token_producer::ProducerFee>,
    instructed_units: instructed_units::InstructedUnits,
    instructed_spells: instructed_spells::InstructedSpells,
    deck_inspection: Option<DeckInspection>,
    inspection_pause: Option<Box<inspection_replacements::Inspection>>,
    reveal_result: Option<(u32, Vec<EntityRef>)>,
    revealed_hand_choice: Option<RevealedHandChoice>,
    private_hand_selection: Option<(ChainId, SeatId, Vec<EntityRef>)>,
    showdown_ledger: Option<ShowdownMembers>,
    uncontrolled_conquest: Option<ZoneId>,
    combat_role_order: Option<SeatId>,
    combat_victory_dispatched: bool,
    pending_triggers: Vec<CapturedTrigger>,
    payment_triggers: Vec<CapturedTrigger>,
    usage: UsageTracker,
    resolving: Option<(ChainId, Vm<'p>)>,
    repeat_execution: Option<spell_choice::SpellExecution>,
    ordinals: [u16; 2],
    pending_tag: Option<named_tag::TagAnnouncement>,
    completed_ordinals: [u16; 2],
    threshold: NonZeroU32,
    deck_actions: Vec<DeckOutcome>,
    successful_draws: [u8; 2],
    // Effective policies are sampled by the enclosing rules before in-line resolution.
    point_prevention: [bool; 2],
    protected_chain: Vec<ChainId>,
    information: crate::information::InformationScopes,
    show_off: show_off::ShowOff,
    optional_move: Option<optional_move::OptionalMove>,
    pending_control: Option<chain_control::PendingControl>,
    pending_move_fee: Option<(Origin, Vec<VmMoveRoute>)>,
    unit_copies: reflection::UnitCopies,
    information_events: Vec<InformationEvent>,
    terminal_after_effect: Option<SeatId>,
    beginning_dispatched: bool,
    projected_choice: ProjectedChoice,
    priority_buffers: PriorityBallotBuffers,
    priority_sequence: u32,
    causal: causal::CausalState,
}

struct ObserverVisibility<'a, 'p> {
    show_off: &'a show_off::ShowOff,
    inspection: Option<&'a DeckInspection>,
    information: crate::information::InformationView<'a, 'p>,
    predict: &'a Predict,
}

impl ObserverVisibility<'_, '_> {
    fn overrides_zone_visibility(&self) -> bool {
        self.show_off.has_private_prediction()
            || self.inspection.is_some()
            || self.information.overrides_zone_visibility()
            || self.predict.has_known_cards()
    }

    fn for_entity(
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

impl<'p, R: RngSource + Clone> Duel<'p, R> {
    pub fn from_opening(pack: &PackView<'p>, entry: DuelEntry<R>) -> Result<Self> {
        let rules = DuelRules::prepare(pack, entry.zones)?;
        Self::from_prepared(pack, entry, rules)
    }

    /// Create fresh match state with a verified read-only ruleset.
    pub fn from_prepared(
        pack: &PackView<'p>,
        mut entry: DuelEntry<R>,
        rules: Arc<DuelRules<'p>>,
    ) -> Result<Self> {
        let zones = entry.zones;
        if rules.pack_sha256 != pack.header.content_sha256 || rules.zones != zones {
            return Err(MatchError::IncompatiblePreparedRules.into());
        }
        entry.world = entry
            .world
            .with_zone_redirects(Arc::clone(&rules.redirects));
        let turn = TurnFlow::from_opening(pack.body, &entry)?;
        let mut successful_draws = [0; 2];
        if turn.phase() == TurnPhase::Main {
            successful_draws[usize::from(turn.active().index())] = 1;
        }
        // Remember the chosen name through zone changes and replacements.
        let chosen_champions = [0, 1].map(|index| {
            let zone = zones.owned(SeatId::new(index)?, SeatZone::Champion)?;
            let id = *entry.world.members(zone)?.first()?;
            let definition = entry.world.entity(id)?.definition;
            Some(
                pack.body
                    .cards
                    .get(definition.0 as usize)?
                    .name_key
                    .to_native(),
            )
        });
        let mut facts = BoardFacts::with_chosen_champions(chosen_champions);
        for field in entry.battlefields {
            facts.set_associated_zone(field.card, rules.site_relation, Some(field.site));
            facts.set_site_controller(field.card, None);
        }
        let [first, second] = zones.fields;
        let fields = [first, second, ZoneId(u8::MAX)].map(|site| BattlefieldControl {
            site,
            controller: None,
        });
        let board = BoardModel::from_catalog(Arc::clone(&rules.board_catalog));
        let mighty = mighty::Mighty::read(pack.body, &entry.world, &rules.triggers);
        let mut game = Self {
            pack: pack.body,
            rules,
            entry,
            registered_main: None,
            turn,
            resources: ResourcePools::default(),
            board,
            hidden: HiddenCards::from_pack(pack.body, zones)?,
            runtime_layers: Vec::new(),
            added_legends: Vec::new(),
            layer_sequence: 0,
            move_contests: VecDeque::new(),
            facts,
            mighty,
            watched_runes: Vec::new(),
            fields,
            additional_battlefield: None,
            board_resolution: board_resolution::Resolution::default(),
            damage_effects: damage_rules::DamageEffects::default(),
            reflexive_play: ReflexivePlay::default(),
            linked_banish: LinkedBanish::default(),
            turn_effects: turn_effects::TurnEffects::default(),
            battlefield_exchange: BattlefieldExchange::default(),
            borrowed_units: Vec::new(),
            token_plays: TokenPlays::default(),
            predict: Predict::new(zones),
            prediction_request: None,
            equipment_detach: None,
            equipment_copies: equipment_copy::EquipmentCopies::default(),
            equipment_followups: equipment_followups::EquipmentFollowups::default(),
            split_damage: split_damage::SplitDamage::default(),
            counter_energy: None,
            producer_fee: None,
            instructed_units: instructed_units::InstructedUnits::default(),
            instructed_spells: instructed_spells::InstructedSpells::default(),
            deck_inspection: None,
            inspection_pause: None,
            reveal_result: None,
            revealed_hand_choice: None,
            private_hand_selection: None,
            showdown_ledger: None,
            uncontrolled_conquest: None,
            combat_role_order: None,
            combat_victory_dispatched: false,
            pending_triggers: Vec::new(),
            payment_triggers: Vec::new(),
            usage: UsageTracker::default(),
            resolving: None,
            repeat_execution: None,
            ordinals: [0; 2],
            pending_tag: None,
            completed_ordinals: [0; 2],
            threshold: THRESHOLD,
            deck_actions: Vec::new(),
            successful_draws,
            point_prevention: [false; 2],
            protected_chain: Vec::new(),
            information: crate::information::InformationScopes::default(),
            show_off: show_off::ShowOff::default(),
            optional_move: None,
            pending_control: None,
            pending_move_fee: None,
            unit_copies: reflection::UnitCopies::default(),
            information_events: Vec::new(),
            terminal_after_effect: None,
            beginning_dispatched: false,
            projected_choice: ProjectedChoice::None,
            priority_buffers: PriorityBallotBuffers::default(),
            priority_sequence: 0,
            causal: causal::CausalState::default(),
        };
        game.refresh_victory_target();
        game.prepare_extra_legends()?;
        Ok(game)
    }

    pub fn turn(&self) -> &TurnFlow<Item> {
        &self.turn
    }
    pub fn world(&self) -> &WorldState {
        &self.entry.world
    }

    /// Fork an open priority observation for hidden-information regression tests.
    #[cfg(feature = "privacy-test-support")]
    #[doc(hidden)]
    pub fn privacy_test_fork_with_definitions(
        &self,
        replacements: &[(tcg_core::EntityId, tcg_core::CardDefId)],
    ) -> Result<Self> {
        let mut fork = self.clone();
        for &(entity, definition) in replacements {
            fork.entry.world.set_definition(entity, definition)?;
        }
        let projection = std::mem::replace(&mut fork.projected_choice, ProjectedChoice::None);
        let ProjectedChoice::Priority { ballot, .. } = &projection else {
            panic!("privacy test requires an open priority ballot");
        };
        fork.rebuild_observers(Some(ballot.projection()))?;
        fork.projected_choice = projection;
        Ok(fork)
    }

    #[cfg(test)]
    pub(crate) fn stored_counters(&self) -> impl Iterator<Item = (EntityRef, u32, i32)> + '_ {
        self.facts.stored_counters()
    }
    pub fn rng(&self) -> &R {
        &self.entry.rng
    }

    pub fn pack(&self) -> &'p ArchivedGamePack {
        self.pack
    }

    /// Resolve a seat's own projected handle on the authoritative host.
    pub fn visible_choice_entity(
        &self,
        seat: SeatId,
        handle: tcg_core::observation::OpaqueHandle,
    ) -> Option<EntityRef> {
        self.entry
            .observers
            .get(usize::from(seat.index()))?
            .resolve_handle(self.world(), handle)
    }
    pub fn zones(&self) -> Zones {
        self.entry.zones
    }
    pub fn battlefield_control(&self) -> &[BattlefieldControl] {
        &self.fields[..self.field_count()]
    }

    fn field_count(&self) -> usize {
        2 + usize::from(self.additional_battlefield.is_some())
    }

    pub fn battlefield_sources(
        &self,
    ) -> impl Iterator<Item = crate::setup::SelectedBattlefield> + Clone + use<R> {
        self.entry
            .battlefields
            .into_iter()
            .chain(self.additional_battlefield)
    }
    pub fn deck_actions(&self) -> &[DeckOutcome] {
        &self.deck_actions
    }

    pub fn pending_triggers(&self) -> &[CapturedTrigger] {
        &self.pending_triggers
    }

    /// Capture a committed event once, after its state mutation is visible.
    pub fn capture_event(
        &mut self,
        event: &Event<Committed<'_>>,
        additional_instances: impl Fn(u32, &LkiSnapshot) -> u16,
    ) -> Result<usize> {
        let pending_start = self.pending_triggers.len();
        let captures = self.rules.triggers.capture(
            &self.entry.world,
            &self.view(),
            event,
            self.turn.active(),
            additional_instances,
        )?;
        let count = self.append_trigger_captures(captures)?;
        let delayed = self.capture_delayed_event(event)?;
        self.observe_causal_from_pending(event, pending_start);
        Ok(count + delayed)
    }

    fn capture_death_event(
        &mut self,
        event: &Event<Committed<'_>>,
        before: crate::combat_apply::UnitBeforeCombatEvent,
    ) -> Result<usize> {
        let pending_start = self.pending_triggers.len();
        self.release_borrowed_gear(before.lki.entity)?;
        self.turn.history_mut().record_death(before.controller())?;
        if self.event_kind("unit_dies") == Some(event.kind) {
            self.turn
                .history_mut()
                .record_unit_death(before.controller(), self.facts.beginning_player)?;
        }
        let mut captures = self.rules.triggers.capture_death(
            &self.entry.world,
            &self
                .view()
                .with_death_snapshot(before.lki.entity, self.was_combat_member(&before.lki)),
            event,
            before,
            self.turn.active(),
        )?;
        if !self.turn_effects.death_watchers.is_empty() {
            captures.extend(self.capture_death_watchers(before.lki));
        }
        let count = self.append_trigger_captures(captures)?;
        let delayed = self.capture_delayed_with_snapshot(event, Some(before))?;
        self.observe_causal_from_pending(event, pending_start);
        Ok(count + delayed)
    }

    fn append_trigger_captures(&mut self, mut captures: Vec<CapturedTrigger>) -> Result<usize> {
        if captures.iter().any(|capture| capture.modal_wave.is_some()) {
            let wave = self
                .pending_triggers
                .iter()
                .filter_map(|capture| capture.modal_wave)
                .max()
                .map_or(0, |n| n + 1);
            for modal in captures
                .iter_mut()
                .filter_map(|capture| capture.modal_wave.as_mut())
            {
                *modal = wave;
            }
        }
        if !self.facts.text_copies.is_empty() {
            // Work on the original declarations only. The host keeps each
            // copy's controller, choices and independent usage identity.
            for index in 0..captures.len() {
                let capture = &captures[index];
                if capture.text_instance != 0 || capture.is_reflexive() {
                    continue;
                }
                // A grant can project its event subject as the source. The
                // copied text still belongs to the donor (CR 817.2, 831.2).
                // Redundant Quick-Draw grants stay singular under CR 819.2.
                if capture.donor != capture.origin.source {
                    if !capture.has_declaration() {
                        continue;
                    }
                    let spec = self.rules.triggers.declaration(capture)?;
                    if spec.capture != tcg_ir::trigger_spec::TriggerCapture::SubjectAsSource
                        || spec.keyword.is_some_and(|key| key.name == "Quick-Draw")
                    {
                        continue;
                    }
                }
                let host = capture.donor;
                let view = if capture.last_known.is_some() {
                    self.view().with_link_snapshot(host)
                } else {
                    self.view()
                };
                let copies = view
                    .text_copies(host)
                    .filter(|copy| copy.definition == capture.donor_definition)
                    .map(|copy| {
                        let mut extra = capture.clone();
                        extra.text_instance = copy.instance;
                        extra
                    })
                    .collect::<Vec<_>>();
                captures.extend(copies);
            }
        }
        if captures.len() > 1 && self.event_kind("attack") == Some(captures[0].event) {
            self.combine_disarm(&mut captures)?;
        }
        if captures.iter().all(|capture| capture.usage.is_none()) {
            let count = captures.len();
            self.pending_triggers.extend(captures);
            return Ok(count);
        }
        let mut queued = Vec::with_capacity(captures.len());
        let mut updated_usage = None;
        for mut capture in captures {
            if let Some(limit) = capture.usage {
                let attempt = trigger_usage_attempt(&capture, self.turn.turn());
                let usage = updated_usage.as_ref().unwrap_or(&self.usage);
                if usage.remaining(&self.entry.world, limit, attempt)? == 0 {
                    continue;
                }
                if self.rules.triggers.declaration(&capture)?.usage_on_capture {
                    let usage = updated_usage.get_or_insert_with(|| self.usage.clone());
                    usage.record(&self.entry.world, limit, attempt)?;
                    capture.usage = None;
                }
            }
            queued.push(capture);
        }
        if let Some(usage) = updated_usage {
            self.usage = usage;
        }
        let count = queued.len();
        self.pending_triggers.extend(queued);
        Ok(count)
    }

    /// Dispatch the receipt from an Applied standard move before entering the Showdown.
    pub fn capture_moved(&mut self, moved: &MoveReceipt) -> Result<()> {
        let first_mover = moved.units.first().map(|u| u.before.entity);
        if let Some(source) = first_mover {
            let cause = self.make_entity_cause(moved.command.actor, source, None);
            self.with_active_cause(Some(cause), |this| {
                this.capture_exhaust_batch(
                    moved.command.actor,
                    moved.units.iter().map(|u| u.before.entity),
                )
            })?;
        } else {
            self.capture_exhaust_batch(
                moved.command.actor,
                moved.units.iter().map(|u| u.before.entity),
            )?;
        }
        for unit in &moved.units {
            let cause = self.make_entity_cause(moved.command.actor, unit.before.entity, None);
            self.with_active_cause(Some(cause), |this| {
                this.capture_orientation_change(moved.command.actor, unit.before.entity)
            })?;
        }
        for event in moved.unit_events() {
            let unit = event.payload;
            self.move_host_attachments(unit.before.entity, unit.destination)?;
            self.observe_showdown_move(unit.before.location.zone, unit.destination)?;
            let captured = Event {
                kind: event.kind,
                intent_kind: event.intent_kind,
                actor: event.actor,
                cause: event.cause,
                audience: event.audience,
                timing: event.timing,
                payload: Committed {
                    subject: Some(TriggerSubject {
                        object: unit.before.entity,
                        controller: unit
                            .before
                            .derived
                            .map_or(unit.before.state.controller, |state| state.controller),
                    }),
                    from: Some(unit.before.location.zone),
                    to: Some(unit.destination),
                    ..Committed::default()
                },
                lki: event.lki,
            };
            self.capture_move_receipt(captured)?;
            self.capture_battlefield_origin_move(&unit)?;
        }
        self.capture_battlefield_move_groups(moved.command.actor, &moved.units)?;
        self.observe_live_static_modifiers();
        Ok(())
    }

    pub fn begin_trigger_placement(&mut self) -> Result<()> {
        if self.board_resolution.has_pending() {
            return Err(MatchError::PendingDeathReplacement.into());
        }
        if self.token_plays.has_pending() {
            return Err(MatchError::PendingTokenPlay.into());
        }
        if self.pending_triggers.is_empty() {
            return Err(MatchError::InvalidTriggerChoice.into());
        }
        Ok(self.turn.priority_mut().begin_trigger_placement()?)
    }

    pub fn trigger_placement_options(&self) -> impl Iterator<Item = usize> + '_ {
        placement_options(&self.pending_triggers, self.trigger_placement_first())
    }

    fn trigger_placement_first(&self) -> SeatId {
        self.combat_role_order.unwrap_or_else(|| self.turn.active())
    }

    /// The caller submits a finalized and paid announcement. An optional
    /// declined trigger is removed without producing a Chain entry.
    pub fn place_trigger(
        &mut self,
        chooser: SeatId,
        index: usize,
        announcement: Announcement,
    ) -> Result<Option<ChainId>> {
        self.place_trigger_with_player(chooser, index, announcement, None)
    }

    fn place_trigger_with_player(
        &mut self,
        chooser: SeatId,
        index: usize,
        announcement: Announcement,
        player: Option<SeatId>,
    ) -> Result<Option<ChainId>> {
        let window = self.turn.priority().window();
        if window != Window::PlacingTriggers {
            return Err(MatchError::Window(window).into());
        }
        if !self
            .trigger_placement_options()
            .any(|candidate| candidate == index)
            || self.pending_triggers[index].chooser != chooser
        {
            return Err(MatchError::InvalidTriggerChoice.into());
        }
        let captured = self.pending_triggers[index].clone();
        if self.is_token_producer(&captured)? {
            return Err(BallotError::StaleRequest.into());
        }
        if captured.has_declaration()
            && let Some(op) = self.rules.battlefield_exchange_op
            && battlefield_exchange::is_exchange_trigger(
                op,
                self.rules.triggers.declaration(&captured)?,
            )?
        {
            return Err(BallotError::StaleRequest.into());
        }
        let prepared = self.rules.triggers.prepare_with_player(
            captured,
            &self.view(),
            announcement,
            player,
        )?;
        self.finish_prepared_trigger(index, prepared)
    }

    fn finish_prepared_trigger(
        &mut self,
        index: usize,
        prepared: Option<PreparedTrigger>,
    ) -> Result<Option<ChainId>> {
        let (placed, usage) = if let Some(prepared) = prepared {
            let capture = &prepared.capture;
            let actor = capture.origin.actor;
            let usage = if let Some(limit) = capture.usage {
                let mut usage = self.usage.clone();
                usage.record(
                    &self.entry.world,
                    limit,
                    trigger_usage_attempt(capture, self.turn.turn()),
                )?;
                Some(usage)
            } else {
                None
            };
            let declared = prepared.targets.values().flatten().copied().collect();
            let id = self
                .turn
                .priority_mut()
                .place_trigger(actor, Item::Trigger { prepared, declared })?;
            (Some(id), usage)
        } else {
            (None, None)
        };
        let chosen = self.pending_triggers.remove(index);
        if placed.is_some() && chosen.modal_wave.is_some() {
            // Only a successful declaration consumes sibling alternatives.
            // Copies and repeated instances choose their own modes.
            self.pending_triggers.retain(|other| {
                other.modal_wave != chosen.modal_wave
                    || other.event != chosen.event
                    || other.donor != chosen.donor
                    || other.donor_definition != chosen.donor_definition
                    || other.text_instance != chosen.text_instance
                    || other.ordinal != chosen.ordinal
            });
        }
        if let Some(usage) = usage {
            let turn = self.turn.turn();
            self.pending_triggers.retain(|capture| {
                !capture.usage.is_some_and(|limit| {
                    usage.remaining(
                        &self.entry.world,
                        limit,
                        trigger_usage_attempt(capture, turn),
                    ) == Ok(0)
                })
            });
            self.usage = usage;
        }
        if let Some(id) = placed {
            let actor = self
                .turn
                .priority()
                .chain()
                .last()
                .expect("the placed trigger is the last Chain item")
                .controller;
            self.capture_announced_targets(id, actor)?;
        }
        if self.pending_triggers.is_empty() {
            self.combat_role_order = None;
        }
        if matches!(
            self.projected_choice,
            ProjectedChoice::TriggerTarget(_)
                | ProjectedChoice::ProducerElection(_)
                | ProjectedChoice::TriggerGroup(_)
                | ProjectedChoice::TriggerOpponent(_)
                | ProjectedChoice::TriggerZone(_)
                | ProjectedChoice::TriggerFee(_)
        ) {
            self.invalidate_priority_ballot();
        }
        Ok(placed)
    }

    pub fn finish_trigger_placement(&mut self) -> Result<Window> {
        self.require_no_pending_triggers()?;
        self.turn.priority_mut().finish_trigger_placement()?;
        self.open_queued_move_contest()?;
        Ok(self.turn.priority().window())
    }

    pub fn project(&mut self, ballot: Option<ProjectionBallot<'_>>) -> Result<()> {
        if self.spell_target_repair().is_some()
            || self.exchange_election().is_some()
            || self.exchange_restore().is_some()
            || self.deployment_payment().is_some()
            || self.deployment_resources().is_some()
            || self.deployment_object().is_some()
            || self.spell_resources().is_some()
            || self.spell_buff_ballot().is_some()
            || self.spell_target().is_some()
            || self.spell_zone_first().is_some()
            || self.spell_modal().is_some()
            || self.spell_object().is_some()
            || self.targeted_trigger().is_some()
            || self.targeted_trigger_group().is_some()
            || self.opponent_trigger().is_some()
            || self.zone_trigger_choice().is_some()
            || self.trigger_fee_ballot().is_some()
            || self.trigger_object_fee_ballot().is_some()
            || self.spell_opponent().is_some()
            || self.revealed_hand_choice.is_some()
            || self.controlled_unit_choice().is_some()
            || self.replay_ballot().is_some()
            || self.linked_replay_ballot().is_some()
            || self.token_destination().is_some()
            || self.ordered_strike().is_some()
            || self.spell_repeat().is_some()
            || self.spell_repeat_target().is_some()
            || self.board_resolution.has_pending()
            || self.predict.pending_player().is_some()
            || self.shown_prediction_prompt().is_some()
            || self.optional_move.is_some()
            || self.granted_attachment_ballot().is_some()
            || self.equipment_detach.is_some()
            || self.instructed_units.prompt().is_some()
            || self.instructed_spells.prompt().is_some()
            || self.deck_inspection.is_some()
        {
            return Err(BallotError::StaleRequest.into());
        }
        self.rebuild_observers(ballot)?;
        self.replace_priority_projection(if ballot.is_some() {
            ProjectedChoice::External
        } else {
            ProjectedChoice::None
        });
        Ok(())
    }

    /// Publish the next native seat choice or clear choices at an automatic window.
    /// `deferred` contains declarations already verified by the enclosing rules.
    pub fn open_priority(
        &mut self,
        routes: impl Fn(&WorldState, MoveRoute) -> RouteRule,
        deferred: &[DeferredAction],
    ) -> Result<PriorityPrompt> {
        if self.pending_tag.is_some() {
            return Err(MatchError::PendingResolution.into());
        }
        if let Some(ballot) = self.priority_ballot().filter(|b| b.amount_page()) {
            return Ok(PriorityPrompt::Choice {
                request: ballot.request(),
                actor: ballot.actor(),
            });
        }
        if let Some((request, actor)) = self
            .equipment_followups
            .choice
            .as_ref()
            .and_then(|choice| choice.prompt())
        {
            return Ok(PriorityPrompt::Weaponmaster { request, actor });
        }
        if let Some((request, actor)) = self
            .damage_effects
            .pending
            .as_ref()
            .and_then(|pending| pending.prompt())
        {
            return Ok(PriorityPrompt::DamagePrevention { request, actor });
        }
        if let Some(ballot) = self.spell_buff_ballot() {
            return Ok(ballot.prompt());
        }
        if let Some((request, actor)) = self
            .producer_fee
            .as_ref()
            .and_then(token_producer::ProducerFee::prompt)
        {
            return Ok(PriorityPrompt::TokenProducer {
                request,
                actor,
                paying: true,
            });
        }
        if let Some(ballot) = self.producer_election() {
            return Ok(ballot.prompt());
        }
        if let Some(ballot) = self.spell_zone_first() {
            return Ok(PriorityPrompt::SpellZoneFirst {
                request: ballot.request(),
                actor: ballot.option().actor,
                selected_zone: ballot.selected_zone(),
            });
        }
        if let Some((request, actor)) = self
            .counter_energy
            .as_ref()
            .and_then(counter_energy::CounterEnergy::prompt)
        {
            return Ok(PriorityPrompt::CounterEnergy { request, actor });
        }
        if let Some(ballot) = self.chain_spell_choice() {
            return Ok(PriorityPrompt::ChainSpell {
                request: ballot.request(),
                actor: ballot.option().actor,
                stage: ballot.stage(),
            });
        }
        if let Some(ballot) = self.show_off_ballot() {
            let (request, actor, step) = ballot.prompt();
            return Ok(PriorityPrompt::ShowOff {
                request,
                actor,
                step,
            });
        }
        if let Some((request, actor)) = self.shown_prediction_prompt() {
            return Ok(PriorityPrompt::ShownPrediction { request, actor });
        }
        if let Some((request, actor)) = self
            .optional_move
            .and_then(optional_move::OptionalMove::prompt)
        {
            return Ok(PriorityPrompt::OptionalZoneMove { request, actor });
        }
        if let Some(ballot) = self.spell_target_repair() {
            return Ok(ballot.prompt());
        }
        if let Some(ballot) = self.exchange_restore() {
            return Ok(ballot.prompt());
        }
        if let Some(ballot) = self.exchange_election() {
            return Ok(ballot.prompt());
        }
        if let Some((request, actor)) = self.revealed_hand_prompt() {
            return Ok(PriorityPrompt::RevealedHand { request, actor });
        }
        if let Some(ballot) = self.hand_selection() {
            return Ok(ballot.prompt());
        }
        if let Some(ballot) = self.equipment_ballot() {
            return Ok(ballot.prompt());
        }
        if let Some(ballot) = self.granted_attachment_ballot() {
            return Ok(PriorityPrompt::GrantedAttachment {
                request: ballot.request,
                actor: ballot.choice.actor,
                choosing_equipment: ballot.choosing_equipment(),
            });
        }
        if let Some(ballot) = self.empower_cost_ballot() {
            return Ok(ballot.prompt());
        }
        if let Some(ballot) = self.spell_opponent() {
            return Ok(PriorityPrompt::SpellOpponent {
                request: ballot.request(),
                actor: ballot.option().actor,
            });
        }
        if let Some((request, actor)) = self
            .deck_inspection
            .as_ref()
            .and_then(DeckInspection::prompt)
        {
            return Ok(PriorityPrompt::DeckInspection { request, actor });
        }
        if let Some(pending) = self.prediction_request {
            return Ok(PriorityPrompt::Predict {
                request: pending.request,
                actor: pending.actor,
            });
        }
        if let Some((request, actor)) = self
            .equipment_detach
            .and_then(action_observers::EquipmentDetach::prompt)
        {
            return Ok(PriorityPrompt::EquipmentDetach { request, actor });
        }
        if let Some((request, actor)) = self.split_damage.prompt() {
            return Ok(PriorityPrompt::SplitDamage { request, actor });
        }
        if let Some((request, actor, step)) = self.instructed_units.prompt() {
            return Ok(PriorityPrompt::InstructedUnit {
                request,
                actor,
                step,
            });
        }
        if let Some((request, actor)) = self.instructed_spells.prompt() {
            return Ok(PriorityPrompt::InstructedSpellPlay { request, actor });
        }
        if let Some((request, pending)) = self.death_prompt() {
            if self.has_combat_death_choice() {
                return Ok(PriorityPrompt::CombatDeathReplacement {
                    request,
                    actor: pending.chooser(),
                });
            }
            if self.board_resolution.waiting_deployment_cost() {
                return Ok(PriorityPrompt::DeploymentCostReplacement {
                    request,
                    actor: pending.chooser(),
                });
            }
            if self.board_resolution.waiting_spell_cost() {
                return Ok(PriorityPrompt::SpellCostReplacement {
                    request,
                    actor: pending.chooser(),
                });
            }
            if self.board_resolution.waiting_trigger_cost() {
                return Ok(PriorityPrompt::TriggerCostReplacement {
                    request,
                    actor: pending.chooser(),
                });
            }
            return Ok(PriorityPrompt::DeathReplacement {
                request,
                actor: pending.chooser(),
            });
        }
        if let Some(ballot) = self.targeted_trigger() {
            return Ok(trigger_actions::trigger_prompt(ballot));
        }
        if let Some(ballot) = self.targeted_trigger_group() {
            return Ok(ballot.prompt());
        }
        if let Some(ballot) = self.opponent_trigger() {
            let request = ballot.request();
            return Ok(PriorityPrompt::TriggerOpponent {
                request: request.request,
                actor: request.chooser,
            });
        }
        if let Some(choice) = self.zone_trigger_choice() {
            return Ok(PriorityPrompt::TriggerZone(choice.prompt()));
        }
        if let Some(ballot) = self.trigger_fee_ballot() {
            return Ok(ballot.prompt());
        }
        if let Some(ballot) = self.trigger_object_fee_ballot() {
            return Ok(ballot.prompt());
        }
        if let Some(choice) = self.controlled_unit_choice() {
            return Ok(choice.prompt());
        }
        if let Some(ballot) = self.replay_ballot() {
            return Ok(ballot.prompt());
        }
        if let Some(ballot) = self.linked_replay_ballot() {
            return Ok(ballot.prompt());
        }
        if let Some(ballot) = self.token_destination() {
            return Ok(PriorityPrompt::TokenDestination {
                request: ballot.request(),
                actor: ballot.actor(),
            });
        }
        if let Some(ballot) = self.deployment_resources() {
            return Ok(PriorityPrompt::DeploymentResources {
                request: ballot.request(),
                actor: ballot.actor(),
            });
        }
        if let Some((request, pending)) = self.deployment_payment() {
            return Ok(PriorityPrompt::DeploymentPayment {
                request,
                actor: pending.actor(),
            });
        }
        if let Some(ballot) = self.deployment_object() {
            return Ok(PriorityPrompt::DeploymentObject {
                request: ballot.request(),
                actor: ballot.choice().actor,
            });
        }
        if let Some(ballot) = self.spell_resources() {
            return Ok(PriorityPrompt::SpellResources {
                request: ballot.request(),
                actor: ballot.option().actor,
            });
        }
        if let Some(ballot) = self.spell_target() {
            return Ok(PriorityPrompt::SpellTarget {
                request: ballot.request(),
                actor: ballot.option().actor,
            });
        }
        if let Some(ballot) = self.spell_modal() {
            return Ok(PriorityPrompt::SpellModal {
                request: ballot.request(),
                actor: ballot.actor(),
                stage: ballot.stage(),
            });
        }
        if let Some(ballot) = self.spell_object() {
            return Ok(PriorityPrompt::SpellObject {
                request: ballot.request(),
                actor: ballot.option().actor,
            });
        }
        if let Some(ballot) = self.ordered_strike() {
            return Ok(PriorityPrompt::OrderedStrike {
                request: ballot.request(),
                actor: ballot.option().actor,
            });
        }
        if let Some(ballot) = self.spell_repeat() {
            return Ok(PriorityPrompt::SpellRepeat {
                request: ballot.request(),
                actor: ballot.option().actor,
            });
        }
        if let Some(cost) = self.optional_spell_cost() {
            return Ok(cost.prompt());
        }
        if let Some(pending) = self.spell_repeat_target() {
            return Ok(PriorityPrompt::SpellRepeatTarget {
                request: pending.request(),
                actor: pending.option().actor,
            });
        }
        let pre_existing_unplaced = !self.pending_triggers.is_empty()
            && self.turn.priority().window() != Window::PlacingTriggers;
        self.pending_triggers.append(&mut self.payment_triggers);
        let recycled = self.capture_recycled_runes()? > 0;
        self.open_queued_move_contest()?;
        let mighty_captured = self.capture_mighty_crossings()? > 0;
        let mut can_begin_placement = !pre_existing_unplaced || mighty_captured || recycled;
        loop {
            if can_begin_placement
                && !self.pending_triggers.is_empty()
                && self.turn.priority().window().seat().is_some()
            {
                self.begin_trigger_placement()?;
            }
            if self.turn.priority().window() != Window::PlacingTriggers {
                break;
            }
            can_begin_placement = true;
            let reflexive = {
                let mut options = self.trigger_placement_options();
                match (options.next(), options.next()) {
                    (Some(index), None) if !self.pending_triggers[index].has_declaration() => {
                        Some(index)
                    }
                    _ => None,
                }
            };
            if let Some(index) = reflexive {
                let capture = &self.pending_triggers[index];
                let chooser = capture.chooser;
                if capture.payment_required {
                    if let Some(prompt) = self.open_trigger_fee(chooser, index)? {
                        return Ok(prompt);
                    }
                } else if capture.optional || capture.scheduled_selection.is_some() {
                    if let Some(prompt) = self.open_trigger_targets(chooser, index)? {
                        return Ok(prompt);
                    }
                } else {
                    let chain = self.place_trigger(
                        chooser,
                        index,
                        Announcement {
                            accepted: true,
                            targets: tcg_ir::vm::TargetBindings::new(),
                            payment: None,
                        },
                    )?;
                    self.finish_targeted_trigger(chain)?;
                    // Placing this trigger can make another player's reflexive
                    // ability the next sole choice. Dispatch it before looking
                    // up declarations on the remaining ordinary triggers.
                    continue;
                }
            }
            if self.turn.priority().window() == Window::PlacingTriggers {
                if let Some(prompt) = self.open_sole_exchange_trigger()? {
                    return Ok(prompt);
                }
                if let Some(prompt) = self.open_sole_zone_trigger()? {
                    return Ok(prompt);
                }
                if let Some(prompt) = self.open_sole_trigger_fee()? {
                    return Ok(prompt);
                }
                if let Some(prompt) = self.open_sole_token_producer()? {
                    return Ok(prompt);
                }
                if let Some(prompt) = self.open_sole_opponent_trigger()? {
                    return Ok(prompt);
                }
                if let Some(prompt) = self.open_sole_trigger_target()? {
                    return Ok(prompt);
                }
            }
            if self.turn.priority().window() == Window::PlacingTriggers {
                break;
            }
        }
        let window = self.turn.priority().window();
        let Some(actor) = window.seat() else {
            self.project(None)?;
            return Ok(PriorityPrompt::Wait(window));
        };
        self.require_no_pending_triggers()?;
        let request = self.next_priority_request()?;
        let spells = self.discover_spells(actor)?;
        let mut gear_activations = self.discover_gear_activations(actor)?;
        gear_activations.extend(self.discover_granted_equipment(actor)?);
        let hides = self.discover_hide_placements(actor, false)?;
        let energy_hides = self.discover_hide_placements(actor, true)?;
        let revealed_units = self.discover_revealed_units(actor);
        let revealed_gear = self.discover_revealed_gear(actor);
        let board = DeploymentBoard {
            board: &self.board,
            fields: &self.fields[..2 + usize::from(self.additional_battlefield.is_some())],
            services: BoardServices {
                history: self.turn.history(),
                resources: None,
                facts: &self.facts,
            },
        };
        let choices = PriorityChoices {
            deployments: &self.rules.deployment,
            movement: &self.movement(),
            fields: &self.fields[..2 + usize::from(self.additional_battlefield.is_some())],
        };
        let (open_site, extra_gankers, base_routes) = if matches!(window, Window::Main(_)) {
            (
                self.open_route_site(),
                self.extra_gankers(),
                self.base_move_routes(actor)?,
            )
        } else {
            (None, Vec::new(), layers::MoveLimits::default())
        };
        let mut ballot = choices.populate_ballot(
            &DeploymentContext {
                world: &mut self.entry.world,
                pools: &mut self.resources,
                runes: &self.rules.runes,
                board: &board,
            },
            &self.turn,
            PriorityBallot::new(
                request,
                actor,
                window,
                std::mem::take(&mut self.priority_buffers),
            ),
            layers::move_rules(
                &self.board,
                self.rules.move_restriction,
                open_site,
                &self.turn_effects.movement_locks,
                &extra_gankers,
                base_routes,
                routes,
            ),
            PriorityPrivateOptions {
                spells: &spells.options,
                gear_activations: &gear_activations,
                hides: &hides,
                revealed_units: &revealed_units,
                revealed_gear: &revealed_gear,
            },
            deferred,
        )?;
        self.append_discounted_gear(actor, &mut ballot)?;
        for option in energy_hides {
            ballot.push(PriorityAction::HideForEnergy(option))?;
        }
        self.rebuild_observers(Some(ballot.projection()))?;
        let actor = ballot.actor();
        self.priority_sequence = request.get();
        self.replace_priority_projection(ProjectedChoice::Priority {
            turn: self.turn.turn(),
            ballot,
            spell_gaps: spells.gaps,
        });
        Ok(PriorityPrompt::Choice { request, actor })
    }

    /// Bind a seat's option against its last projection before running the command.
    /// A Move returns the group selection continuation before units are exhausted.
    pub fn submit_priority(
        &mut self,
        actor: SeatId,
        response: PriorityResponse,
        routes: impl Fn(&WorldState, MoveRoute) -> RouteRule,
    ) -> Result<PrioritySubmission> {
        let ballot = self.priority_ballot().ok_or(BallotError::StaleRequest)?;
        let cache = self
            .entry
            .observers
            .get(usize::from(actor.index()))
            .ok_or(BallotError::WrongSeat)?;
        let action = ballot.bind(
            &self.entry.world,
            self.turn.priority().window(),
            cache,
            actor,
            response,
        )?;
        let action = match action {
            PriorityAction::DiscountedGear(option, mask) => {
                self.select_gear_discounts(actor, mask)?;
                PriorityAction::Deploy(option)
            }
            PriorityAction::DiscountedReveal(option, mask) => {
                self.select_gear_discounts(actor, mask)?;
                PriorityAction::RevealGear(option)
            }
            other => other,
        };
        if let Some(submission) = self.offer_show_off(action)? {
            return Ok(submission);
        }
        let result = match action {
            PriorityAction::DiscountedGear(..) | PriorityAction::DiscountedReveal(..) => {
                unreachable!()
            }
            PriorityAction::Deploy(option) => {
                return self.select_deployment(option.choice, Some(option.acceleration));
            }
            PriorityAction::ActivateGear(option) => return self.select_gear_activation(option),
            PriorityAction::Move(command) => {
                PrioritySubmission::Move(self.prepare_move(command, routes)?)
            }
            PriorityAction::Rune(action) => PrioritySubmission::Rune(self.rune(actor, action)?),
            PriorityAction::LegendResource(action) => {
                if let crate::legend_resources::ActivationCredit::AmountRange {
                    first, last, ..
                } = action.value()
                {
                    return self.select_resource_amount(actor, action, first, last);
                }
                if let Some(target) = self
                    .rules
                    .deployment
                    .legend_resources()
                    .destroy_cost(self.world(), action)
                {
                    let mut next = self.clone();
                    let added = next.activate_legend_resource(actor, action)?;
                    let submission = next.begin_card_cost_death(
                        board_resolution::PaidCardDestroy::Resource(added, target),
                        self.resources.clone(),
                    )?;
                    *self = next;
                    submission
                } else {
                    PrioritySubmission::LegendResource(
                        self.activate_legend_resource(actor, action)?,
                    )
                }
            }
            PriorityAction::Hide(option) => return self.select_hide(option.choice, false),
            PriorityAction::HideForEnergy(option) => return self.select_hide(option.choice, true),
            PriorityAction::RevealUnit(option) => {
                PrioritySubmission::RevealUnit(self.reveal_unit(option)?)
            }
            PriorityAction::RevealGear(option) => {
                PrioritySubmission::RevealGear(self.reveal_gear(option.choice)?)
            }
            PriorityAction::Spell(option) => return self.select_spell(option),
            PriorityAction::EndTurn => {
                self.begin_ending(actor)?;
                PrioritySubmission::EndTurn
            }
            PriorityAction::Pass => PrioritySubmission::Passed(self.pass(actor)?),
            PriorityAction::Unsupported(action) => PrioritySubmission::Unsupported(action),
        };
        self.invalidate_priority_ballot();
        Ok(result)
    }

    pub fn observe(&self, seat: SeatId) -> Option<DuelObservation<'_>> {
        let cache = self.entry.observers.get(usize::from(seat.index()))?;
        let token_producer_request = self
            .producer_fee
            .as_ref()
            .and_then(token_producer::ProducerFee::prompt)
            .filter(|&(_, actor)| actor == seat && cache.is_current(self.world()))
            .map(|(request, _)| (request, true))
            .or_else(|| {
                self.producer_election()
                    .filter(|_| cache.is_current(self.world()))
                    .and_then(|election| election.request_for(seat))
                    .map(|request| (request, false))
            });
        let counter_energy_request = self
            .counter_energy
            .as_ref()
            .and_then(counter_energy::CounterEnergy::prompt)
            .filter(|&(_, actor)| seat == actor && cache.is_current(self.world()))
            .map(|(request, _)| request);
        let chain_spell = self
            .chain_spell_choice()
            .filter(|ballot| ballot.option().actor == seat && cache.is_current(self.world()));
        let enemy = SeatId::new(1 - seat.index())?;
        let board = cache.observe_view();
        let ballot = self.priority_ballot().filter(|ballot| {
            ballot.actor() == seat && !board.cards.is_empty() && cache.is_current(&self.entry.world)
        });
        let spell_modal = self.spell_modal().filter(|ballot| ballot.actor() == seat);
        let target_ballot = self
            .spell_target()
            .filter(|ballot| ballot.option().actor == seat);
        let spell_target = target_ballot.map(SpellTargetBallot::request);
        let spell_target_budget = target_ballot
            .and_then(SpellTargetBallot::budget)
            .or_else(|| {
                self.spell_zone_first()
                    .filter(|b| b.option().actor == seat)
                    .and_then(|b| b.budget)
            })
            .or_else(|| {
                self.spell_repeat_target()
                    .filter(|r| r.option().actor == seat)
                    .and_then(SpellRepeatTargets::budget)
            });
        let spell_target_repair = self
            .spell_target_repair()
            .and_then(|ballot| ballot.visible(seat, cache, &self.entry.world));
        let spell_resources = self
            .spell_resources()
            .filter(|ballot| ballot.option().actor == seat)
            .map(SpellResourceBallot::request);
        let spell_object = self
            .spell_object()
            .filter(|ballot| ballot.option().actor == seat)
            .map(crate::spells::SpellObjectBallot::request);
        let trigger_target = self
            .targeted_trigger()
            .filter(|ballot| {
                ballot.request().chooser == seat && cache.is_current(&self.entry.world)
            })
            .map(|ballot| (ballot.request().request, ballot.stage()))
            .or_else(|| {
                self.targeted_trigger_group()
                    .filter(|ballot| {
                        ballot.request.chooser == seat && cache.is_current(&self.entry.world)
                    })
                    .map(|ballot| (ballot.request.request, TriggerTargetStage::Target))
            });
        let exchange_election_request = self
            .exchange_election()
            .and_then(|ballot| ballot.visible_request(seat, cache, &self.entry.world));
        let exchange_restore_request = self
            .exchange_restore()
            .and_then(|ballot| ballot.visible_request(seat, cache, &self.entry.world));
        let opponent_request = self
            .opponent_trigger()
            .filter(|ballot| {
                ballot.request().chooser == seat && cache.is_current(&self.entry.world)
            })
            .map(|ballot| ballot.request().request);
        let zone_trigger = self
            .zone_trigger_choice()
            .map(|choice| choice.prompt())
            .filter(|prompt| prompt.actor == seat && cache.is_current(&self.entry.world));
        let spell_opponent_request = self
            .spell_opponent()
            .filter(|ballot| ballot.option().actor == seat && cache.is_current(&self.entry.world))
            .map(crate::spells::SpellOpponentBallot::request);
        let spell_buff_request = self
            .spell_buff_ballot()
            .and_then(|ballot| ballot.visible_request(seat, cache.is_current(&self.entry.world)));
        let damage_prevention_request = self
            .damage_effects
            .pending
            .as_ref()
            .and_then(|pending| pending.prompt())
            .filter(|&(_, actor)| seat == actor && cache.is_current(&self.entry.world))
            .map(|(request, _)| request);
        let spell_zone_first_request = self
            .spell_zone_first()
            .filter(|ballot| ballot.option().actor == seat && cache.is_current(&self.entry.world))
            .map(|ballot| (ballot.request(), ballot.selected_zone()));
        let revealed_hand_request = self
            .revealed_hand_prompt()
            .filter(|(_, actor)| *actor == seat && cache.is_current(&self.entry.world))
            .map(|(request, _)| request);
        let hand_selection_request = self
            .hand_selection()
            .and_then(|ballot| ballot.visible_request(seat, cache.is_current(&self.entry.world)));
        let equipment_host_request = self
            .equipment_ballot()
            .and_then(|ballot| ballot.visible_request(seat, cache.is_current(&self.entry.world)));
        let weaponmaster_request = self
            .equipment_followups
            .choice
            .as_ref()
            .and_then(|choice| choice.prompt())
            .filter(|&(_, actor)| actor == seat && cache.is_current(&self.entry.world))
            .map(|(request, _)| request);
        let granted_attachment_request = self
            .granted_attachment_ballot()
            .filter(|ballot| ballot.choice.actor == seat && cache.is_current(&self.entry.world))
            .map(|ballot| (ballot.request, ballot.choosing_equipment()));
        let equipment_cost_request = self.equipment_ballot().and_then(|ballot| {
            ballot.visible_cost_request(seat, cache.is_current(&self.entry.world))
        });
        let empower_cost_request = self
            .empower_cost_ballot()
            .and_then(|ballot| ballot.visible_request(seat, cache.is_current(&self.entry.world)));
        let controlled_unit_request = self
            .controlled_unit_choice()
            .and_then(|choice| choice.visible_request(seat, cache, &self.entry.world));
        let instructed_spell_request =
            self.instructed_spell_request(seat, cache.is_current(&self.entry.world));
        let trigger_fee_request = self
            .trigger_fee_ballot()
            .and_then(|ballot| ballot.visible_request(seat, cache.is_current(&self.entry.world)))
            .or_else(|| {
                self.trigger_object_fee_ballot().and_then(|ballot| {
                    ballot.visible_request(seat, cache.is_current(&self.entry.world))
                })
            });
        let detach_equipment_request = self
            .equipment_detach
            .and_then(action_observers::EquipmentDetach::prompt)
            .filter(|&(_, actor)| actor == seat && cache.is_current(&self.entry.world))
            .map(|(request, _)| request);
        let split_damage_request = self
            .split_damage
            .prompt()
            .filter(|&(_, actor)| actor == seat && cache.is_current(&self.entry.world))
            .map(|(request, _)| request);
        let show_off_request = self
            .show_off_ballot()
            .map(show_off::ShowOffBallot::prompt)
            .filter(|&(_, actor, _)| actor == seat && cache.is_current(&self.entry.world))
            .map(|(request, _, step)| (request, step));
        let shown_prediction_request = self
            .shown_prediction_prompt()
            .filter(|&(_, actor)| actor == seat && cache.is_current(&self.entry.world))
            .map(|(request, _)| request);
        let optional_zone_move_request = self
            .optional_move
            .and_then(optional_move::OptionalMove::prompt)
            .filter(|&(_, actor)| actor == seat && cache.is_current(&self.entry.world))
            .map(|(request, _)| request);
        let instructed_unit_request = self
            .instructed_units
            .prompt()
            .filter(|&(_, actor, _)| actor == seat && cache.is_current(&self.entry.world))
            .map(|(request, _, step)| (request, step));
        let instructed_spell_play_request = self
            .instructed_spells
            .prompt()
            .filter(|&(_, actor)| actor == seat && cache.is_current(&self.entry.world))
            .map(|(request, _)| request);
        let linked_replay = self.visible_linked_replay(seat, cache.is_current(&self.entry.world));
        let token_destination = self
            .token_destination()
            .filter(|ballot| ballot.actor() == seat && cache.is_current(&self.entry.world))
            .map(|ballot| (ballot.request(), ballot.options_for(seat)));
        let ordered_strike = self
            .ordered_strike()
            .filter(|ballot| ballot.option().actor == seat);
        let spell_repeat = self
            .spell_repeat()
            .filter(|ballot| ballot.option().actor == seat)
            .map(|ballot| (ballot.request(), ballot.options_for(seat)));
        let repeat_target_ballot = self
            .spell_repeat_target()
            .filter(|pending| pending.option().actor == seat);
        let spell_repeat_target = repeat_target_ballot.map(SpellRepeatTargets::request);
        let optional_spell_cost_request = self
            .optional_spell_cost()
            .and_then(|cost| cost.visible_request(seat, cache.is_current(&self.entry.world)));
        let spell_target_deflect_cap = target_ballot
            .and_then(SpellTargetBallot::deflect_cap)
            .or_else(|| spell_target_budget.and_then(|b| b.max_total_deflect))
            .or_else(|| repeat_target_ballot.and_then(SpellRepeatTargets::deflect_cap));
        let deployment_resources = self
            .deployment_resources()
            .filter(|ballot| ballot.actor() == seat)
            .map(DeploymentResourceBallot::request);
        let deployment_object = self
            .deployment_object()
            .filter(|ballot| ballot.choice().actor == seat)
            .map(crate::deployment::DeploymentObjectBallot::request);
        let prediction = self
            .prediction_request
            .filter(|pending| pending.actor == seat)
            .map(|pending| pending.request);
        let deck_inspection = self
            .deck_inspection
            .as_ref()
            .and_then(DeckInspection::prompt)
            .filter(|&(_, actor)| actor == seat)
            .map(|(request, _)| request);
        let death_replacement = self
            .death_prompt()
            .filter(|(_, pending)| pending.chooser() == seat)
            .map(|(request, pending)| (request, pending.options_for(seat)));
        let deployment_payment = self
            .deployment_payment()
            .filter(|(_, pending)| pending.actor() == seat)
            .map(|(request, pending)| (request, pending.options_for(seat)));
        let session_special = cache.is_current(&self.entry.world)
            && board
                .candidates
                .and_then(|choices| choices.first())
                .is_some_and(|choice| match choice.kind {
                    session::PAY_OPTIONAL_DEPLOYMENT | session::SKIP_OPTIONAL_DEPLOYMENT => {
                        deployment_payment.is_some()
                    }
                    session::SELECT_DEATH_REPLACEMENT => death_replacement.is_some(),
                    _ => false,
                });
        let candidates = (ballot.is_some()
            || deployment_resources.is_some()
            || deployment_object.is_some()
            || spell_resources.is_some()
            || spell_target.is_some()
            || spell_target_repair.is_some()
            || spell_modal.is_some()
            || spell_object.is_some()
            || trigger_target.is_some()
            || exchange_election_request.is_some()
            || exchange_restore_request.is_some()
            || opponent_request.is_some()
            || zone_trigger.is_some()
            || trigger_fee_request.is_some()
            || detach_equipment_request.is_some()
            || split_damage_request.is_some()
            || show_off_request.is_some()
            || shown_prediction_request.is_some()
            || optional_zone_move_request.is_some()
            || instructed_unit_request.is_some()
            || instructed_spell_play_request.is_some()
            || spell_opponent_request.is_some()
            || spell_buff_request.is_some()
            || damage_prevention_request.is_some()
            || spell_zone_first_request.is_some()
            || revealed_hand_request.is_some()
            || hand_selection_request.is_some()
            || equipment_host_request.is_some()
            || weaponmaster_request.is_some()
            || granted_attachment_request.is_some()
            || equipment_cost_request.is_some()
            || empower_cost_request.is_some()
            || controlled_unit_request.is_some()
            || chain_spell.is_some()
            || counter_energy_request.is_some()
            || token_producer_request.is_some()
            || instructed_spell_request.is_some()
            || linked_replay.is_some()
            || token_destination.is_some()
            || ordered_strike.is_some()
            || spell_repeat.is_some()
            || spell_repeat_target.is_some()
            || optional_spell_cost_request.is_some()
            || prediction.is_some()
            || deck_inspection.is_some()
            || session_special
            || matches!(self.projected_choice, ProjectedChoice::External))
        .then_some(board.candidates)
        .flatten();
        Some(DuelObservation {
            token_producer_request,
            counter_energy_request,
            chain_spell,
            board,
            visibility: ObserverVisibility {
                show_off: &self.show_off,
                inspection: self.deck_inspection.as_ref(),
                information: self.information_view(),
                predict: &self.predict,
            },
            information_events: &self.information_events,
            exchange_election_request,
            exchange_restore_request,
            opponent_request,
            zone_trigger,
            trigger_fee_request,
            detach_equipment_request,
            split_damage_request,
            show_off_request,
            shown_prediction_request,
            optional_zone_move_request,
            instructed_unit_request,
            instructed_spell_play_request,
            spell_opponent_request,
            spell_buff_request,
            damage_prevention_request,
            spell_zone_first_request,
            revealed_hand_request,
            hand_selection_request,
            equipment_host_request,
            weaponmaster_request,
            granted_attachment_request,
            equipment_cost_request,
            empower_cost_request,
            controlled_unit_request,
            instructed_spell_request,
            linked_replay,
            token_destination,
            declared_chain_players: self
                .turn
                .priority()
                .chain()
                .iter()
                .filter_map(|entry| match &entry.payload {
                    Item::Trigger { prepared, .. } => {
                        prepared.player_target().map(|player| (entry.id, player))
                    }
                    Item::Spell(spell) => spell.declared_player().map(|player| (entry.id, player)),
                    _ => None,
                })
                .collect(),
            chain: self.turn.priority().chain(),
            ballot,
            candidates,
            deployment_resources,
            deployment_object,
            spell_resources,
            spell_target,
            spell_target_budget,
            spell_target_deflect_cap,
            spell_target_repair,
            spell_modal,
            spell_object,
            trigger_target,
            ordered_strike,
            spell_repeat,
            spell_repeat_target,
            optional_spell_cost_request,
            prediction,
            deck_inspection,
            inspection_choice: self
                .inspection_pause
                .as_ref()
                .and_then(|plan| plan.choice_for(seat)),
            world: &self.entry.world,
            observer: cache,
            facts: &self.facts,
            hidden: &self.hidden,
            death_replacement,
            deployment_payment,
            hidden_reserve: self
                .entry
                .zones
                .owned(enemy, SeatZone::BattlefieldReserve)?,
            turn: self.turn.turn(),
            phase: self.turn.phase(),
            active: self.turn.active(),
            priority: self.turn.priority().window().seat(),
            points: [
                self.turn.scores().points(SeatId::new(0)?).ok()?,
                self.turn.scores().points(SeatId::new(1)?).ok()?,
            ],
        })
    }

    pub fn set_point_prevention(&mut self, seat: SeatId, prevents: bool) -> Result<()> {
        let Some(value) = self.point_prevention.get_mut(usize::from(seat.index())) else {
            return Err(MatchError::Window(self.turn.priority().window()).into());
        };
        *value = prevents;
        Ok(())
    }

    pub fn set_protected_chain(&mut self, protected: Vec<ChainId>) {
        self.protected_chain = protected;
    }

    pub fn rune(&mut self, actor: SeatId, action: RuneAction) -> Result<PaymentReceipt> {
        self.capture_recycled_runes()?;
        let receipt = self.rules.runes.commit(
            &mut self.entry.world,
            &mut self.resources,
            self.turn.priority_mut(),
            actor,
            action,
        )?;
        self.capture_recycled_runes()?;
        self.invalidate_priority_ballot();
        Ok(receipt)
    }

    pub fn pass(&mut self, actor: SeatId) -> Result<Window> {
        if self.spell_modal().is_some() {
            return Err(BallotError::StaleRequest.into());
        }
        self.require_no_pending_triggers()?;
        let window = self.turn.priority_mut().pass(actor)?;
        self.invalidate_priority_ballot();
        Ok(window)
    }

    pub fn begin_ending(&mut self, actor: SeatId) -> Result<()> {
        self.require_no_pending_triggers()?;
        self.turn.begin_ending(actor)?;
        self.facts.play_permissions.retain(|&(owner, object)| {
            owner != actor && self.entry.world.resolve_entity(object).is_some()
        });
        // Ordinary ending effects have no subject. Equipment with an attached
        // subject must still capture its own host in the dedicated pass below.
        if let Some(kind) = self.event_kind("ending_step") {
            self.capture_event(&board_event(kind, actor, None), |_, _| 0)?;
        }
        self.capture_attached_ending(actor)?;
        self.capture_ending_units()?;
        self.recall_borrowed_units()?;
        self.invalidate_priority_ballot();
        for field in self.fields.into_iter().take(self.field_count()) {
            if field.controller == Some(actor) {
                self.capture_local_field("local_battlefield_ending_step", actor, field.site)?;
            }
        }
        let scheduled = std::mem::take(&mut self.turn_effects.ending);
        self.append_trigger_captures(scheduled)?;
        Ok(())
    }

    pub fn finish_ending(&mut self) -> Result<SeatId> {
        self.require_no_pending_triggers()?;
        self.finish_delayed_turn()?;
        let next = self.turn.finish_ending(&mut self.resources)?;
        self.facts
            .play_permissions
            .retain(|&(_, object)| self.entry.world.resolve_entity(object).is_some());
        self.facts.max_spell_energy = [0; 2];
        self.facts.spell_locks = [false; 2];
        self.facts.unit_locks = [false; 2];
        self.facts.gear_locks = [false; 2];
        self.facts.used_gear_discounts.clear();
        self.facts.selected_gear_discounts.clear();
        self.facts.attached_this_turn.clear();
        self.facts.sacrifice_recalls_this_turn.clear();
        self.facts.unit_events_this_turn.clear();
        self.facts.next_unit_ready = [false; 2];
        self.facts.enter_ready_this_turn = [false; 2];
        self.facts.site_events_this_turn.clear();
        self.show_off.begin_turn();
        self.turn_effects.movement_locks.clear();
        self.turn_effects.discounted_plays.clear();
        self.turn_effects.ending_units.clear();
        self.turn_effects.death_watchers.clear();
        self.expire_information()?;
        self.clear_legend_resources()?;
        self.ordinals = [0; 2];
        self.completed_ordinals = [0; 2];
        self.successful_draws = [0; 2];
        self.board_resolution.clear_turn_registrations();
        self.facts.expire_next_card_discounts();
        self.facts.next_spell_repeats = [0; 2];
        self.resources.reset_spending();
        self.facts.next_unit_accelerate = [false; 2];
        self.facts.next_unit_any_site = [false; 2];
        self.facts.next_spell_damage = [0; 2];
        self.facts.spell_damage.clear();
        self.facts.spell_damage_counts.clear();
        self.facts.gear_waivers = Default::default();
        self.facts.spell_waivers = Default::default();
        self.facts.used_token_duplicators.clear();
        self.facts.buff_bonus = [0; 2];
        self.facts.free_hiding = [false; 2];
        if let Some(counter) = pack_symbol(self.pack, "counter", "double_damage") {
            self.facts.clear_counter(counter);
        }
        self.facts.repeat_election = None;
        self.facts.temporary_flow.clear();
        self.damage_effects.shields.clear();
        self.damage_effects.global.clear();
        self.damage_effects.credits.clear();
        self.beginning_dispatched = false;
        if let Some(damage) = pack_symbol(self.pack, "counter", "damage") {
            for (entity, state) in self.entry.world.entities() {
                self.facts.set_counter(
                    EntityRef {
                        entity,
                        incarnation: state.incarnation,
                    },
                    damage,
                    0,
                );
            }
        }
        self.board.set_time(u64::from(self.turn.turn()));
        self.expire_board_layers()?;
        Ok(next.seat)
    }

    pub fn awaken(&mut self, skip_units: bool) -> Result<Vec<EntityRef>> {
        let active = self.turn.active();
        let skip_units = skip_units || self.view().restricts_entry_rule(active, "awaken_unit");
        let skip_entities: Vec<EntityRef> = if skip_units {
            Vec::new()
        } else {
            let unit = pack_symbol(self.pack, "card_type", "unit");
            let view = self.view();
            self.friendly_permanents(active)
                .filter(|&object| {
                    unit.is_some_and(|kind| view.has_card_type(object, kind) == Some(true))
                        && view.prevents_unit_awaken(object)
                })
                .collect()
        };
        let changed = self.turn.awaken_filtered(
            self.pack,
            &mut self.entry.world,
            skip_units,
            &skip_entities,
        )?;
        let actor = self.turn.active();
        self.facts.beginning_player = Some(actor);
        for &object in &changed {
            self.capture_orientation_change(actor, object)?;
        }
        Ok(changed)
    }

    fn refresh_victory_target(&mut self) {
        let bonus = self
            .battlefield_sources()
            .filter(|site| {
                self.view()
                    .scoring_rule(self.turn.active(), site.card, "increased_victory_score")
            })
            .count() as u32;
        self.threshold = THRESHOLD.saturating_add(bonus);
        self.turn.scores_mut().set_victory_target(self.threshold);
    }

    fn prevents_point_gain(&self, player: SeatId) -> bool {
        self.point_prevention[usize::from(player.index())]
            || self
                .zones()
                .active_battlefields(self.world())
                .flat_map(|site| self.world().members(site).unwrap_or_default())
                .filter_map(|&id| self.world().bind_entity(id))
                .any(|object| {
                    self.view()
                        .scoring_rule(player, object, "prevent_point_gain")
                })
    }

    pub fn score(
        &mut self,
        score: BattlefieldScore,
        mut policy: ScorePolicy,
    ) -> Result<BattlefieldOutcome> {
        policy.threshold = self.threshold;
        if policy.replace_point_with_draw.is_none() {
            policy.replace_point_with_draw = self.world().entities().find_map(|(entity, state)| {
                let source = EntityRef {
                    entity,
                    incarnation: state.incarnation,
                };
                self.view()
                    .scoring_rule(score.actor, source, "replace_site_point_with_draw")
                    .then_some(source)
            });
        }
        policy.point_gain_prevented |= self.prevents_point_gain(score.actor);
        policy.battlefield_prevented |=
            self.view()
                .restricts_site_action(score.actor, score.site, "score");
        let controller = self
            .fields
            .iter()
            .find(|field| field.site == score.site)
            .and_then(|field| field.controller);
        let result = self.turn.score_site(score, controller, policy)?;
        if let BattlefieldOutcome::Scored { award, .. } = result {
            if matches!(
                award,
                BattlefieldAward::ConquerDraw | BattlefieldAward::ReplacementDraw { .. }
            ) {
                self.take_cards(score.actor, DeckAction::Draw, 1)?;
                if let Some(winner) = self.terminal_after_effect.take() {
                    self.turn.finish(winner);
                    self.clear_finished_information()?;
                    return Ok(result);
                }
            }
            self.capture_score(score)?;
        }
        Ok(result)
    }

    /// Dispatch the first Beginning window before Hold and Channel. The printed
    /// battlefield remains the effect source while the active player is its actor.
    pub fn capture_beginning(&mut self) -> Result<usize> {
        if self.turn.phase() != TurnPhase::Beginning || self.beginning_dispatched {
            return Err(MatchError::Window(self.turn.priority().window()).into());
        }
        let actor = self.turn.active();
        let Some(kind) = self.event_kind("beginning_phase_start") else {
            return Ok(0);
        };
        let mut pending = Vec::new();
        let sites = self.battlefield_sources();
        let global = board_event(kind, actor, None);
        pending.extend(self.rules.triggers.capture_filtered(
            &self.entry.world,
            &self.view(),
            &global,
            actor,
            |_, _| 0,
            |candidate| !sites.clone().any(|site| site.card == candidate),
        )?);
        for site in sites {
            let event = board_event(kind, actor, Some(site.card));
            pending.extend(self.rules.triggers.capture_filtered(
                &self.entry.world,
                &self.view(),
                &event,
                actor,
                |_, _| 0,
                |candidate| candidate == site.card,
            )?);
        }
        self.beginning_dispatched = true;
        self.capture_copied_temporary(actor, &mut pending);
        pending.retain(|trigger| {
            let temporary = self.rules.triggers.declaration(trigger).is_ok_and(|spec| {
                spec.keyword
                    .is_some_and(|keyword| keyword.name == "Temporary")
            });
            !temporary
                || self.entity_zone(trigger.origin.source).is_none_or(|site| {
                    !self
                        .view()
                        .restricts_local_unit_site_action(actor, site, "capture_temporary")
                })
        });
        let count = pending.len();
        self.pending_triggers.extend(pending);
        Ok(count)
    }

    fn capture_score(&mut self, score: BattlefieldScore) -> Result<()> {
        let first = self.pending_triggers.len();
        let (site_event, unit_event) = match score.kind {
            UnitScoringKind::Hold => ("battlefield_hold", "hold"),
            UnitScoringKind::Conquer => ("battlefield_conquer", "conquer"),
        };
        // Keep the scoring site independent of the units that happened to
        // participate. A hold and a conquest are distinct receipts.
        if let Some(kind) = self.event_kind(site_event) {
            self.facts
                .site_events_this_turn
                .insert((score.actor, score.site, u32::from(kind.0)));
        }
        if let Some(kind) = self.event_kind(site_event)
            && let Some(site) = self
                .battlefield_sources()
                .find(|site| site.site == score.site)
        {
            let mut event = self.caused_board_event(kind, score.actor, Some(site.card), None);
            event.payload.to = Some(score.site);
            let source = site.card;
            let legends = [SeatId::new(0).unwrap(), SeatId::new(1).unwrap()]
                .map(|seat| self.zones().owned(seat, SeatZone::Legend));
            let pending_start = self.pending_triggers.len();
            let captured = self.rules.triggers.capture_filtered(
                &self.entry.world,
                &self.view(),
                &event,
                self.turn.active(),
                |_, _| 0,
                |candidate| {
                    candidate == source
                        || self
                            .entity_zone(candidate)
                            .is_some_and(|zone| legends.contains(&Some(zone)))
                },
            )?;
            self.pending_triggers.extend(captured);
            self.observe_causal_from_pending(&event, pending_start);
            self.capture_delayed_event(&event)?;
        }
        let uncontrolled = matches!(score.kind, UnitScoringKind::Conquer)
            && self.uncontrolled_conquest == Some(score.site);
        let arena = self.battlefield_sources().find(|site| {
            score.kind == UnitScoringKind::Hold
                && site.site == score.site
                && self
                    .view()
                    .scoring_rule(score.actor, site.card, "hold_activates_conquer")
        });
        if !self.rules.legacy_scoring
            && let Some(site) = arena
            && let Some(kind) = self.event_kind(site_event)
        {
            self.pending_triggers
                .push(CapturedTrigger::from_conquer_activation(
                    kind,
                    site,
                    score.actor,
                ));
        }
        if let Some(kind) = self.event_kind(unit_event) {
            let unit = pack_symbol(self.pack, "card_type", "unit")
                .ok_or(MatchError::MissingSymbol("unit"))?;
            let objects = self.zone_members(score.site).unwrap_or_default();
            for object in objects {
                if self.controller(object) == Some(score.actor)
                    && self.has_card_type(object, unit) == Some(true)
                {
                    self.facts
                        .unit_events_this_turn
                        .insert((object, u32::from(kind.0)));
                    let mut event =
                        self.caused_board_event(kind, score.actor, Some(object), Some(object));
                    event.payload.to = Some(score.site);
                    self.capture_event(&event, |_, _| 0)?;
                    // Mirror only this unit's ability declarations. This does not
                    // score again, publish a second event or revisit the mirror.
                    let opposite = match score.kind {
                        UnitScoringKind::Conquer => "hold",
                        UnitScoringKind::Hold => "conquer",
                    };
                    if (self.rules.legacy_scoring && arena.is_some())
                        || self.rules.triggers.mirrors_score(&self.view(), object)?
                    {
                        let hidden = (score.kind == UnitScoringKind::Conquer
                            && self
                                .hidden
                                .controls_at(self.world(), score.actor, score.site))
                        .then_some("hold_with_hidden");
                        for name in std::iter::once(opposite).chain(hidden) {
                            let Some(alias) = self.event_kind(name) else {
                                continue;
                            };
                            let mut mirrored = self.caused_board_event(
                                alias,
                                score.actor,
                                Some(object),
                                Some(object),
                            );
                            mirrored.payload.to = Some(score.site);
                            let pending_start = self.pending_triggers.len();
                            let captures = self.rules.triggers.capture_filtered(
                                &self.entry.world,
                                &self.view(),
                                &mirrored,
                                self.turn.active(),
                                |_, _| 0,
                                |source| source == object || self.attachment_live(source, object),
                            )?;
                            self.append_trigger_captures(captures)?;
                            self.observe_causal_from_pending(&mirrored, pending_start);
                        }
                    }
                    self.capture_hunt(kind, score, object)?;
                    if matches!(score.kind, UnitScoringKind::Hold)
                        && self
                            .hidden
                            .controls_at(self.world(), score.actor, score.site)
                        && let Some(alias) = self.event_kind("hold_with_hidden")
                    {
                        self.capture_event(
                            &self.caused_board_event(
                                alias,
                                score.actor,
                                Some(object),
                                Some(object),
                            ),
                            |_, _| 0,
                        )?;
                    }
                    if uncontrolled && let Some(alias) = self.event_kind("uncontrolled_conquer") {
                        self.capture_event(
                            &self.caused_board_event(
                                alias,
                                score.actor,
                                Some(object),
                                Some(object),
                            ),
                            |_, _| 0,
                        )?;
                    }
                }
            }
        }
        let local = match score.kind {
            UnitScoringKind::Hold => "local_battlefield_hold",
            UnitScoringKind::Conquer => "local_battlefield_conquer",
        };
        self.capture_attacking_conquer(score)?;
        self.capture_local_field(local, score.actor, score.site)?;
        let copies = if matches!(score.kind, UnitScoringKind::Conquer) {
            self.rules
                .triggers
                .additional_conquests(&self.view(), score.site, score.actor)?
        } else {
            self.zone_members(score.site)
                .unwrap_or_default()
                .into_iter()
                .filter(|&unit| {
                    self.controller(unit) == Some(score.actor)
                        && self
                            .view()
                            .scoring_rule(score.actor, unit, "additional_hold")
                })
                .count()
        };
        if copies > 0 {
            let original = self.pending_triggers[first..]
                .iter()
                .filter(|trigger| trigger.origin.actor == score.actor)
                .cloned()
                .collect::<Vec<_>>();
            for _ in 0..copies {
                self.pending_triggers.extend_from_slice(&original);
            }
        }
        self.capture_local_field("battlefield_score", score.actor, score.site)?;
        self.resolve_immediate_score_adds(first)?;
        for capture in &mut self.pending_triggers[first..] {
            capture.group_score(score.kind, score.site);
        }
        Ok(())
    }

    // Resource abilities resolve once for each captured copy before priority.
    fn resolve_immediate_score_adds(&mut self, first: usize) -> Result<()> {
        let mut adds = Vec::new();
        let mut at = first;
        while at < self.pending_triggers.len() {
            let capture = &self.pending_triggers[at];
            if capture.has_declaration()
                && self
                    .rules
                    .triggers
                    .declaration(capture)?
                    .keyword
                    .is_some_and(|keyword| keyword.name == "Add")
            {
                adds.push(self.pending_triggers.remove(at));
            } else {
                at += 1;
            }
        }
        self.apply_immediate_adds(adds)
    }

    // CR 383.4.g.1–2. At resolution, activate the conquer effects of units
    // still here. The named condition alone is satisfied. No score, actual
    // conquest, battlefield trigger or additional-conquest multiplier occurs.
    fn activate_local_conquer(&mut self, site: ZoneId) -> Result<()> {
        let Some(kind) = self.event_kind("conquer") else {
            return Ok(());
        };
        let unit =
            pack_symbol(self.pack, "card_type", "unit").ok_or(MatchError::MissingSymbol("unit"))?;
        let first = self.pending_triggers.len();
        for object in self.zone_members(site).unwrap_or_default() {
            let Some(actor) = self.controller(object) else {
                continue;
            };
            if self.has_card_type(object, unit) != Some(true) {
                continue;
            }
            let mut event = self.caused_board_event(kind, actor, Some(object), Some(object));
            event.payload.to = Some(site);
            let captures = self.rules.triggers.capture_filtered(
                &self.entry.world,
                &self.view(),
                &event,
                self.turn.active(),
                |_, _| 0,
                |source| source == object || self.attachment_live(source, object),
            )?;
            self.append_trigger_captures(captures)?;
            // Hunt is itself both a Conquer and a Hold effect (CR 823.1.b).
            self.capture_hunt(
                kind,
                BattlefieldScore {
                    actor,
                    site,
                    kind: UnitScoringKind::Conquer,
                },
                object,
            )?;
        }
        self.resolve_immediate_score_adds(first)?;
        for capture in &mut self.pending_triggers[first..] {
            capture.group_score(UnitScoringKind::Conquer, site);
        }
        Ok(())
    }

    fn capture_hunt(
        &mut self,
        event: EventKind,
        score: BattlefieldScore,
        unit: EntityRef,
    ) -> Result<()> {
        let Some(rules) = self.rules.hunt else {
            return Ok(());
        };
        let keyword = rules.keyword();
        let view = self.view();
        if view.has_keyword(unit, keyword) != Some(true) {
            return Ok(());
        }
        let actual = self
            .board
            .derived(self.world(), unit)
            .ok_or(HuntError::MissingUnitState)?;
        let printed = if actual.keywords.contains(u8::try_from(keyword)?) {
            rules.printed_amount(self.pack, actual.definition)?
        } else {
            0
        };
        let extra = view
            .extra_keyword_amount(unit, keyword)
            .ok_or(HuntError::MissingUnitState)?;
        let amount = printed
            .checked_add(u16::try_from(extra)?)
            .ok_or(HuntError::InvalidPrintedKeyword)?;
        let dispatch = UnitScoringDispatch {
            kind: score.kind,
            source: unit,
            site: score.site,
        };
        if let Some(hunt) = rules.capture(self.world(), &view, dispatch, |_, _| Some(amount))? {
            self.pending_triggers
                .push(CapturedTrigger::from_hunt(event, actual.definition, hunt));
        }
        Ok(())
    }

    fn capture_local_field(&mut self, name: &str, actor: SeatId, site: ZoneId) -> Result<()> {
        let Some(kind) = self.event_kind(name) else {
            return Ok(());
        };
        let event = Event {
            payload: Committed {
                to: Some(site),
                ..Committed::default()
            },
            ..self.caused_board_event(kind, actor, None, None)
        };
        self.capture_event(&event, |_, _| 0)?;
        Ok(())
    }

    fn event_kind(&self, name: &str) -> Option<EventKind> {
        self.rules.events.get(name).copied()
    }

    pub fn finish_beginning(&mut self) -> Result<()> {
        if !self.beginning_dispatched {
            self.capture_beginning()?;
        }
        self.require_no_pending_triggers()?;
        self.turn.finish_beginning(self.threshold)?;
        self.facts.beginning_player = None;
        Ok(())
    }

    pub fn channel(&mut self, ready_count: u16, exhausted_bonus: u16) -> Result<RuneChannel> {
        let active = self.turn.active();
        let ready_count = if ready_count > 1 && self.view().single_phase_channel(active) {
            1
        } else {
            ready_count
        };
        let bonus = self.view().extra_exhausted_runes(active);
        let exhausted_bonus = exhausted_bonus.saturating_add(bonus);
        Ok(self
            .turn
            .channel(&mut self.entry.world, ready_count, exhausted_bonus)?)
    }

    pub fn draw_for_turn(&mut self) -> Result<&DeckOutcome> {
        let receiver = SeatId::new(self.turn.active().index() ^ 1).unwrap();
        if self
            .view()
            .controls_trait(self.turn.active(), "skip_draw_phase")
        {
            self.turn.skip_draw()?;
            self.deck_actions.push(DeckOutcome {
                player: self.turn.active(),
                count: 0,
                winner: None,
                events: Vec::new(),
            });
            return Ok(self.deck_actions.last().expect("skipped draw"));
        }
        let prevented = self.prevents_point_gain(receiver);
        let outcome = self.turn.draw(
            &mut self.entry.world,
            &mut self.entry.rng,
            self.threshold,
            prevented,
        )?;
        self.record_deck_outcome(outcome)?;
        Ok(self.deck_actions.last().expect("action recorded"))
    }

    pub fn finish_draw(&mut self) -> Result<()> {
        self.require_no_pending_triggers()?;
        self.turn.finish_draw()?;
        // Both pools empty before any main-phase-start abilities add resources.
        if !self.rules.prior_merge_replay {
            self.turn.empty_rune_pools(&mut self.resources)?;
            self.clear_legend_resources()?;
        }
        if let Some(kind) = self.event_kind("immediate_main_phase_start") {
            self.capture_delayed_event(&board_event(kind, self.turn.active(), None))?;
        }
        if let Some(kind) = self.event_kind("main_phase_start") {
            self.capture_event(&board_event(kind, self.turn.active(), None), |_, _| 0)?;
        }
        Ok(())
    }

    pub fn prepare_move(
        &self,
        command: MoveCommand,
        rules: impl Fn(&WorldState, MoveRoute) -> RouteRule,
    ) -> Result<PreparedMove> {
        let extra_gankers = self.extra_gankers();
        let rules = layers::move_rules(
            &self.board,
            self.rules.move_restriction,
            self.open_route_site(),
            &self.turn_effects.movement_locks,
            &extra_gankers,
            self.base_move_routes(command.actor)?,
            rules,
        );
        let mut movement = self.movement().prepare(
            &self.entry.world,
            &self.turn,
            self.battlefield_control(),
            command,
            rules,
        )?;
        let fees = self
            .view()
            .charges_for_move(command.actor, command.destination)?;
        if fees[1] != (0, 0) {
            for count in 2..=movement.candidates().len() {
                let mut charge = layers::MoveCharge::default();
                charge.accumulate(fees, count);
                if self.quote_move_charge(command.actor, charge).is_none() {
                    movement.limit((count - 1) as u16);
                    break;
                }
            }
        }
        Ok(movement)
    }

    pub fn commit_move<'m>(
        &mut self,
        request: &'m mut PreparedMove,
        picks: &[u16],
        rules: impl Fn(&WorldState, MoveRoute) -> RouteRule,
    ) -> Result<MoveCommit<'m>> {
        let extra_gankers = self.extra_gankers();
        let rules = layers::move_rules(
            &self.board,
            self.rules.move_restriction,
            self.open_route_site(),
            &self.turn_effects.movement_locks,
            &extra_gankers,
            self.base_move_routes(self.turn.active())?,
            rules,
        );
        if request.needs_price() {
            let command = request.command();
            let mut charge = layers::MoveCharge::default();
            charge.accumulate(
                self.view()
                    .charges_for_move(command.actor, command.destination)?,
                picks.len(),
            );
            let cost = if charge.free() {
                None
            } else {
                Some(
                    self.quote_move_charge(command.actor, charge)
                        .ok_or(crate::movement::MoveError::InvalidSelection)?,
                )
            };
            request.quote(&self.rules.runes, cost);
        }
        let field_count = self.field_count();
        let movement_rules = self.movement();
        let mut state = MoveState {
            world: &mut self.entry.world,
            turn: &mut self.turn,
            resources: &mut self.resources,
            fields: &mut self.fields[..field_count],
        };
        let result = movement_rules.commit(&mut state, request, picks, rules)?;
        if let MoveCommit::Applied(receipt) = &result {
            for field in &receipt.abandoned {
                self.trash_displaced_hidden(field.site, None)?;
            }
        }
        self.sync_site_controllers();
        if matches!(result, MoveCommit::Applied(_)) && !self.rules.prior_wave_five_replay {
            self.refresh_witness_layers()?;
        }
        Ok(result)
    }

    /// Called after the Move's successful events and their triggers are processed.
    pub fn open_move_showdown(
        &mut self,
        moved: &MoveReceipt,
        has_pending_attack: bool,
    ) -> Result<bool> {
        self.require_no_pending_triggers()?;
        let Some(showdown) = moved.showdown(
            &self.movement(),
            &self.entry.world,
            self.battlefield_control(),
        ) else {
            return Ok(false);
        };
        self.open_showdown_members(showdown, has_pending_attack)?;
        Ok(true)
    }

    fn open_showdown_members(
        &mut self,
        showdown: ShowdownStart,
        has_pending_attack: bool,
    ) -> Result<()> {
        let ledger = self.rules.showdown_members.open(&self.view(), showdown)?;
        let priority = self.turn.priority_mut();
        if priority.window() == Window::BetweenTurns {
            priority.open_turn_step_showdown(
                showdown.battlefield,
                showdown.attacker,
                has_pending_attack,
            )?;
        } else {
            priority.open_showdown(showdown.battlefield, showdown.attacker, has_pending_attack)?;
        }
        self.showdown_ledger = Some(ledger);
        self.facts.showdown_site = Some(showdown.battlefield);
        self.combat_victory_dispatched = false;
        self.capture_showdown_beginning(showdown.attacker, showdown.battlefield)?;
        self.capture_showdown_role_gains()?;
        self.capture_mighty_crossings()?;
        self.observe_live_static_modifiers();
        Ok(())
    }

    /// Apply finalized assignments after both Focus passes. Death events
    /// are captured before the later combat victory and control checks.
    pub fn apply_combat(
        &mut self,
        mut input: CombatInput<'_>,
        policy: &impl CombatPolicy,
    ) -> Result<CombatReceipt> {
        self.require_no_pending_triggers()?;
        let board_rules = self.combat_assignment_rules();
        input.rules.ignore_attacker_targets_tank |= board_rules.ignore_attacker_targets_tank;
        input.rules.ignore_defender_targets_tank |= board_rules.ignore_defender_targets_tank;
        input.rules.recall_defenders_on_tie |= board_rules.recall_defenders_on_tie;
        let priority = self.turn.priority();
        let window = priority.window();
        if window != Window::FinishShowdown
            || !priority.showdown().is_some_and(|showdown| {
                showdown.attacker == input.showdown.attacker
                    && showdown.battlefield == input.showdown.battlefield
            })
        {
            return Err(MatchError::Window(window).into());
        }
        let controllers = self
            .rules
            .damage
            .lethal_controllers(&self.view(), self.zones());
        let needs_replacements =
            input.showdown.combat && self.combat_can_replace_deaths(input.roster);
        let turn = self
            .board_resolution
            .combat_turn(self.turn.active(), self.turn.turn());
        let choices = self.board_resolution.combat_choices(input)?;
        let effects = &self.rules.battlefield_effects;
        let mut pending = None;
        let replace =
            |state: &mut CombatState<'_, '_>,
             undo: &mut Vec<(EntityRef, i32)>,
             deaths: &[(crate::combat_apply::UnitBeforeCombatEvent, bool)]| {
                use crate::{
                    battlefield_effects::CombatReplacementProgress,
                    combat_apply::{CombatApplyError, CombatRuleStage},
                };
                let progress = effects
                    .replace_combat_deaths(
                        state,
                        undo,
                        input.showdown.attacker,
                        deaths,
                        turn,
                        choices,
                    )
                    .map_err(|error| VmError::HostFailure(error.to_string()))?;
                match progress {
                    CombatReplacementProgress::Applied(receipt) => Ok(receipt),
                    CombatReplacementProgress::Awaiting(next) => {
                        pending = Some(next);
                        Err(CombatApplyError::NeedsHost {
                            stage: CombatRuleStage::Defeat,
                            unit: deaths[0].0.lki.entity,
                        })
                    }
                }
            };
        let has_immunity = input
            .outcome
            .damage
            .iter()
            .any(|hit| self.rules.damage.immune(&self.view(), hit.target));
        let mut state = CombatState {
            world: &mut self.entry.world,
            facts: &mut self.facts,
            model: &self.board,
            history: self.turn.history(),
            pools: Some(&self.resources),
        };
        let receipt = if !has_immunity && self.damage_effects.shields.is_empty() && controllers == 0
        {
            if needs_replacements {
                self.rules
                    .combat
                    .apply_with_replacements(&mut state, input, policy, replace)
            } else {
                self.rules.combat.apply(&mut state, input, policy)
            }
        } else {
            let adjusted = damage_rules::CombatDamagePolicy {
                damage_rules: &self.rules.damage,
                delegate: policy,
                original_shields: &self.damage_effects.shields,
                shields: self.damage_effects.shields.clone().into(),
                credits: self.damage_effects.credits.clone().into(),
                controllers,
            };
            let receipt = if needs_replacements {
                self.rules
                    .combat
                    .apply_with_replacements(&mut state, input, &adjusted, replace)
            } else {
                self.rules.combat.apply(&mut state, input, &adjusted)
            };
            if receipt.is_ok() {
                self.damage_effects.shields = adjusted.shields.into_inner();
                self.damage_effects
                    .shields
                    .retain(damage_rules::DamageShield::has_remaining);
            }
            receipt
        };
        if let Some(next) = pending {
            self.suspend_combat_death(input, next)?;
            return Err(MatchError::PendingDeathReplacement.into());
        }
        let receipt = receipt?;
        self.commit_paid_death_replacements(
            &receipt.death_replacements.applied,
            receipt.death_replacements.pools_after.as_deref(),
        )?;
        self.complete_combat_death_choices();
        if input.showdown.combat {
            self.damage_effects.credits.clear();
        }
        Ok(receipt)
    }

    pub fn capture_combat_deaths(&mut self, combat: &CombatReceipt) -> Result<()> {
        for hit in &combat.damage {
            self.capture_unit_damage(hit.before, hit.placed)?;
        }
        self.capture_combat_death_replacements(&combat.death_replacements)?;
        for recall in &combat.recalls {
            self.move_host_attachments(recall.object, recall.base)?;
        }
        let mut casualties = tcg_core::SeatMask::EMPTY;
        for event in combat.death_events() {
            let death = event.payload;
            casualties = casualties.union(tcg_core::SeatMask::one(death.before.controller()));
            let captured = Event {
                kind: event.kind,
                intent_kind: event.intent_kind,
                actor: event.actor,
                cause: event.cause,
                audience: event.audience,
                timing: event.timing,
                payload: Committed {
                    subject: Some(TriggerSubject {
                        object: death.before.lki.entity,
                        controller: death.before.controller(),
                    }),
                    from: Some(death.before.lki.location.zone),
                    to: Some(death.trash),
                    ..Committed::default()
                },
                lki: event.lki,
            };
            self.capture_death_event(&captured, death.before)?;
            if let Some(kind) = self.event_kind("unit_killed")
                && let Some(hit) = combat.damage.iter().find(|hit| {
                    hit.before.lki.entity == death.before.lki.entity
                        && hit.placed > 0
                        && hit.assigner != death.before.controller()
                })
            {
                let killed = Event {
                    kind,
                    intent_kind: IntentKind(kind.0),
                    actor: Some(hit.assigner),
                    ..captured
                };
                let pending_start = self.pending_triggers.len();
                let observers = self.rules.triggers.capture_death(
                    &self.entry.world,
                    self,
                    &killed,
                    death.before,
                    self.turn.active(),
                )?;
                self.append_trigger_captures(observers)?;
                self.capture_delayed_with_snapshot(&killed, Some(death.before))?;
                self.observe_causal_from_pending(&killed, pending_start);
            }
        }
        self.capture_unit_deaths(casualties)?;
        self.recall_unattached_equipment()?;
        Ok(())
    }

    pub fn combat_victory(&mut self, receipt: &CombatReceipt) -> Result<Option<CombatVictory>> {
        if self.has_combat_death_choice() {
            return Err(MatchError::PendingDeathReplacement.into());
        }
        self.require_no_pending_triggers()?;
        let state = CombatState {
            world: &mut self.entry.world,
            facts: &mut self.facts,
            model: &self.board,
            history: self.turn.history(),
            pools: Some(&self.resources),
        };
        let victory = self.rules.combat.victory(&state, receipt)?;
        if let Some(ledger) = &mut self.showdown_ledger {
            ledger.record_assignment(receipt);
        }
        if !self.combat_victory_dispatched
            && let Some(result) = victory
            && let Some(winner) = result.winner
        {
            // CR 468 (42036). The winner's legends listen to the player event,
            // independently of battlefield and surviving member abilities.
            if !self.rules.prior_wave_four_replay {
                self.capture_local_field("combat_win", winner, result.site)?;
            }
            self.capture_local_field("local_battlefield_combat_win", winner, result.site)?;
            if let Some(kind) = self.event_kind("combat_member_win") {
                for &member in &receipt.members {
                    if self.entity_zone(member) == Some(result.site)
                        && self.controller(member) == Some(winner)
                    {
                        let mut event =
                            self.caused_board_event(kind, winner, Some(member), Some(member));
                        event.payload.to = Some(result.site);
                        self.capture_event(&event, |_, _| 0)?;
                    }
                }
            }
            self.combat_victory_dispatched = true;
        }
        Ok(victory)
    }

    /// Run after combat-win observers. The returned Conquer can now be scored.
    pub fn update_showdown_control(&mut self) -> Result<CombatControl> {
        if self.has_combat_death_choice() {
            return Err(MatchError::PendingDeathReplacement.into());
        }
        self.require_no_pending_triggers()?;
        let priority = self.turn.priority();
        if priority.window() != Window::FinishShowdown {
            return Err(MatchError::Window(priority.window()).into());
        }
        let site = priority.showdown().expect("showdown exists").battlefield;
        let index = self
            .fields
            .iter()
            .position(|field| field.site == site)
            .ok_or(MatchError::MissingSymbol("showdown site"))?;
        let state = CombatState {
            world: &mut self.entry.world,
            facts: &mut self.facts,
            model: &self.board,
            history: self.turn.history(),
            pools: Some(&self.resources),
        };
        let control = self
            .rules
            .combat
            .control_change(&state, self.fields[index])?;
        if control.previous.controller != control.next.controller {
            self.trash_displaced_hidden(site, control.next.controller)?;
        }
        self.fields[index] = control.next;
        self.uncontrolled_conquest = control
            .conquer
            .filter(|_| control.previous.controller.is_none())
            .map(|score| score.site);
        self.sync_site_controllers();
        Ok(control)
    }

    pub fn finish_showdown(&mut self) -> Result<()> {
        if self.has_combat_death_choice() {
            return Err(MatchError::PendingDeathReplacement.into());
        }
        self.require_no_pending_triggers()?;
        self.uncontrolled_conquest = None;
        if self.turn.priority().window() == Window::FinishShowdown
            && let Some(winner) = self.turn.scores().winner(self.threshold)
        {
            self.turn.finish(winner);
            self.clear_finished_information()?;
            self.showdown_ledger = None;
            return Ok(());
        }
        if self.turn.phase() == TurnPhase::Main {
            self.turn.priority_mut().finish_showdown()?;
        } else {
            self.turn.priority_mut().finish_turn_step_showdown()?;
        }
        self.capture_ending_combat_members()?;
        self.capture_mighty_crossings()?;
        self.open_queued_move_contest()
    }

    pub fn cast(&mut self, choice: SpellChoice<'_>) -> Result<ChainId> {
        self.cast_from(choice, None)
    }

    fn cast_from(
        &mut self,
        choice: SpellChoice<'_>,
        record: Option<tcg_core::concealed::ConcealedRecord>,
    ) -> Result<ChainId> {
        self.require_no_pending_triggers()?;
        let actor = choice.actor;
        let ordinal = self.next_ordinal(actor)?;
        let (history, priority) = self.turn.history_and_priority();
        let board = self
            .board
            .spells_for_play(history, &self.facts, &self.resources);
        let mut context = SpellContext {
            world: &mut self.entry.world,
            pools: &mut self.resources,
            rune_rules: &self.rules.runes,
            board: &board,
        };
        let id = if let Some(record) = record {
            self.rules
                .spells
                .cast_concealed(&mut context, priority, choice, record)?
        } else {
            self.rules.spells.cast(&mut context, priority, choice)?
        };
        drop(board);
        self.record_announced(actor, id, ordinal)?;
        self.invalidate_priority_ballot();
        if record.is_some() {
            self.hidden.prune_moved(&self.entry.world);
            self.rebuild_observers(None)?;
        }
        Ok(id)
    }

    pub fn deploy(&mut self, choice: DeploymentChoice) -> Result<ChainId> {
        self.deploy_selected(choice, None)
    }

    fn deploy_selected(
        &mut self,
        choice: DeploymentChoice,
        acceleration: Option<crate::deployment::DeploymentAcceleration>,
    ) -> Result<ChainId> {
        self.require_no_pending_triggers()?;
        let actor = choice.actor;
        let ordinal = self.next_ordinal(actor)?;
        let (history, priority) = self.turn.history_and_priority();
        let board = DeploymentBoard {
            board: &self.board,
            fields: &self.fields[..2 + usize::from(self.additional_battlefield.is_some())],
            services: BoardServices {
                history,
                resources: None,
                facts: &self.facts,
            },
        };
        let id = self.rules.deployment.announce_selected(
            &mut DeploymentContext {
                world: &mut self.entry.world,
                pools: &mut self.resources,
                runes: &self.rules.runes,
                board: &board,
            },
            priority,
            choice,
            acceleration,
        )?;
        self.record_announced(actor, id, ordinal)?;
        self.invalidate_priority_ballot();
        Ok(id)
    }

    fn quote_deployment_payment(
        &mut self,
        choice: DeploymentChoice,
        acceleration: Option<crate::deployment::DeploymentAcceleration>,
    ) -> Result<Option<PendingDeploymentPayment>> {
        let board = DeploymentBoard {
            board: &self.board,
            fields: &self.fields[..2 + usize::from(self.additional_battlefield.is_some())],
            services: BoardServices {
                history: self.turn.history(),
                resources: None,
                facts: &self.facts,
            },
        };
        Ok(self.rules.deployment.selected_optional_payment(
            &DeploymentContext {
                world: &mut self.entry.world,
                pools: &mut self.resources,
                runes: &self.rules.runes,
                board: &board,
            },
            self.turn.priority(),
            choice,
            acceleration,
        )?)
    }

    /// Commit the actor's quoted option once, after checking the live price.
    pub fn submit_deployment_payment(
        &mut self,
        actor: SeatId,
        response: PriorityResponse,
    ) -> Result<ChainId> {
        let (request, pending) = self.deployment_payment().ok_or(BallotError::StaleRequest)?;
        if request != response.request {
            return Err(BallotError::StaleRequest.into());
        }
        if actor != pending.actor() {
            return Err(BallotError::WrongSeat.into());
        }
        let answer = pending
            .options_for(actor)
            .get(usize::from(response.option))
            .ok_or(BallotError::InvalidOption)?
            .answer;
        let pending = pending.clone();
        let ordinal = self.next_ordinal(actor)?;
        let (history, priority) = self.turn.history_and_priority();
        let board = DeploymentBoard {
            board: &self.board,
            fields: &self.fields[..2 + usize::from(self.additional_battlefield.is_some())],
            services: BoardServices {
                history,
                resources: None,
                facts: &self.facts,
            },
        };
        let id = self.rules.deployment.submit_optional_payment(
            &mut DeploymentContext {
                world: &mut self.entry.world,
                pools: &mut self.resources,
                runes: &self.rules.runes,
                board: &board,
            },
            priority,
            &pending,
            actor,
            answer,
        )?;
        self.record_announced(actor, id, ordinal)?;
        self.invalidate_priority_ballot();
        Ok(id)
    }

    pub fn begin_chain_resolution(&mut self, fizzle: FizzlePolicy) -> Result<ChainProgress> {
        if self.resolving.is_some() {
            return Err(MatchError::PendingResolution.into());
        }
        let priority = self.turn.priority();
        let Window::ReadyToResolve(id) = priority.window() else {
            return Err(MatchError::Window(priority.window()).into());
        };
        let payload = priority
            .chain()
            .last()
            .expect("ready item exists")
            .payload
            .clone();
        if let Some(card) = self.live_chain_item_card_def(id.get()) {
            self.causal.record_chain_card(id.get(), card);
        }
        match payload {
            Item::Token(token) => self.resolve_fixed_token_entry(id, token),
            Item::Activation(mut activation) => {
                let standard_profile = self.is_standard_activation_slot(activation.slot);
                if !self.retain_orientation_targets(&mut activation)?
                    || (!standard_profile
                        && !activation.declared.is_empty()
                        && (self.entity_zone(activation.paid.source).is_none_or(|zone| {
                            !self.is_board_zone(zone)
                                && self.zones().owned(activation.paid.actor, SeatZone::Legend)
                                    != Some(zone)
                        }) || activation.declared.iter().any(|&target| {
                            self.entity_zone(target).is_none_or(|zone| {
                                !self.is_board_zone(zone)
                                    && !self.battlefield_sources().any(|field| field.card == target)
                                    && !(activation.allows_concealed_targets
                                        && (self.zones().is_concealed(self.world(), zone)
                                            || self
                                                .zones()
                                                .owned(activation.paid.actor, SeatZone::Champion)
                                                == Some(zone)))
                            })
                        }) || !self.valid_declared_mover(&activation)?))
                {
                    self.turn.priority_mut().begin_resolution(id)?;
                    return self.finish_spell(id);
                }
                let vm = activation.start(self.pack, id)?;
                self.turn.priority_mut().begin_resolution(id)?;
                self.resolving = Some((id, vm));
                Ok(ChainProgress::Effect(Progress::Running))
            }
            Item::Spell(spell) => {
                let follow_up =
                    (spell.execution_count() > 1).then_some(spell_choice::SpellExecution {
                        id,
                        next: 1,
                        fizzle,
                    });
                let (history, priority) = self.turn.history_and_priority();
                let board = self
                    .board
                    .spells_for_play(history, &self.facts, &self.resources);
                let context = SpellContext {
                    world: &mut self.entry.world,
                    pools: &mut self.resources,
                    rune_rules: &self.rules.runes,
                    board: &board,
                };
                let vm = match self
                    .rules
                    .spells
                    .prepare_execution(&context, priority, id, &spell, 0, fizzle)?
                {
                    crate::spells::SpellExecutionStart::Fizzled => None,
                    crate::spells::SpellExecutionStart::Ready(prepared) => Some(
                        self.rules
                            .spells
                            .start_prepared_execution(&context, priority, id, &spell, prepared)?,
                    ),
                    crate::spells::SpellExecutionStart::Repair(repair) => {
                        drop(board);
                        let progress = self.publish_spell_target_repair(repair)?;
                        self.repeat_execution = follow_up;
                        return Ok(progress);
                    }
                };
                priority.begin_resolution(id)?;
                drop(board);
                self.repeat_execution = follow_up;
                if let Some(vm) = vm {
                    self.resolving = Some((id, vm));
                    Ok(ChainProgress::Effect(Progress::Running))
                } else {
                    self.continue_spell(id)
                }
            }
            Item::Deployment(item) => {
                self.turn.priority_mut().begin_resolution(id)?;
                let named = self.facts.named_tags.get(&item.paid.source).cloned();
                let entered = self.resolve_permanent_entry(id, &item)?;
                if let Some(name) = named
                    && let Some(tag) = pack_symbol(self.pack, "trait", &name)
                {
                    self.facts.set_trait(entered.object, tag, Some(true));
                    self.facts.named_tags.insert(entered.object, name);
                }
                self.turn.priority_mut().finish_resolution(id)?;
                self.register_entry_for_board_effects(entered);
                if !self.rules.prior_wave_five_replay {
                    self.refresh_witness_layers()?;
                }
                self.observe_showdown_move(entered.from, entered.destination)?;
                if entered.kind == crate::deployment::DeploymentKind::Unit {
                    self.queue_move_contest(entered.actor, entered.destination);
                }
                self.capture_completed_deployment(id, &item, entered)?;
                self.recall_entered_hidden_gear(&item, entered)?;
                let entered_cause =
                    self.make_entity_cause(entered.actor, entered.object, Some(id.get()));
                self.with_active_cause(Some(entered_cause), |this| {
                    this.capture_mighty_crossings()
                })?;
                self.observe_live_static_modifiers();
                Ok(ChainProgress::CleaningUp {
                    id,
                    entered: Some(entered),
                })
            }
            Item::Trigger { prepared, .. } => {
                if let Some(site) = prepared.capture.conquer_activation() {
                    self.turn.priority_mut().begin_resolution(id)?;
                    self.activate_local_conquer(site)?;
                    return self.finish_spell(id);
                }
                if let Some(hunt) = prepared.capture.hunt() {
                    self.turn.priority_mut().begin_resolution(id)?;
                    let origin = Origin {
                        chain_item: Some(id.get()),
                        ..hunt.origin
                    };
                    let HostStep::Complete(_) =
                        tcg_ir::vm::VmHost::emit(self, origin, hunt.into_intent())?
                    else {
                        return Err(VmError::Malformed("Hunt must resolve without a choice").into());
                    };
                    return self.finish_spell(id);
                }
                if let Some(selection) = &prepared.capture.scheduled_selection {
                    let bind = selection.bind;
                    let mut prepared = prepared;
                    let chosen = prepared
                        .targets
                        .remove(&bind)
                        .ok_or(VmError::InvalidChoice)?;
                    let actor = prepared.capture.origin.actor;
                    let mut vm = prepared.start(self.pack, id.get())?;
                    self.turn.priority_mut().begin_resolution(id)?;
                    let Progress::NeedChoice(ballot) = vm.step(self)? else {
                        return Err(VmError::InvalidChoice.into());
                    };
                    let answer = ChoiceAnswer::Entities(chosen);
                    // Rebuild the actual VM filter after responses and never
                    // replace an illegal or departed target with another one.
                    if !vm.accepts_pending_choice(actor, &answer) {
                        let empty = ChoiceAnswer::Entities(Vec::new());
                        if vm.accepts_pending_choice(actor, &empty) {
                            vm.resume(self, ballot.ticket, actor, &empty)?;
                            self.resolving = Some((id, vm));
                            return Ok(ChainProgress::Effect(Progress::Running));
                        }
                        return self.finish_spell(id);
                    }
                    vm.resume(self, ballot.ticket, actor, &answer)?;
                    self.resolving = Some((id, vm));
                    return Ok(ChainProgress::Effect(Progress::Running));
                }
                let vm = self
                    .rules
                    .triggers
                    .revalidate(prepared, &self.view(), fizzle)?
                    .map(|trigger| trigger.start(self.pack, id.get()))
                    .transpose()?;
                self.turn.priority_mut().begin_resolution(id)?;
                if let Some(vm) = vm {
                    self.resolving = Some((id, vm));
                    Ok(ChainProgress::Effect(Progress::Running))
                } else {
                    self.finish_spell(id)
                }
            }
        }
    }

    pub fn advance_effect(&mut self, steps: usize) -> Result<ChainProgress> {
        if let Some(ballot) = self.spell_target_repair() {
            return Ok(ballot.progress());
        }
        if self.resolving.is_none()
            && let Some(execution) = self.repeat_execution
        {
            let progress = self.continue_spell(execution.id)?;
            if self.resolving.is_none() {
                return Ok(progress);
            }
        }
        self.run_effect(|vm, host| {
            for _ in 0..steps {
                let next = vm.step(host)?;
                if next != Progress::Running || host.terminal_after_effect.is_some() {
                    return Ok(next);
                }
            }
            Ok(Progress::Running)
        })
    }

    pub fn resume_effect(
        &mut self,
        ticket: u64,
        actor: SeatId,
        answer: &ChoiceAnswer,
    ) -> Result<ChainProgress> {
        if self.damage_effects.pending.is_some() || self.equipment_followups.choice.is_some() {
            return Err(BallotError::StaleRequest.into());
        }
        if self.revealed_hand_choice.is_some()
            || self.controlled_unit_choice().is_some()
            || self.hand_selection().is_some()
            || self.exchange_restore().is_some()
            || self.equipment_detach.is_some()
            || self.split_damage.waiting()
            || self.counter_energy.is_some()
            || self.producer_fee.is_some()
            || self.shown_prediction_prompt().is_some()
            || self.optional_move.is_some()
            || self.instructed_units.choosing_source()
            || self.instructed_spells.choosing_source()
        {
            return Err(BallotError::StaleRequest.into());
        }
        self.run_effect(|vm, host| vm.resume(host, ticket, actor, answer))
    }

    pub fn finish_chain_cleanup(&mut self, id: ChainId) -> Result<Window> {
        if self.turn.priority().window() != Window::CleaningUp(id) {
            return Err(MatchError::Window(self.turn.priority().window()).into());
        }
        self.show_off.cleanup(self.turn.priority().chain());
        if self.token_destination().is_some()
            || self.deployment_object().is_some()
            || self.board_resolution.waiting_deployment_cost()
        {
            return Ok(Window::CleaningUp(id));
        }
        if !self.sweep_board_lethal()? {
            return Ok(Window::CleaningUp(id));
        }
        self.recall_unattached_equipment()?;
        self.capture_recycled_runes()?;
        let stat_cause = self
            .causal
            .last_chain_stat_cause
            .filter(|&(item, _)| item == id.get())
            .map(|(_, cause)| cause);
        self.with_active_cause(stat_cause, |this| this.capture_mighty_crossings())?;
        if self
            .causal
            .last_chain_stat_cause
            .is_some_and(|(item, _)| item == id.get())
        {
            self.causal.last_chain_stat_cause = None;
        }
        self.observe_live_static_modifiers();
        self.finish_split_damage_cleanup(id);
        if self.open_token_destination()? {
            return Ok(Window::CleaningUp(id));
        }
        if let Some(window) = self.promote_token_after_cleanup(id)? {
            return Ok(window);
        }
        if let Some(winner) = self.turn.scores().winner(self.threshold) {
            self.drop_unannouncable_triggers()?;
            if self.pending_triggers.is_empty() {
                self.turn.finish(winner);
                self.clear_finished_information()?;
                return Ok(Window::Ended);
            }
        }
        // A staged play still belongs to this item. Trigger placement leaves
        // the cleanup window, so complete that play before yielding to triggers.
        loop {
            if self.open_pending_play(id)? {
                return Ok(Window::CleaningUp(id));
            }
            let Some(window) = self.open_scoped_spell_after_cleanup(id)? else {
                break;
            };
            if window != Window::CleaningUp(id) || self.facts.instructed_spell.is_some() {
                return Ok(window);
            }
            // A no-choice spell was finalized immediately. Continue the batch
            // before opening responses to any of its spells.
        }
        if self.open_replay_after_cleanup(id)?
            || self.open_linked_replay(id)?
            || self.open_instructed_unit_destination(id)?
        {
            return Ok(Window::CleaningUp(id));
        }
        self.drop_unannouncable_triggers()?;
        self.require_no_pending_triggers()?;
        if self.capture_showdown_role_gains()? {
            return Ok(Window::CleaningUp(id));
        }
        self.turn.priority_mut().finish_cleanup(id)?;
        if self.turn.priority().chain().is_empty() {
            self.clear_field_control_after_chain()?;
        }
        self.open_queued_move_contest()?;
        Ok(self.turn.priority().window())
    }

    fn clear_field_control_after_chain(&mut self) -> Result<()> {
        let unit =
            pack_symbol(self.pack, "card_type", "unit").ok_or(MatchError::MissingSymbol("unit"))?;
        let showdown = self.turn.priority().showdown().map(|open| open.battlefield);
        let mut changed = false;
        for (index, field) in self.fields.into_iter().take(self.field_count()).enumerate() {
            let Some(controller) = field.controller else {
                continue;
            };
            if showdown == Some(field.site)
                || self
                    .world()
                    .members(field.site)
                    .ok_or(WorldError::NoZone(field.site))?
                    .iter()
                    .filter_map(|&id| self.world().bind_entity(id))
                    .any(|card| {
                        self.controller(card) == Some(controller)
                            && self.has_card_type(card, unit) == Some(true)
                    })
            {
                continue;
            }
            self.trash_displaced_hidden(field.site, None)?;
            self.fields[index].controller = None;
            changed = true;
        }
        if changed {
            self.sync_site_controllers();
            self.refresh_witness_layers()?;
        }
        Ok(())
    }

    fn drop_unannouncable_triggers(&mut self) -> Result<()> {
        use tcg_ir::trigger_spec::read_trigger_spec;

        // Order a simultaneous wave before announcing its targets. An earlier
        // declaration can change what is legal for the next capture.
        let multiple = self.trigger_placement_options().nth(1).is_some();
        if multiple
            && self
                .pending_triggers
                .iter()
                .all(|pending| pending.modal_wave.is_none())
        {
            return Ok(());
        }
        let mut unavailable = Vec::new();
        for (index, pending) in self.pending_triggers.iter().enumerate() {
            if !pending.has_declaration() || (multiple && pending.modal_wave.is_none()) {
                continue;
            }
            let spec = read_trigger_spec(self.pack, pending.donor_definition, pending.slot)?;
            let Some(spec) = spec.filter(|spec| spec.targets.len() == 1) else {
                continue;
            };
            if spec.zone_target.is_some() {
                if !self.zone_trigger_has_targets(pending)? {
                    unavailable.push(index);
                }
                continue;
            }
            // A paid optional trigger still offers its decline when its target
            // cannot be declared.
            if !(pending.optional && pending.payment_required)
                && !self.has_minimum_trigger_targets(pending)?
            {
                unavailable.push(index);
            }
        }
        for index in unavailable.into_iter().rev() {
            self.pending_triggers.remove(index);
        }
        Ok(())
    }

    fn has_minimum_trigger_targets(&self, capture: &CapturedTrigger) -> Result<bool> {
        let offers = self.rules.triggers.target_offers(
            capture,
            &self.view(),
            &tcg_ir::vm::TargetBindings::new(),
        )?;
        Ok(offers
            .iter()
            .all(|target| target.candidates.len() >= usize::from(target.count[0])))
    }

    fn run_effect(
        &mut self,
        execute: impl FnOnce(&mut Vm<'p>, &mut Self) -> std::result::Result<Progress, VmError>,
    ) -> Result<ChainProgress> {
        let (id, mut vm) = self.resolving.take().ok_or(MatchError::NoResolution)?;
        let progress = execute(&mut vm, self);
        if let Some(winner) = self.terminal_after_effect.take() {
            self.turn.finish(winner);
            self.clear_zone_return()?;
            self.clear_controlled_unit_choice()?;
            self.clear_hand_selection()?;
            self.clear_exchange_restore()?;
            self.clear_finished_information()?;
            self.repeat_execution = None;
            return Ok(ChainProgress::Finished(winner));
        }
        match progress {
            Ok(Progress::Complete(_)) => {
                self.clear_predict_request()?;
                self.clear_zone_return()?;
                self.clear_controlled_unit_choice()?;
                self.clear_hand_selection()?;
                self.clear_exchange_restore()?;
                match self.continue_spell(id) {
                    Ok(progress) => {
                        if matches!(progress, ChainProgress::CleaningUp { .. }) {
                            let stat_cause = self
                                .causal
                                .last_chain_stat_cause
                                .filter(|&(item, _)| item == id.get())
                                .map(|(_, cause)| cause);
                            self.with_active_cause(stat_cause, |this| {
                                this.capture_mighty_crossings()
                            })?;
                            self.observe_live_static_modifiers();
                        }
                        Ok(progress)
                    }
                    Err(error) => {
                        self.resolving = Some((id, vm));
                        Err(error)
                    }
                }
            }
            outcome => {
                self.resolving = Some((id, vm));
                let progress = outcome?;
                self.sync_vm_death_prompt(&progress)?;
                self.sync_predict_request(&progress)?;
                self.sync_deck_inspection(&progress)?;
                self.sync_zone_return(&progress)?;
                self.sync_revealed_hand_choice(id, &progress)?;
                self.sync_controlled_unit_choice(&progress)?;
                self.sync_hand_selection(&progress)?;
                self.sync_exchange_restore(&progress)?;
                self.sync_equipment_detach(&progress)?;
                self.sync_weaponmaster(&progress)?;
                self.sync_split_damage(&progress)?;
                self.sync_counter_energy(&progress)?;
                self.sync_damage_prevention(&progress)?;
                self.sync_producer_fee(&progress)?;
                self.sync_shown_prediction(&progress)?;
                self.sync_optional_zone_move(&progress)?;
                self.sync_instructed_unit(&progress)?;
                self.sync_scoped_spell(&progress)?;
                Ok(ChainProgress::Effect(progress))
            }
        }
    }

    fn finish_spell(&mut self, id: ChainId) -> Result<ChainProgress> {
        let item = self
            .turn
            .priority()
            .chain()
            .last()
            .expect("resolving item exists");
        let arrived = if let Item::Spell(spell) = &item.payload {
            self.rules
                .spells
                .discard_resolved(&mut self.entry.world, spell)?
        } else {
            None
        };
        let finished = self.turn.priority_mut().finish_resolution(id)?;
        self.facts.fury_spell_targets.remove(&id.get());
        self.close_resolving_information()?;
        match finished.payload {
            Item::Spell(spell) => {
                self.finish_reflexive_source(id, &spell, arrived);
                if let Some(arrived) = arrived {
                    if let Some(zone) = self.entity_zone(arrived) {
                        self.capture_owned_banish(spell.paid.actor, arrived, zone)?;
                    }
                    self.capture_chain_recycle(arrived)?;
                    self.capture_completed_spell(&spell, arrived)?;
                }
            }
            Item::Activation(activation) => self.capture_completed_activation(&activation)?,
            _ => {}
        }
        Ok(ChainProgress::CleaningUp { id, entered: None })
    }

    fn next_ordinal(&self, actor: SeatId) -> Result<NonZeroU16> {
        let previous = self
            .ordinals
            .get(usize::from(actor.index()))
            .copied()
            .ok_or(MatchError::OrdinalOverflow)?;
        previous
            .checked_add(1)
            .and_then(NonZeroU16::new)
            .ok_or_else(|| MatchError::OrdinalOverflow.into())
    }

    fn record_announced(&mut self, actor: SeatId, id: ChainId, ordinal: NonZeroU16) -> Result<()> {
        if let Some(Item::Deployment(item)) = self
            .turn
            .priority()
            .chain()
            .last()
            .map(|entry| &entry.payload)
        {
            let source = item.paid.source;
            let tags = self.view().tag_choices(source);
            if !tags.is_empty() {
                self.pending_tag = Some(named_tag::TagAnnouncement {
                    actor,
                    id,
                    ordinal,
                    source,
                    tags,
                });
                return Ok(());
            }
        }
        self.finish_announced(actor, id, ordinal)
    }

    fn finish_announced(&mut self, actor: SeatId, id: ChainId, ordinal: NonZeroU16) -> Result<()> {
        let active = self.turn.active();
        let (history, priority) = self.turn.history_and_priority();
        let item = priority
            .chain()
            .last()
            .filter(|entry| entry.id == id)
            .expect("new announcement exists");
        let (played, deployment) = match &item.payload {
            Item::Spell(spell) => (
                CompletedPlay {
                    actor,
                    object: spell.paid.source,
                    definition: spell.definition,
                    kind: CompletedPlayKind::Card {
                        ordinal,
                        payment: &spell.paid.receipt,
                    },
                },
                None,
            ),
            Item::Deployment(deployment) => (
                deployment.completed_play(ordinal),
                Some((deployment.destination, deployment.kind)),
            ),
            Item::Trigger { .. } | Item::Token(_) | Item::Activation(_) => {
                unreachable!("only cards use the paid announcement path")
            }
        };
        self.show_off
            .attach_paid(&self.entry.world, id, played.object, actor);
        if let Some((destination, kind)) = deployment {
            let board = self
                .board
                .view(
                    &self.entry.world,
                    BoardServices {
                        history,
                        resources: None,
                        facts: &self.facts,
                    },
                )
                .with_play_card_type(played.object, self.rules.deployment.play_card_type(kind));
            let sources = self
                .rules
                .deployment
                .local_play_costs()
                .matching_first_play_sources(
                    &board,
                    PlayCostDestination {
                        actor,
                        active,
                        object: played.object,
                        destination,
                    },
                )
                .map_err(DeploymentError::from)?;
            for source in sources {
                history.record_permanent_at(actor, source)?;
            }
        }
        let announcement_facts = history.record_play(
            self.pack,
            &self.entry.world,
            &played,
            deployment.map(|(destination, _)| destination),
        )?;
        let source = played.object;
        match priority
            .last_payload_mut(id)
            .expect("new announcement exists")
        {
            Item::Spell(spell) => {
                spell.announcement_facts = announcement_facts;
                if self.show_off.disclosed_on(id)
                    && let Some(counter) = pack_symbol(self.pack, "counter", "object_disclosed")
                {
                    self.facts.set_counter(source, counter, 1);
                }
                if let Some(might) = self.show_off.disclosed_might(id)
                    && let Some(counter) = pack_symbol(self.pack, "counter", "disclosed_might")
                {
                    self.facts.set_counter(source, counter, might);
                }
                // Count a single finalized spell's actual payment, even if later countered.
                let spent = self
                    .rules
                    .deployment
                    .legend_resources()
                    .spent_energy(&spell.paid.receipt, actor);
                let prior = &mut self.facts.max_spell_energy[usize::from(actor.index())];
                *prior = (*prior).max(spent);
                if matches!(spell.origin(), crate::spells::SpellOrigin::Concealed { .. })
                    && let Some(counter) = pack_symbol(self.pack, "counter", "played_face_down")
                {
                    self.facts.set_counter(source, counter, 1);
                }
                self.facts.next_spell_repeats[usize::from(actor.index())] = 0;
                self.facts.spell_waivers[usize::from(actor.index())].clear();
                let damage =
                    std::mem::take(&mut self.facts.next_spell_damage[usize::from(actor.index())]);
                if damage != 0 {
                    self.facts.spell_damage.insert(source, damage);
                }
                self.facts.repeat_election = None;
            }
            Item::Deployment(deployment) => {
                deployment.announcement_facts = announcement_facts;
                let index = usize::from(actor.index());
                if deployment.kind == DeploymentKind::Unit {
                    self.facts.next_unit_accelerate[index] = false;
                    self.facts.next_unit_any_site[index] = false;
                    self.turn_effects.discounted_plays.extend(
                        self.facts.next_unit_discounts[index]
                            .drain(..)
                            .map(|(donor, _, _)| (id, donor)),
                    );
                    // Reserve a one-shot grant on the paid play. Reactions can
                    // enter first without taking it from the earlier announcement.
                    if std::mem::take(&mut self.facts.next_unit_ready[index]) {
                        deployment.grant_ready_entry();
                    }
                } else {
                    self.facts
                        .used_gear_discounts
                        .extend(self.facts.selected_gear_discounts.drain(..));
                    if deployment.waived_gear_energy {
                        self.facts.gear_waivers[index].pop();
                    }
                }
            }
            _ => unreachable!("only cards use the paid announcement path"),
        }
        self.facts
            .temporary_flow
            .retain(|&(seat, granted)| seat != actor || granted.entity != source.entity);
        self.ordinals[usize::from(actor.index())] = ordinal.get();
        self.finish_scoped_spell_announcement(actor, source);
        self.consume_next_card_discount(actor);
        if let Some((_, donors)) = self.facts.spell_exhaustion.take() {
            self.capture_exhaust_batch(actor, donors.iter().copied())?;
            for donor in donors {
                self.capture_orientation_change(actor, donor)?;
            }
        }
        let donor = self.take_announced_buff_donor(actor, source);
        if let Some(donor) = donor {
            self.spend_unit_buff(donor)?;
        }
        self.capture_announced_targets(id, actor)?;
        if donor.is_some() {
            self.settle_buff_payment(id, actor)?;
        }
        Ok(())
    }

    fn was_combat_member(&self, snapshot: &LkiSnapshot) -> bool {
        self.showdown_ledger.as_ref().is_some_and(|ledger| {
            ledger.has_designation_at(snapshot.entity, snapshot.location.zone)
        })
    }

    fn view(&self) -> BoardView<'_, 'p> {
        self.board.view(
            &self.entry.world,
            BoardServices {
                history: self.turn.history(),
                resources: Some(&self.resources),
                facts: &self.facts,
            },
        )
    }

    fn sync_site_controllers(&mut self) {
        for (site, field) in self.battlefield_sources().zip(self.fields) {
            debug_assert_eq!(site.site, field.site);
            self.facts.set_site_controller(site.card, field.controller);
        }
    }

    fn rebuild_observers(&mut self, ballot: Option<ProjectionBallot<'_>>) -> Result<()> {
        let world = &self.entry.world;
        self.information.prune_departures(world);
        let visibility = ObserverVisibility {
            show_off: &self.show_off,
            inspection: self.deck_inspection.as_ref(),
            information: self
                .information
                .view(
                    world,
                    &self.hidden,
                    self.turn.priority().window(),
                    self.turn.turn(),
                )
                .with_disclosed_facedown(self.show_off_revealed_source()),
            predict: &self.predict,
        };
        if visibility.overrides_zone_visibility() {
            ObservationCache::rebuild_all(
                &mut self.entry.observers,
                world,
                ballot,
                |seat, entity, location, zone| visibility.for_entity(seat, entity, location, zone),
            )?;
        } else {
            ObservationCache::rebuild_all_default(&mut self.entry.observers, world, ballot)?;
        }
        self.project_attachment_faces();
        Ok(())
    }

    fn priority_ballot(&self) -> Option<&PriorityBallot> {
        match &self.projected_choice {
            ProjectedChoice::Priority { turn, ballot, .. }
                if *turn == self.turn.turn()
                    && ballot.window() == self.turn.priority().window()
                    && self.pending_triggers.is_empty() =>
            {
                Some(ballot)
            }
            _ => None,
        }
    }

    fn next_priority_request(&self) -> Result<NonZeroU32> {
        self.priority_sequence
            .checked_add(1)
            .and_then(NonZeroU32::new)
            .ok_or_else(|| MatchError::PrioritySequenceExhausted.into())
    }

    fn deployment_payment(&self) -> Option<(NonZeroU32, &PendingDeploymentPayment)> {
        match &self.projected_choice {
            ProjectedChoice::DeploymentPayment { request, pending }
                if self.turn.priority().window().seat() == Some(pending.actor())
                    && self.pending_triggers.is_empty() =>
            {
                Some((*request, pending))
            }
            _ => None,
        }
    }

    fn invalidate_priority_ballot(&mut self) {
        if matches!(
            self.projected_choice,
            ProjectedChoice::Priority { .. }
                | ProjectedChoice::ChainSpell(_)
                | ProjectedChoice::ShowOff(_)
                | ProjectedChoice::HandSelection(_)
                | ProjectedChoice::ControlledUnit(_)
                | ProjectedChoice::EquipmentHost(_)
                | ProjectedChoice::EmpowerCost(_)
                | ProjectedChoice::DeploymentPayment { .. }
                | ProjectedChoice::DeploymentResources(_)
                | ProjectedChoice::DeploymentObject(_)
                | ProjectedChoice::SpellResources { .. }
                | ProjectedChoice::SpellTarget { .. }
                | ProjectedChoice::SpellModal(_)
                | ProjectedChoice::SpellObject { .. }
                | ProjectedChoice::TriggerTarget(_)
                | ProjectedChoice::ProducerElection(_)
                | ProjectedChoice::TriggerGroup(_)
                | ProjectedChoice::TriggerOpponent(_)
                | ProjectedChoice::TriggerZone(_)
                | ProjectedChoice::TriggerFee(_)
                | ProjectedChoice::SpellOpponent(_)
                | ProjectedChoice::SpellZoneFirst(_)
                | ProjectedChoice::GrantedAttachment(_)
                | ProjectedChoice::InstructedSpell(_)
                | ProjectedChoice::LinkedReplay(_)
                | ProjectedChoice::TokenDestination(_)
                | ProjectedChoice::OrderedStrike { .. }
                | ProjectedChoice::SpellRepeat { .. }
                | ProjectedChoice::SpellRepeatTargets { .. }
        ) {
            self.replace_priority_projection(ProjectedChoice::None);
        }
    }

    fn replace_priority_projection(&mut self, next: ProjectedChoice) {
        if let ProjectedChoice::Priority { ballot, .. } =
            std::mem::replace(&mut self.projected_choice, next)
        {
            self.priority_buffers = ballot.into_empty_buffers();
        }
    }

    fn require_no_pending_triggers(&self) -> Result<()> {
        if self.pending_tag.is_some() {
            return Err(MatchError::PendingResolution.into());
        }
        if self.board_resolution.waiting_card_cost() {
            return Err(MatchError::PendingDeathReplacement.into());
        }
        if self.pending_triggers.is_empty() {
            Ok(())
        } else {
            Err(MatchError::PendingTriggers.into())
        }
    }
}

fn trigger_usage_attempt(capture: &CapturedTrigger, turn: u32) -> UsageAttempt {
    let turn = u64::from(turn);
    UsageAttempt {
        actor: capture.origin.actor,
        source: capture.origin.source,
        ability: (u32::from(capture.text_instance) << 16) | capture.slot,
        clock: UsageClock {
            turn,
            round: turn.div_ceil(2),
        },
    }
}

struct DeploymentBoard<'a, 'p> {
    board: &'a BoardModel<'p>,
    fields: &'a [BattlefieldControl],
    services: BoardServices<'a>,
}

impl DeploymentState for DeploymentBoard<'_, '_> {
    fn discount_unit(&self, actor: SeatId, price: &mut crate::resources::BoxCost) {
        self.services.facts.discount_unit(actor, price);
    }

    fn permits_permanent(&self, actor: SeatId, kind: DeploymentKind) -> bool {
        self.services.facts.permits_permanent(actor, kind)
    }

    fn permits_trash(&self, world: &WorldState, actor: SeatId) -> bool {
        self.board
            .view(world, self.services)
            .controls_trait(actor, "play_from_trash")
    }
    fn permits_name(&self, world: &WorldState, actor: SeatId, source: EntityRef) -> bool {
        self.board
            .view(world, self.services)
            .permits_name(actor, source)
    }

    fn permits_banished(&self, actor: SeatId, source: EntityRef) -> bool {
        self.services
            .facts
            .play_permissions
            .contains(&(actor, source))
    }
    fn next_unit_any_site(&self, actor: SeatId) -> bool {
        self.services.facts.next_unit_any_site[usize::from(actor.index())]
    }
    fn next_unit_accelerate(&self, actor: SeatId) -> bool {
        self.services.facts.next_unit_accelerate[usize::from(actor.index())]
    }

    fn gear_waiver(&self, actor: SeatId) -> Option<u32> {
        self.services.facts.gear_waivers[usize::from(actor.index())]
            .last()
            .copied()
    }

    fn expressions<'s>(&'s self, world: &'s WorldState) -> impl ExprHost + 's {
        self.board.view(world, self.services)
    }

    fn grant_expressions<'s>(
        &'s self,
        world: &'s WorldState,
        pools: &'s ResourcePools,
        source: EntityRef,
        staged_origin: Option<ZoneId>,
    ) -> impl ExprHost + 's {
        self.board
            .view(
                world,
                BoardServices {
                    resources: Some(pools),
                    ..self.services
                },
            )
            .with_staged_origin(source, staged_origin)
    }

    fn play_cost_expressions<'s>(
        &'s self,
        world: &'s WorldState,
        source: EntityRef,
        card_type: u32,
    ) -> impl ExprHost + 's {
        self.board
            .view(world, self.services)
            .with_play_card_type(source, card_type)
    }
    fn adjust_next_card_box(
        &self,
        _: &WorldState,
        actor: SeatId,
        cost: &mut crate::resources::BoxCost,
    ) {
        self.services.facts.adjust_next_card_box(actor, cost);
    }
    fn grants_play_keyword(
        &self,
        world: &WorldState,
        actor: SeatId,
        card: EntityRef,
        keyword: u32,
    ) -> bool {
        self.board
            .view(world, self.services)
            .grants_play_keyword(actor, card, keyword)
    }
    fn optional_cost_rebates(&self, world: &WorldState, actor: SeatId) -> u32 {
        self.board
            .view(world, self.services)
            .optional_cost_rebates(actor)
    }
    fn battlefield_controller(&self, _: &WorldState, zone: ZoneId) -> Option<SeatId> {
        self.fields
            .iter()
            .find(|field| field.site == zone)
            .and_then(|field| field.controller)
    }
    fn has_played_permanent_at(&self, actor: SeatId, source: EntityRef) -> bool {
        self.services.history.has_played_permanent_at(actor, source)
    }
    fn is_attacking(&self, actor: SeatId, site: ZoneId) -> bool {
        self.services.facts.is_attacking(actor, site)
    }
    fn has_site_event(&self, actor: SeatId, zone: ZoneId, event: u32) -> bool {
        self.services
            .facts
            .site_events_this_turn
            .contains(&(actor, zone, event))
    }
    fn allows_unit_play(&self, world: &WorldState, actor: SeatId, zone: ZoneId) -> bool {
        !self
            .board
            .view(world, self.services)
            .restricts_site_action(actor, zone, "play_unit")
    }
    fn destination_surcharge(
        &self,
        world: &WorldState,
        actor: SeatId,
        source: EntityRef,
        site: ZoneId,
    ) -> Option<u32> {
        self.board
            .view(world, self.services)
            .destination_surcharge(actor, source, site)
    }
    fn grants_lone_enemy_play(&self, world: &WorldState, actor: SeatId, source: EntityRef) -> bool {
        self.board
            .view(world, self.services)
            .grants_lone_enemy_play(actor, source)
    }

    fn grants_open_play(&self, world: &WorldState, actor: SeatId) -> bool {
        self.board
            .view(world, self.services)
            .grants_open_play(actor)
    }
    fn adjust_permanent_cost(
        &self,
        world: &WorldState,
        choice: DeploymentChoice,
        kind: DeploymentKind,
        cost: &mut crate::resources::BoxCost,
    ) -> std::result::Result<(), VmError> {
        self.board.view(world, self.services).adjust_permanent_cost(
            choice.actor,
            choice.source,
            kind == DeploymentKind::Unit,
            cost,
        )
    }
    fn entry_orientation(
        &self,
        world: &WorldState,
        pools: &ResourcePools,
        item: &AnnouncedDeployment,
        orientation: u8,
    ) -> u8 {
        let view = self.board.view(
            world,
            BoardServices {
                resources: Some(pools),
                ..self.services
            },
        );
        if item.kind == DeploymentKind::Unit
            && (self.services.facts.enter_ready_this_turn[usize::from(item.paid.actor.index())]
                || view.restricts_entry_rule(item.paid.actor, "enter_exhausted")
                || view.restricts_site_action(item.paid.actor, item.destination, "enter_exhausted")
                || (self
                    .fields
                    .iter()
                    .any(|field| field.site == item.destination)
                    && view.restricts_action_on(
                        item.paid.actor,
                        item.paid.source,
                        item.paid.source,
                        "enter_exhausted_at_battlefield",
                    ))
                || view.restricts_action_on(
                    item.paid.actor,
                    item.paid.source,
                    item.paid.source,
                    "enter_exhausted",
                ))
        {
            READY
        } else {
            orientation
        }
    }
}

macro_rules! delegate_view {
    ($(fn $name:ident($($arg:ident: $ty:ty),*) -> $ret:ty;)*) => {
        $(fn $name(&self, $($arg: $ty),*) -> $ret { self.view().$name($($arg),*) })*
    };
}

impl<R: RngSource + Clone> ExprHost for Duel<'_, R> {
    fn associated_zone(&self, relation: u32, entity: EntityRef) -> Option<ZoneId> {
        if pack_symbol(self.pack, "relation", "declared_move_destination") == Some(relation) {
            let entry = self.turn.priority().chain().last()?;
            if self.turn.priority().window() != Window::Resolving(entry.id) {
                return None;
            }
            return match &entry.payload {
                Item::Activation(ability) if ability.paid.source == entity => {
                    ability.source_destination
                }
                Item::Activation(ability) if ability.declared.contains(&entity) => {
                    ability.move_destination
                }
                Item::Trigger { prepared, declared } if declared.contains(&entity) => {
                    prepared.move_destination
                }
                _ => None,
            };
        }
        self.view().associated_zone(relation, entity)
    }

    fn active_player(&self) -> Option<SeatId> {
        Some(self.turn.active())
    }

    fn counter_at_snapshot(&self, snapshot: &LkiSnapshot, counter: u32) -> Option<i32> {
        if pack_symbol(self.pack, "counter", "in_combat") == Some(counter) {
            return Some(i32::from(self.was_combat_member(snapshot)));
        }
        self.view().counter_at_snapshot(snapshot, counter)
    }

    delegate_view! {
        fn entities() -> Vec<EntityRef>;
        fn is_live(entity: EntityRef) -> bool;
        fn same_allocation(candidate: EntityRef, earlier: EntityRef) -> bool;
        fn card_definition(entity: EntityRef) -> Option<CardDefId>;
        fn entity_zone(entity: EntityRef) -> Option<ZoneId>;
        fn zone(kind: u32, owner: Option<SeatId>) -> Option<ZoneId>;
        fn zone_kind(zone: ZoneId) -> Option<u32>;
        fn orientation(entity: EntityRef) -> Option<tcg_ir::vm::Orientation>;
        fn zone_members(zone: ZoneId) -> Option<Vec<EntityRef>>;
        fn owner(entity: EntityRef) -> Option<SeatId>;
        fn controller(entity: EntityRef) -> Option<SeatId>;
        fn allows_target(actor: SeatId, source: EntityRef, target: EntityRef) -> bool;
        fn controlled_by(entity: EntityRef, player: SeatId) -> Option<bool>;
        fn opponent(player: SeatId) -> Option<SeatId>;
        fn derived_stat(entity: EntityRef, stat: u32) -> Option<i32>;
        fn counter(entity: EntityRef, counter: u32) -> Option<i32>;
        fn resource_amount(player: SeatId, resource: u32) -> Option<u32>;
        fn player_metric(player: SeatId, metric: u32) -> Option<i32>;
        fn entity_event_this_turn(entity: EntityRef, event: u32) -> Option<bool>;
        fn has_player_history(player: SeatId, history: u32, excluding: EntityRef) -> Option<bool>;
        fn moved_this_turn(entity: EntityRef) -> Option<bool>;
        fn is_token(entity: EntityRef) -> Option<bool>;
        fn has_card_type(entity: EntityRef, kind: u32) -> Option<bool>;
        fn has_trait(entity: EntityRef, kind: u32) -> Option<bool>;
        fn has_keyword(entity: EntityRef, kind: u32) -> Option<bool>;
        fn related(relation: u32, from: EntityRef, to: EntityRef) -> Option<bool>;
    }
}

impl<R: RngSource + Clone> Duel<'_, R> {
    /// Take actual physical Main Deck cards using the same Burn Out path as turn draw.
    fn take_cards(&mut self, player: SeatId, action: DeckAction, count: u32) -> Result<VmOutcome> {
        let opponent = self
            .view()
            .opponent(player)
            .ok_or(MatchError::Window(self.turn.priority().window()))?;
        let prevent_burn_out_points = self.prevents_point_gain(opponent);
        let outcome = main_deck::take(
            &mut self.entry.world,
            self.turn.scores_mut(),
            &mut self.entry.rng,
            self.entry.zones,
            DeckRequest {
                player,
                action,
                count,
                check_victory_after: false,
                victory_threshold: self.threshold,
                prevent_burn_out_points,
            },
        )?;
        let zone = self.entry.zones.owned(
            player,
            match action {
                DeckAction::Draw => SeatZone::Hand,
                DeckAction::Burn => SeatZone::Trash,
            },
        );
        let result = applied(outcome.count as i32, zone);
        self.terminal_after_effect = outcome.winner.or(self.terminal_after_effect);
        self.record_deck_outcome(outcome)?;
        Ok(result)
    }

    fn gain_resources(&mut self, player: SeatId, resource: u32, count: i32) -> Result<VmOutcome> {
        if player.index() >= self.entry.world.seat_count() {
            return Err(MatchError::Window(self.turn.priority().window()).into());
        }
        let id =
            ResourceId(u8::try_from(resource).map_err(|_| MatchError::MissingSymbol("resource"))?);
        let amount = self
            .resources
            .amount(player, id)
            .ok_or(MatchError::MissingSymbol("resource"))?;
        let next = amount
            .checked_add_signed(count)
            .ok_or(MatchError::MissingSymbol("resource balance"))?;
        self.resources.set(player, id, next)?;
        if count > 0 && Some(resource) == pack_symbol(self.pack, "resource", "experience") {
            self.turn.history_mut().record_experience(player, count)?;
        }
        Ok(applied(count, None))
    }

    fn native_orientation(orientation: tcg_ir::vm::Orientation) -> Result<u8> {
        use tcg_ir::vm::Orientation;
        match orientation {
            Orientation::Ready => Ok(crate::setup::READY),
            Orientation::Exhausted => Ok(crate::turn::EXHAUSTED),
            _ => Err(MatchError::MissingSymbol("orientation").into()),
        }
    }

    fn set_orientations(
        &mut self,
        actor: SeatId,
        targets: &[EntityRef],
        orientation: tcg_ir::vm::Orientation,
    ) -> Result<VmOutcome> {
        let next = Self::native_orientation(orientation)?;
        let changes = targets
            .iter()
            .filter_map(|&target| {
                if next == READY && self.view().prevents_effect_ready(target) {
                    return None;
                }
                self.entry
                    .world
                    .resolve_entity(target)
                    .filter(|state| state.orientation != next)
                    .map(|_| target)
            })
            .collect::<Vec<_>>();
        let world = &mut self.entry.world;
        let mark = world.begin()?;
        for &target in &changes {
            if let Err(error) = world.set_orientation(target.entity, next) {
                world.rollback(mark)?;
                return Err(error.into());
            }
        }
        world.commit(mark)?;
        if next == crate::turn::EXHAUSTED {
            self.capture_exhaust_batch(actor, changes.iter().copied())?;
        }
        for &target in &changes {
            self.capture_orientation_change(actor, target)?;
        }
        Ok(applied(changes.len() as i32, None))
    }

    fn return_to_owners(
        &mut self,
        actor: SeatId,
        targets: &[EntityRef],
        zone_kind: u32,
    ) -> Result<VmOutcome> {
        self.place_with_owners(actor, targets, zone_kind, None)
    }

    fn place_with_owners(
        &mut self,
        actor: SeatId,
        targets: &[EntityRef],
        zone_kind: u32,
        placement: Option<tcg_ir::vm::Placement>,
    ) -> Result<VmOutcome> {
        let world = &self.entry.world;
        let view = self.view();
        let recycle = pack_symbol(self.pack, "zone", "deck") == Some(zone_kind);
        // CR 186.1。回手作为费用时仍算一次完整移区，衍生物到手后立即消失。
        // 保留历史包原有的手牌投影及移动轨迹。
        use archived_packs::{BATCH10, MERGED_952, TOURNAMENT, WAVE_ONE, WAVE_TWO};
        let return_to_hand = pack_symbol(self.pack, "zone", "hand") == Some(zone_kind)
            && !matches!(
                self.rules.pack_sha256,
                TOURNAMENT | BATCH10 | WAVE_ONE | WAVE_TWO | MERGED_952
            );
        let mut moves = targets
            .iter()
            .filter_map(|&card| {
                world.resolve_entity(card).map(|entity| {
                    let destination = (0..world.zone_count())
                        .map(ZoneId)
                        .find(|&zone| {
                            world.zone(zone).is_some_and(|spec| {
                                spec.owner == Some(entity.owner)
                                    && u32::from(spec.kind) == zone_kind
                            })
                        })
                        .ok_or(MatchError::MissingSymbol("owner exit zone"))?;
                    let location = world
                        .locate(card.entity)
                        .ok_or(WorldError::NoEntity(card.entity))?;
                    let before =
                        if self.is_board_zone(location.zone) && !self.is_board_zone(destination) {
                            Some(LkiSnapshot {
                                entity: card,
                                state: *entity,
                                location,
                                derived: view.effective(card),
                            })
                        } else {
                            None
                        };
                    // Banish/replay effects perform their own printed-token cleanup.
                    let retire = before.is_some()
                        && (self.facts.is_copied_token(card)
                            || ((recycle || return_to_hand) && view.is_token(card) == Some(true)));
                    Ok((card, entity.owner, destination, before, retire))
                })
            })
            .collect::<Result<Vec<_>>>()?;
        // Each owner recycles their simultaneous Main Deck cards in random
        // order (417.5). Tokens never reach a deck. Rune order is chosen.
        let mut rng = self.entry.rng.clone();
        if moves.len() > 1 && recycle {
            moves.sort_by_key(|entry| (entry.4, entry.1));
            for group in moves.chunk_by_mut(|a, b| a.1 == b.1 && a.4 == b.4) {
                if !group[0].4 {
                    tcg_core::random::shuffle(group, &mut rng)?;
                }
            }
        }
        let world = &mut self.entry.world;
        let mark = world.begin()?;
        let result = (|| {
            for &(card, owner, zone, before, retire) in &moves {
                if retire && !return_to_hand {
                    world.retire_entity(card)?;
                    continue;
                }
                let same_zone = world
                    .locate(card.entity)
                    .is_some_and(|location| location.zone == zone);
                let len = world.members(zone).ok_or(WorldError::NoZone(zone))?.len() as u16;
                let slot = if placement == Some(tcg_ir::vm::Placement::Top) {
                    0
                } else if same_zone {
                    len.saturating_sub(1)
                } else {
                    len
                };
                world.move_entity(
                    card.entity,
                    Location { zone, slot },
                    IncarnationChange::Advance,
                )?;
                if retire {
                    let arrived = world
                        .bind_entity(card.entity)
                        .ok_or(WorldError::NoEntity(card.entity))?;
                    world.retire_entity(arrived)?;
                    continue;
                }
                world.set_controller(card.entity, owner)?;
                if before.is_some() {
                    world.set_orientation(card.entity, READY)?;
                }
            }
            Ok::<_, WorldError>(())
        })();
        if let Err(error) = result {
            world.rollback(mark)?;
            return Err(error.into());
        }
        world.commit(mark)?;
        self.entry.rng = rng;
        self.facts.retain_live(world);
        for &(card, _, destination, before, _) in &moves {
            if let Some(before) = before {
                let target_controller = before
                    .derived
                    .map_or(before.state.controller, |state| state.controller);
                let answer_kind = self
                    .causal
                    .active
                    .and_then(|active| active.intent_name)
                    .unwrap_or("move_to_owner");
                self.observe_causal_answer(
                    answer_kind,
                    None,
                    before.entity,
                    before.card_definition(),
                    target_controller,
                );
                if recycle {
                    self.observe_board_departure(before.location.zone, destination, None)?;
                }
                self.capture_board_exit(actor, before, destination)?;
            } else {
                self.capture_owned_banish(actor, card, destination)?;
            }
        }
        // Explicit positioning on top/bottom is not a recycle. A simultaneous
        // group can include cards belonging to both players and retiring tokens.
        if recycle && placement.is_none() {
            for owner in (0..self.entry.world.seat_count()).filter_map(SeatId::new) {
                if moves.iter().any(|entry| entry.1 == owner && !entry.4) {
                    self.capture_card_recycle(owner)?;
                }
            }
        }
        let destination = moves
            .first()
            .map(|entry| entry.2)
            .filter(|&zone| moves.iter().all(|entry| entry.2 == zone));
        Ok(applied(moves.len() as i32, destination))
    }

    fn channel_from_effect(
        &mut self,
        player: SeatId,
        from: ZoneId,
        to: ZoneId,
        count: u32,
        orientation: tcg_ir::vm::Orientation,
    ) -> Result<VmOutcome> {
        if self.entry.zones.owned(player, SeatZone::RuneDeck) != Some(from)
            || self.entry.zones.owned(player, SeatZone::Runes) != Some(to)
        {
            return Err(MatchError::MissingSymbol("rune channel zones").into());
        }
        let orientation = Self::native_orientation(orientation)?;
        let bonus = if count > 0 {
            usize::from(self.view().extra_exhausted_runes(player))
        } else {
            0
        };
        let world = &mut self.entry.world;
        let available = world.members(from).ok_or(WorldError::NoZone(from))?;
        // Only the requested runes count for follow-up conditions. All
        // replacements share the same transaction and consume the next runes.
        let original = available.len().min(count as usize);
        let objects = available[..available.len().min(original + bonus)].to_vec();
        let bottom = world.members(to).ok_or(WorldError::NoZone(to))?.len();
        let mark = world.begin()?;
        let result = (|| {
            for (index, &entity) in objects.iter().enumerate() {
                world.set_orientation(
                    entity,
                    if index < original {
                        orientation
                    } else {
                        crate::turn::EXHAUSTED
                    },
                )?;
                world.move_entity(
                    entity,
                    Location {
                        zone: to,
                        slot: (bottom + index) as u16,
                    },
                    IncarnationChange::Advance,
                )?;
            }
            Ok::<_, WorldError>(())
        })();
        if let Err(error) = result {
            world.rollback(mark)?;
            return Err(error.into());
        }
        world.commit(mark)?;
        Ok(applied(original as i32, Some(to)))
    }
}

impl<R: RngSource + Clone> tcg_ir::vm::VmHost for Duel<'_, R> {
    fn start_dialect(
        &mut self,
        origin: Origin,
        op: u16,
        arguments: &[tcg_ir::vm::Immediate],
    ) -> std::result::Result<HostStep<()>, VmError> {
        let active = self.make_active_cause(origin, None);
        let step = self.with_active_cause(Some(active), |this| {
            this.start_dialect_inner(origin, op, arguments)
        })?;
        if matches!(step, HostStep::NeedChoice { .. }) {
            self.causal.pending_dialect = Some(active);
        }
        Ok(step)
    }

    fn resume_dialect(
        &mut self,
        origin: Origin,
        op: u16,
        payload: ResumePayload,
        answer: &ChoiceAnswer,
    ) -> std::result::Result<HostStep<()>, VmError> {
        let active = self
            .causal
            .pending_dialect
            .take()
            .filter(|p| p.cause.source == origin.source && p.cause.chain_item == origin.chain_item)
            .unwrap_or_else(|| self.make_active_cause(origin, None));
        let step = self.with_active_cause(Some(active), |this| {
            this.resume_dialect_inner(origin, op, payload, answer)
        })?;
        if matches!(step, HostStep::NeedChoice { .. }) {
            self.causal.pending_dialect = Some(active);
        }
        Ok(step)
    }

    fn register_trigger(
        &mut self,
        request: tcg_ir::vm::TriggerRequest,
    ) -> std::result::Result<(), VmError> {
        let schedule = request.schedule;
        if matches!(
            schedule,
            tcg_ir::vm::TriggerSchedule::Delayed { .. }
                | tcg_ir::vm::TriggerSchedule::DelayedWithSubject { .. }
        ) {
            self.register_delayed(request)
        } else {
            self.register_reflexive(request)
        }
    }

    fn offer_play(
        &mut self,
        request: tcg_ir::vm::OfferPlayRequest,
    ) -> std::result::Result<HostStep<VmOutcome>, VmError> {
        self.offer_scoped_spell(request)
            .map_err(|error| VmError::HostFailure(error.to_string()))
    }

    fn offer_play_with_bindings(
        &mut self,
        request: tcg_ir::vm::OfferPlayRequest,
        registers: &tcg_ir::vm::Bindings,
        inputs: &tcg_ir::vm::Bindings,
        targets: &tcg_ir::vm::TargetBindings,
    ) -> std::result::Result<HostStep<VmOutcome>, VmError> {
        let grant = tcg_ir::play_spec::read_inline_play_grant(self.pack, request.grant)
            .map_err(|error| VmError::HostFailure(error.to_string()))?;
        if matches!(
            grant.duration,
            tcg_ir::play_spec::GrantDurationRef::UntilEndOfNextTurn
        ) {
            use tcg_ir::play_spec::{CostOverrideRef, TimingRef};
            let actor = request.player;
            if request.origin.actor != actor
                || !request.optional
                || !matches!(grant.origin_zones.as_slice(), [zone] if zone.name=="banish")
                || !matches!(grant.timing, TimingRef::Inherit)
                || !matches!(grant.cost_override, CostOverrideRef::Base)
                || grant.condition.is_some()
                || grant.exit_replacement.is_some()
            {
                return Err(VmError::InvalidChoice);
            }
            let zone = self
                .zones()
                .owned(actor, SeatZone::Banish)
                .ok_or(VmError::InvalidChoice)?;
            let filter = grant.target_filter.ok_or(VmError::InvalidChoice)?;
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
            let mut allowed = Vec::new();
            for card in self.zone_members(zone).unwrap_or_default() {
                if eval.filter(filter.index, card)? {
                    allowed.push(card);
                }
            }
            let result = applied(allowed.len() as i32, Some(zone));
            for card in allowed {
                self.facts.play_permissions.insert((actor, card));
            }
            return Ok(HostStep::Complete(result));
        }
        if matches!(grant.origin_zones.as_slice(), [zone] if matches!(zone.name, "banish" | "trash"))
            && matches!(
                grant.duration,
                tcg_ir::play_spec::GrantDurationRef::OneShotImmediate
            )
        {
            return self
                .queue_zone_play(request, grant, registers, inputs, targets)
                .map_err(|error| VmError::HostFailure(error.to_string()));
        }
        // A discounted trash spell carries its own exit replacement. Preserve
        // that grant for the spell pipeline, including target and payment checks.
        if matches!(grant.origin_zones.as_slice(), [zone] if zone.name == "hand"
            || zone.name == "deck"
            || (matches!(zone.name, "trash" | "banish")
                && grant.exit_replacement.is_none()
                && matches!(grant.cost_override, tcg_ir::play_spec::CostOverrideRef::Discount(_) | tcg_ir::play_spec::CostOverrideRef::Free)))
            && !(matches!(grant.origin_zones.as_slice(), [zone] if zone.name == "banish")
                && matches!(
                    grant.cost_override,
                    tcg_ir::play_spec::CostOverrideRef::Free
                ))
        {
            self.offer_filtered_unit(request, grant, registers, inputs, targets)
                .map_err(|error| VmError::HostFailure(error.to_string()))
        } else if matches!(grant.origin_zones.as_slice(), [zone] if zone.name == "banish")
            && matches!(
                grant.cost_override,
                tcg_ir::play_spec::CostOverrideRef::Free
            )
        {
            self.offer_bound_units(request, grant, registers, inputs, targets)
                .map_err(|error| VmError::HostFailure(error.to_string()))
        } else {
            self.offer_play(request)
        }
    }

    fn resume_play(
        &mut self,
        request: tcg_ir::vm::OfferPlayRequest,
        payload: ResumePayload,
        answer: &ChoiceAnswer,
    ) -> std::result::Result<HostStep<VmOutcome>, VmError> {
        if payload == instructed_units::SELECT_UNIT {
            let count =
                i32::from(matches!(answer, ChoiceAnswer::Entities(cards) if !cards.is_empty()));
            return match self.resume_instructed_unit(request.origin, payload, answer)? {
                HostStep::Complete(()) => Ok(HostStep::Complete(applied(count, None))),
                HostStep::NeedChoice { request, payload } => {
                    Ok(HostStep::NeedChoice { request, payload })
                }
            };
        }
        self.resume_scoped_spell(request.origin, payload, answer)
            .map_err(|error| VmError::HostFailure(error.to_string()))?
            .ok_or(VmError::InvalidChoice)
    }

    fn emit(
        &mut self,
        origin: Origin,
        intent: VmIntent,
    ) -> std::result::Result<HostStep<VmOutcome>, VmError> {
        self.dispatch_inspection(origin, intent, None)
    }

    fn replaces_revealed_prefixes(&self) -> bool {
        true
    }

    fn emit_prefix(
        &mut self,
        origin: Origin,
        intent: VmIntent,
        prefix: tcg_ir::vm::RevealPrefix,
    ) -> std::result::Result<HostStep<VmOutcome>, VmError> {
        self.dispatch_inspection(origin, intent, Some(prefix))
    }

    fn take_reveal_result(&mut self) -> Option<(u32, Vec<EntityRef>)> {
        self.reveal_result.take()
    }

    fn resume_intent(
        &mut self,
        origin: Origin,
        payload: ResumePayload,
        answer: &ChoiceAnswer,
    ) -> std::result::Result<HostStep<VmOutcome>, VmError> {
        let active = self
            .causal
            .pending_vm_intent
            .take()
            .filter(|p| p.cause.source == origin.source && p.cause.chain_item == origin.chain_item)
            .unwrap_or_else(|| self.make_active_cause(origin, None));
        let step = self.with_active_cause(Some(active), |this| {
            this.resume_intent_inner(origin, payload, answer)
        })?;
        if matches!(step, HostStep::NeedChoice { .. }) {
            self.causal.pending_vm_intent = Some(active);
        }
        Ok(step)
    }
}

impl<R: RngSource + Clone> Duel<'_, R> {
    fn dispatch_inspection(
        &mut self,
        origin: Origin,
        intent: VmIntent,
        prefix: Option<tcg_ir::vm::RevealPrefix>,
    ) -> std::result::Result<HostStep<VmOutcome>, VmError> {
        let active = self.make_active_cause(origin, Some(intent.kind_name()));
        let step = self.with_active_cause(Some(active), |this| {
            this.emit_inspection(origin, intent, prefix)
        })?;
        if matches!(step, HostStep::NeedChoice { .. }) {
            self.causal.pending_vm_intent = Some(active);
        }
        Ok(step)
    }

    fn resume_dialect_inner(
        &mut self,
        origin: Origin,
        op: u16,
        payload: ResumePayload,
        answer: &ChoiceAnswer,
    ) -> std::result::Result<HostStep<()>, VmError> {
        if pack_symbol(self.pack, "dialect_op", named_play::OP) == Some(u32::from(op)) {
            return self.accept_name(origin, payload, answer);
        }
        if payload == inspection_replacements::INSPECTION {
            return self
                .resume_inspection(origin, answer)
                .map(inspection_replacements::discard)
                .map_err(inspection_replacements::failure);
        }
        if self.equipment_copies.waiting_for(payload) {
            return self
                .resume_attachment_copy(origin, answer)
                .map(equipment_copy::discard_outcome);
        }
        if self.rules.weaponmaster_op == Some(op) {
            return self.resume_weaponmaster(origin, payload, answer);
        }
        if self.rules.counter_energy_op == Some(op) {
            return self.resume_counter_energy(origin, payload, answer);
        }
        if self.rules.token_producer_op == Some(op) {
            return self.resume_token_producer(origin, payload, answer);
        }
        if [
            self.rules.disclosed_predict_op,
            self.rules.signed_prefix_predict_op,
        ]
        .contains(&Some(op))
        {
            return self.resume_shown_prediction(origin, payload, answer);
        }
        if self.rules.optional_zone_move_op == Some(op) {
            return self.resolve_optional_zone_move(origin, payload, answer);
        }
        if self.rules.action_observers.detach == Some(op) {
            return self.resume_equipment_detach(origin, payload, answer);
        }
        if self.rules.split_damage_op == Some(op) {
            return self.resume_split_damage(origin, payload, answer);
        }
        if self.rules.instructed_units.handles(op) {
            return self.resume_instructed_unit(origin, payload, answer);
        }
        self.resume_battlefield_exchange(origin, op, payload, answer)
    }

    fn start_dialect_inner(
        &mut self,
        origin: Origin,
        op: u16,
        arguments: &[tcg_ir::vm::Immediate],
    ) -> std::result::Result<HostStep<()>, VmError> {
        if pack_symbol(self.pack, "dialect_op", named_play::OP) == Some(u32::from(op)) {
            return self.name_for_play(origin, arguments);
        }
        if self.rules.temporary_control_op == Some(op) {
            return self.borrow_declared_unit(origin, arguments);
        }
        if self.rules.linked_banish.handles(op) {
            return self.start_linked_banish(origin, op, arguments);
        }
        if self.rules.turn_operations.handles(op) {
            return self.apply_turn_operation(origin, op, arguments);
        }
        if self.damage_operation(op) {
            return self.register_damage_prevention(origin, op, arguments);
        }
        if self.rules.action_observers.reveal_top == Some(op) {
            return self.reveal_top_and_draw_spell(origin, arguments);
        }
        if self.rules.action_observers.detach == Some(op) {
            return self.start_equipment_detach(origin, arguments);
        }
        if self.rules.draw_from_origin_op == Some(op) {
            return self.draw_if_cast_from(origin, arguments);
        }
        if self.rules.disclosed_secondary_op == Some(op) {
            return self.ready_disclosed_selection(origin, arguments);
        }
        if self.rules.disclosed_predict_op == Some(op) {
            return self.start_shown_prediction(origin, arguments);
        }
        if self.rules.signed_prefix_predict_op == Some(op) {
            return self.start_signed_prefix_prediction(origin, arguments);
        }
        if self.rules.optional_zone_move_op == Some(op) {
            return self.offer_optional_zone_move(origin, arguments);
        }
        if self.rules.play_unit_copy_op == Some(op) {
            return self.play_unit_copy_token(origin, arguments);
        }
        if self.rules.apply_unit_copy_op == Some(op) {
            return self.apply_unit_copy_token(origin, arguments);
        }
        if self.rules.split_damage_op == Some(op) {
            return self.start_split_damage(origin, arguments);
        }
        if self.rules.apply_paid_stat_op == Some(op) {
            return self.apply_paid_stat(origin, arguments);
        }
        if self.rules.instructed_units.handles(op) {
            return self.start_instructed_unit(origin, op, arguments);
        }
        if self.rules.next_card_discount_op == Some(op) {
            return self.grant_next_card_discount(origin, arguments);
        }
        if self.rules.counter_energy_op == Some(op) {
            return self.start_counter_energy(origin, arguments);
        }
        if self.rules.temporary_flow_op == Some(op) {
            return self.grant_temporary_flow(origin, arguments);
        }
        if self.rules.token_producer_op == Some(op) {
            return self.start_token_producer(origin, arguments);
        }
        if self.rules.showdown_recall_op == Some(op) {
            return self
                .resolve_showdown_recall(origin, arguments)
                .map_err(|error| VmError::HostFailure(error.to_string()));
        }
        if self.rules.combat_might_bonus_op == Some(op) {
            self.record_stat_change_cause();
            return self
                .add_combat_might_bonus(origin, arguments)
                .map_err(|error| VmError::HostFailure(error.to_string()));
        }
        if self.rules.spell_turn_lock_op == Some(op) {
            return self
                .counter_and_lock_spell_player(origin, arguments)
                .map_err(|error| VmError::HostFailure(error.to_string()));
        }
        if self.rules.battlefield_gear_token_op == Some(op) {
            return self.choose_battlefield_gear_token(origin, arguments);
        }
        if self.rules.watch_declared_death_op == Some(op) {
            return self.watch_declared_death(origin, arguments);
        }
        if self.rules.weaponmaster_op == Some(op) {
            return self.start_weaponmaster(origin, arguments);
        }
        if self.rules.borrow_gear_op == Some(op) {
            return self.borrow_declared_gear(origin, arguments);
        }
        self.start_battlefield_exchange(origin, op, arguments)
    }

    fn emit_inner(
        &mut self,
        origin: Origin,
        mut intent: VmIntent,
    ) -> std::result::Result<HostStep<VmOutcome>, VmError> {
        if self.replace_chosen_intent(origin, &mut intent)? {
            return Ok(HostStep::Complete(VmOutcome {
                status: OutcomeStatus::Replaced,
                ..applied(0, None)
            }));
        }
        if let VmIntent::Attach {
            relation,
            attachment,
            host,
            eligibility,
        } = intent
        {
            return self
                .attach_with_followup(origin, relation, attachment, host, eligibility)
                .map_err(equipment_copy::vm_failure);
        }
        if let VmIntent::CounterChainItem {
            item,
            owner_zone,
            control_instead: Some(resource),
        } = intent
        {
            return self.offer_chain_control(origin, item, owner_zone, resource);
        }
        if let VmIntent::PayCost { resources } = &intent {
            return self.begin_resolution_payment(origin, resources);
        }
        if let VmIntent::RestrictPlayUntilTurnEnd { player, card_type } = intent {
            self.restrict_card_type(player, card_type)?;
            return Ok(HostStep::Complete(applied(1, None)));
        }
        if let VmIntent::WinGame { player } = intent {
            self.terminal_after_effect = Some(player);
            return Ok(HostStep::Complete(applied(1, None)));
        }
        if let VmIntent::InspectReorder {
            player,
            zone,
            max_count,
        } = intent
        {
            if player != origin.actor || self.zones().owned(player, SeatZone::Deck) != Some(zone) {
                return Err(VmError::InvalidChoice);
            }
            return self
                .start_private_prediction(origin, u32::from(max_count))
                .map(inspection_step);
        }
        if let VmIntent::InspectTop { player, zone } = intent {
            return self
                .predict
                .begin(&self.entry.world, origin, player, zone)
                .map_err(|error| VmError::HostFailure(error.to_string()));
        }
        if let VmIntent::InspectPrefix {
            player,
            zone,
            max_count,
            selection,
            filter,
            selected_to,
            remainder,
        } = &intent
            && let Some(route) = match (selection, remainder) {
                (PrefixSelection::LookThenOptionalDrawOne, PrefixRemainder::ToZone(trash)) => {
                    Some(deck_inspection::InspectionRoute::DrawAndTrash(*trash))
                }
                (PrefixSelection::LookThenTakeOne, PrefixRemainder::RandomizedBottom) => {
                    Some(deck_inspection::InspectionRoute::TakeOneAndRecycle)
                }
                (PrefixSelection::LookThenChooseOne, PrefixRemainder::RandomizedBottom) => {
                    Some(deck_inspection::InspectionRoute::DrawOneAndRecycle)
                }
                (PrefixSelection::LookThenOptionalRevealOne, PrefixRemainder::RandomizedBottom) => {
                    Some(deck_inspection::InspectionRoute::RevealAndRecycle)
                }
                (PrefixSelection::RevealThenAutomatic, PrefixRemainder::RandomizedBottom) => {
                    Some(deck_inspection::InspectionRoute::RevealAutomaticAndRecycle)
                }
                (PrefixSelection::RevealThenAutomatic, PrefixRemainder::ToZone(trash)) => Some(
                    deck_inspection::InspectionRoute::RevealAutomaticAndTrash(*trash),
                ),
                _ => None,
            }
        {
            return self
                .begin_deck_inspection(
                    origin,
                    *player,
                    *max_count,
                    filter,
                    [*zone, *selected_to],
                    route,
                )
                .map_err(|error| VmError::HostFailure(error.to_string()));
        }
        if let VmIntent::MoveToOwner { cards, zone_kind } = &intent
            && pack_symbol(self.pack, "zone", "rune_deck") == Some(*zone_kind)
            && cards.len() > 1
            && let Some(owner) = self.owner(cards[0])
            && cards.iter().all(|&card| {
                self.owner(card) == Some(owner)
                    && self.entity_zone(card) == self.zones().owned(owner, SeatZone::Runes)
            })
        {
            return self.order_recycled_runes(owner, cards.clone());
        }
        if let VmIntent::ReturnToOwner { cards, zone_kind } = &intent
            && let [card] = cards.as_slice()
            && self.entity_zone(*card).is_some_and(|zone| {
                self.zones().is_concealed(self.world(), zone)
                    || self.zones().owned(origin.actor, SeatZone::Champion) == Some(zone)
            })
            && pack_symbol(self.pack, "zone", "hand") == Some(*zone_kind)
        {
            if let Some(target_card) = self.entity_card_def(*card)
                && let Some(owner) = self.owner(*card)
            {
                self.observe_causal_answer("return_to_owner", None, *card, target_card, owner);
            }
            let result = self
                .return_to_owners(origin.actor, cards, *zone_kind)
                .map_err(|error| VmError::HostFailure(error.to_string()))?;
            self.hidden.prune_moved(&self.entry.world);
            return Ok(HostStep::Complete(result));
        }
        if BattlefieldEffects::handles(&intent)
            || matches!(intent, VmIntent::RegisterTurnReplacement(_))
        {
            return self.resolve_board_intent(origin, &intent);
        }
        let intent = match intent {
            VmIntent::Move {
                cards,
                to,
                position: None,
                reason: Some(MoveReason::Relocate),
                preserve_orientation: true,
            } => {
                return self.offer_relocation(
                    origin,
                    cards.into_iter().map(|entity| VmMoveRoute {
                        entity,
                        destination: to,
                    }),
                );
            }
            VmIntent::MoveAlongRoutes {
                routes,
                reason: MoveReason::Relocate,
                preserve_orientation: true,
            } => return self.offer_relocation(origin, routes),
            other => other,
        };
        let outcome = (|| match intent {
            VmIntent::Move {
                cards,
                to,
                reason: Some(MoveReason::Effect),
                ..
            } if self.zones().owned(origin.actor, SeatZone::Legend) == Some(to) => {
                self.add_selected_legend(origin, &cards, to)
            }
            VmIntent::PlayUnitTokens { .. }
            | VmIntent::QueueTokenPlays { .. }
            | VmIntent::QueueTokenPlaysInKind { .. } => {
                self.emit_signed_token_play(origin, &intent)
            }
            VmIntent::Draw { player, count } => {
                self.take_cards(player, DeckAction::Draw, u32::try_from(count)?)
            }
            VmIntent::DiscardDeckTop { player, count } => {
                let outcome = self.take_cards(player, DeckAction::Burn, count.get())?;
                self.capture_burn_receipt(origin, player)?;
                Ok(outcome)
            }
            VmIntent::AddCounters {
                targets,
                counter,
                amount,
            } => self.add_counters(origin, &targets, counter, amount),
            VmIntent::Reveal {
                cards,
                audience: tcg_ir::vm::Audience::All,
            } => self.reveal_deck_prefix(origin, &cards),
            VmIntent::Reveal {
                cards,
                audience: tcg_ir::vm::Audience::Players(viewers),
            } => self.look_at_deck_prefix(&viewers, &cards),
            VmIntent::RevealZoneForResolution { .. }
            | VmIntent::GrantControlledZoneVisibilityUntilTurnEnd { .. } => {
                self.apply_information(origin, &intent)
            }
            VmIntent::MoveToOwner { cards, zone_kind }
                if pack_symbol(self.pack, "zone", "deck") == Some(zone_kind)
                    && cards.iter().all(|&card| {
                        let owner = cards
                            .first()
                            .and_then(|&top| self.owner(top))
                            .unwrap_or(origin.actor);
                        self.entity_zone(card) == self.zones().owned(owner, SeatZone::Deck)
                    }) =>
            {
                let count = i32::try_from(cards.len())?;
                let origin = Origin {
                    actor: cards
                        .first()
                        .and_then(|&top| self.owner(top))
                        .unwrap_or(origin.actor),
                    ..origin
                };
                self.recycle_revealed(origin, cards)?;
                Ok(applied(
                    count,
                    self.zones().owned(origin.actor, SeatZone::Deck),
                ))
            }
            VmIntent::MoveToOwner { cards, zone_kind } => {
                self.return_to_owners(origin.actor, &cards, zone_kind)
            }
            VmIntent::Detach {
                relation,
                attachment,
                host,
            } => self.detach_equipment(origin.actor, relation, attachment, host),
            VmIntent::Move {
                cards,
                to,
                position: Some(position),
                reason: Some(MoveReason::Effect),
                preserve_orientation: true,
            } if cards.len() == 1
                && self
                    .entity_zone(cards[0])
                    .is_some_and(|z| self.is_board_zone(z))
                && self
                    .owner(cards[0])
                    .and_then(|seat| self.zones().owned(seat, SeatZone::Deck))
                    == Some(to) =>
            {
                let owner = self.owner(cards[0]).ok_or(VmError::InvalidChoice)?;
                let deck = pack_symbol(self.pack, "zone", "deck").ok_or(VmError::InvalidChoice)?;
                self.place_with_owners(owner, &cards, deck, Some(position))
            }
            VmIntent::Move {
                cards,
                to,
                position: Some(position),
                reason: Some(MoveReason::Effect),
                preserve_orientation: true,
            } if self.zones().owned(origin.actor, SeatZone::Deck) == Some(to) => {
                self.place_hand_card(origin, &cards, to, position)
            }
            VmIntent::Move {
                cards,
                to,
                position: Some(tcg_ir::vm::Placement::Bottom),
                reason: Some(MoveReason::Discard),
                preserve_orientation: true,
            } => self.discard_for_effect(origin, &cards, to),
            VmIntent::Move {
                cards,
                to,
                position: None,
                reason: Some(MoveReason::Recall),
                preserve_orientation: true,
            } => self.recall_controlled_units(origin.actor, &cards, to),

            VmIntent::MovePrefix {
                player,
                from,
                to,
                count,
                orientation,
            } => self.channel_from_effect(player, from, to, u32::try_from(count)?, orientation),
            VmIntent::CounterChainItem { .. } => {
                let countered = self.counter_chain_intent(&intent)?.expect("counter intent");
                Ok(match countered {
                    CounterResult::Removed { moved, .. } => {
                        applied(1, moved.and_then(|card| self.entity_zone(card)))
                    }
                    CounterResult::Unavailable => applied(0, None),
                    CounterResult::Prevented => VmOutcome {
                        status: OutcomeStatus::Replaced,
                        ..applied(0, None)
                    },
                })
            }
            VmIntent::GrantPlayModifierUntilTurnEnd {
                player,
                card_type,
                next_only,
                modifier,
            } => self.grant_play_modifier(player, card_type, next_only, modifier),
            VmIntent::GrantNextPlayRepeatUntilTurnEnd { player, card_type }
                if pack_symbol(self.pack, "card_type", "spell") == Some(card_type) =>
            {
                let repeats = self
                    .facts
                    .next_spell_repeats
                    .get_mut(usize::from(player.index()))
                    .ok_or(BallotError::WrongSeat)?;
                *repeats = repeats.checked_add(1).ok_or(MatchError::OrdinalOverflow)?;
                Ok(applied(1, None))
            }
            VmIntent::AwardPoints { player, .. } => {
                if player.index() >= self.entry.world.seat_count() {
                    return Err(MatchError::Window(self.turn.priority().window()).into());
                }
                let prevented = self.prevents_point_gain(player);
                let point = self
                    .turn
                    .scores_mut()
                    .resolve_points_intent(&intent, prevented)?;
                Ok(match point {
                    Some(PointOutcome::Gained { gain, .. }) => applied(gain.amount as i32, None),
                    Some(PointOutcome::Prevented(_)) => VmOutcome {
                        status: OutcomeStatus::Replaced,
                        ..applied(0, None)
                    },
                    None => applied(0, None),
                })
            }
            VmIntent::QueueExtraTurn { player } => {
                self.turn.queue_extra_turn(player)?;
                Ok(applied(1, None))
            }
            VmIntent::AddResource {
                player,
                resource,
                count,
            } => self.gain_resources(player, resource, count),
            VmIntent::SetCounter {
                target,
                counter,
                amount,
            } => self.set_board_counter(origin.actor, target, counter, amount),
            intent @ VmIntent::GrantKeywords { .. } => self.grant_board_keywords(origin, &intent),
            VmIntent::ChangeKeyword {
                target,
                keyword,
                present,
                duration,
            } => {
                let layer = pack_symbol(self.pack, "layer", "keywords")
                    .ok_or(MatchError::MissingSymbol("keyword layer"))?;
                let modifier = if present {
                    tcg_ir::vm::VmModifier::AddKeyword {
                        keyword,
                        argument: None,
                    }
                } else {
                    tcg_ir::vm::VmModifier::RemoveKeyword(keyword)
                };
                self.add_board_modifiers(&[target], layer, modifier, duration)
            }
            VmIntent::AddModifier {
                target,
                layer,
                modifier: tcg_ir::vm::VmModifier::PlayCostIncrease { resource, amount },
                duration: tcg_ir::vm::Duration::UntilEndOfTurn,
            } if origin.source == target
                && pack_symbol(self.pack, "layer", "unit_cost") == Some(layer)
                && pack_symbol(self.pack, "resource", "energy") == Some(resource) =>
            {
                let tax = &mut self.facts.unit_cost_increase[usize::from(origin.actor.index())];
                *tax = tax
                    .checked_add(amount)
                    .ok_or(VmError::Malformed("unit cost overflow"))?;
                Ok(applied(1, None))
            }
            VmIntent::AddModifier {
                target,
                layer,
                modifier,
                duration,
            } => self.add_linked_or_ordinary(origin.source, target, layer, modifier, duration),
            VmIntent::AddGroupModifier {
                targets,
                layer,
                mut modifier,
                duration,
            } => {
                if let tcg_ir::vm::VmModifier::AddStat { amount, .. } = &mut modifier
                    && let Some(entry) = self.turn.priority().chain().last()
                    && origin.chain_item == Some(entry.id.get())
                    && let Item::Trigger { prepared, .. } = &entry.payload
                    && prepared.capture.extra_disarm != 0
                {
                    *amount = amount
                        .checked_add(prepared.capture.extra_disarm)
                        .ok_or(VmError::Malformed("Disarm total overflow"))?;
                }
                self.add_board_modifiers(&targets, layer, modifier, duration)
            }
            VmIntent::SetOrientation {
                target,
                orientation,
            } => self.set_orientations(origin.actor, &[target], orientation),
            VmIntent::SetGroupOrientation {
                targets,
                orientation,
            } => self.set_orientations(origin.actor, &targets, orientation),
            other => {
                Err(VmError::HostFailure(format!("unsupported Riftbound effect {other:?}")).into())
            }
        })();
        outcome
            .map(HostStep::Complete)
            .map_err(|error: Box<dyn Error + Send + Sync>| VmError::HostFailure(error.to_string()))
    }

    fn resume_intent_inner(
        &mut self,
        origin: Origin,
        payload: ResumePayload,
        answer: &ChoiceAnswer,
    ) -> std::result::Result<HostStep<VmOutcome>, VmError> {
        if payload == inspection_replacements::INSPECTION {
            return self
                .resume_inspection(origin, answer)
                .map_err(inspection_replacements::failure);
        }
        if self.damage_effects.pending.is_some() {
            return self.resume_damage_prevention(origin, payload, answer);
        }
        if payload == rune_recycle::ORDER_RUNES {
            return self.finish_recycling_runes(origin.actor, answer);
        }
        if payload == chain_control::CONTROL {
            return self.resume_chain_control(origin, answer);
        }
        if payload == resolution_payment::MOVE_FEE {
            return self.resolve_move_fee(origin, answer);
        }
        if resolution_payment::is_amount(payload) {
            return self.resume_resolution_payment(origin, payload, answer);
        }
        if self.equipment_copies.waiting_for(payload) {
            return self.resume_attachment_copy(origin, answer);
        }
        if self.shown_prediction_zone().is_some() {
            return self
                .resume_shown_prediction(origin, payload, answer)
                .map(inspection_step);
        }
        if let Some(inspection) = TopInspection::from_payload(payload) {
            let step = self
                .predict
                .resume(&mut self.entry.world, origin, payload, answer)
                .map_err(|error| VmError::HostFailure(error.to_string()))?;
            if matches!(&step, HostStep::Complete(outcome) if outcome.destination.is_some())
                && self.zones().owned(inspection.player(), SeatZone::Deck)
                    == Some(inspection.zone())
            {
                self.capture_card_recycle(inspection.player())
                    .map_err(|error| VmError::HostFailure(error.to_string()))?;
            }
            return Ok(step);
        }
        if self.deck_inspection.is_some() {
            return self
                .resume_optional_draw_inspection(origin, payload, answer)
                .map_err(|error| VmError::HostFailure(error.to_string()));
        }
        self.resume_board_intent(payload, answer)
    }
}

fn inspection_step(step: HostStep<()>) -> HostStep<VmOutcome> {
    match step {
        HostStep::Complete(()) => HostStep::Complete(applied(1, None)),
        HostStep::NeedChoice { request, payload } => HostStep::NeedChoice { request, payload },
    }
}

fn applied(count: i32, destination: Option<ZoneId>) -> VmOutcome {
    VmOutcome {
        status: if count == 0 {
            OutcomeStatus::Fizzled
        } else {
            OutcomeStatus::Applied
        },
        actual_count: count,
        excess: 0,
        destination,
        lki: None,
    }
}

fn board_event(
    kind: EventKind,
    actor: SeatId,
    subject: Option<EntityRef>,
) -> Event<Committed<'static>> {
    board_event_caused(kind, actor, subject, None)
}

fn board_event_caused(
    kind: EventKind,
    actor: SeatId,
    subject: Option<EntityRef>,
    cause: Option<EventCause>,
) -> Event<Committed<'static>> {
    Event {
        kind,
        intent_kind: IntentKind(kind.0),
        actor: Some(actor),
        cause,
        audience: tcg_core::SeatMask::from_bits(3),
        timing: TimingFlag::Last,
        payload: Committed {
            subject: subject.map(|object| TriggerSubject {
                object,
                controller: actor,
            }),
            ..Committed::default()
        },
        lki: Vec::new(),
    }
}

impl<R: RngSource + Clone> Duel<'_, R> {
    #[inline]
    pub(super) fn caused_board_event(
        &self,
        kind: EventKind,
        actor: SeatId,
        subject: Option<EntityRef>,
        fallback_source: Option<EntityRef>,
    ) -> Event<Committed<'static>> {
        let cause = self.current_event_cause().or_else(|| {
            fallback_source.map(|source| EventCause {
                actor,
                source,
                chain_item: None,
            })
        });
        board_event_caused(kind, actor, subject, cause)
    }
}
