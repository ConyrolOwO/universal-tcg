//! Authoritative match state and native Chain resolution.

mod action_observers;
mod chain_flow;
mod combat_flow;
mod deployment_board;
mod priority_flow;
mod trigger_flow;
mod turn_flow;
mod types;
mod vm_host;

pub(in crate::duel) use deployment_board::DeploymentBoard;
pub use types::{
    ChainProgress, DuelObservation, Item, PriorityPrompt, PrioritySubmission, SpellRepeatSubmission,
};
pub(in crate::duel) use types::{MatchError, ObserverVisibility, ProjectedChoice};
pub(in crate::duel) use vm_host::{applied, board_event, board_event_caused, inspection_step};
mod activation_receipts;
#[cfg(test)]
use crate::compat::packs as archived_packs;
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
#[path = "duel/tests/features/deploy_gear_tests.rs"]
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
pub(crate) mod named_play;
mod named_tag;
mod next_card_discount;
mod resolution_payment;
mod rune_recycle;
pub use next_card_discount::{PublicCostModifier, PublicCostRoute, PublicPlayDiscounts};
mod optional_move;
mod optional_spell_cost;
mod ordered_spells;
#[cfg(test)]
#[path = "duel/tests/perf/performance.rs"]
mod performance;
#[cfg(test)]
#[allow(non_snake_case)]
#[path = "duel/tests/regression/phaseB_wave1_tests.rs"]
mod phaseB_wave1_tests;
#[cfg(test)]
#[allow(non_snake_case)]
#[path = "duel/tests/regression/phaseB_wave2_tests.rs"]
mod phaseB_wave2_tests;
#[cfg(test)]
#[allow(non_snake_case)]
#[path = "duel/tests/regression/phaseB_wave3_tests.rs"]
mod phaseB_wave3_tests;
#[cfg(test)]
#[allow(non_snake_case)]
#[path = "duel/tests/regression/phaseB_wave4_tests.rs"]
mod phaseB_wave4_tests;
mod play_modifiers;
mod player_information;
mod prediction;
#[cfg(test)]
#[path = "duel/tests/features/priority_tests.rs"]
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
#[path = "duel/tests/features/unit_destinations_tests.rs"]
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

/// Immutable verified rules reused by matches of a frozen pack.
pub struct DuelRules<'p> {
    pub(super) explicit_deflect: bool,
    // 历史归档回放兼容开关位集合；新建对局恒为 CURRENT（全零）。
    pub(crate) compat: crate::compat::ReplayCompatEra,
    pub(super) symbols: crate::symbols::ResolvedSymbols,
    battlefield_might_auras:
        crate::symbols::CardRuleTable<tcg_ir::static_spec::StaticSpecRef<'p>>,
    pack_sha256: [u8; 32],
    zones: Zones,
    events: std::collections::BTreeMap<&'p str, EventKind>,
    event_names: std::collections::BTreeMap<EventKind, &'p str>,
    event_rune_recycled: Option<EventKind>,
    redirects: Arc<[tcg_core::ZoneRedirect]>,
    static_specs: std::collections::BTreeMap<CardDefId, Vec<causal::CachedStaticSpec<'p>>>,
    board_catalog: Arc<BoardCatalog<'p>>,
    disclosure_cards: Arc<[Option<tcg_ir::play_spec::ObjectDisclosureRef<'p>>]>,
    replacement_cards: Arc<[bool]>,
    completed_play_events: [Option<EventKind>; 6],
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
    hidden_template: crate::hidden::HiddenTemplate,
    spells: Spells<'p>,
    deployment: Deployments<'p>,
    rune_exhaust_sensitive_cards: Arc<[bool]>,
    combat: CombatApplication<'p>,
    battlefield_effects: BattlefieldEffects<'p>,
    damage: damage_rules::DamageRules<'p>,
    hunt: Option<HuntRules>,
    showdown_members: ShowdownMemberRules<'p>,
    triggers: Triggers<'p>,
    turn_template: crate::turn::TurnFlowTemplate,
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
        let battlefield_type = pack_symbol(pack.body, "card_type", "battlefield");
        let mut battlefield_might_buckets = vec![Vec::new(); pack.body.cards.len()];
        let mut disclosure_cards = vec![None; pack.body.cards.len()];
        let mut replacement_cards = vec![false; pack.body.cards.len()];
        for (index, card) in pack.body.cards.iter().enumerate() {
            let definition = CardDefId(index as u32);
            if card.play_slot.is_some()
                && let Ok(Some(play)) = tcg_ir::play_spec::read_play_spec(pack.body, definition)
            {
                disclosure_cards[index] = play.object_disclosure;
            }
            let is_battlefield =
                battlefield_type.is_some_and(|kind| crate::has_type(card, kind));
            let start = card.slots.start.to_native();
            for slot in start..start + card.slots.len.to_native() {
                let entry = &pack.body.bytecode.slots[slot as usize];
                if matches!(entry.kind, tcg_pack::ArchivedSlotKind::Replacement)
                    && matches!(entry.status, tcg_pack::ArchivedSlotStatus::Executable)
                {
                    replacement_cards[index] = true;
                }
                if matches!(entry.kind, tcg_pack::ArchivedSlotKind::StaticAbility)
                    && matches!(entry.status, tcg_pack::ArchivedSlotStatus::Executable)
                    && let Ok(spec) =
                        tcg_ir::static_spec::read_static_spec(pack.body, definition, slot)
                {
                    if is_battlefield && spec.layer.name == "add_might" {
                        battlefield_might_buckets[index].push(spec.clone());
                    }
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
        let triggers = Triggers::from_archive(pack.body)?;
        let mut board_catalog =
            BoardCatalog::from_archive_with_triggers(pack.body, Some(&triggers))?;
        let symbols = board_catalog.symbols;
        let battlefield_might_auras = crate::symbols::CardRuleTable::from_grouped(
            pack.body.cards.len(),
            battlefield_might_buckets,
            |spec| crate::symbols::zone_kind_mask(&spec.active_zones),
        );
        let completed_play_events = [
            "immediate_completed_play",
            "completed_play_before_observers",
            "play_card",
            "completed_play",
            "completed_play_with_return",
            "completed_play_after_observers",
        ]
        .map(|name| events.get(name).copied());
        let runes = RuneRules::read(pack, zones)?.configured(pack.body, zones, version);
        let hidden_template = crate::hidden::HiddenTemplate::from_pack(pack.body, &runes)?;
        let deployment = Deployments::from_pack(pack.body, zones)?;
        let spells = Spells::from_pack(pack.body, zones)?;
        let dynamic_battlefield = dynamic_battlefield::DynamicBattlefield::read(pack.body)?;
        let gear_activations = GearActivations::read(pack.body)?;
        let granted_equipment = granted_equipment::GrantedEquipment::read(pack.body)?;
        let showdown_members = ShowdownMemberRules::from_archive(pack.body, zones)?;
        let turn_template = crate::turn::TurnFlowTemplate::from_pack(pack.body)?;
        if let Some(catalog) = Arc::get_mut(&mut board_catalog) {
            for card in spells.unhandled_payment_source_cards() {
                catalog.add_card_flag(card, crate::board_view::RULE_UNHANDLED_PAYMENT_SOURCE);
            }
            for card in deployment.legend_resources().activation_cards() {
                catalog.add_card_flag(card, crate::board_view::RULE_LEGEND_RESOURCE);
            }
            let (aura_table, aura_mask) = gear_activations.aura_rule_info();
            if !aura_table.is_empty() {
                catalog.add_non_public_flag_if_needed(aura_mask, crate::board_view::RULE_GEAR_AURA);
                for idx in 0..pack.body.cards.len() {
                    let def = CardDefId(idx as u32);
                    if aura_table.contains_key(def) {
                        catalog.add_card_flag(def, crate::board_view::RULE_GEAR_AURA);
                    }
                }
            }
            if let Some((card, mask)) = showdown_members.witness_rule_info() {
                catalog.add_card_flag(card, crate::board_view::RULE_WITNESS_MIGHT);
                catalog.add_non_public_flag_if_needed(mask, crate::board_view::RULE_WITNESS_MIGHT);
            }
            if !battlefield_might_auras.is_empty() {
                catalog.add_non_public_flag_if_needed(
                    battlefield_might_auras.active_zone_mask(),
                    crate::board_view::RULE_EXCHANGE_MIGHT,
                );
                for idx in 0..pack.body.cards.len() {
                    let def = CardDefId(idx as u32);
                    if battlefield_might_auras.contains_key(def) {
                        catalog.add_card_flag(def, crate::board_view::RULE_EXCHANGE_MIGHT);
                    }
                }
            }
            let (dyn_cards, dyn_mask) = dynamic_battlefield.aura_cards();
            let mut has_dyn = false;
            for card in dyn_cards {
                has_dyn = true;
                catalog.add_card_flag(card, crate::board_view::RULE_DYNBF_AURA);
            }
            if has_dyn {
                catalog.add_non_public_flag_if_needed(dyn_mask, crate::board_view::RULE_DYNBF_AURA);
            }
            for card in granted_equipment.provider_cards() {
                catalog.add_card_flag(card, crate::board_view::RULE_GRANTED_EQUIP);
            }
            let (own_masks, timing_zone_masks) = gear_activations.own_timing_rule_info();
            let gear_act_bits = [
                crate::board_view::RULE_GEAR_ACT_MAIN,
                crate::board_view::RULE_GEAR_ACT_ACTION,
                crate::board_view::RULE_GEAR_ACT_REACTION,
            ];
            for (bit_idx, &bit) in gear_act_bits.iter().enumerate() {
                if timing_zone_masks[bit_idx] != 0 {
                    catalog.add_non_public_flag_if_needed(timing_zone_masks[bit_idx], bit);
                }
            }
            for (idx, &mask) in own_masks.iter().enumerate() {
                if mask != 0 {
                    let mut bits = 0u64;
                    if (mask & (1 << 0)) != 0 {
                        bits |= gear_act_bits[0];
                    }
                    if (mask & (1 << 1)) != 0 {
                        bits |= gear_act_bits[1];
                    }
                    if (mask & (1 << 2)) != 0 {
                        bits |= gear_act_bits[2];
                    }
                    catalog.add_card_flag(CardDefId(idx as u32), bits);
                }
            }
        }
        let rune_exhaust_sensitive_cards =
            compute_rune_exhaust_sensitive_cards(pack.body, deployment.legend_resources());
        Ok(Arc::new(Self {
            explicit_deflect: false,
            compat: crate::compat::ReplayCompatEra::CURRENT,
            symbols,
            battlefield_might_auras,
            pack_sha256: pack.header.content_sha256,
            zones,
            event_rune_recycled: events.get("rune_recycled").copied(),
            events,
            event_names,
            static_specs,
            redirects: redirects.into(),
            board_catalog,
            disclosure_cards: disclosure_cards.into(),
            replacement_cards: replacement_cards.into(),
            completed_play_events,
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
            dynamic_battlefield,
            gear_activations,
            granted_equipment,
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
            runes,
            hidden_template,
            spells,
            deployment,
            rune_exhaust_sensitive_cards,
            combat: CombatApplication::from_archive(pack.body, zones)?,
            battlefield_effects: BattlefieldEffects::from_archive_with_payment(
                pack.body, zones, version,
            )?,
            damage: damage_rules::DamageRules::read(pack.body)?,
            showdown_members,
            triggers,
            turn_template,
        }))
    }

    pub(crate) fn enable_compat(&mut self, era: crate::compat::ReplayCompatEra) {
        self.compat.insert(era);
        self.deployment.compat.insert(era);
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
    rune_exhaust_ballot_safe: bool,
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

impl<'p, R> Duel<'p, R> {
    /// Replace the match RNG while preserving the exact physical world, hidden cards, and ballots.
    pub fn with_rng<R2>(self, rng: R2) -> Duel<'p, R2> {
        Duel {
            pack: self.pack,
            rules: self.rules,
            entry: self.entry.with_rng(rng),
            registered_main: self.registered_main,
            turn: self.turn,
            resources: self.resources,
            board: self.board,
            hidden: self.hidden,
            runtime_layers: self.runtime_layers,
            added_legends: self.added_legends,
            layer_sequence: self.layer_sequence,
            move_contests: self.move_contests,
            facts: self.facts,
            mighty: self.mighty,
            watched_runes: self.watched_runes,
            fields: self.fields,
            additional_battlefield: self.additional_battlefield,
            board_resolution: self.board_resolution,
            damage_effects: self.damage_effects,
            reflexive_play: self.reflexive_play,
            linked_banish: self.linked_banish,
            turn_effects: self.turn_effects,
            battlefield_exchange: self.battlefield_exchange,
            borrowed_units: self.borrowed_units,
            token_plays: self.token_plays,
            predict: self.predict,
            prediction_request: self.prediction_request,
            equipment_detach: self.equipment_detach,
            equipment_copies: self.equipment_copies,
            equipment_followups: self.equipment_followups,
            split_damage: self.split_damage,
            counter_energy: self.counter_energy,
            producer_fee: self.producer_fee,
            instructed_units: self.instructed_units,
            instructed_spells: self.instructed_spells,
            deck_inspection: self.deck_inspection,
            inspection_pause: self.inspection_pause,
            reveal_result: self.reveal_result,
            revealed_hand_choice: self.revealed_hand_choice,
            private_hand_selection: self.private_hand_selection,
            showdown_ledger: self.showdown_ledger,
            uncontrolled_conquest: self.uncontrolled_conquest,
            combat_role_order: self.combat_role_order,
            combat_victory_dispatched: self.combat_victory_dispatched,
            pending_triggers: self.pending_triggers,
            payment_triggers: self.payment_triggers,
            usage: self.usage,
            resolving: self.resolving,
            repeat_execution: self.repeat_execution,
            ordinals: self.ordinals,
            pending_tag: self.pending_tag,
            completed_ordinals: self.completed_ordinals,
            threshold: self.threshold,
            deck_actions: self.deck_actions,
            successful_draws: self.successful_draws,
            point_prevention: self.point_prevention,
            protected_chain: self.protected_chain,
            information: self.information,
            show_off: self.show_off,
            optional_move: self.optional_move,
            rune_exhaust_ballot_safe: self.rune_exhaust_ballot_safe,
            pending_control: self.pending_control,
            pending_move_fee: self.pending_move_fee,
            unit_copies: self.unit_copies,
            information_events: self.information_events,
            terminal_after_effect: self.terminal_after_effect,
            beginning_dispatched: self.beginning_dispatched,
            projected_choice: self.projected_choice,
            priority_buffers: self.priority_buffers,
            priority_sequence: self.priority_sequence,
            causal: self.causal,
        }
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
        let turn = TurnFlow::from_opening_with_template(&rules.turn_template, &entry)?;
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
        let mighty = mighty::Mighty::read(&rules.symbols, &entry.world, &rules.triggers);
        let hidden = HiddenCards::from_template(pack.body, &rules.hidden_template, zones);
        let rune_exhaust_ballot_safe = !entry.world.entities().any(|(_, state)| {
            rules
                .rune_exhaust_sensitive_cards
                .get(state.definition.0 as usize)
                .copied()
                .unwrap_or(false)
        });
        let mut game = Self {
            pack: pack.body,
            rules,
            entry,
            registered_main: None,
            turn,
            resources: ResourcePools::default(),
            board,
            hidden,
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
            rune_exhaust_ballot_safe,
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

    #[inline]
    pub(super) fn observer_cache(&self, seat: SeatId) -> Option<&ObservationCache> {
        self.entry.observers.get(usize::from(seat.index()))
    }

    /// Fork an open priority observation for hidden-information regression tests.
    #[cfg(feature = "privacy-test-support")]
    #[doc(hidden)]
    pub fn privacy_test_fork_with_definitions(
        &self,
        replacements: &[(tcg_core::EntityId, tcg_core::CardDefId)],
    ) -> Result<Self> {
        let mut fork = self.clone();
        fork.rune_exhaust_ballot_safe = false;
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
        if self.information.has_departures_to_prune() {
            self.information.prune_departures(world);
        }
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
        let override_mask = visibility.override_zone_mask();
        if override_mask != 0 {
            ObservationCache::rebuild_all_masked(
                &mut self.entry.observers,
                world,
                ballot,
                override_mask,
                |seat, entity, location, zone| visibility.for_entity(seat, entity, location, zone),
            )?;
        } else {
            ObservationCache::rebuild_all_default(&mut self.entry.observers, world, ballot)?;
        }
        self.project_attachment_faces();
        Ok(())
    }

    pub(super) fn rune_exhaust_ballot_is_safe(&self, actor: SeatId) -> bool {
        if self.rune_exhaust_ballot_safe {
            return true;
        }
        let sensitive = &self.rules.rune_exhaust_sensitive_cards;
        let world = self.world();
        let zones = self.zones();
        let check_zone = |zone: ZoneId| {
            world.members(zone).unwrap_or_default().iter().any(|&id| {
                world.entity(id).is_some_and(|state| {
                    sensitive
                        .get(state.definition.0 as usize)
                        .copied()
                        .unwrap_or(false)
                })
            })
        };
        for role in [
            SeatZone::Hand,
            SeatZone::Champion,
            SeatZone::Trash,
            SeatZone::Banish,
        ] {
            if zones.owned(actor, role).is_some_and(check_zone) {
                return false;
            }
        }
        for seat_idx in 0..world.seat_count() {
            if let Some(seat) = SeatId::new(seat_idx) {
                for role in [SeatZone::Legend, SeatZone::Base, SeatZone::Runes] {
                    if zones.owned(seat, role).is_some_and(check_zone) {
                        return false;
                    }
                }
            }
        }
        for field in self.battlefield_control() {
            if check_zone(field.site) {
                return false;
            }
        }
        if check_zone(zones.battlefield_cards) {
            return false;
        }
        if self.hidden.has_placements(actor) {
            for &zone in &zones.concealed {
                if check_zone(zone) {
                    return false;
                }
            }
        }
        true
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

fn compute_rune_exhaust_sensitive_cards(
    pack: &ArchivedGamePack,
    legends: &crate::legend_resources::LegendResources<'_>,
) -> Arc<[bool]> {
    let player_resource_tag = tcg_pack::symbol_tag("player_resource");
    let orientation_tag = tcg_pack::symbol_tag("orientation");
    let resource_field_tag = tcg_pack::symbol_tag("resource");
    let mut rune_zone_sym_idx: Option<u32> = None;
    let mut energy_sym_idx: Option<u32> = None;
    for (idx, sym) in pack.schema.symbols.iter().enumerate() {
        let Some(kind) = pack.strings.get(sym.kind.to_native() as usize) else {
            continue;
        };
        let Some(name) = pack.strings.get(sym.name.to_native() as usize) else {
            continue;
        };
        if kind.as_str() == "zone" && name.as_str() == "runes" {
            rune_zone_sym_idx = Some(idx as u32);
        } else if kind.as_str() == "resource" && name.as_str() == "energy" {
            energy_sym_idx = Some(idx as u32);
        }
    }
    let mut sensitive = vec![false; pack.cards.len()];
    for (index, card) in pack.cards.iter().enumerate() {
        let def = CardDefId(index as u32);
        if legends.card_is_rune_exhaust_sensitive(def) {
            sensitive[index] = true;
            continue;
        }
        let start = card.slots.start.to_native();
        let end = start + card.slots.len.to_native();
        for slot in start..end {
            let entry = &pack.bytecode.slots[slot as usize];
            if !matches!(entry.status, tcg_pack::ArchivedSlotStatus::Executable) {
                continue;
            }
            let Ok(program) = tcg_ir::RuleProgram::new(pack, slot) else {
                continue;
            };
            if program.has_node_tag(player_resource_tag) {
                let node_start = entry.nodes.start.to_native() as usize;
                let node_len = entry.nodes.len.to_native() as usize;
                let reads_energy = (0..node_len).any(|local_idx| {
                    let Some(node) = pack.expressions.nodes.get(node_start + local_idx) else {
                        return false;
                    };
                    if node.tag.to_native() != player_resource_tag {
                        return false;
                    }
                    let Ok(fields) = program.node_fields(local_idx as u32) else {
                        return true;
                    };
                    fields.iter().any(|cell| {
                        cell.key.to_native() == resource_field_tag
                            && match cell.value {
                                tcg_pack::ArchivedCellValue::Symbol(sym_idx) => {
                                    energy_sym_idx.is_none_or(|e| sym_idx.to_native() == e)
                                }
                                _ => true,
                            }
                    })
                });
                if reads_energy {
                    sensitive[index] = true;
                    break;
                }
            }
            if program.has_node_tag(orientation_tag)
                && let Some(rune_sym) = rune_zone_sym_idx
            {
                let op_start = entry.operands.start.to_native() as usize;
                let op_end = op_start + entry.operands.len.to_native() as usize;
                if pack
                    .expressions
                    .operands
                    .get(op_start..op_end)
                    .is_some_and(|ops| {
                        ops.iter().any(|cell| {
                            matches!(
                                cell.value,
                                tcg_pack::ArchivedCellValue::Symbol(idx)
                                    if idx.to_native() == rune_sym
                            )
                        })
                    })
                {
                    sensitive[index] = true;
                    break;
                }
            }
        }
    }
    sensitive.into()
}
