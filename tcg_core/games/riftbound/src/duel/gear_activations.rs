//! Native, deferred Gear abilities with a checked resource and optional self-exhaust cost.

use tcg_core::{
    derived::{LayerDuration, LayerOp, LayerPredicate},
    play::{
        self, Payment, PaymentContext, PlayError, PlayPolicy, PlayRequest, TargetSelection,
        TargetSpec,
    },
    usage::{UsageReset, UsageScope},
};
use tcg_ir::{
    activation_spec::{ActivationSpecRef, read_activation_spec},
    eval::EvalContext,
    play_spec::{ObjectCostActionRef, PaymentRef, TimingRef},
    static_spec::{StaticSpecRef, read_static_spec},
    vm::{Bindings, TargetBindings, VmModifier},
};
use tcg_pack::{ArchivedSlotKind, ArchivedSlotStatus, symbol_tag};

use super::*;
use crate::{
    empower::EmpowerRules,
    legend_resources::{SpendContext, SpendPurpose},
    priority::Timing,
    resources::{BoxCost, PowerRequirement, RuneDomain},
    setup::READY,
    triggers::zone_ballot::deflect::DeflectFunds,
    turn::EXHAUSTED,
};

pub(super) const SELF_EXHAUST: u16 = 0x35;
const RECYCLE_TRASH: u16 = 0x36;
const DISCARD_HAND: u16 = 0x3c;
const DESTROY_UNIT: u16 = 0x3d;
const BANISH_SOURCE: u16 = 0x3e;
const EXHAUST_UNIT: u16 = 0x37;
const SELF_DISEMPOWER: u16 = 0x38;
const SELF_DESTROY: u16 = 0x3a;
const EXHAUST_DONOR: u16 = 0x3b;
const SELF_REMOVE_BUFF: u16 = 0x3f;
static EMPTY_BINDINGS: Bindings = Bindings::new();
static EMPTY_TARGETS: TargetBindings = TargetBindings::new();

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ActivatedGear {
    pub paid: play::PaidPlay,
    pub definition: CardDefId,
    pub(super) base_energy: Option<i32>,
    pub(super) slot: u16,
    pub(crate) targets: TargetBindings,
    pub(crate) declared: Vec<EntityRef>,
    pub(super) move_destination: Option<ZoneId>,
    pub(super) source_destination: Option<ZoneId>,
    pub(super) allows_concealed_targets: bool,
}

impl ActivatedGear {
    pub(super) fn granted(
        paid: play::PaidPlay,
        definition: CardDefId,
        slot: u16,
        targets: TargetBindings,
        declared: Vec<EntityRef>,
    ) -> Self {
        Self {
            paid,
            definition,
            base_energy: Some(0),
            slot,
            targets,
            declared,
            move_destination: None,
            source_destination: None,
            allows_concealed_targets: false,
        }
    }

    pub(super) fn start<'p>(&self, pack: &'p ArchivedGamePack, id: ChainId) -> Result<Vm<'p>> {
        let vm = Vm::new(
            pack,
            self.definition,
            u32::from(self.slot),
            Origin {
                actor: self.paid.actor,
                source: self.paid.source,
                chain_item: Some(id.get()),
            },
            self.targets.clone(),
            Vec::new(),
        )?;
        if let Some(objects) = self
            .paid
            .receipt
            .stages
            .iter()
            .flatten()
            .find_map(|payment| match payment {
                tcg_core::play::PaymentFact::Objects {
                    action: EXHAUST_DONOR,
                    selected,
                } => Some(selected.clone()),
                _ => None,
            })
            && read_activation_spec(pack, self.definition, u32::from(self.slot))
                .map_err(|_| BallotError::InvalidOption)?
                .is_some_and(|spec| {
                    spec.cost.stages.iter().flat_map(|s| &s.payments).any(|p| {
                        matches!(
                            p,
                            PaymentRef::Object {
                                bind: Some(_),
                                count: [1, 1],
                                ..
                            }
                        )
                    })
                })
        {
            return Ok(vm.with_activation_payment(objects)?);
        }
        Ok(vm)
    }
}

#[derive(Clone, Copy)]
pub(super) enum AuraTargetScope {
    SelfOnly,
    AttachedHost,
    BoardZones,
}

#[derive(Clone)]
pub(super) struct GearActivations<'p> {
    profiles: Vec<Profile<'p>>,
    slot_to_profile: Vec<(u16, u16)>,
    card_profiles: Vec<(u16, u16)>,
    card_own_timing_mask: Vec<u8>,
    own_timing_zone_masks: [u128; 3],
    grants: Vec<usize>,
    card_is_grant_donor: Vec<bool>,
    grant_donor_defs: Vec<CardDefId>,
    grant_donor_zone_mask: u128,
    aura_table: crate::symbols::CardRuleTable<(AuraTargetScope, StaticSpecRef<'p>)>,
    board_target_zone_mask: u128,
    pub(super) tags: Vec<&'p str>,
}

#[derive(Clone)]
struct Profile<'p> {
    spec: ActivationSpecRef<'p>,
    providers: Vec<StaticSpecRef<'p>>,
    slot: u16,
    aura: Option<StaticSpecRef<'p>>,
    caps: ActivationCaps,
    donor_filter: Option<u32>,
    timing: Timing,
    exhausts_source: bool,
    offers_exhaust_price: bool,
    target_priced: bool,
    active_zone_mask: u128,
    target_zone_mask: u128,
    destroy_cost_zone_mask: u128,
}

impl Profile<'_> {
    fn new<'p>(
        pack: &'p ArchivedGamePack,
        spec: ActivationSpecRef<'p>,
        providers: Vec<StaticSpecRef<'p>>,
        slot: u16,
        aura: Option<StaticSpecRef<'p>>,
        caps: ActivationCaps,
        donor_filter: Option<u32>,
    ) -> Profile<'p> {
        let timing = if matches!(spec.timing, TimingRef::Named(t) if t.name == "reaction") {
            Timing::Reaction
        } else if matches!(spec.timing, TimingRef::Named(t) if t.name == "action") {
            Timing::Action
        } else {
            Timing::Main
        };
        let exhausts_source = spec
            .cost
            .stages
            .iter()
            .flat_map(|stage| &stage.payments)
            .any(|payment| {
                matches!(payment, PaymentRef::Object {
                    action: ObjectCostActionRef::Exhaust, candidates, count: [1, 1], ..
                } if spec.program().is_self_filter(candidates.index) == Some(true))
            });
        let offers_exhaust_price = spec.cost.stages[0].payments.iter().any(|payment| {
            matches!(
                payment,
                PaymentRef::Object {
                    action: ObjectCostActionRef::Exhaust,
                    count: [0, 1],
                    bind: Some(_),
                    ..
                }
            )
        });
        let target_priced = caps.is_equip
            && spec.cost.stages[0].payments.iter().any(|payment| {
                matches!(payment, PaymentRef::Resource { resource, amount, .. }
                if resource.name == "energy"
                    && spec.program().node_tag(amount.index) != Some(symbol_tag("constant")))
            });
        let active_zone_mask = crate::symbols::zone_kind_mask(&spec.active_zones);
        let target_zone_mask = spec.targets.first().map_or(u128::MAX, |target| {
            tcg_ir::eval::filter_zone_kind_mask(pack, spec.program(), target.item_filter.index)
        });
        let destroy_cost_zone_mask = if caps.consumes_source != SourceConsumption::Destroy {
            spec.cost.stages[0]
                .payments
                .iter()
                .find_map(|payment| match payment {
                    PaymentRef::Object {
                        action: ObjectCostActionRef::Destroy,
                        candidates,
                        ..
                    } => Some(tcg_ir::eval::filter_zone_kind_mask(
                        pack,
                        spec.program(),
                        candidates.index,
                    )),
                    _ => None,
                })
                .unwrap_or(u128::MAX)
        } else {
            u128::MAX
        };
        Profile {
            spec,
            providers,
            slot,
            aura,
            caps,
            donor_filter,
            timing,
            exhausts_source,
            offers_exhaust_price,
            target_priced,
            active_zone_mask,
            target_zone_mask,
            destroy_cost_zone_mask,
        }
    }

    #[inline]
    fn exhausts_source(&self) -> bool {
        self.exhausts_source
    }

    #[inline]
    fn timing(&self) -> Timing {
        self.timing
    }

    fn usage_attempt(&self, actor: SeatId, source: EntityRef, turn: u32) -> UsageAttempt {
        let turn = u64::from(turn);
        UsageAttempt {
            actor,
            source,
            ability: u32::from(self.slot),
            clock: UsageClock {
                turn,
                round: turn.div_ceil(2),
            },
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct ActivationPrice {
    pub energy: u32,
    pub power: u32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum EquipPrice {
    Power,
    Exhaust(EntityRef),
}

impl EquipPrice {
    fn payer(self) -> Option<EntityRef> {
        match self {
            Self::Power => None,
            Self::Exhaust(unit) => Some(unit),
        }
    }
}

struct ActivationPlan {
    option: GearActivationOption,
    request: PlayRequest,
    choices: Option<Vec<ActivationPrice>>,
    card_cost: Option<ActivationCardCost>,
    exhaust: Option<ActivationExhaust>,
}

struct ActivationExhaust {
    filter: u32,
    candidates: Vec<EntityRef>,
}

pub(super) struct ActivationCardCost {
    pub count: u16,
    pub candidates: Vec<EntityRef>,
    filter: u32,
    route: Option<(ZoneId, ZoneId)>,
    action: u16,
}

pub(super) enum WeaponmasterOffers {
    Immediate,
    Alternatives(Vec<EquipPrice>),
    Recycle(ActivationCardCost),
}

impl ActivationCardCost {
    pub(super) const fn is_recycle(&self) -> bool {
        self.action == RECYCLE_TRASH
    }

    fn payment(&self, selected: &[EntityRef]) -> Result<Payment> {
        let objects: Vec<_> = self
            .candidates
            .iter()
            .copied()
            .filter(|object| selected.contains(object))
            .collect();
        if selected.len() != usize::from(self.count) || selected.len() != objects.len() {
            return Err(BallotError::InvalidOption.into());
        }
        Ok(Payment::Objects {
            action: self.action,
            selection: TargetSelection {
                spec: TargetSpec {
                    count: [self.count; 2],
                    filter: self.filter,
                    group_constraint: None,
                },
                objects,
            },
        })
    }
}

/// How an activated ability consumes its own source as part of paying its cost.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum SourceConsumption {
    None,
    /// Cost destroys its own source (`allow_consumed_source` + `Destroy(self)`).
    Destroy,
    /// Cost banishes its own source (`allow_consumed_source` + `Move(self -> banish)`).
    Banish,
}

/// Special movement path required during declaration or resolution of an activation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ActivationMoveRoute {
    None,
    /// Source and target exchange board positions (`id == "rules-swap"`).
    ExchangePositions,
    /// Legend-zone relocation: choose destination battlefield from base, or recall to base (`move_from_or_to_base`).
    RelocateFromLegend,
    /// Must exhaust a friendly donor distinct from the target (bound exhaust donor + 1 target).
    DistinctDonor,
}

/// Pre-resolution target revalidation policy when a targeted activation pops off the chain.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum TargetResolutionPolicy {
    /// Non-targeted activation.
    None,
    /// Classic targeted activation: source stays on board/legend, target stays present (or concealed if allowed), and declared move remains valid.
    BoardPresence,
    /// Filter-based targeted activation: retain targets matching the resolver filter; fizzle if none remain.
    RetainNonEmpty,
    /// Independent multi-step or source-consuming activation (e.g. `bloodharbor-ripper` / `divining-shells`): filter remaining targets but still resolve independent steps if none remain.
    RetainIndependent,
}

/// Orthogonal capabilities derived declaratively from `ActivationSpecRef` (replaces the legacy 38-variant `BodyProfile`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct ActivationCaps {
    /// Equipment attachment ability (`id == "rules-equip"`).
    is_equip: bool,
    /// Named tag selection ability (`id == "rules-named-tag"`).
    is_named_tag: bool,
    /// Self-empower activation (single `add_counters(self, empowered, 1)` used for empower auras and discounts).
    is_empower_self: bool,
    /// Legend multi-target orientation group (`set_group_orientation` + energy + self-exhaust).
    is_orient_group: bool,
    /// Showdown recall legend ability (`dialect_op == RECALL_OPERATION`; own turn only, targets showdown battlefield).
    showdown_recall: bool,
    /// Allows concealed / champion-zone targets and supports three-instruction return-to-hand replay bindings.
    allows_concealed_targets: bool,
    /// Includes an extra card-selection object cost (discard, recycle, or destroy non-self unit).
    has_card_cost: bool,
    /// How the activation consumes its own source.
    consumes_source: SourceConsumption,
    /// Special movement path, if any.
    move_route: ActivationMoveRoute,
    /// Pre-resolution target revalidation policy.
    target_resolution: TargetResolutionPolicy,
    /// Historical replay compatibility mask hiding this activation on older frozen packs.
    compat_hide: crate::compat::ReplayCompatEra,
    /// Also hide this activation on pre-Wave-3 archived packs (`is_pre_wave_three`).
    hide_pre_wave_three: bool,
}

fn validate_granted_spec(spec: &ActivationSpecRef<'_>) -> Option<ActivationCaps> {
    let valid = !spec.allow_consumed_source
        && !spec.objects_before_targets
        && matches!(spec.timing, TimingRef::Named(timing) if timing.name == "own_main_priority")
        && spec.usage_limit.is_none_or(|limit| {
            limit.scope == UsageScope::PerEntityPerPlayer && limit.reset == UsageReset::PerTurn
        })
        && matches!(spec.cost.stages.as_slice(), [stage] if stage.payments.iter().all(|payment| {
            matches!(
                payment,
                PaymentRef::Resource { .. }
                    | PaymentRef::AnyResource { .. }
                    | PaymentRef::Object {
                        action: ObjectCostActionRef::Exhaust,
                        count: [1, 1],
                        bind: None,
                        ..
                    }
            )
        }))
        && match spec.targets.as_slice() {
            [] => true,
            [target] => target.count == [1, 1] && target.group_constraint.is_none(),
            _ => false,
        };
    valid.then_some(ActivationCaps {
        is_equip: false,
        is_named_tag: false,
        is_empower_self: false,
        is_orient_group: false,
        showdown_recall: false,
        allows_concealed_targets: false,
        has_card_cost: false,
        consumes_source: SourceConsumption::None,
        move_route: ActivationMoveRoute::None,
        target_resolution: if spec.targets.is_empty() {
            TargetResolutionPolicy::None
        } else {
            TargetResolutionPolicy::BoardPresence
        },
        compat_hide: crate::compat::ReplayCompatEra::CURRENT,
        hide_pre_wave_three: false,
    })
}

fn classify_activation(
    pack: &ArchivedGamePack,
    spec: &ActivationSpecRef<'_>,
    legend_source: bool,
) -> Option<ActivationCaps> {
    if spec.body.is_empty()
        || spec.active_zones.is_empty()
        || !spec.active_zones.iter().all(|zone| {
            matches!(zone.name, "base" | "battlefield" | "legend")
                && ((zone.name == "legend") == legend_source)
        })
        || !match spec.timing {
            TimingRef::Inherit => true,
            TimingRef::Named(timing) => {
                matches!(timing.name, "own_main_priority" | "action" | "reaction")
            }
            _ => false,
        }
        || !spec.usage_limit.is_none_or(|limit| {
            matches!(
                limit.scope,
                UsageScope::PerIncarnation | UsageScope::PerEntityPerPlayer
            ) && limit.reset == UsageReset::PerTurn
        })
    {
        return None;
    }
    let program = spec.program();
    if program.is_pure_add_resource_body(&spec.body) {
        return None;
    }
    let is_equip = spec.id.value == "rules-equip";
    let is_named_tag = spec.id.value == "rules-named-tag";
    let is_orient_group = matches!(spec.active_zones.as_slice(), [zone] if zone.name == "legend")
        && matches!(spec.body.as_slice(), [op] if program.emits_intent_tag(*op, "set_group_orientation"))
        && matches!(spec.cost.stages.as_slice(), [stage] if matches!(stage.payments.as_slice(),
            [
                PaymentRef::Resource { resource, .. },
                PaymentRef::Object {
                    action: ObjectCostActionRef::Exhaust,
                    candidates,
                    count: [1, 1],
                    bind: None,
                }
            ] if resource.name == "energy" && program.is_self_filter(candidates.index) == Some(true)
        ));
    let targeted = match spec.targets.as_slice() {
        [] => false,
        [target]
            if (target.count == [1, 1] || (is_orient_group && target.count == [2, 2]))
                && target.group_constraint.is_none()
                && target.stat_budget.is_none()
                && target.distinct_zones.is_none()
                && target.count_at_most_stat.is_none() =>
        {
            true
        }
        _ => return None,
    };
    let [stage] = spec.cost.stages.as_slice() else {
        return None;
    };
    let mut consumes_source = SourceConsumption::None;
    let mut card_costs = 0usize;
    let mut has_bound_exhaust_donor = false;
    for payment in &stage.payments {
        match payment {
            PaymentRef::Resource { .. } | PaymentRef::AnyResource { .. } => {}
            PaymentRef::Object {
                action: ObjectCostActionRef::Exhaust,
                count: [1, 1],
                bind,
                ..
            } => {
                if bind.is_some() {
                    has_bound_exhaust_donor = true;
                }
            }
            PaymentRef::Object {
                action: ObjectCostActionRef::Exhaust,
                count: [0, 1],
                bind: Some(_),
                ..
            } if is_equip => {}
            PaymentRef::Object {
                action: ObjectCostActionRef::RemoveCounter { counter, .. },
                candidates,
                count: [1, 1],
                bind: None,
            } if matches!(counter.name, "buff" | "empowered")
                && program.is_self_filter(candidates.index) == Some(true) => {}
            PaymentRef::Object {
                action: ObjectCostActionRef::Destroy,
                candidates,
                count: [1, 1],
                bind: None,
            } => match program.is_self_filter(candidates.index) {
                Some(true)
                    if spec.allow_consumed_source && consumes_source == SourceConsumption::None =>
                {
                    consumes_source = SourceConsumption::Destroy;
                }
                Some(false) => card_costs += 1,
                _ => return None,
            },
            PaymentRef::Object {
                action: ObjectCostActionRef::Move { .. },
                candidates,
                count: [1, 1],
                bind: None,
            } if spec.allow_consumed_source
                && consumes_source == SourceConsumption::None
                && program.is_self_filter(candidates.index) == Some(true) =>
            {
                consumes_source = SourceConsumption::Banish;
            }
            PaymentRef::Object {
                action: ObjectCostActionRef::Discard | ObjectCostActionRef::Recycle { .. },
                count: [minimum, maximum],
                bind: None,
                ..
            } if minimum == maximum && *minimum > 0 => {
                card_costs += 1;
            }
            _ => return None,
        }
    }
    if card_costs > 1 || (consumes_source != SourceConsumption::None && card_costs > 0) {
        return None;
    }

    let is_empower_self = !targeted
        && matches!(
            spec.body.as_slice(),
            [op] if program.emits_self_counter_constant(pack, *op, "empowered", 1)
        );
    let showdown_recall = pack_symbol(pack, "dialect_op", super::legend_combat::RECALL_OPERATION)
        .is_some_and(|op| program.single_dialect_op(&spec.body) == Some(op));
    let allows_concealed_targets = targeted && program.body_returns_to_owner(&spec.body);
    let move_route = if targeted && spec.id.value == "rules-swap" {
        ActivationMoveRoute::ExchangePositions
    } else if targeted && legend_source && spec.targets[0].bind.value == "move_from_or_to_base" {
        ActivationMoveRoute::RelocateFromLegend
    } else if targeted && has_bound_exhaust_donor {
        ActivationMoveRoute::DistinctDonor
    } else {
        ActivationMoveRoute::None
    };

    let spends_experience = stage.payments.iter().any(|payment| {
        matches!(
            payment,
            PaymentRef::Resource { resource, .. } if resource.name == "experience"
        )
    });
    let wave_six_only = crate::compat::is_wave_six_only_activation(
        spec,
        is_empower_self,
        consumes_source == SourceConsumption::Destroy,
        consumes_source == SourceConsumption::Banish,
    );
    let target_resolution = if !targeted {
        TargetResolutionPolicy::None
    } else if is_equip
        || is_named_tag
        || showdown_recall
        || allows_concealed_targets
        || move_route != ActivationMoveRoute::None
    {
        TargetResolutionPolicy::BoardPresence
    } else if is_orient_group || (legend_source && spends_experience) {
        TargetResolutionPolicy::RetainNonEmpty
    } else if consumes_source != SourceConsumption::None
        || wave_six_only
        || (spec.body.len() > 1 && program.first_nested_intent_tag(spec.body[0]).is_some())
    {
        TargetResolutionPolicy::RetainIndependent
    } else {
        TargetResolutionPolicy::BoardPresence
    };

    let mut compat_hide = crate::compat::ReplayCompatEra::CURRENT;
    if is_orient_group {
        compat_hide.insert(crate::compat::ReplayCompatEra::LEGACY_PROJECTION);
    }
    if is_empower_self && spec.allow_consumed_source {
        compat_hide.insert(crate::compat::ReplayCompatEra::PRIOR_WAVE_FOUR);
    }
    if wave_six_only {
        compat_hide.insert(crate::compat::ReplayCompatEra::PRIOR_WAVE_SIX);
    }

    Some(ActivationCaps {
        is_equip,
        is_named_tag,
        is_empower_self,
        is_orient_group,
        showdown_recall,
        allows_concealed_targets,
        has_card_cost: card_costs > 0,
        consumes_source,
        move_route,
        target_resolution,
        compat_hide,
        hide_pre_wave_three: wave_six_only,
    })
}

fn exhaust_donor_filter(spec: &ActivationSpecRef<'_>) -> Option<u32> {
    let [stage] = spec.cost.stages.as_slice() else {
        return None;
    };
    let has_bound_cost = stage.payments.iter().any(|payment| {
        matches!(
            payment,
            PaymentRef::Object {
                action: ObjectCostActionRef::Exhaust,
                count: [1, 1],
                bind: Some(_),
                ..
            }
        )
    });
    let mut donors = stage.payments.iter().filter_map(|payment| match payment {
        PaymentRef::Object {
            action: ObjectCostActionRef::Exhaust,
            candidates,
            count: [1, 1],
            bind,
        } if bind.is_some()
            || (!has_bound_cost
                && spec.program().is_self_filter(candidates.index) == Some(false)) =>
        {
            Some(candidates.index)
        }
        _ => None,
    });
    let donor = donors.next()?;
    donors.next().is_none().then_some(donor)
}

fn target_priced(profile: &Profile<'_>) -> bool {
    profile.caps.is_equip
        && profile.spec.cost.stages[0].payments.iter().any(|payment| {
            matches!(payment, PaymentRef::Resource { resource, amount, .. }
            if resource.name == "energy"
                && profile.spec.program().node_tag(amount.index) != Some(symbol_tag("constant")))
        })
}

fn offers_exhaust_price(spec: &ActivationSpecRef<'_>) -> bool {
    spec.cost.stages[0].payments.iter().any(|payment| {
        matches!(
            payment,
            PaymentRef::Object {
                action: ObjectCostActionRef::Exhaust,
                count: [0, 1],
                bind: Some(_),
                ..
            }
        )
    })
}

#[derive(Clone, Copy, Default)]
struct ActivationElection {
    discounted: Option<ActivationPrice>,
    host: Option<EntityRef>,
    equipment: Option<EquipPrice>,
    weaponmaster: bool,
}

impl<'p> GearActivations<'p> {
    pub(super) fn read(pack: &'p ArchivedGamePack) -> Result<Self> {
        let gear =
            pack_symbol(pack, "card_type", "gear").ok_or(MatchError::MissingSymbol("gear"))?;
        let unit =
            pack_symbol(pack, "card_type", "unit").ok_or(MatchError::MissingSymbol("unit"))?;
        let legend =
            pack_symbol(pack, "card_type", "legend").ok_or(MatchError::MissingSymbol("legend"))?;
        let spell = pack_symbol(pack, "card_type", "spell");
        let mut profiles = Vec::new();
        let mut grants = Vec::new();
        for (index, card) in pack.cards.iter().enumerate() {
            let definition = CardDefId(u32::try_from(index)?);
            let start = card.slots.start.to_native();
            let slots = start..start + card.slots.len.to_native();
            let mut providers = Vec::new();
            for slot in slots.clone() {
                let entry = &pack.bytecode.slots[slot as usize];
                if matches!(entry.kind, ArchivedSlotKind::StaticAbility)
                    && matches!(entry.status, ArchivedSlotStatus::Executable)
                {
                    let rule = read_static_spec(pack, definition, slot)?;
                    for grant in rule.activation_grants()? {
                        providers.push((grant.index, rule.clone()));
                    }
                }
            }
            let spell_source = spell.is_some_and(|kind| crate::has_type(card, kind));
            if !spell_source
                && providers.is_empty()
                && ![gear, unit, legend]
                    .into_iter()
                    .any(|kind| crate::has_type(card, kind))
            {
                continue;
            }
            for slot in slots.clone() {
                let entry = &pack.bytecode.slots[slot as usize];
                if !matches!(entry.kind, ArchivedSlotKind::Effect)
                    || !matches!(entry.status, ArchivedSlotStatus::Executable)
                {
                    continue;
                }
                let spec = read_activation_spec(pack, definition, slot)
                    .map_err(|error| VmError::HostFailure(error.to_string()))?;
                let Some(spec) = spec else {
                    continue;
                };
                let rules: Vec<_> = providers
                    .iter()
                    .filter_map(|(id, rule)| (*id == spec.id.index).then_some(rule.clone()))
                    .collect();
                if spell_source || !rules.is_empty() {
                    if let Some(caps) = validate_granted_spec(&spec) {
                        if !rules.is_empty() {
                            grants.push(profiles.len());
                        }
                        profiles.push(Profile::new(
                            pack,
                            spec,
                            rules,
                            u16::try_from(slot)?,
                            None,
                            caps,
                            None,
                        ));
                    }
                    continue;
                }
                let legend_source = crate::has_type(card, legend);
                let Some(caps) = classify_activation(pack, &spec, legend_source) else {
                    continue;
                };
                let aura = if caps.is_equip || caps.is_empower_self {
                    read_might_aura(pack, definition, slots.clone())?
                } else {
                    None
                };
                let donor_filter = exhaust_donor_filter(&spec);
                profiles.push(Profile::new(
                    pack,
                    spec,
                    Vec::new(),
                    u16::try_from(slot)?,
                    aura,
                    caps,
                    donor_filter,
                ));
            }
        }
        let tags = if profiles.iter().any(|profile| profile.caps.is_named_tag) {
            super::named_tag::catalogue(pack)?
        } else {
            Vec::new()
        };
        let mut aura_buckets = vec![Vec::new(); pack.cards.len()];
        for profile in &profiles {
            if let Some(aura) = &profile.aura {
                let idx = profile.spec.card.0 as usize;
                if !aura_buckets[idx].iter().any(
                    |(_, existing): &(AuraTargetScope, StaticSpecRef<'_>)| {
                        existing.card == aura.card && existing.id.index == aura.id.index
                    },
                ) {
                    let scope = if aura.is_self_targeted() {
                        AuraTargetScope::SelfOnly
                    } else if profile.caps.is_equip {
                        AuraTargetScope::AttachedHost
                    } else {
                        AuraTargetScope::BoardZones
                    };
                    aura_buckets[idx].push((scope, aura.clone()));
                }
            }
        }
        let aura_table = crate::symbols::CardRuleTable::from_grouped(
            pack.cards.len(),
            aura_buckets,
            |(_, spec)| crate::symbols::zone_kind_mask(&spec.active_zones),
        );
        let mut board_target_zone_mask = 0u128;
        for kind in [
            pack_symbol(pack, "zone", "base"),
            pack_symbol(pack, "zone", "battlefield"),
        ]
        .into_iter()
        .flatten()
        {
            if kind < 128 {
                board_target_zone_mask |= 1u128 << kind;
            }
        }
        let mut grant_donor_defs = Vec::new();
        let mut grant_donor_zone_mask = 0u128;
        for &index in &grants {
            let profile = &profiles[index];
            if !grant_donor_defs.contains(&profile.spec.card) {
                grant_donor_defs.push(profile.spec.card);
            }
            for rule in &profile.providers {
                grant_donor_zone_mask |= crate::symbols::zone_kind_mask(&rule.active_zones);
            }
        }
        grant_donor_defs.sort_unstable();
        let mut card_is_grant_donor = vec![false; pack.cards.len()];
        for &def in &grant_donor_defs {
            if let Some(slot) = card_is_grant_donor.get_mut(def.0 as usize) {
                *slot = true;
            }
        }
        let mut card_profiles = vec![(0u16, 0u16); pack.cards.len()];
        let mut card_own_timing_mask = vec![0u8; pack.cards.len()];
        let mut own_timing_zone_masks = [0u128; 3];
        let mut cursor = 0usize;
        while cursor < profiles.len() {
            let def = profiles[cursor].spec.card;
            let start = cursor;
            let mut mask = 0u8;
            while cursor < profiles.len() && profiles[cursor].spec.card == def {
                if profiles[cursor].providers.is_empty() {
                    match profiles[cursor].timing {
                        Timing::Main => {
                            mask |= 1 << 0;
                            own_timing_zone_masks[0] |= profiles[cursor].active_zone_mask;
                        }
                        Timing::Action => {
                            mask |= 1 << 1;
                            own_timing_zone_masks[1] |= profiles[cursor].active_zone_mask;
                        }
                        Timing::Reaction => {
                            mask |= 1 << 2;
                            own_timing_zone_masks[2] |= profiles[cursor].active_zone_mask;
                        }
                        Timing::Resource => {}
                    }
                }
                cursor += 1;
            }
            if let Some(slot) = card_profiles.get_mut(def.0 as usize) {
                *slot = (start as u16, cursor as u16);
            }
            if let Some(slot) = card_own_timing_mask.get_mut(def.0 as usize) {
                *slot = mask;
            }
        }
        let mut slot_to_profile: Vec<(u16, u16)> = profiles
            .iter()
            .enumerate()
            .map(|(index, profile)| (profile.slot, index as u16))
            .collect();
        slot_to_profile.sort_unstable_by_key(|&(slot, _)| slot);
        Ok(Self {
            profiles,
            slot_to_profile,
            card_profiles,
            card_own_timing_mask,
            own_timing_zone_masks,
            grants,
            card_is_grant_donor,
            grant_donor_defs,
            grant_donor_zone_mask,
            aura_table,
            board_target_zone_mask,
            tags,
        })
    }

    pub(super) fn retained_return_binding(&self, slot: u32) -> Option<(u32, u32)> {
        let slot = u16::try_from(slot).ok()?;
        let profile = self.profile_by_slot(slot)?;
        let [binding, _, _] = *profile.spec.body.as_slice() else {
            return None;
        };
        let target = profile.spec.targets.first()?.bind.index;
        profile
            .caps
            .allows_concealed_targets
            .then_some((binding, target))
    }

    pub(super) fn granted_slot(
        &self,
        pack: &ArchivedGamePack,
        slot: u32,
        ability: u32,
    ) -> Option<u16> {
        self.profiles.iter().find_map(|profile| {
            let owner = &pack.cards[profile.spec.card.0 as usize];
            let start = owner.slots.start.to_native();
            ((start..start + owner.slots.len.to_native()).contains(&slot)
                && profile.spec.id.index == ability)
                .then_some(profile.slot)
        })
    }

    pub(super) fn requires_tag(&self, definition: CardDefId) -> bool {
        self.profiles_for(definition)
            .iter()
            .any(|profile| profile.caps.is_named_tag)
    }

    pub(super) fn own_timing_rule_info(&self) -> (&[u8], [u128; 3]) {
        (&self.card_own_timing_mask, self.own_timing_zone_masks)
    }

    pub(super) fn aura_rule_info(
        &self,
    ) -> (
        &crate::symbols::CardRuleTable<(AuraTargetScope, StaticSpecRef<'p>)>,
        u128,
    ) {
        (&self.aura_table, self.aura_table.active_zone_mask())
    }

    #[inline]
    fn profile_by_slot(&self, slot: u16) -> Option<&Profile<'p>> {
        let idx = self
            .slot_to_profile
            .binary_search_by_key(&slot, |&(s, _)| s)
            .ok()?;
        let (_, profile_index) = self.slot_to_profile[idx];
        self.profiles.get(usize::from(profile_index))
    }

    #[inline]
    fn profiles_for(&self, definition: CardDefId) -> &[Profile<'p>] {
        let Some(&(start, end)) = self.card_profiles.get(definition.0 as usize) else {
            return &[];
        };
        &self.profiles[usize::from(start)..usize::from(end)]
    }

    #[inline]
    fn own_timing_mask(&self, definition: CardDefId) -> u8 {
        self.card_own_timing_mask
            .get(definition.0 as usize)
            .copied()
            .unwrap_or(0)
    }

    #[inline]
    fn is_grant_donor(&self, definition: CardDefId) -> bool {
        self.card_is_grant_donor
            .get(definition.0 as usize)
            .copied()
            .unwrap_or(false)
    }

    pub(super) fn append_aura_layers(
        &self,
        world: &WorldState,
        board: &impl ExprHost,
        has_copy_layer: bool,
        facts: &BoardFacts,
        attached_relation: Option<u32>,
        rules: &mut Vec<LayerRule>,
    ) -> Result<()> {
        if self.aura_table.is_empty() {
            return Ok(());
        }
        let mask = self.aura_table.active_zone_mask();
        let mut board_targets: Option<Vec<EntityRef>> = None;
        for zone in (0..world.zone_count()).map(ZoneId) {
            let Some(zone_state) = world.zone(zone) else {
                continue;
            };
            let kind = u32::from(zone_state.kind);
            if mask != u128::MAX && (kind >= 128 || (mask & (1u128 << kind)) == 0) {
                continue;
            }
            for &id in world.members(zone).unwrap_or_default() {
                let Some(state) = world.entity(id) else {
                    continue;
                };
                if !has_copy_layer && self.aura_table.get(state.definition).is_none() {
                    continue;
                }
                let source = EntityRef {
                    entity: id,
                    incarnation: state.incarnation,
                };
                let def = if has_copy_layer {
                    let Some(def) = board.card_definition(source) else {
                        continue;
                    };
                    def
                } else {
                    state.definition
                };
                let Some(auras) = self.aura_table.get(def) else {
                    continue;
                };
                for (scope, aura) in auras {
                    if !aura.active_zones.iter().any(|z| z.id == kind) {
                        continue;
                    }
                    let layer = u8::try_from(aura.layer.id)?;
                    let push_target =
                        |target: EntityRef, rules: &mut Vec<LayerRule>| -> Result<()> {
                            for modifier in aura.modifiers_for(board, source, target)? {
                                let operation = match modifier {
                                    VmModifier::AddStat { stat, amount } => LayerOp::AddStat {
                                        index: u8::try_from(stat)?,
                                        amount,
                                    },
                                    VmModifier::AddKeyword {
                                        keyword,
                                        argument: None,
                                    } => LayerOp::Keyword {
                                        keyword: u8::try_from(keyword)?,
                                        present: true,
                                    },
                                    _ => {
                                        return Err(VmError::HostFailure(
                                            "unsupported Gear aura modifier".into(),
                                        )
                                        .into());
                                    }
                                };
                                rules.push(LayerRule {
                                    layer,
                                    timestamp: 0,
                                    source: Some(source),
                                    duration: LayerDuration::Ongoing,
                                    predicate: LayerPredicate::Entity(target),
                                    operation,
                                });
                            }
                            Ok(())
                        };
                    match scope {
                        AuraTargetScope::SelfOnly => {
                            push_target(source, rules)?;
                        }
                        AuraTargetScope::AttachedHost => {
                            if let Some(host) =
                                attached_relation.and_then(|rel| facts.relation_target(rel, source))
                            {
                                push_target(host, rules)?;
                            }
                        }
                        AuraTargetScope::BoardZones => {
                            let targets = board_targets.get_or_insert_with(|| {
                                let tmask = self.board_target_zone_mask;
                                let mut list = Vec::with_capacity(16);
                                for tz in (0..world.zone_count()).map(ZoneId) {
                                    if let Some(zs) = world.zone(tz) {
                                        let tk = u32::from(zs.kind);
                                        if tk < 128 && (tmask & (1u128 << tk)) != 0 {
                                            for &tid in world.members(tz).unwrap_or_default() {
                                                if let Some(t) = world.bind_entity(tid) {
                                                    list.push(t);
                                                }
                                            }
                                        }
                                    }
                                }
                                list
                            });
                            for &target in targets.iter() {
                                push_target(target, rules)?;
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    pub(super) fn has_auras(&self) -> bool {
        !self.aura_table.is_empty()
    }

    pub(super) fn is_equipment(&self, definition: CardDefId) -> bool {
        self.profiles_for(definition)
            .iter()
            .any(|profile| profile.caps.is_equip)
    }
}

fn read_might_aura(
    pack: &ArchivedGamePack,
    card: CardDefId,
    slots: std::ops::Range<u32>,
) -> Result<Option<StaticSpecRef<'_>>> {
    for slot in slots {
        let entry = &pack.bytecode.slots[slot as usize];
        if matches!(entry.kind, ArchivedSlotKind::StaticAbility)
            && matches!(entry.status, ArchivedSlotStatus::Executable)
        {
            let spec = read_static_spec(pack, card, slot)?;
            if spec.layer.name == "add_might" {
                return Ok(Some(spec));
            }
        }
    }
    Ok(None)
}

mod execute;
mod plan;
