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

#[derive(Clone)]
pub(super) struct GearActivations<'p> {
    profiles: Vec<Profile<'p>>,
    grants: Vec<usize>,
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
}

impl Profile<'_> {
    fn exhausts_source(&self) -> bool {
        self.spec
            .cost
            .stages
            .iter()
            .flat_map(|stage| &stage.payments)
            .any(|payment| {
                matches!(payment, PaymentRef::Object {
                    action: ObjectCostActionRef::Exhaust, candidates, count: [1, 1], ..
                } if self.spec.program().is_self_filter(candidates.index) == Some(true))
            })
    }

    fn timing(&self) -> Timing {
        if matches!(self.spec.timing, TimingRef::Named(timing) if timing.name == "reaction") {
            return Timing::Reaction;
        }
        if matches!(self.spec.timing, TimingRef::Named(timing) if timing.name == "action") {
            Timing::Action
        } else {
            Timing::Main
        }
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
                        profiles.push(Profile {
                            spec,
                            slot: u16::try_from(slot)?,
                            providers: rules,
                            aura: None,
                            caps,
                            donor_filter: None,
                        });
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
                profiles.push(Profile {
                    providers: Vec::new(),
                    donor_filter,
                    spec,
                    slot: u16::try_from(slot)?,
                    aura,
                    caps,
                });
            }
        }
        let tags = if profiles.iter().any(|profile| profile.caps.is_named_tag) {
            super::named_tag::catalogue(pack)?
        } else {
            Vec::new()
        };
        Ok(Self {
            profiles,
            grants,
            tags,
        })
    }

    pub(super) fn retained_return_binding(&self, slot: u32) -> Option<(u32, u32)> {
        let profile = self.profiles.iter().find(|p| u32::from(p.slot) == slot)?;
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

    fn profiles_for(&self, definition: CardDefId) -> &[Profile<'p>] {
        let start = self
            .profiles
            .partition_point(|profile| profile.spec.card < definition);
        let end = self.profiles[start..].partition_point(|profile| profile.spec.card == definition);
        &self.profiles[start..start + end]
    }

    pub(super) fn aura_layers(&self, board: &impl ExprHost) -> Result<Vec<LayerRule>> {
        let mut rules = Vec::new();
        if self.profiles.iter().all(|profile| profile.aura.is_none()) {
            return Ok(rules);
        }
        let entities = board.entities();
        for source in entities.iter().copied() {
            let Some(aura) = self.profiles.iter().find_map(|profile| {
                (board.card_definition(source) == Some(profile.spec.card))
                    .then_some(profile.aura.as_ref())
                    .flatten()
            }) else {
                continue;
            };
            if !board
                .entity_zone(source)
                .and_then(|zone| board.zone_kind(zone))
                .is_some_and(|kind| aura.active_zones.iter().any(|zone| zone.id == kind))
            {
                continue;
            }
            let layer = u8::try_from(aura.layer.id)?;
            for target in entities.iter().copied() {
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
            }
        }
        Ok(rules)
    }

    pub(super) fn has_auras(&self) -> bool {
        self.profiles.iter().any(|profile| profile.aura.is_some())
    }

    pub(super) fn is_equipment(&self, definition: CardDefId) -> bool {
        self.profiles
            .iter()
            .any(|profile| profile.spec.card == definition && profile.caps.is_equip)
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
