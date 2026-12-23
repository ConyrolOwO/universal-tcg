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
    ArchivedCellValue, ArchivedOperandCell, RuleProgram,
    activation_spec::{ActivationSpecRef, read_activation_spec},
    eval::EvalContext,
    play_spec::{ObjectCostActionRef, PaymentRef, TimingRef},
    static_spec::{StaticSpecRef, read_static_spec},
    vm::{Bindings, TargetBindings, VmModifier},
};
use tcg_pack::{ArchivedSlotKind, ArchivedSlotStatus, Opcode, symbol_tag};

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
    pub(super) legacy_projection: bool,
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
    body: BodyProfile,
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
            } if self_filter(self.spec.program(), candidates.index) == Some(true))
            })
    }

    fn timing(&self) -> Timing {
        if self.body == BodyProfile::ReactiveDraw
            || matches!(self.spec.timing, TimingRef::Named(timing) if timing.name == "reaction")
        {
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

fn archived_field<'p>(
    fields: &'p [ArchivedOperandCell],
    key: &str,
) -> Option<&'p ArchivedCellValue> {
    let key = symbol_tag(key);
    fields
        .iter()
        .find(|field| field.key.to_native() == key)
        .map(|field| &field.value)
}

fn matching_self(program: RuleProgram<'_>, node: u32, key: &str) -> Option<bool> {
    let ArchivedCellValue::Node(expression) = archived_field(program.node_fields(node).ok()?, key)?
    else {
        return None;
    };
    let expression = expression.to_native();
    if program.node(expression).ok()?.tag.to_native() != symbol_tag("matching") {
        return Some(false);
    }
    let ArchivedCellValue::Node(filter) =
        archived_field(program.node_fields(expression).ok()?, "filter")?
    else {
        return None;
    };
    self_filter(program, filter.to_native())
}

fn self_filter(program: RuleProgram<'_>, filter: u32) -> Option<bool> {
    if program.node(filter).ok()?.tag.to_native() == symbol_tag("entity") {
        let ArchivedCellValue::Node(entity) =
            archived_field(program.node_fields(filter).ok()?, "entity")?
        else {
            return None;
        };
        return Some(program.node(entity.to_native()).ok()?.tag.to_native() == symbol_tag("self"));
    }
    if program.node(filter).ok()?.tag.to_native() != symbol_tag("all") {
        return Some(false);
    }
    let ArchivedCellValue::List(filters) =
        archived_field(program.node_fields(filter).ok()?, "filters")?
    else {
        return None;
    };
    let matches_self = |cell: &ArchivedOperandCell| -> Option<bool> {
        let ArchivedCellValue::Node(member) = &cell.value else {
            return None;
        };
        let member = member.to_native();
        if program.node(member).ok()?.tag.to_native() != symbol_tag("entity") {
            return Some(false);
        }
        let ArchivedCellValue::Node(entity) =
            archived_field(program.node_fields(member).ok()?, "entity")?
        else {
            return None;
        };
        Some(program.node(entity.to_native()).ok()?.tag.to_native() == symbol_tag("self"))
    };
    Some(
        program
            .operands_in(filters)
            .ok()?
            .iter()
            .any(|cell| matches_self(cell) == Some(true)),
    )
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum BodyProfile {
    TransferAndRecall,
    ExchangePositions,
    RelocateFromLegend,
    ExperienceTarget,
    RelocateSelf,
    RelocateOther,
    RelocateToDonor,
    RestrictTarget,
    Granted {
        targeted: bool,
    },
    DestroySelf,
    EmpowerSelf,
    StrengthenSelf,
    DisempowerTarget,
    ReplayLinkedUnit,
    DestroyAndInspect,
    ReplayBoundCards,
    BanishReplaySelf,
    Equip,
    ReturnObject,
    ShowdownRecall,
    GrantKeywords,
    BattlefieldGear,
    PlayUnitTokens,
    ConsumeSource,
    ReactiveDraw,
    NamedTag,
    DrawAfterExhaust,
    DiscardThenDraw,
    OrientTarget,
    OrientSelf,
    OrientGroup,
    PlayModifier,
    UnitDiscount,
    RegisterTurnReplacement,
    OpponentGuessDraw,
    RelocateSelfToField,
    DamageTarget,
    GrantSelfKeywords,
    Standard {
        targeted: bool,
        consumes_source: bool,
    },
}

impl BodyProfile {
    fn is_targeted(self) -> bool {
        matches!(
            self,
            Self::Granted { targeted: true }
                | Self::Standard { targeted: true, .. }
                | Self::DestroyAndInspect
                | Self::ExchangePositions
                | Self::RelocateFromLegend
                | Self::ExperienceTarget
                | Self::Equip
                | Self::ReturnObject
                | Self::ShowdownRecall
                | Self::GrantKeywords
                | Self::DisempowerTarget
                | Self::RestrictTarget
                | Self::RelocateToDonor
                | Self::OrientTarget
                | Self::OrientGroup
                | Self::NamedTag
                | Self::RegisterTurnReplacement
                | Self::RelocateSelfToField
                | Self::DamageTarget
        )
    }

    fn is_legend_action(self) -> bool {
        matches!(
            self,
            Self::ShowdownRecall | Self::GrantKeywords | Self::DiscardThenDraw
        )
    }

    fn has_exhaust_donor(self) -> bool {
        matches!(
            self,
            Self::DrawAfterExhaust | Self::OrientTarget | Self::RelocateToDonor
        )
    }

    fn pays_target_deflect(self) -> bool {
        matches!(
            self,
            Self::DisempowerTarget
                | Self::ExperienceTarget
                | Self::ReturnObject
                | Self::RestrictTarget
                | Self::Granted { targeted: true }
                | Self::Standard { targeted: true, .. }
                | Self::GrantKeywords
                | Self::OrientTarget
                | Self::OrientGroup
                | Self::NamedTag
                | Self::DamageTarget
        )
    }
}

fn body_profile(pack: &ArchivedGamePack, spec: &ActivationSpecRef<'_>) -> Option<BodyProfile> {
    let program = spec.program();
    // A self modifier can be preceded by a ready instruction in the same ability.
    let emits_on_self = |op: u32, tag: &str| -> Option<bool> {
        if program.opcode(op).ok()? != Opcode::EmitIntent {
            return Some(false);
        }
        let ArchivedCellValue::Node(node) =
            archived_field(program.instruction_fields(op).ok()?, "intent")?
        else {
            return None;
        };
        if program.node(node.to_native()).ok()?.tag.to_native() != symbol_tag(tag) {
            return Some(false);
        }
        let ArchivedCellValue::Node(target) =
            archived_field(program.node_fields(node.to_native()).ok()?, "target")?
        else {
            return None;
        };
        Some(program.node(target.to_native()).ok()?.tag.to_native() == symbol_tag("self"))
    };
    if let [prior @ .., stat] = spec.body.as_slice()
        && emits_on_self(*stat, "add_modifier") == Some(true)
        && (prior.is_empty()
            || matches!(prior,[op] if emits_on_self(*op, "set_orientation") == Some(true)))
    {
        return Some(BodyProfile::StrengthenSelf);
    }
    if let [destroy, bind, look, decision, recycle] = spec.body.as_slice()
        && program.opcode(*bind).ok()? == Opcode::Bind
        && program.opcode(*decision).ok()? == Opcode::Branch
        && [(*destroy, "destroy"), (*look, "reveal"), (*recycle, "move_to_owner")]
            .into_iter().all(|(op, tag)| {
                program.opcode(op).ok() == Some(Opcode::EmitIntent)
                    && matches!(program.instruction_fields(op).ok().and_then(|fields| archived_field(fields, "intent")),
                        Some(ArchivedCellValue::Node(node)) if program.node(node.to_native()).is_ok_and(|value| value.tag.to_native() == symbol_tag(tag)))
            })
    {
        return Some(BodyProfile::DestroyAndInspect);
    }
    if let [inspect, draw, credit] = spec.body.as_slice()
        && spec.allow_consumed_source
        && [(*inspect,"inspect_reorder"), (*draw,"draw"), (*credit,"add_resource")].into_iter()
            .all(|(index, name)| program.opcode(index).ok() == Some(Opcode::EmitIntent)
                && matches!(program.instruction_fields(index).ok().and_then(|f|archived_field(f,"intent")),
                    Some(ArchivedCellValue::Node(node)) if program.node(node.to_native()).is_ok_and(|n| n.tag.to_native() == symbol_tag(name))))
    {
        return Some(BodyProfile::ConsumeSource);
    }
    if let [offer] = spec.body.as_slice()
        && spec.allow_consumed_source
        && program.opcode(*offer).ok()? == Opcode::OfferPlay
    {
        return Some(BodyProfile::ReplayBoundCards);
    }
    if let [bind, bounce, offer] = spec.body.as_slice()
        && program.opcode(*bind).ok()? == Opcode::Bind
        && program.opcode(*bounce).ok()? == Opcode::EmitIntent
        && program.opcode(*offer).ok()? == Opcode::OfferPlay
        && let ArchivedCellValue::Node(intent) =
            archived_field(program.instruction_fields(*bounce).ok()?, "intent")?
        && program.node(intent.to_native()).ok()?.tag.to_native() == symbol_tag("return_to_owner")
    {
        return Some(BodyProfile::ReturnObject);
    }
    if let [select, recycle] = spec.body.as_slice()
        && spec.allow_consumed_source
        && spec.program().opcode(*select).ok()? == Opcode::SelectCards
        && spec.program().opcode(*recycle).ok()? == Opcode::EmitIntent
    {
        let ArchivedCellValue::Node(intent) =
            archived_field(spec.program().instruction_fields(*recycle).ok()?, "intent")?
        else {
            return None;
        };
        return (spec
            .program()
            .node(intent.to_native())
            .ok()?
            .tag
            .to_native()
            == symbol_tag("move_to_owner"))
        .then_some(BodyProfile::ConsumeSource);
    }
    if let [branch, draw] = spec.body.as_slice()
        && spec.program().opcode(*branch).ok()? == Opcode::Branch
        && spec.program().opcode(*draw).ok()? == Opcode::EmitIntent
        && spec
            .cost
            .stages
            .iter()
            .flat_map(|stage| &stage.payments)
            .any(|fee| {
                matches!(
                    fee,
                    PaymentRef::Object {
                        action: ObjectCostActionRef::RemoveCounter { .. },
                        ..
                    }
                )
            })
    {
        let program = spec.program();
        let ArchivedCellValue::Node(intent) =
            archived_field(program.instruction_fields(*draw).ok()?, "intent")?
        else {
            return None;
        };
        return (program.node(intent.to_native()).ok()?.tag.to_native() == symbol_tag("draw"))
            .then_some(BodyProfile::DiscardThenDraw);
    }
    if let [grant, restrict] = spec.body.as_slice() {
        let program = spec.program();
        let intent_tag = |instruction| {
            (program.opcode(instruction).ok()? == Opcode::EmitIntent)
                .then(|| archived_field(program.instruction_fields(instruction).ok()?, "intent"))
                .flatten()
                .and_then(|value| match value {
                    ArchivedCellValue::Node(intent) => {
                        Some(program.node(intent.to_native()).ok()?.tag.to_native())
                    }
                    _ => None,
                })
        };
        if intent_tag(*grant) == Some(symbol_tag("add_group_modifier"))
            && intent_tag(*restrict) == Some(symbol_tag("move"))
        {
            return Some(BodyProfile::TransferAndRecall);
        }
        if intent_tag(*grant) == Some(symbol_tag("grant_keywords"))
            && intent_tag(*restrict) == Some(symbol_tag("add_group_modifier"))
        {
            return Some(BodyProfile::RestrictTarget);
        }
    }
    let [index] = spec.body.as_slice() else {
        return None;
    };
    let program = spec.program();
    let fields = program.instruction_fields(*index).ok()?;
    match program.opcode(*index).ok()? {
        Opcode::DialectOp => {
            let ArchivedCellValue::Unsigned(id) = archived_field(fields, "op_id")? else {
                return None;
            };
            let operation = u32::try_from(id.to_native()).ok()?;
            return [
                (
                    super::turn_effects::NEXT_UNIT_DISCOUNT,
                    BodyProfile::UnitDiscount,
                ),
                (
                    super::linked_banish::REPLAY_OPERATION,
                    BodyProfile::ReplayLinkedUnit,
                ),
                (
                    super::instructed_units::BANISH_AND_REPLAY,
                    BodyProfile::BanishReplaySelf,
                ),
                (
                    super::legend_combat::RECALL_OPERATION,
                    BodyProfile::ShowdownRecall,
                ),
                (
                    super::token_play::BATTLEFIELD_GEAR_OPERATION,
                    BodyProfile::BattlefieldGear,
                ),
            ]
            .into_iter()
            .find_map(|(name, body)| {
                (pack_symbol(pack, "dialect_op", name) == Some(operation)).then_some(body)
            });
        }
        op @ (Opcode::ForEach | Opcode::Branch) => {
            if op == Opcode::ForEach
                && spec.targets.len() == 1
                && let Some(ArchivedCellValue::List(body)) = archived_field(fields, "body")
                && let Some(ArchivedCellValue::Instruction(first)) = program
                    .operands_in(body)
                    .ok()?
                    .first()
                    .map(|field| &field.value)
            {
                let i = first.to_native();
                if program.opcode(i).ok()? == Opcode::EmitIntent
                    && let Some(ArchivedCellValue::Node(node)) =
                        archived_field(program.instruction_fields(i).ok()?, "intent")
                    && program.node(node.to_native()).ok()?.tag.to_native()
                        == symbol_tag("move_along_routes")
                {
                    return Some(BodyProfile::ExchangePositions);
                }
                if program.opcode(i).ok()? == Opcode::EmitIntent
                    && spec.targets[0].bind.value == "move_from_or_to_base"
                    && matches!(spec.active_zones.as_slice(),[zone] if zone.name=="legend")
                {
                    return Some(BodyProfile::RelocateFromLegend);
                }
                if matches!(
                    spec.targets[0].bind.value,
                    "enemy_battlefield" | "open_battlefield"
                ) {
                    return Some(BodyProfile::RelocateSelfToField);
                }
            }
            if op == Opcode::ForEach
                && exhaust_donor_filter(spec).is_some()
                && spec.cost.stages[0].payments.iter().any(|p| {
                    matches!(
                        p,
                        PaymentRef::Object {
                            action: ObjectCostActionRef::Exhaust,
                            count: [1, 1],
                            bind: Some(_),
                            ..
                        }
                    )
                })
            {
                return Some(BodyProfile::RelocateToDonor);
            }
            let field = if op == Opcode::Branch { "then" } else { "body" };
            let ArchivedCellValue::List(body) = archived_field(fields, field)? else {
                return None;
            };
            let children = program.operands_in(body).ok()?;
            if op == Opcode::Branch
                && let [select, movement] = children
                && matches!(&select.value, ArchivedCellValue::Instruction(i) if program.opcode(i.to_native()).ok()==Some(Opcode::SelectCards))
                && let ArchivedCellValue::Instruction(i) = &movement.value
                && program.opcode(i.to_native()).ok()? == Opcode::EmitIntent
                && let ArchivedCellValue::Node(intent) =
                    archived_field(program.instruction_fields(i.to_native()).ok()?, "intent")?
                && program.node(intent.to_native()).ok()?.tag.to_native() == symbol_tag("move")
            {
                return Some(BodyProfile::RelocateOther);
            }
            let [child] = children else {
                return None;
            };
            let ArchivedCellValue::Instruction(child) = &child.value else {
                return None;
            };
            if program.opcode(child.to_native()).ok()? != Opcode::EmitIntent {
                return None;
            }
            let fields = program.instruction_fields(child.to_native()).ok()?;
            let ArchivedCellValue::Node(intent) = archived_field(fields, "intent")? else {
                return None;
            };
            let operation = program.node(intent.to_native()).ok()?.tag.to_native();
            if op == Opcode::Branch {
                return (operation == symbol_tag("grant_play_modifier_until_turn_end"))
                    .then_some(BodyProfile::PlayModifier);
            }
            // 主行动传奇以经验和横置为费用。逐目标执行依赖结算时重验后的绑定。
            if (operation == symbol_tag("add_counters") || operation == symbol_tag("move"))
                && matches!(spec.active_zones.as_slice(), [zone] if zone.name == "legend")
                && matches!(spec.cost.stages.as_slice(), [stage] if matches!(stage.payments.as_slice(),
                    [PaymentRef::Resource { resource, .. }, PaymentRef::Object {
                        action: ObjectCostActionRef::Exhaust, candidates, count: [1, 1], bind: None,
                    }] if resource.name == "experience" && self_filter(program, candidates.index) == Some(true)
                ))
            {
                return Some(BodyProfile::ExperienceTarget);
            }
            if operation == symbol_tag("add_modifier") && spec.id.value == "rules-named-tag" {
                return Some(BodyProfile::NamedTag);
            }
            if operation == symbol_tag("register_turn_replacement") {
                return Some(BodyProfile::RegisterTurnReplacement);
            }
            if operation == symbol_tag("deal_damage") {
                return Some(BodyProfile::DamageTarget);
            }
            return (operation == symbol_tag("set_orientation"))
                .then_some(BodyProfile::OrientTarget);
        }
        Opcode::ChooseMode => return Some(BodyProfile::OpponentGuessDraw),
        Opcode::EmitIntent => {}
        _ => return None,
    }
    let ArchivedCellValue::Node(intent) = archived_field(fields, "intent")? else {
        return None;
    };
    let intent = intent.to_native();
    match program.node(intent).ok()?.tag.to_native() {
        tag if tag == symbol_tag("attach") && spec.id.value == "rules-equip" => {
            Some(BodyProfile::Equip)
        }
        tag if tag == symbol_tag("return_to_owner") => Some(BodyProfile::ReturnObject),
        tag if tag == symbol_tag("grant_keywords") && spec.targets.is_empty() => {
            Some(BodyProfile::GrantSelfKeywords)
        }
        tag if tag == symbol_tag("grant_keywords") => Some(BodyProfile::GrantKeywords),
        tag if tag == symbol_tag("set_orientation") && spec.targets.is_empty() => {
            Some(BodyProfile::OrientSelf)
        }
        tag if (tag == symbol_tag("set_group_orientation") || tag == symbol_tag("add_group_modifier"))
            && spec.cost.stages.iter().flat_map(|stage| &stage.payments).any(|fee| matches!(fee,
                PaymentRef::Object { action: ObjectCostActionRef::RemoveCounter { counter, .. }, .. } if counter.name == "empowered"
            )) => Some(BodyProfile::DisempowerTarget),
        tag if tag == symbol_tag("set_group_orientation")
            && matches!(spec.active_zones.as_slice(), [zone] if zone.name == "legend")
            && matches!(spec.cost.stages.as_slice(), [stage] if matches!(stage.payments.as_slice(),
                [PaymentRef::Resource { resource, .. }, PaymentRef::Object {
                    action: ObjectCostActionRef::Exhaust, candidates, count: [1, 1], bind: None,
                }] if resource.name == "energy" && self_filter(program, candidates.index) == Some(true)
            )) => Some(BodyProfile::OrientGroup),
        tag if tag == symbol_tag("grant_play_modifier_until_turn_end")
            || tag == symbol_tag("grant_next_play_repeat_until_turn_end") =>
        {
            Some(BodyProfile::PlayModifier)
        }
        tag if tag == symbol_tag("play_unit_tokens") => Some(BodyProfile::PlayUnitTokens),
        tag if tag == symbol_tag("queue_token_plays") => Some(BodyProfile::BattlefieldGear),
        tag if tag == symbol_tag("move") => Some(BodyProfile::RelocateSelf),
        tag if tag == symbol_tag("add_group_modifier") => Some(BodyProfile::RestrictTarget),
        tag if tag == symbol_tag("draw") => Some(if spec.allow_consumed_source {
            BodyProfile::ConsumeSource
        } else if matches!(spec.timing, TimingRef::Named(timing) if timing.name == "reaction") {
            BodyProfile::ReactiveDraw
        } else {
            BodyProfile::DrawAfterExhaust
        }),
        tag if tag == symbol_tag("destroy") && matching_self(program, intent, "cards")? => {
            Some(BodyProfile::DestroySelf)
        }
        tag if tag == symbol_tag("add_counters") && matching_self(program, intent, "targets")? => {
            let ArchivedCellValue::Symbol(counter) =
                archived_field(program.node_fields(intent).ok()?, "counter")?
            else {
                return None;
            };
            let counter = pack.schema.symbols.get(counter.to_native() as usize)?;
            let kind = pack
                .strings
                .get(counter.kind.to_native() as usize)?
                .as_str();
            let name = pack
                .strings
                .get(counter.name.to_native() as usize)?
                .as_str();
            let ArchivedCellValue::Node(amount) =
                archived_field(program.node_fields(intent).ok()?, "amount")?
            else {
                return None;
            };
            let amount = amount.to_native();
            let value = archived_field(program.node_fields(amount).ok()?, "value")?;
            let one = matches!(value, ArchivedCellValue::Int(value) if value.to_native() == 1)
                || matches!(value, ArchivedCellValue::Unsigned(value) if value.to_native() == 1);
            if kind == "counter" && name == "buff" && one {
                return Some(BodyProfile::StrengthenSelf);
            }
            (kind == "counter"
                && name == "empowered"
                && one
                && program.node(amount).ok()?.tag.to_native() == symbol_tag("constant"))
            .then_some(BodyProfile::EmpowerSelf)
        }
        _ => None,
    }
}

fn signature(spec: &ActivationSpecRef<'_>, body: BodyProfile) -> bool {
    if let BodyProfile::Granted { targeted } = body {
        return !spec.allow_consumed_source
            && !spec.objects_before_targets
            && matches!(spec.timing, TimingRef::Named(timing) if timing.name == "own_main_priority")
            && spec.usage_limit.is_none_or(|limit| {
                limit.scope == UsageScope::PerEntityPerPlayer && limit.reset == UsageReset::PerTurn
            })
            && matches!(spec.cost.stages.as_slice(), [stage] if stage.payments.iter().all(|payment| {
                matches!(payment, PaymentRef::Resource { .. } | PaymentRef::AnyResource { .. }
                    | PaymentRef::Object { action: ObjectCostActionRef::Exhaust, count: [1, 1], bind: None, .. })
            }))
            && (!targeted
                || matches!(spec.targets.as_slice(), [target] if target.count == [1, 1] && target.group_constraint.is_none()));
    }
    // CR 355.10.c.1, 357.2, 827.1.c. Paying for Empower can destroy
    // the source itself. The selected object is a cost, never a target.
    let destroy_for_empower = body == BodyProfile::EmpowerSelf
        && matches!(spec.cost.stages.as_slice(), [stage] if matches!(stage.payments.as_slice(),
            [PaymentRef::Object { action: ObjectCostActionRef::Destroy, count: [1, 1], bind: None, .. }]));
    (spec.allow_consumed_source
        == (destroy_for_empower
            || matches!(
                body,
                BodyProfile::ConsumeSource | BodyProfile::ReplayBoundCards
            )))
        && (body != BodyProfile::ReplayBoundCards
            || spec
                .cost
                .stages
                .iter()
                .flat_map(|stage| &stage.payments)
                .filter(|payment| {
                    matches!(
                        payment,
                        PaymentRef::Object {
                            action: ObjectCostActionRef::Move { .. },
                            ..
                        }
                    )
                })
                .count()
                == 1)
        && (body != BodyProfile::ConsumeSource
            || spec
                .cost
                .stages
                .iter()
                .flat_map(|stage| &stage.payments)
                .filter(|payment| {
                    matches!(
                        payment,
                        PaymentRef::Object {
                            action: ObjectCostActionRef::Destroy,
                            ..
                        }
                    )
                })
                .count()
                == 1)
        && !spec.objects_before_targets
        && {
            let spends_self_buff = spec
                .cost
                .stages
                .iter()
                .flat_map(|stage| &stage.payments)
                .any(|payment| {
                    matches!(
                        payment,
                        PaymentRef::Object {
                            action: ObjectCostActionRef::RemoveCounter { counter, .. },
                            count: [1, 1],
                            bind: None,
                            ..
                        } if counter.name == "buff"
                    )
                });
            spec.usage_limit.is_none_or(|limit| {
                (body.has_exhaust_donor()
                    || spends_self_buff
                    || matches!(
                        body,
                        BodyProfile::StrengthenSelf | BodyProfile::ExchangePositions
                    ))
                    && limit.scope == UsageScope::PerIncarnation
                    && limit.reset == UsageReset::PerTurn
            })
        }
        && (!body.has_exhaust_donor() || exhaust_donor_filter(spec).is_some())
        && if body == BodyProfile::OrientGroup {
            matches!(spec.targets.as_slice(), [target]
                if matches!(target.count, [1, 1] | [2, 2])
                    && target.group_constraint.is_none()
                    && target.stat_budget.is_none()
                    && target.distinct_zones.is_none()
                    && target.count_at_most_stat.is_none())
        } else if body.is_targeted() {
            matches!(spec.targets.as_slice(), [target] if target.count == [1, 1] && target.group_constraint.is_none())
        } else {
            spec.targets.is_empty()
        }
        && spec.condition.is_some()
        && matches!(spec.timing, TimingRef::Named(timing) if timing.name ==
        if body == BodyProfile::ReactiveDraw {
            "reaction"
        } else if body.is_legend_action()
            || matches!(body, BodyProfile::BanishReplaySelf | BodyProfile::RelocateSelf | BodyProfile::RelocateToDonor | BodyProfile::ExchangePositions)
            || (body == BodyProfile::RestrictTarget
                && !matches!(spec.active_zones.as_slice(), [zone] if zone.name == "legend")
                && !spec.cost.stages.iter().flat_map(|s| &s.payments).any(|p| matches!(p, PaymentRef::Object { action: ObjectCostActionRef::RemoveCounter { counter, .. }, .. } if counter.name == "buff")))
        {
            "action"
        } else {
            "own_main_priority"
        })
        && spec
            .active_zones
            .iter()
            .all(|zone| matches!(zone.name, "base" | "battlefield" | "legend"))
        && matches!(spec.cost.stages.as_slice(), [stage] if stage.payments.iter().all(|payment| {
            matches!(payment, PaymentRef::Resource { .. } if body != BodyProfile::GrantKeywords)
                || matches!(payment,PaymentRef::AnyResource {..} if body==BodyProfile::RestrictTarget)
                || matches!(payment, PaymentRef::Object {
                    action: ObjectCostActionRef::Exhaust, count: [1, 1], bind: Some(_), ..
                } if body == BodyProfile::RelocateToDonor)
                || matches!(payment, PaymentRef::Object {
                    action: ObjectCostActionRef::Exhaust, count: [1, 1], bind: None, ..
                })
                || matches!(payment, PaymentRef::Object {
                    action: ObjectCostActionRef::Destroy, count: [1, 1], bind: None, ..
                } if destroy_for_empower || matches!(body, BodyProfile::ConsumeSource | BodyProfile::Equip))
                || matches!(payment, PaymentRef::Object {
                    action: ObjectCostActionRef::Move { .. }, count: [1, 1], bind: None, ..
                } if body == BodyProfile::ReplayBoundCards)
                || matches!(payment, PaymentRef::Object {
                    action: ObjectCostActionRef::Recycle { .. }, count: [minimum, maximum], bind: None, ..
                } if body == BodyProfile::Equip && minimum == maximum && *minimum > 0)
                || matches!(payment, PaymentRef::Object {
                    action: ObjectCostActionRef::Discard, count: [1, 1], bind: None, ..
                } if matches!(body, BodyProfile::BanishReplaySelf | BodyProfile::EmpowerSelf | BodyProfile::PlayUnitTokens | BodyProfile::RegisterTurnReplacement))
                || matches!(payment, PaymentRef::Object {
                    action: ObjectCostActionRef::Exhaust, count: [0, 1], bind: Some(_), ..
                } if body == BodyProfile::Equip)
                || matches!(payment, PaymentRef::AnyResource { .. }
                    if matches!(body, BodyProfile::Equip | BodyProfile::EmpowerSelf | BodyProfile::DisempowerTarget | BodyProfile::PlayModifier | BodyProfile::BattlefieldGear))
                || matches!(payment, PaymentRef::Object {
                    action: ObjectCostActionRef::RemoveCounter { counter, .. },
                    count: [1, 1], bind: None, ..
                } if matches!(body, BodyProfile::GrantKeywords | BodyProfile::DiscardThenDraw | BodyProfile::DisempowerTarget | BodyProfile::UnitDiscount | BodyProfile::TransferAndRecall) && counter.name == "empowered")
                || matches!(payment, PaymentRef::Object {
                    action: ObjectCostActionRef::RemoveCounter { counter, .. },
                    count: [1, 1], bind: None, ..
                } if matches!(body, BodyProfile::DamageTarget | BodyProfile::RestrictTarget | BodyProfile::OrientSelf | BodyProfile::GrantSelfKeywords) && counter.name == "buff")
        }))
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
                && self_filter(spec.program(), candidates.index) == Some(false)) =>
        {
            Some(candidates.index)
        }
        _ => None,
    });
    let donor = donors.next()?;
    donors.next().is_none().then_some(donor)
}

fn allowed_card_type(body: BodyProfile, gear_source: bool, legend_source: bool) -> bool {
    if (body.is_legend_action() || body == BodyProfile::ReactiveDraw) && !legend_source {
        return false;
    }
    gear_source
        || body.is_legend_action()
        || matches!(
            body,
            BodyProfile::EmpowerSelf
                | BodyProfile::StrengthenSelf
                | BodyProfile::DisempowerTarget
                | BodyProfile::UnitDiscount
                | BodyProfile::ReactiveDraw
                | BodyProfile::RelocateSelf
                | BodyProfile::RelocateOther
                | BodyProfile::ExchangePositions
                | BodyProfile::RelocateFromLegend
                | BodyProfile::ExperienceTarget
                | BodyProfile::RestrictTarget
                | BodyProfile::BanishReplaySelf
                | BodyProfile::BattlefieldGear
                | BodyProfile::PlayUnitTokens
                | BodyProfile::OrientTarget
                | BodyProfile::OrientSelf
                | BodyProfile::OrientGroup
                | BodyProfile::ReturnObject
                | BodyProfile::RelocateSelfToField
                | BodyProfile::DamageTarget
                | BodyProfile::GrantSelfKeywords
        )
}

fn standard_profile(spec: &ActivationSpecRef<'_>, legend_source: bool) -> Option<BodyProfile> {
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
    let targeted = match spec.targets.as_slice() {
        [] => false,
        [target]
            if target.count == [1, 1]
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
    let mut consumes_source = false;
    let mut card_costs = 0usize;
    for payment in &stage.payments {
        match payment {
            PaymentRef::Resource { .. } | PaymentRef::AnyResource { .. } => {}
            PaymentRef::Object {
                action: ObjectCostActionRef::Exhaust,
                count: [1, 1],
                bind: None,
                ..
            } => {}
            PaymentRef::Object {
                action: ObjectCostActionRef::RemoveCounter { counter, .. },
                candidates,
                count: [1, 1],
                bind: None,
            } if matches!(counter.name, "buff" | "empowered")
                && self_filter(spec.program(), candidates.index) == Some(true) => {}
            PaymentRef::Object {
                action: ObjectCostActionRef::Destroy,
                candidates,
                count: [1, 1],
                bind: None,
            } => match self_filter(spec.program(), candidates.index) {
                Some(true) if spec.allow_consumed_source && !consumes_source => {
                    consumes_source = true;
                }
                Some(false) => card_costs += 1,
                _ => return None,
            },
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
    (card_costs <= 1 && (!consumes_source || card_costs == 0)).then_some(BodyProfile::Standard {
        targeted,
        consumes_source,
    })
}

fn target_priced(profile: &Profile<'_>) -> bool {
    profile.body == BodyProfile::Equip
        && profile.spec.cost.stages[0].payments.iter().any(|payment| {
            matches!(payment, PaymentRef::Resource { resource, amount, .. }
            if resource.name == "energy" && profile.spec.program().node(amount.index)
            .is_ok_and(|node| node.tag.to_native() != symbol_tag("constant")))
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
                    let body = BodyProfile::Granted {
                        targeted: !spec.targets.is_empty(),
                    };
                    if signature(&spec, body) {
                        if !rules.is_empty() {
                            grants.push(profiles.len());
                        }
                        profiles.push(Profile {
                            spec,
                            slot: u16::try_from(slot)?,
                            providers: rules,
                            aura: None,
                            body,
                            donor_filter: None,
                        });
                    }
                    continue;
                }
                let legend_source = crate::has_type(card, legend);
                let gear_source = crate::has_type(card, gear);
                if spec
                    .active_zones
                    .iter()
                    .any(|zone| (zone.name == "legend") != legend_source)
                {
                    continue;
                }
                let body = body_profile(pack, &spec)
                    .filter(|&body| {
                        signature(&spec, body)
                            && allowed_card_type(body, gear_source, legend_source)
                    })
                    .or_else(|| standard_profile(&spec, legend_source));
                let Some(body) = body else {
                    continue;
                };
                let aura = if matches!(body, BodyProfile::EmpowerSelf | BodyProfile::Equip) {
                    read_might_aura(pack, definition, slots.clone())?
                } else {
                    None
                };
                let donor_filter =
                    if body.has_exhaust_donor() || matches!(body, BodyProfile::Standard { .. }) {
                        exhaust_donor_filter(&spec)
                    } else {
                        None
                    };
                profiles.push(Profile {
                    providers: Vec::new(),
                    donor_filter,
                    spec,
                    slot: u16::try_from(slot)?,
                    aura,
                    body,
                });
            }
        }
        let tags = if profiles
            .iter()
            .any(|profile| profile.body == BodyProfile::NamedTag)
        {
            super::named_tag::catalogue(pack)?
        } else {
            Vec::new()
        };
        Ok(Self {
            legacy_projection: false,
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
        (profile.body == BodyProfile::ReturnObject).then_some((binding, target))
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
            .any(|profile| profile.body == BodyProfile::NamedTag)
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
            .any(|profile| profile.spec.card == definition && profile.body == BodyProfile::Equip)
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

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn discover_gear_activations(
        &self,
        actor: SeatId,
    ) -> Result<Vec<GearActivationOption>> {
        if !self.turn.priority().allows(actor, Timing::Reaction)
            || self.rules.gear_activations.profiles.is_empty()
        {
            return Ok(Vec::new());
        }
        let board = self.view();
        let mut options = Vec::new();
        let legend = self.zones().owned(actor, SeatZone::Legend);
        let world = self.world();
        for (entity, state) in world.entities() {
            if !world.locate(entity).is_some_and(|location| {
                legend == Some(location.zone)
                    || self.is_board_zone(location.zone)
                    || location.zone == self.zones().battlefield_cards
            }) {
                continue;
            }
            let source = EntityRef {
                entity,
                incarnation: state.incarnation,
            };
            let Some(definition) = board.card_definition(source) else {
                continue;
            };
            let catalog = &self.rules.gear_activations;
            let own = catalog
                .profiles_for(definition)
                .iter()
                .filter(|profile| profile.providers.is_empty());
            let grants = catalog.grants.iter().map(|&index| &catalog.profiles[index]);
            let temporary = self
                .facts
                .granted_activations
                .iter()
                .filter(|(target, _)| *target == source)
                .filter_map(|(_, slot)| catalog.profiles.iter().find(|p| p.slot == *slot));
            let inherited_profiles = if board.has_self_trait(source, "inherit_exhaust_abilities") {
                catalog.profiles.as_slice()
            } else {
                &[]
            };
            let inherited = inherited_profiles.iter().filter(|profile| {
                profile.providers.is_empty()
                    && profile.spec.card != definition
                    && profile.exhausts_source()
            });
            for profile in own.chain(grants).chain(temporary).chain(inherited) {
                if catalog.legacy_projection && profile.body == BodyProfile::OrientGroup {
                    continue;
                }
                if self.rules.prior_wave_four_replay
                    && profile.body == BodyProfile::EmpowerSelf
                    && profile.spec.allow_consumed_source
                {
                    continue;
                }
                if (self.rules.prior_wave_six_replay
                    || matches!(
                        self.rules.pack_sha256,
                        super::archived_packs::TOURNAMENT
                            | super::archived_packs::BATCH10
                            | super::archived_packs::WAVE_ONE
                            | super::archived_packs::WAVE_TWO
                            | super::archived_packs::MERGED_952
                    ))
                    && matches!(profile.body, BodyProfile::Standard { .. })
                {
                    continue;
                }
                if let Some(plan) = self.gear_activation_plan(
                    &board,
                    actor,
                    source,
                    profile,
                    ActivationElection::default(),
                )? {
                    options.push(plan.option);
                }
            }
        }
        Ok(options)
    }

    fn available_activation_attempt(
        &self,
        source: EntityRef,
        actor: SeatId,
        profile: &Profile<'_>,
    ) -> Result<Option<UsageAttempt>> {
        let Some(limit) = profile.spec.usage_limit else {
            return Ok(None);
        };
        let slot = u32::from(profile.slot);
        let view = self.view();
        let original = self.attachment_copy_ability(source, slot);
        let copies = view
            .text_copies(source)
            .filter(|copy| copy.definition == profile.spec.card)
            .map(|copy| (u32::from(copy.instance) << 16) | slot);
        for ability in std::iter::once(original).chain(copies) {
            let attempt = UsageAttempt {
                ability,
                ..profile.usage_attempt(actor, source, self.turn.turn())
            };
            if self.usage.remaining(self.world(), limit, attempt)? != 0 {
                return Ok(Some(attempt));
            }
        }
        Ok(None)
    }

    // Inherited text is read from the current board both on discovery and on
    // announcement. An exhausted provider still has its printed abilities.
    fn inherited_provider(
        &self,
        board: &impl ExprHost,
        source: EntityRef,
        actor: SeatId,
        profile: &Profile<'_>,
    ) -> Result<Option<EntityRef>> {
        if board.controller(source) != Some(actor)
            || !board
                .entity_zone(source)
                .is_some_and(|zone| self.is_board_zone(zone))
            || !profile.exhausts_source()
            || !self
                .view()
                .has_self_trait(source, "inherit_exhaust_abilities")
        {
            return Ok(None);
        }
        let legend = self
            .zones()
            .owned(actor, SeatZone::Legend)
            .and_then(|zone| self.world().members(zone))
            .into_iter()
            .flatten()
            .filter_map(|&id| self.world().bind_entity(id));
        for provider in self.friendly_permanents(actor).chain(legend) {
            if source == provider
                || board.controller(provider) != Some(actor)
                || !board
                    .entity_zone(provider)
                    .and_then(|zone| board.zone_kind(zone))
                    .is_some_and(|kind| {
                        profile.spec.active_zones.iter().any(|zone| zone.id == kind)
                    })
            {
                continue;
            }
            if profile.providers.is_empty() {
                if board.card_definition(provider) == Some(profile.spec.card) {
                    return Ok(Some(provider));
                }
            } else {
                for donor in self
                    .friendly_permanents(actor)
                    .filter(|&object| board.card_definition(object) == Some(profile.spec.card))
                {
                    for rule in &profile.providers {
                        if rule.applies_to_actor(board, donor, provider, actor)? {
                            return Ok(Some(provider));
                        }
                    }
                }
            }
        }
        Ok(None)
    }

    fn gear_activation_plan(
        &self,
        board: &impl ExprHost,
        actor: SeatId,
        source: EntityRef,
        profile: &Profile<'_>,
        election: ActivationElection,
    ) -> Result<Option<ActivationPlan>> {
        let spec = &profile.spec;
        let inherited = if (board.card_definition(source) != Some(spec.card)
            || !profile.providers.is_empty())
            && !self
                .facts
                .granted_activations
                .contains(&(source, profile.slot))
        {
            self.inherited_provider(board, source, actor, profile)?
        } else {
            None
        };
        if (!election.weaponmaster && !self.turn.priority().allows(actor, profile.timing()))
            || (profile.body == BodyProfile::ShowdownRecall && self.turn.active() != actor)
            || inherited.is_none()
                && !board
                    .entity_zone(source)
                    .and_then(|zone| board.zone_kind(zone))
                    .is_some_and(|kind| spec.active_zones.iter().any(|zone| zone.id == kind))
        {
            return Ok(None);
        }
        if profile.providers.is_empty() {
            if (inherited.is_none()
                && board.card_definition(source) != Some(spec.card)
                && !self
                    .facts
                    .granted_activations
                    .contains(&(source, profile.slot)))
                || board.controller(source) != Some(actor)
            {
                return Ok(None);
            }
        } else if inherited.is_none() {
            // Re-read the live providers on announcement too. A granted ability
            // uses the recipient as its source even after its provider leaves.
            let mut authorized = false;
            for (entity, state) in self
                .world()
                .entities()
                .filter(|(_, state)| state.definition == spec.card)
            {
                let donor = EntityRef {
                    entity,
                    incarnation: state.incarnation,
                };
                for rule in &profile.providers {
                    authorized |= rule.applies_to_actor(board, donor, source, actor)?;
                }
            }
            if !authorized {
                return Ok(None);
            }
        }
        let targets = spec
            .targets
            .first()
            .zip(election.host)
            .map_or_else(TargetBindings::new, |(target, host)| {
                [(target.bind.index, vec![host])].into()
            });
        let mut registers = Bindings::new();
        let eval = EvalContext {
            pack: self.pack,
            program: spec.program(),
            host: board,
            actor,
            source,
            registers: &EMPTY_BINDINGS,
            inputs: &EMPTY_BINDINGS,
            targets: &targets,
        };
        if !election.weaponmaster
            && let Some(condition) = spec.condition
            && !match inherited {
                Some(provider) => eval.inherited_condition(
                    condition.index,
                    provider,
                    spec.active_zones.iter().any(|zone| zone.name == "legend"),
                ),
                None => eval.bool(condition.index),
            }
            .map_err(VmError::from)?
        {
            return Ok(None);
        }
        if spec.usage_limit.is_some()
            && self
                .available_activation_attempt(source, actor, profile)?
                .is_none()
        {
            return Ok(None);
        }
        // A variable fee can be quoted only after binding its declared target.
        // Discovery advertises the least payable price, never a fictitious zero.
        if election.host.is_none() && target_priced(profile) {
            let mut best: Option<ActivationPlan> = None;
            for host in board.entities() {
                if self.activation_target_in_scope(board, profile.body, source, host)
                    && spec.targets[0]
                        .matches_announcement(&eval, host)
                        .map_err(VmError::from)?
                    && let Some(plan) = self.gear_activation_plan(
                        board,
                        actor,
                        source,
                        profile,
                        ActivationElection {
                            host: Some(host),
                            ..election
                        },
                    )?
                    && best
                        .as_ref()
                        .is_none_or(|old| old.option.energy > plan.option.energy)
                {
                    best = Some(plan);
                }
            }
            return Ok(best);
        }
        if profile.body == BodyProfile::OrientGroup {
            // RB-OURS-002 / CR 355.8. The two-object version requires two
            // distinct legal targets and enough Power for the entire group.
            if self
                .orientation_candidates(actor, source, profile)?
                .is_empty()
            {
                return Ok(None);
            }
        } else if let [target] = spec.targets.as_slice()
            && !board.entities().into_iter().any(|entity| {
                self.activation_target_in_scope(board, profile.body, source, entity)
                    && target.matches_announcement(&eval, entity).unwrap_or(false)
                    && (!profile.body.pays_target_deflect()
                        || self
                            .keyword_activation_tax(actor, entity)
                            .is_ok_and(|tax| tax.is_some()))
            })
        {
            return Ok(None);
        }
        let mut energy = None;
        let mut power = None;
        let mut exhaust = None;
        let mut disempower = None;
        let mut remove_buff = None;
        let mut exhaust_unit = None;
        let mut card_cost = None;
        let mut experience = None;
        for payment in &spec.cost.stages[0].payments {
            match payment {
                PaymentRef::Object {
                    action: ObjectCostActionRef::Exhaust,
                    candidates,
                    count: [1, 1],
                    ..
                } if profile.donor_filter == Some(candidates.index) => {}
                PaymentRef::Resource {
                    payer,
                    resource,
                    amount,
                } if exhaust.is_none() => {
                    if let Some(payer) = payer
                        && eval.player(payer.index).map_err(VmError::from)? != actor
                    {
                        return Ok(None);
                    }
                    let amount = u32::try_from(eval.int(amount.index).map_err(VmError::from)?)?;
                    if resource.id == u32::from(self.rules.runes.energy().0)
                        && energy.is_none()
                        && power.is_none()
                    {
                        energy = Some(amount);
                    } else if resource.name == "experience"
                        && matches!(
                            profile.body,
                            BodyProfile::Equip
                                | BodyProfile::ExperienceTarget
                                | BodyProfile::Standard { .. }
                        )
                        && experience.is_none()
                    {
                        let resource = tcg_core::play::ResourceId(u8::try_from(resource.id)?);
                        if self
                            .resources
                            .amount(actor, resource)
                            .is_none_or(|balance| balance < amount)
                        {
                            return Ok(None);
                        }
                        experience = Some(Payment::Spend {
                            payer: actor,
                            resource,
                            amount,
                        });
                    } else if power.is_none() {
                        let Some(domain) = RuneDomain::ALL.into_iter().find(|domain| {
                            resource.id == u32::from(self.rules.runes.power(*domain).0)
                        }) else {
                            return Ok(None);
                        };
                        power = Some((amount, vec![domain]));
                    } else {
                        return Ok(None);
                    }
                }
                PaymentRef::AnyResource {
                    payer,
                    resources,
                    amount,
                } if power.is_none() => {
                    if let Some(payer) = payer
                        && eval.player(payer.index).map_err(VmError::from)? != actor
                    {
                        return Ok(None);
                    }
                    let domains = resources
                        .iter()
                        // The rune payment planner already considers stored Wild
                        // for every domain. Some signed prices list it explicitly.
                        .filter(|resource| resource.id != u32::from(self.rules.runes.wild().0))
                        .map(|resource| {
                            RuneDomain::ALL.into_iter().find(|domain| {
                                resource.id == u32::from(self.rules.runes.power(*domain).0)
                            })
                        })
                        .collect::<Option<Vec<_>>>();
                    let Some(domains) = domains else {
                        return Ok(None);
                    };
                    let payment_eval = EvalContext {
                        registers: &registers,
                        ..eval
                    };
                    let amount =
                        u32::try_from(payment_eval.int(amount.index).map_err(VmError::from)?)?;
                    power = Some((amount, domains));
                }
                PaymentRef::Object {
                    action: ObjectCostActionRef::RemoveCounter { counter, amount },
                    candidates,
                    count: [1, 1],
                    bind: None,
                } if disempower.is_none() && remove_buff.is_none() => {
                    if board.counter(source, counter.id).unwrap_or_default() <= 0
                        || eval.int(amount.index).map_err(VmError::from)? != 1
                        || !eval
                            .filter(candidates.index, source)
                            .map_err(VmError::from)?
                    {
                        return Ok(None);
                    }
                    if counter.name == "buff" {
                        remove_buff = Some(candidates.index);
                    } else {
                        disempower = Some(candidates.index);
                    }
                }
                PaymentRef::Object {
                    action: ObjectCostActionRef::Exhaust,
                    candidates,
                    count: [0, 1],
                    bind: Some(bind),
                } if exhaust_unit.is_none() => {
                    let selected = if let Some(EquipPrice::Exhaust(unit)) = election.equipment {
                        // RB-OURS-005. The printed cost selects its own object. Signed
                        // historical filters still require the previously bound host.
                        if election.host.is_none()
                            || !eval.filter(candidates.index, unit).map_err(VmError::from)?
                        {
                            return Ok(None);
                        }
                        exhaust_unit = Some((candidates.index, unit));
                        vec![unit]
                    } else {
                        Vec::new()
                    };
                    registers.insert(bind.index, tcg_ir::vm::VmValue::EntitySet(selected));
                }
                PaymentRef::Object {
                    action: ObjectCostActionRef::Exhaust,
                    candidates,
                    count: [1, 1],
                    ..
                } if exhaust.is_none() => {
                    if self
                        .entry
                        .world
                        .resolve_entity(source)
                        .is_none_or(|state| state.orientation != READY)
                        || !eval
                            .filter(candidates.index, source)
                            .map_err(VmError::from)?
                    {
                        return Ok(None);
                    }
                    exhaust = Some(candidates.index);
                }
                PaymentRef::Object {
                    action: ObjectCostActionRef::Destroy,
                    candidates,
                    count: [1, 1],
                    bind: None,
                } if matches!(
                    profile.body,
                    BodyProfile::ConsumeSource
                        | BodyProfile::Standard {
                            consumes_source: true,
                            ..
                        }
                ) =>
                {
                    if !eval
                        .filter(candidates.index, source)
                        .map_err(VmError::from)?
                    {
                        return Ok(None);
                    }
                }
                PaymentRef::Object {
                    action: ObjectCostActionRef::Move { destination },
                    candidates,
                    ..
                } if profile.body == BodyProfile::ReplayBoundCards => {
                    if !eval
                        .filter(candidates.index, source)
                        .map_err(VmError::from)?
                        || Some(eval.zone(destination.index).map_err(VmError::from)?)
                            != self.zones().owned(actor, SeatZone::Banish)
                    {
                        return Ok(None);
                    }
                }
                PaymentRef::Object {
                    action: ObjectCostActionRef::Destroy,
                    candidates,
                    ..
                } if matches!(
                    profile.body,
                    BodyProfile::Equip
                        | BodyProfile::EmpowerSelf
                        | BodyProfile::Standard {
                            consumes_source: false,
                            ..
                        }
                ) && card_cost.is_none() =>
                {
                    let filter = candidates.index;
                    let mut candidates = Vec::new();
                    for object in board.entities() {
                        if board.controller(object) == Some(actor)
                            && eval.filter(filter, object).map_err(VmError::from)?
                        {
                            candidates.push(object);
                        }
                    }
                    if candidates.is_empty() {
                        return Ok(None);
                    }
                    card_cost = Some(ActivationCardCost {
                        count: 1,
                        candidates,
                        filter,
                        route: None,
                        action: DESTROY_UNIT,
                    });
                }
                PaymentRef::Object {
                    action,
                    candidates,
                    count: [count, _],
                    ..
                } if card_cost.is_none() => {
                    let zones = self.zones();
                    let (from, destination, action) = match action {
                        ObjectCostActionRef::Discard
                            if matches!(
                                profile.body,
                                BodyProfile::BanishReplaySelf
                                    | BodyProfile::EmpowerSelf
                                    | BodyProfile::PlayUnitTokens
                                    | BodyProfile::RegisterTurnReplacement
                                    | BodyProfile::Standard { .. }
                            ) =>
                        {
                            (
                                SeatZone::Hand,
                                zones
                                    .owned(actor, SeatZone::Trash)
                                    .ok_or(BallotError::StaleRequest)?,
                                DISCARD_HAND,
                            )
                        }
                        ObjectCostActionRef::Recycle { destination } => {
                            let destination =
                                eval.zone(destination.index).map_err(VmError::from)?;
                            if zones.owned(actor, SeatZone::Deck) != Some(destination) {
                                return Ok(None);
                            }
                            (SeatZone::Trash, destination, RECYCLE_TRASH)
                        }
                        _ => return Ok(None),
                    };
                    let Some(origin) = zones.owned(actor, from) else {
                        return Ok(None);
                    };
                    let filter = candidates.index;
                    let mut candidates = Vec::new();
                    for object in board.zone_members(origin).unwrap_or_default() {
                        if board.owner(object) == Some(actor)
                            && eval.filter(filter, object).map_err(VmError::from)?
                        {
                            candidates.push(object);
                        }
                    }
                    if candidates.len() < usize::from(*count) {
                        return Ok(None);
                    }
                    card_cost = Some(ActivationCardCost {
                        count: *count,
                        candidates,
                        filter,
                        route: Some((origin, destination)),
                        action,
                    });
                }
                _ => return Ok(None),
            }
        }
        let exhaust_donor = if let Some(filter) = profile.donor_filter {
            let mut candidates = Vec::new();
            for donor in board.entities() {
                if (exhaust.is_none() || donor != source)
                    && board.controller(donor) == Some(actor)
                    && board
                        .entity_zone(donor)
                        .is_some_and(|zone| self.is_board_zone(zone))
                    && self
                        .world()
                        .resolve_entity(donor)
                        .is_some_and(|state| state.orientation == READY)
                    && eval.filter(filter, donor).map_err(VmError::from)?
                {
                    candidates.push(donor);
                }
            }
            if candidates.is_empty()
                || (profile.body == BodyProfile::RelocateToDonor
                    && !board.entities().into_iter().any(|unit| {
                        candidates.iter().any(|&donor| donor != unit)
                            && spec.targets[0]
                                .matches_announcement(&eval, unit)
                                .unwrap_or(false)
                    }))
            {
                return Ok(None);
            }
            Some(ActivationExhaust { filter, candidates })
        } else {
            None
        };
        let energy = energy.unwrap_or(0);
        let energy = if energy > 0 && !election.weaponmaster {
            energy.saturating_sub(self.view().first_activation_rebate(actor, source)?)
        } else {
            energy
        };
        let power_amount = power.as_ref().map_or(0, |(amount, _)| *amount);
        let weaponmaster_discount = u32::from(
            election.weaponmaster
                && power
                    .as_ref()
                    .is_some_and(|(_, domains)| domains.len() == RuneDomain::ALL.len()),
        );
        let reducers = if profile.body == BodyProfile::EmpowerSelf {
            self.view().empower_cost_rebates(actor, source)
        } else {
            0
        };
        let purpose = if self.has_card_type(
            source,
            pack_symbol(self.pack, "card_type", "gear").unwrap_or(u32::MAX),
        ) == Some(true)
        {
            SpendPurpose::GearAbility
        } else if self.has_card_type(
            source,
            pack_symbol(self.pack, "card_type", "unit").unwrap_or(u32::MAX),
        ) == Some(true)
        {
            SpendPurpose::UnitAbility
        } else {
            SpendPurpose::Other
        };
        let mut prices = Vec::<(ActivationPrice, _)>::new();
        for energy_rebate in (0..=reducers).rev() {
            let price = ActivationPrice {
                energy: energy.saturating_sub(energy_rebate),
                power: power_amount
                    .saturating_sub(reducers - energy_rebate + weaponmaster_discount),
            };
            if prices.iter().any(|(existing, _)| *existing == price) {
                continue;
            }
            let cost = BoxCost {
                energy: price.energy,
                power: power.as_ref().filter(|_| price.power != 0).map_or(
                    PowerRequirement::None,
                    |(_, domains)| PowerRequirement::OneOf {
                        amount: price.power,
                        domains: domains.clone(),
                    },
                ),
            };
            if let Some(costs) = self.rules.deployment.legend_resources().quote_box(
                &self.rules.runes,
                &self.entry.world,
                &self.resources,
                actor,
                &cost,
                SpendContext::from_priority(purpose, self.turn.priority()),
            ) {
                prices.push((price, costs));
            }
        }
        let choices = (reducers != 0).then(|| prices.iter().map(|&(price, _)| price).collect());
        let quoted = prices
            .into_iter()
            .find(|(price, _)| election.discounted.is_none_or(|elected| elected == *price));
        let mut costs = if let Some((_, costs)) = quoted {
            costs
        } else if election.host.is_none() && offers_exhaust_price(spec) {
            let Some(hosts) = spec.targets.first() else {
                return Ok(None);
            };
            let mut legal_exhaust = false;
            'hosts: for host in board.entities() {
                if !hosts
                    .matches_announcement(&eval, host)
                    .map_err(VmError::from)?
                {
                    continue;
                }
                for payer in self.ready_equip_payers(actor) {
                    if self
                        .gear_activation_plan(
                            board,
                            actor,
                            source,
                            profile,
                            ActivationElection {
                                host: Some(host),
                                equipment: Some(EquipPrice::Exhaust(payer)),
                                ..election
                            },
                        )?
                        .is_some()
                    {
                        legal_exhaust = true;
                        break 'hosts;
                    }
                }
            }
            if !legal_exhaust {
                return Ok(None);
            }
            play::CostBundle::default()
        } else {
            return Ok(None);
        };
        for (action, filter) in [
            (SELF_DISEMPOWER, disempower),
            (SELF_REMOVE_BUFF, remove_buff),
            (SELF_EXHAUST, exhaust),
        ] {
            let Some(filter) = filter else {
                continue;
            };
            costs.stages[0].push(Payment::Objects {
                action,
                selection: TargetSelection {
                    spec: TargetSpec {
                        count: [1, 1],
                        filter,
                        group_constraint: None,
                    },
                    objects: vec![source],
                },
            });
        }
        if let Some((filter, host)) = exhaust_unit {
            costs.stages[0].push(Payment::Objects {
                action: EXHAUST_UNIT,
                selection: TargetSelection {
                    spec: TargetSpec {
                        count: [1, 1],
                        filter,
                        group_constraint: None,
                    },
                    objects: vec![host],
                },
            });
        }
        if let Some(experience) = experience {
            costs.stages[0].insert(0, experience);
        }
        let mut grant = spec.payment_grant(0)?;
        if inherited.is_some() {
            let kind = board
                .entity_zone(source)
                .and_then(|zone| board.zone_kind(zone))
                .ok_or(BallotError::InvalidOption)?;
            grant.origin_kinds = vec![u8::try_from(kind)?];
        }
        Ok(Some(ActivationPlan {
            option: GearActivationOption {
                actor,
                source,
                slot: profile.slot,
                energy,
                power: power_amount,
            },
            request: PlayRequest {
                actor,
                source,
                grant,
                modes: Vec::new(),
                targets: Vec::new(),
                costs,
            },
            choices,
            card_cost,
            exhaust: exhaust_donor,
        }))
    }

    pub(super) fn requires_distinct_donor(&self, choice: GearActivationOption) -> bool {
        self.rules
            .gear_activations
            .profiles
            .iter()
            .any(|p| p.slot == choice.slot && p.body == BodyProfile::RelocateToDonor)
    }

    pub(super) fn activation_exhaust_donors(
        &self,
        choice: GearActivationOption,
    ) -> Result<Option<Vec<EntityRef>>> {
        let profile = self
            .rules
            .gear_activations
            .profiles
            .iter()
            .find(|profile| profile.slot == choice.slot)
            .ok_or(BallotError::StaleRequest)?;
        if profile.donor_filter.is_none() {
            return Ok(None);
        }
        let plan = self
            .gear_activation_plan(
                &self.view(),
                choice.actor,
                choice.source,
                profile,
                ActivationElection::default(),
            )?
            .filter(|plan| plan.option == choice)
            .ok_or(BallotError::StaleRequest)?;
        Ok(plan.exhaust.map(|payment| payment.candidates))
    }

    pub(super) fn activation_card_cost(
        &self,
        choice: GearActivationOption,
    ) -> Result<Option<ActivationCardCost>> {
        let profile = self
            .rules
            .gear_activations
            .profiles
            .iter()
            .find(|profile| profile.slot == choice.slot)
            .ok_or(BallotError::StaleRequest)?;
        if !matches!(
            profile.body,
            BodyProfile::Equip
                | BodyProfile::BanishReplaySelf
                | BodyProfile::EmpowerSelf
                | BodyProfile::PlayUnitTokens
                | BodyProfile::RegisterTurnReplacement
                | BodyProfile::Standard { .. }
        ) {
            return Ok(None);
        }
        let plan = self
            .gear_activation_plan(
                &self.view(),
                choice.actor,
                choice.source,
                profile,
                ActivationElection::default(),
            )?
            .filter(|plan| plan.option == choice)
            .ok_or(BallotError::StaleRequest)?;
        Ok(plan.card_cost)
    }

    pub(super) fn activation_prices(
        &self,
        choice: GearActivationOption,
    ) -> Result<Option<Vec<ActivationPrice>>> {
        let profile = self
            .rules
            .gear_activations
            .profiles
            .iter()
            .find(|profile| profile.slot == choice.slot)
            .ok_or(BallotError::StaleRequest)?;
        let plan = self
            .gear_activation_plan(
                &self.view(),
                choice.actor,
                choice.source,
                profile,
                ActivationElection::default(),
            )?
            .filter(|plan| plan.option == choice)
            .ok_or(BallotError::StaleRequest)?;
        Ok(plan.choices)
    }

    pub(super) fn valid_declared_mover(&self, activation: &ActivatedGear) -> Result<bool> {
        let Some(destination) = activation.move_destination else {
            return Ok(true);
        };
        let [mover] = activation.declared.as_slice() else {
            return Ok(false);
        };
        let profile = self
            .rules
            .gear_activations
            .profiles
            .iter()
            .find(|p| p.slot == activation.slot)
            .ok_or(BallotError::StaleRequest)?;
        let [target] = profile.spec.targets.as_slice() else {
            return Ok(false);
        };
        let board = self.view();
        let eval = EvalContext {
            pack: self.pack,
            program: profile.spec.program(),
            host: &board,
            actor: activation.paid.actor,
            source: activation.paid.source,
            registers: &EMPTY_BINDINGS,
            inputs: &EMPTY_BINDINGS,
            targets: &activation.targets,
        };
        let base = self.zones().owned(activation.paid.actor, SeatZone::Base);
        if profile.body == BodyProfile::RelocateFromLegend
            && Some(destination) != base
            && self.entity_zone(*mover) != base
        {
            return Ok(false);
        }
        Ok(target
            .matches_resolution(&eval, *mover)
            .map_err(VmError::from)?)
    }

    pub(super) fn chooses_battlefield_from_base(
        &self,
        choice: GearActivationOption,
        target: EntityRef,
    ) -> bool {
        self.rules.gear_activations.profiles.iter().any(|profile| {
            profile.slot == choice.slot && profile.body == BodyProfile::RelocateFromLegend
        }) && self.entity_zone(target) == self.zones().owned(choice.actor, SeatZone::Base)
    }

    pub(super) fn activation_uses_pair(&self, choice: GearActivationOption) -> bool {
        self.rules.gear_activations.profiles.iter().any(|profile| {
            profile.slot == choice.slot
                && profile.body == BodyProfile::OrientGroup
                && profile.spec.targets[0].count == [2, 2]
        })
    }

    fn orientation_candidates(
        &self,
        actor: SeatId,
        source: EntityRef,
        profile: &Profile<'_>,
    ) -> Result<Vec<EntityRef>> {
        let rule = &profile.spec.targets[0];
        let view = self.view();
        let eval = EvalContext {
            pack: self.pack,
            program: profile.spec.program(),
            host: &view,
            actor,
            source,
            registers: &EMPTY_BINDINGS,
            inputs: &EMPTY_BINDINGS,
            targets: &EMPTY_TARGETS,
        };
        let mut candidates = Vec::new();
        for object in view.entities() {
            if rule
                .matches_announcement(&eval, object)
                .map_err(VmError::from)?
                && self.keyword_activation_tax(actor, object)?.is_some()
            {
                candidates.push(object);
            }
        }
        if rule.count == [1, 1] {
            return Ok(candidates);
        }
        let mut paired = Vec::new();
        for &first in &candidates {
            for &second in &candidates {
                if first != second
                    && self
                        .activation_group_tax(actor, &[first, second])?
                        .is_some()
                {
                    paired.push(first);
                    break;
                }
            }
        }
        Ok(paired)
    }

    pub(super) fn is_standard_activation_slot(&self, slot: u16) -> bool {
        self.rules
            .gear_activations
            .profiles
            .iter()
            .any(|p| p.slot == slot && matches!(p.body, BodyProfile::Standard { .. }))
    }

    // CR 359.3.e.7–8. Keep each surviving target of the orientation instruction.
    // An object that left play and re-entered has a different incarnation.
    pub(super) fn retain_orientation_targets(
        &self,
        activation: &mut ActivatedGear,
    ) -> Result<bool> {
        let Some(profile) = self.rules.gear_activations.profiles.iter().find(|profile| {
            profile.slot == activation.slot
                && matches!(
                    profile.body,
                    BodyProfile::OrientGroup
                        | BodyProfile::ExperienceTarget
                        | BodyProfile::Standard { targeted: true, .. }
                )
        }) else {
            return Ok(true);
        };
        let rule = &profile.spec.targets[0];
        let view = self.view();
        let eval = EvalContext {
            pack: self.pack,
            program: profile.spec.program(),
            host: &view,
            actor: activation.paid.actor,
            source: activation.paid.source,
            registers: &EMPTY_BINDINGS,
            inputs: &EMPTY_BINDINGS,
            targets: &activation.targets,
        };
        let mut valid = Vec::new();
        for &object in &activation.declared {
            if self.entity_zone(object).is_some_and(|zone| {
                self.is_board_zone(zone)
                    || self.battlefield_sources().any(|field| field.card == object)
            }) && rule
                .matches_resolution(&eval, object)
                .map_err(VmError::from)?
            {
                valid.push(object);
            }
        }
        activation.targets.insert(rule.bind.index, valid.clone());
        activation.declared = valid;
        Ok(matches!(profile.body, BodyProfile::Standard { .. }) || !activation.declared.is_empty())
    }

    pub(super) fn activation_targets(
        &self,
        choice: GearActivationOption,
    ) -> Result<Option<Vec<EntityRef>>> {
        let profile = self
            .rules
            .gear_activations
            .profiles
            .iter()
            .find(|profile| profile.slot == choice.slot)
            .ok_or(BallotError::StaleRequest)?;
        let [target] = profile.spec.targets.as_slice() else {
            return Ok(None);
        };
        if profile.body == BodyProfile::OrientGroup {
            return self
                .orientation_candidates(choice.actor, choice.source, profile)
                .map(Some);
        }
        let board = self.view();
        let eval = EvalContext {
            pack: self.pack,
            program: profile.spec.program(),
            host: &board,
            actor: choice.actor,
            source: choice.source,
            registers: &EMPTY_BINDINGS,
            inputs: &EMPTY_BINDINGS,
            targets: &EMPTY_TARGETS,
        };
        let candidates = board
            .entities()
            .into_iter()
            .filter(|&entity| {
                self.activation_target_in_scope(&board, profile.body, choice.source, entity)
            })
            .filter_map(|entity| match target.matches_announcement(&eval, entity) {
                Ok(true) => Some(Ok(entity)),
                Ok(false) => None,
                Err(error) => Some(Err(VmError::from(error))),
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        if profile.body == BodyProfile::RelocateToDonor {
            let donors = self.activation_exhaust_donors(choice)?.unwrap_or_default();
            return Ok(Some(
                candidates
                    .into_iter()
                    .filter(|unit| donors.iter().any(|donor| donor != unit))
                    .collect(),
            ));
        }
        if profile.body.pays_target_deflect() {
            let mut payable = Vec::new();
            for target in candidates {
                if self.keyword_activation_tax(choice.actor, target)?.is_some() {
                    payable.push(target);
                }
            }
            return Ok(Some(payable));
        }
        if target_priced(profile) {
            let mut payable = Vec::new();
            for host in candidates {
                if self
                    .gear_activation_plan(
                        &board,
                        choice.actor,
                        choice.source,
                        profile,
                        ActivationElection {
                            host: Some(host),
                            ..Default::default()
                        },
                    )?
                    .is_some()
                {
                    payable.push(host);
                }
            }
            return Ok(Some(payable));
        }
        if !offers_exhaust_price(&profile.spec) {
            return Ok(Some(candidates));
        }
        let mut payable = Vec::new();
        for host in candidates {
            if self
                .equip_prices(choice, host, false)?
                .is_some_and(|prices| !prices.is_empty())
            {
                payable.push(host);
            }
        }
        Ok(Some(payable))
    }

    fn activation_target_in_scope(
        &self,
        board: &impl ExprHost,
        body: BodyProfile,
        source: EntityRef,
        target: EntityRef,
    ) -> bool {
        if body == BodyProfile::NamedTag {
            return self.has_named_tag(source, target);
        }
        body != BodyProfile::ShowdownRecall
            || self
                .turn
                .priority()
                .showdown()
                .is_some_and(|showdown| board.entity_zone(target) == Some(showdown.battlefield))
    }

    fn keyword_activation_tax(
        &self,
        actor: SeatId,
        target: EntityRef,
    ) -> Result<Option<(u16, play::CostBundle)>> {
        self.activation_group_tax(actor, &[target])
    }

    fn activation_group_tax(
        &self,
        actor: SeatId,
        targets: &[EntityRef],
    ) -> Result<Option<(u16, play::CostBundle)>> {
        let board = self.view();
        let deflect = pack_symbol(self.pack, "keyword", "Deflect");
        let funds = DeflectFunds {
            runes: &self.rules.runes,
            pools: &self.resources,
            effective_amount: &|_, target| board.effective_deflect(target, deflect?),
        };
        let mut amount = 0_u16;
        for &target in targets {
            amount = amount
                .checked_add(funds.amount(&self.rules.triggers, &board, actor, target)?)
                .ok_or(BallotError::InvalidOption)?;
        }
        if amount == 0 {
            return Ok(Some((0, play::CostBundle::default())));
        }
        Ok(funds
            .quote(self.world(), actor, amount)
            .map(|cost| (amount, cost)))
    }

    pub(super) fn activation_target_tax(
        &self,
        choice: GearActivationOption,
        target: EntityRef,
    ) -> Result<u16> {
        if let Some(profile) = self
            .rules
            .gear_activations
            .profiles
            .iter()
            .find(|profile| profile.slot == choice.slot && target_priced(profile))
        {
            let quote = self
                .gear_activation_plan(
                    &self.view(),
                    choice.actor,
                    choice.source,
                    profile,
                    ActivationElection {
                        host: Some(target),
                        ..Default::default()
                    },
                )?
                .ok_or(BallotError::InvalidOption)?;
            return Ok(u16::try_from(quote.option.energy)?);
        }
        if self
            .rules
            .gear_activations
            .profiles
            .iter()
            .any(|profile| profile.slot == choice.slot && profile.body.pays_target_deflect())
        {
            return self
                .keyword_activation_tax(choice.actor, target)?
                .map(|(amount, _)| amount)
                .ok_or(BallotError::InvalidOption.into());
        }
        Ok(0)
    }

    fn ready_equip_payers(&self, actor: SeatId) -> impl Iterator<Item = EntityRef> + '_ {
        self.world().entities().filter_map(move |(entity, state)| {
            let unit = EntityRef {
                entity,
                incarnation: state.incarnation,
            };
            (state.orientation == READY
                && self.controller(unit) == Some(actor)
                && self
                    .entity_zone(unit)
                    .is_some_and(|zone| self.is_board_zone(zone)))
            .then_some(unit)
        })
    }

    pub(super) fn equip_prices(
        &self,
        choice: GearActivationOption,
        host: EntityRef,
        weaponmaster: bool,
    ) -> Result<Option<Vec<EquipPrice>>> {
        let profile = self
            .rules
            .gear_activations
            .profiles
            .iter()
            .find(|profile| profile.slot == choice.slot)
            .ok_or(BallotError::StaleRequest)?;
        if !offers_exhaust_price(&profile.spec) {
            return Ok(None);
        }
        let board = self.view();
        let mut choices = Vec::new();
        for equipment in std::iter::once(EquipPrice::Power).chain(
            self.ready_equip_payers(choice.actor)
                .map(EquipPrice::Exhaust),
        ) {
            if self
                .gear_activation_plan(
                    &board,
                    choice.actor,
                    choice.source,
                    profile,
                    ActivationElection {
                        host: Some(host),
                        equipment: Some(equipment),
                        weaponmaster,
                        ..ActivationElection::default()
                    },
                )?
                .is_some()
            {
                choices.push(equipment);
            }
        }
        Ok(Some(choices))
    }

    pub(super) fn has_equip_price_election(&self, choice: GearActivationOption) -> Result<bool> {
        let profile = self
            .rules
            .gear_activations
            .profiles
            .iter()
            .find(|profile| profile.slot == choice.slot)
            .ok_or(BallotError::StaleRequest)?;
        Ok(offers_exhaust_price(&profile.spec))
    }

    pub(super) fn activate_gear(&mut self, choice: GearActivationOption) -> Result<ChainId> {
        self.activate_gear_with_target(choice, None)
    }

    pub(super) fn activate_gear_with_target(
        &mut self,
        choice: GearActivationOption,
        target: Option<EntityRef>,
    ) -> Result<ChainId> {
        self.activate_with_election(choice, target, None)
    }

    pub(super) fn activate_with_election(
        &mut self,
        choice: GearActivationOption,
        target: Option<EntityRef>,
        elected: Option<ActivationPrice>,
    ) -> Result<ChainId> {
        self.activate_with_object_cost(choice, target, elected, &[])
    }

    pub(super) fn activate_with_object_cost(
        &mut self,
        choice: GearActivationOption,
        target: Option<EntityRef>,
        elected: Option<ActivationPrice>,
        selected: &[EntityRef],
    ) -> Result<ChainId> {
        match self.activate_equipment_payment(choice, target, elected, selected, None)? {
            PrioritySubmission::Activation(id) => Ok(id),
            _ => Err(BallotError::InvalidOption.into()),
        }
    }

    pub(super) fn activate_equipment_payment(
        &mut self,
        choice: GearActivationOption,
        target: Option<EntityRef>,
        elected: Option<ActivationPrice>,
        selected: &[EntityRef],
        equipment: Option<EquipPrice>,
    ) -> Result<PrioritySubmission> {
        if self.rules.gear_activations.profiles.iter().any(|profile| {
            profile.slot == choice.slot
                && (matches!(
                    profile.body,
                    BodyProfile::ConsumeSource
                        | BodyProfile::ReplayBoundCards
                        | BodyProfile::Standard {
                            consumes_source: true,
                            ..
                        }
                ) || profile.spec.cost.stages[0].payments.iter().any(|payment| {
                    matches!(
                        payment,
                        PaymentRef::Object {
                            action: ObjectCostActionRef::Destroy,
                            ..
                        }
                    )
                }))
        }) {
            let mut trial = self.clone();
            let id =
                trial.commit_equipment_payment(choice, target, elected, selected, equipment)?;
            *self = trial;
            return Ok(id);
        }
        self.commit_equipment_payment(choice, target, elected, selected, equipment)
    }

    fn commit_equipment_payment(
        &mut self,
        choice: GearActivationOption,
        target: Option<EntityRef>,
        elected: Option<ActivationPrice>,
        selected: &[EntityRef],
        equipment: Option<EquipPrice>,
    ) -> Result<PrioritySubmission> {
        let profile = self
            .rules
            .gear_activations
            .profiles
            .iter()
            .find(|profile| profile.slot == choice.slot)
            .ok_or(BallotError::StaleRequest)?;
        let timing = profile.timing();
        self.turn
            .priority()
            .check_announcement(choice.actor, timing)?;
        let ActivationPlan {
            option: fresh,
            mut request,
            card_cost,
            exhaust,
            ..
        } = self
            .gear_activation_plan(
                &self.view(),
                choice.actor,
                choice.source,
                profile,
                ActivationElection {
                    discounted: elected,
                    host: target,
                    equipment,
                    weaponmaster: false,
                },
            )?
            .ok_or(BallotError::StaleRequest)?;
        if fresh.source != choice.source
            || fresh.slot != choice.slot
            || fresh.actor != choice.actor
            || (fresh != choice
                && !matches!(equipment, Some(EquipPrice::Exhaust(_)))
                && !target_priced(profile))
            || (offers_exhaust_price(&profile.spec) != equipment.is_some())
        {
            return Err(BallotError::StaleRequest.into());
        }
        let mut targets = TargetBindings::new();
        let pair =
            profile.body == BodyProfile::OrientGroup && profile.spec.targets[0].count == [2, 2];
        let declared = if pair { selected } else { target.as_slice() };
        match (profile.spec.targets.as_slice(), target) {
            ([], None) => {}
            ([rule], _)
                if (!pair || target.is_none())
                    && declared.len() == usize::from(rule.count[0])
                    && (!pair || declared[0] != declared[1])
                    && self.activation_targets(choice)?.is_some_and(|candidates| {
                        declared.iter().all(|t| candidates.contains(t))
                    }) =>
            {
                request.targets.push(TargetSelection {
                    spec: rule.into(),
                    objects: declared.to_vec(),
                });
                targets.insert(rule.bind.index, declared.to_vec());
                if profile.body.pays_target_deflect() {
                    let (_, cost) = self
                        .activation_group_tax(choice.actor, declared)?
                        .ok_or(BallotError::InvalidOption)?;
                    request.costs.stages[0].splice(0..0, cost.stages.into_iter().flatten());
                }
            }
            _ => return Err(BallotError::InvalidOption.into()),
        }
        let (move_destination, source_destination) = match (profile.body, target) {
            (BodyProfile::ExchangePositions, Some(other)) => {
                (self.entity_zone(choice.source), self.entity_zone(other))
            }
            (BodyProfile::RelocateFromLegend, Some(other))
                if self.chooses_battlefield_from_base(choice, other) =>
            {
                let [anchor] = selected else {
                    return Err(BallotError::InvalidOption.into());
                };
                let field = self
                    .battlefield_sources()
                    .find(|field| field.card == *anchor)
                    .ok_or(BallotError::StaleRequest)?;
                (Some(field.site), None)
            }
            (BodyProfile::RelocateFromLegend, Some(_)) => {
                (self.zones().owned(choice.actor, SeatZone::Base), None)
            }
            _ => (None, None),
        };
        let mut donor = None;
        if let Some(exhaust) = exhaust {
            let [selected] = selected else {
                return Err(BallotError::InvalidOption.into());
            };
            if !exhaust.candidates.contains(selected)
                || (profile.body == BodyProfile::RelocateToDonor && target == Some(*selected))
            {
                return Err(BallotError::InvalidOption.into());
            }
            donor = Some((exhaust.filter, *selected));
            let stages = &mut request.costs.stages[0];
            let first_source_cost = stages.iter().position(|payment| {
                matches!(
                    payment,
                    Payment::Objects {
                        action: SELF_EXHAUST,
                        ..
                    }
                )
            });
            stages.insert(
                first_source_cost.unwrap_or(stages.len()),
                Payment::Objects {
                    action: EXHAUST_DONOR,
                    selection: TargetSelection {
                        spec: TargetSpec {
                            count: [1, 1],
                            filter: exhaust.filter,
                            group_constraint: None,
                        },
                        objects: vec![*selected],
                    },
                },
            );
        } else if let Some(card_cost) = &card_cost {
            request.costs.stages[0].push(card_cost.payment(selected)?);
        } else if !selected.is_empty() && profile.body != BodyProfile::RelocateFromLegend && !pair {
            return Err(BallotError::InvalidOption.into());
        }
        let policy = ActivationPayment {
            actor: choice.actor,
            source: choice.source,
            timing: request.grant.timing,
            runes: &self.rules.runes,
            target,
            equip_payer: equipment.and_then(EquipPrice::payer),
            granted_targets: if pair { declared } else { &[] },
            card_cost: card_cost.as_ref(),
            donor,
            empowerment: (matches!(
                profile.body,
                BodyProfile::GrantKeywords
                    | BodyProfile::DiscardThenDraw
                    | BodyProfile::DisempowerTarget
                    | BodyProfile::UnitDiscount
                    | BodyProfile::TransferAndRecall
            ) || (matches!(profile.body, BodyProfile::Standard { .. })
                && request.costs.stages[0].iter().any(|payment| {
                    matches!(
                        payment,
                        Payment::Objects {
                            action: SELF_DISEMPOWER,
                            ..
                        }
                    )
                })))
            .then(|| EmpowerRules::from_pack(self.pack).map(|rules| (rules, self.pack)))
            .transpose()
            .map_err(|error| VmError::HostFailure(error.to_string()))?,
        };
        let was_ready = self
            .entry
            .world
            .resolve_entity(choice.source)
            .is_some_and(|source| source.orientation == READY);
        let usage = if let Some(limit) = profile.spec.usage_limit {
            let mut usage = self.usage.clone();
            usage.record(
                self.world(),
                limit,
                self.available_activation_attempt(choice.source, choice.actor, profile)?
                    .ok_or(BallotError::StaleRequest)?,
            )?;
            Some(usage)
        } else {
            None
        };
        let destroy_pools = card_cost
            .as_ref()
            .filter(|cost| cost.action == DESTROY_UNIT)
            .map(|_| self.resources.clone());
        let mut paid = play::play_with_rng(
            &mut self.entry.world,
            &mut self.resources,
            &policy,
            &request,
            &mut self.entry.rng,
        )
        .map_err(DeploymentError::from)?;
        let destroy = matches!(
            profile.body,
            BodyProfile::ConsumeSource
                | BodyProfile::Standard {
                    consumes_source: true,
                    ..
                }
        );
        let consume = profile.body == BodyProfile::ReplayBoundCards;
        let definition = profile.spec.card;
        let base_energy = super::activation_receipts::printed_activation_energy(
            &profile.spec,
            u32::from(self.rules.runes.energy().0),
        );
        let allows_concealed_targets = profile.body == BodyProfile::ReturnObject;
        if consume {
            self.banish_activation_source(choice.actor, choice.source)?;
            paid.receipt.stages[0].push(tcg_core::play::PaymentFact::Objects {
                action: BANISH_SOURCE,
                selected: vec![choice.source],
            });
        }
        if destroy {
            if was_ready
                && self
                    .world()
                    .resolve_entity(choice.source)
                    .is_some_and(|source| source.orientation == EXHAUSTED)
            {
                self.capture_orientation_change(choice.actor, choice.source)?;
            }
            let outcome = self.resolve_board_intent(
                Origin {
                    actor: choice.actor,
                    source: choice.source,
                    chain_item: None,
                },
                &VmIntent::Destroy {
                    cards: vec![choice.source],
                },
            )?;
            if !matches!(outcome, HostStep::Complete(outcome) if outcome.actual_count == 1) {
                return Err(BallotError::InvalidOption.into());
            }
            paid.receipt.stages[0].push(tcg_core::play::PaymentFact::Objects {
                action: SELF_DESTROY,
                selected: vec![choice.source],
            });
        }
        let disempowered = request.costs.stages[0].iter().any(|payment| {
            matches!(
                payment,
                Payment::Objects {
                    action: SELF_DISEMPOWER,
                    ..
                }
            )
        });
        if disempowered {
            self.facts.set_counter(
                choice.source,
                self.rules.showdown_members.empowered_counter(),
                0,
            );
        }
        let spent_self_buff = request.costs.stages[0].iter().any(|payment| {
            matches!(
                payment,
                Payment::Objects {
                    action: SELF_REMOVE_BUFF,
                    ..
                }
            )
        });
        if spent_self_buff {
            self.spend_unit_buff(choice.source)?;
        }
        let item = ActivatedGear {
            paid,
            definition,
            base_energy,
            slot: choice.slot,
            targets,
            declared: declared.to_vec(),
            move_destination,
            source_destination,
            allows_concealed_targets,
        };
        if card_cost
            .as_ref()
            .is_some_and(|cost| cost.action == DISCARD_HAND)
        {
            self.capture_discards(choice.actor, selected)?;
        } else if !selected.is_empty()
            && card_cost
                .as_ref()
                .is_some_and(|cost| cost.action == RECYCLE_TRASH)
        {
            self.capture_card_recycle(choice.actor)?;
        }
        if let Some(before) = destroy_pools {
            let [victim] = selected else {
                return Err(BallotError::InvalidOption.into());
            };
            return self.begin_card_cost_death(
                super::board_resolution::PaidCardDestroy::Equipment(
                    Box::new(item),
                    timing,
                    *victim,
                ),
                before,
            );
        }
        let id = self
            .turn
            .priority_mut()
            .announce(choice.actor, timing, Item::Activation(item))?;
        self.causal.record_chain_card(id.get(), definition);
        if let Some(usage) = usage {
            self.usage = usage;
        }
        if disempowered {
            self.refresh_witness_layers()?;
        }
        if spent_self_buff {
            self.settle_buff_payment(id, choice.actor)?;
        }
        let act_cause = self.make_entity_cause(choice.actor, choice.source, Some(id.get()));
        self.with_active_cause(Some(act_cause), |this| -> Result<()> {
            if let Some((_, donor)) = donor
                && donor != choice.source
            {
                this.capture_orientation_change(choice.actor, donor)?;
            }
            if !destroy
                && was_ready
                && this
                    .entry
                    .world
                    .resolve_entity(choice.source)
                    .is_some_and(|source| source.orientation == EXHAUSTED)
            {
                this.capture_orientation_change(choice.actor, choice.source)?;
            }
            if let Some(EquipPrice::Exhaust(unit)) = equipment {
                this.capture_orientation_change(choice.actor, unit)?;
            }
            this.capture_gear_activation(choice.actor, choice.source)?;
            Ok(())
        })?;
        Ok(PrioritySubmission::Activation(id))
    }

    fn destroy_for_activation(
        &mut self,
        actor: SeatId,
        source: EntityRef,
        selected: &[EntityRef],
    ) -> Result<()> {
        let outcome = self.resolve_board_intent(
            Origin {
                actor,
                source,
                chain_item: None,
            },
            &VmIntent::Destroy {
                cards: selected.to_vec(),
            },
        )?;
        if !matches!(outcome, HostStep::Complete(outcome) if outcome.actual_count == 1) {
            return Err(BallotError::InvalidOption.into());
        }
        Ok(())
    }

    pub(super) fn pay_granted_legend_exhaust(
        &mut self,
        request: &PlayRequest,
        targets: &[EntityRef],
    ) -> Result<play::PaidPlay> {
        let policy = ActivationPayment {
            actor: request.actor,
            source: request.source,
            timing: request.grant.timing,
            runes: &self.rules.runes,
            target: None,
            equip_payer: None,
            granted_targets: targets,
            card_cost: None,
            donor: None,
            empowerment: None,
        };
        Ok(
            play::play(&mut self.entry.world, &mut self.resources, &policy, request)
                .map_err(DeploymentError::from)?,
        )
    }

    fn weaponmaster_profile(
        &self,
        gear: EntityRef,
        actor: SeatId,
        host: EntityRef,
    ) -> Result<Option<&Profile<'_>>> {
        let Some(definition) = self.card_definition(gear) else {
            return Ok(None);
        };
        let Some(profile) =
            self.rules.gear_activations.profiles.iter().find(|profile| {
                profile.spec.card == definition && profile.body == BodyProfile::Equip
            })
        else {
            return Ok(None);
        };
        let [target] = profile.spec.targets.as_slice() else {
            return Ok(None);
        };
        let board = self.view();
        let eval = EvalContext {
            program: profile.spec.program(),
            pack: self.pack,
            host: &board,
            actor,
            source: gear,
            registers: &EMPTY_BINDINGS,
            inputs: &EMPTY_BINDINGS,
            targets: &EMPTY_TARGETS,
        };
        Ok(target
            .matches_announcement(&eval, host)
            .map_err(VmError::from)?
            .then_some(profile))
    }

    pub(super) fn weaponmaster_offers(
        &self,
        actor: SeatId,
        gear: EntityRef,
        host: EntityRef,
    ) -> Result<Option<WeaponmasterOffers>> {
        let Some(profile) = self.weaponmaster_profile(gear, actor, host)? else {
            return Ok(None);
        };
        if offers_exhaust_price(&profile.spec) {
            let choice = GearActivationOption {
                actor,
                source: gear,
                slot: profile.slot,
                energy: 0,
                power: 0,
            };
            return Ok(self
                .equip_prices(choice, host, true)?
                .filter(|prices| !prices.is_empty())
                .map(WeaponmasterOffers::Alternatives));
        }
        let election = ActivationElection {
            host: Some(host),
            weaponmaster: true,
            ..ActivationElection::default()
        };
        Ok(self
            .gear_activation_plan(&self.view(), actor, gear, profile, election)?
            .map(|plan| {
                plan.card_cost
                    .map_or(WeaponmasterOffers::Immediate, WeaponmasterOffers::Recycle)
            }))
    }

    pub(super) fn pay_weaponmaster(
        &mut self,
        actor: SeatId,
        gear: EntityRef,
        host: EntityRef,
        alternative: Option<EquipPrice>,
        selected: &[EntityRef],
    ) -> Result<bool> {
        let Some(profile) = self.weaponmaster_profile(gear, actor, host)? else {
            return Ok(false);
        };
        if offers_exhaust_price(&profile.spec) != alternative.is_some() {
            return Err(BallotError::InvalidOption.into());
        }
        let election = ActivationElection {
            host: Some(host),
            equipment: alternative,
            weaponmaster: true,
            ..ActivationElection::default()
        };
        let Some(ActivationPlan {
            mut request,
            card_cost,
            ..
        }) = self.gear_activation_plan(&self.view(), actor, gear, profile, election)?
        else {
            return Ok(false);
        };
        if let Some(card_cost) = &card_cost {
            request.costs.stages[0].push(card_cost.payment(selected)?);
        } else if !selected.is_empty() {
            return Err(BallotError::InvalidOption.into());
        }
        let policy = ActivationPayment {
            actor,
            source: gear,
            timing: request.grant.timing,
            runes: &self.rules.runes,
            target: Some(host),
            equip_payer: alternative.and_then(EquipPrice::payer),
            granted_targets: &[],
            card_cost: card_cost.as_ref(),
            donor: None,
            empowerment: None,
        };
        play::play_with_rng(
            &mut self.entry.world,
            &mut self.resources,
            &policy,
            &request,
            &mut self.entry.rng,
        )
        .map_err(DeploymentError::from)?;
        if card_cost
            .as_ref()
            .is_some_and(|cost| cost.action == DISCARD_HAND)
        {
            self.capture_discards(actor, selected)?;
        } else if !selected.is_empty()
            && card_cost
                .as_ref()
                .is_some_and(|cost| cost.action == RECYCLE_TRASH)
        {
            self.capture_card_recycle(actor)?;
        }
        if let Some(EquipPrice::Exhaust(unit)) = alternative {
            self.capture_orientation_change(actor, unit)?;
        }
        if card_cost
            .as_ref()
            .is_some_and(|cost| cost.action == DESTROY_UNIT)
        {
            self.destroy_for_activation(actor, gear, selected)?;
        }
        Ok(true)
    }
}

struct ActivationPayment<'a> {
    actor: SeatId,
    source: EntityRef,
    timing: u16,
    runes: &'a RuneRules,
    target: Option<EntityRef>,
    equip_payer: Option<EntityRef>,
    granted_targets: &'a [EntityRef],
    card_cost: Option<&'a ActivationCardCost>,
    donor: Option<(u32, EntityRef)>,
    empowerment: Option<(EmpowerRules, &'a ArchivedGamePack)>,
}

impl PlayPolicy for ActivationPayment<'_> {
    fn timing_allows(&self, _: &WorldState, actor: SeatId, source: EntityRef, timing: u16) -> bool {
        (actor, source, timing) == (self.actor, self.source, self.timing)
    }

    fn modes_allow(&self, _: &WorldState, _: SeatId, _: EntityRef, modes: &[u16]) -> bool {
        modes.is_empty()
    }

    fn matches_target(
        &self,
        world: &WorldState,
        actor: SeatId,
        source: EntityRef,
        filter: u32,
        target: EntityRef,
    ) -> bool {
        actor == self.actor
            && source == self.source
            && world.resolve_entity(target).is_some_and(|state| {
                self.target == Some(target)
                    || self.equip_payer == Some(target)
                    || self.granted_targets.contains(&target)
                    || self.donor == Some((filter, target))
                    || target == source
                        && (state.orientation == READY
                            || self.empowerment.is_some()
                            || self.target != Some(source))
                    || self.card_cost.is_some_and(|card_cost| {
                        card_cost.filter == filter
                            && card_cost.candidates.contains(&target)
                            && card_cost.route.is_none_or(|(origin, _)| {
                                state.owner == actor
                                    && world
                                        .locate(target.entity)
                                        .is_some_and(|location| location.zone == origin)
                            })
                    })
            })
    }

    fn matches_group(
        &self,
        _: &WorldState,
        _: SeatId,
        _: EntityRef,
        _: u32,
        _: &[EntityRef],
    ) -> bool {
        false
    }

    fn pay_objects(
        &self,
        context: &mut PaymentContext<'_>,
        actor: SeatId,
        action: u16,
        choices: &[EntityRef],
    ) -> std::result::Result<(), PlayError> {
        if actor == self.actor {
            match action {
                SELF_DISEMPOWER
                    if let Some((rules, pack)) = self.empowerment
                        && choices == [self.source] =>
                {
                    return rules
                        .pay_disempower(pack, context, actor, self.source)
                        .ok()
                        .flatten()
                        .map(|_| ())
                        .ok_or(PlayError::IllegalTarget(self.source));
                }
                SELF_REMOVE_BUFF if choices == [self.source] => {
                    return Ok(());
                }
                SELF_EXHAUST if choices == [self.source] => {
                    return context.set_orientation(self.source, EXHAUSTED);
                }
                EXHAUST_DONOR
                    if let Some((_, donor)) = self.donor
                        && choices == [donor]
                        && context
                            .world()
                            .resolve_entity(donor)
                            .is_some_and(|state| state.orientation == READY) =>
                {
                    return context.set_orientation(donor, EXHAUSTED);
                }
                EXHAUST_UNIT
                    if let Some(unit) = self.equip_payer
                        && choices == [unit]
                        && context
                            .world()
                            .resolve_entity(unit)
                            .is_some_and(|state| state.orientation == READY) =>
                {
                    return context.set_orientation(unit, EXHAUSTED);
                }
                // The host commits the checked destroy through the board intent
                // pipeline, including death replacements and LKI observers.
                DESTROY_UNIT
                    if self.card_cost.is_some_and(|cost| {
                        cost.action == action
                            && choices.len() == 1
                            && cost.candidates.contains(&choices[0])
                    }) =>
                {
                    return Ok(());
                }
                DISCARD_HAND
                    if let Some((_, destination)) = self.card_cost.and_then(|cost| cost.route)
                        && !choices.is_empty() =>
                {
                    for &card in choices {
                        context.move_to_end(card, destination)?;
                    }
                    return Ok(());
                }
                RECYCLE_TRASH
                    if let Some((_, destination)) = self.card_cost.and_then(|cost| cost.route) =>
                {
                    context.append_shuffled(choices, destination)?;
                    return Ok(());
                }
                _ => {}
            }
        }
        Err(PlayError::UnsupportedPayment(action))
    }

    fn produce(
        &self,
        context: &mut PaymentContext<'_>,
        actor: SeatId,
        ability: u16,
        source: EntityRef,
    ) -> std::result::Result<(), PlayError> {
        self.runes
            .produce(context, actor, ability, source)
            .unwrap_or(Err(PlayError::UnsupportedPayment(ability)))
    }
}
