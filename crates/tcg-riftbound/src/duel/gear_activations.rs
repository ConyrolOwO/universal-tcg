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
const EXHAUST_HOST: u16 = 0x37;
const SELF_DISEMPOWER: u16 = 0x38;
const SELF_DESTROY: u16 = 0x3a;
const EXHAUST_DONOR: u16 = 0x3b;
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
            allows_concealed_targets: false,
        }
    }

    pub(super) fn start<'p>(&self, pack: &'p ArchivedGamePack, id: ChainId) -> Result<Vm<'p>> {
        Ok(Vm::new(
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
        )?)
    }
}

#[derive(Clone)]
pub(super) struct GearActivations<'p> {
    profiles: Vec<Profile<'p>>,
    pub(super) tags: Vec<&'p str>,
}

#[derive(Clone)]
struct Profile<'p> {
    spec: ActivationSpecRef<'p>,
    slot: u16,
    aura: Option<StaticSpecRef<'p>>,
    body: BodyProfile,
    donor_filter: Option<u32>,
}

impl Profile<'_> {
    fn timing(&self) -> Timing {
        if self.body == BodyProfile::ReactiveDraw {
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
    Exhaust,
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
    origin: ZoneId,
    destination: ZoneId,
    action: u16,
}

pub(super) enum WeaponmasterOffers {
    Immediate,
    Alternatives(Vec<EquipPrice>),
    Recycle(ActivationCardCost),
}

impl ActivationCardCost {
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
    DestroySelf,
    EmpowerSelf,
    ReplayLinkedUnit,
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
    PlayModifier,
}

impl BodyProfile {
    fn is_targeted(self) -> bool {
        matches!(
            self,
            Self::Equip
                | Self::ReturnObject
                | Self::ShowdownRecall
                | Self::GrantKeywords
                | Self::OrientTarget
                | Self::NamedTag
        )
    }

    fn is_legend_action(self) -> bool {
        matches!(
            self,
            Self::ShowdownRecall | Self::GrantKeywords | Self::DiscardThenDraw
        )
    }

    fn has_exhaust_donor(self) -> bool {
        matches!(self, Self::DrawAfterExhaust | Self::OrientTarget)
    }

    fn pays_target_deflect(self) -> bool {
        matches!(
            self,
            Self::GrantKeywords | Self::OrientTarget | Self::NamedTag
        )
    }
}

fn body_profile(pack: &ArchivedGamePack, spec: &ActivationSpecRef<'_>) -> Option<BodyProfile> {
    let program = spec.program();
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
            let field = if op == Opcode::Branch { "then" } else { "body" };
            let ArchivedCellValue::List(body) = archived_field(fields, field)? else {
                return None;
            };
            let [child] = program.operands_in(body).ok()? else {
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
            if operation == symbol_tag("add_modifier") && spec.id.value == "rules-named-tag" {
                return Some(BodyProfile::NamedTag);
            }
            return (operation == symbol_tag("set_orientation"))
                .then_some(BodyProfile::OrientTarget);
        }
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
        tag if tag == symbol_tag("grant_keywords") => Some(BodyProfile::GrantKeywords),
        tag if tag == symbol_tag("grant_play_modifier_until_turn_end")
            || tag == symbol_tag("grant_next_play_repeat_until_turn_end") =>
        {
            Some(BodyProfile::PlayModifier)
        }
        tag if tag == symbol_tag("play_unit_tokens") => Some(BodyProfile::PlayUnitTokens),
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
    (spec.allow_consumed_source == (body == BodyProfile::ConsumeSource))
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
        && spec.usage_limit.is_none_or(|limit| {
            body.has_exhaust_donor()
                && limit.scope == UsageScope::PerIncarnation
                && limit.reset == UsageReset::PerTurn
        })
        && (!body.has_exhaust_donor() || exhaust_donor_filter(spec).is_some())
        && if body.is_targeted() {
            matches!(spec.targets.as_slice(), [target] if target.count == [1, 1] && target.group_constraint.is_none())
        } else {
            spec.targets.is_empty()
        }
        && spec.condition.is_some()
        && matches!(spec.timing, TimingRef::Named(timing) if timing.name ==
            if body == BodyProfile::ReactiveDraw { "reaction" } else if body.is_legend_action() || body == BodyProfile::BanishReplaySelf { "action" } else { "own_main_priority" })
        && spec
            .active_zones
            .iter()
            .all(|zone| matches!(zone.name, "base" | "battlefield" | "legend"))
        && matches!(spec.cost.stages.as_slice(), [stage] if stage.payments.iter().all(|payment| {
            matches!(payment, PaymentRef::Resource { .. } if body != BodyProfile::GrantKeywords)
                || matches!(payment, PaymentRef::Object {
                    action: ObjectCostActionRef::Exhaust, count: [1, 1], bind: None, ..
                })
                || matches!(payment, PaymentRef::Object {
                    action: ObjectCostActionRef::Destroy, count: [1, 1], bind: None, ..
                } if body == BodyProfile::ConsumeSource)
                || matches!(payment, PaymentRef::Object {
                    action: ObjectCostActionRef::Recycle { .. }, count: [minimum, maximum], bind: None, ..
                } if body == BodyProfile::Equip && minimum == maximum && *minimum > 0)
                || matches!(payment, PaymentRef::Object {
                    action: ObjectCostActionRef::Discard, count: [1, 1], bind: None, ..
                } if body == BodyProfile::BanishReplaySelf)
                || matches!(payment, PaymentRef::Object {
                    action: ObjectCostActionRef::Exhaust, count: [0, 1], bind: Some(_), ..
                } if body == BodyProfile::Equip)
                || matches!(payment, PaymentRef::AnyResource { .. }
                    if matches!(body, BodyProfile::Equip | BodyProfile::EmpowerSelf | BodyProfile::PlayModifier))
                || matches!(payment, PaymentRef::Object {
                    action: ObjectCostActionRef::RemoveCounter { counter, .. },
                    count: [1, 1], bind: None, ..
                } if matches!(body, BodyProfile::GrantKeywords | BodyProfile::DiscardThenDraw) && counter.name == "empowered")
        }))
}

fn exhaust_donor_filter(spec: &ActivationSpecRef<'_>) -> Option<u32> {
    let [stage] = spec.cost.stages.as_slice() else {
        return None;
    };
    let mut donors = stage.payments.iter().filter_map(|payment| match payment {
        PaymentRef::Object {
            action: ObjectCostActionRef::Exhaust,
            candidates,
            count: [1, 1],
            bind: None,
        } if self_filter(spec.program(), candidates.index) == Some(false) => Some(candidates.index),
        _ => None,
    });
    let donor = donors.next()?;
    donors.next().is_none().then_some(donor)
}

fn pays_by_exhausting_host(spec: &ActivationSpecRef<'_>) -> bool {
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
        let mut profiles = Vec::new();
        for (index, card) in pack.cards.iter().enumerate().filter(|(_, card)| {
            [gear, unit, legend]
                .into_iter()
                .any(|kind| crate::has_type(card, kind))
        }) {
            let definition = CardDefId(u32::try_from(index)?);
            let start = card.slots.start.to_native();
            let slots = start..start + card.slots.len.to_native();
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
                let Some(body) = body_profile(pack, &spec) else {
                    continue;
                };
                if !signature(&spec, body) {
                    continue;
                }
                let legend_source = crate::has_type(card, legend);
                if spec
                    .active_zones
                    .iter()
                    .any(|zone| (zone.name == "legend") != legend_source)
                    || ((body.is_legend_action() || body == BodyProfile::ReactiveDraw)
                        && !legend_source)
                    || (!crate::has_type(card, gear)
                        && !matches!(
                            body,
                            BodyProfile::EmpowerSelf
                                | BodyProfile::ReactiveDraw
                                | BodyProfile::BanishReplaySelf
                                | BodyProfile::BattlefieldGear
                                | BodyProfile::PlayUnitTokens
                                | BodyProfile::OrientTarget
                                | BodyProfile::ReturnObject
                        )
                        && !body.is_legend_action())
                {
                    continue;
                }
                let aura = if matches!(body, BodyProfile::EmpowerSelf | BodyProfile::Equip) {
                    read_might_aura(pack, definition, slots.clone())?
                } else {
                    None
                };
                profiles.push(Profile {
                    donor_filter: body
                        .has_exhaust_donor()
                        .then(|| exhaust_donor_filter(&spec))
                        .flatten(),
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
        Ok(Self { profiles, tags })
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
                legend == Some(location.zone) || self.is_board_zone(location.zone)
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
            for profile in self.rules.gear_activations.profiles_for(definition) {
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

    fn gear_activation_plan(
        &self,
        board: &impl ExprHost,
        actor: SeatId,
        source: EntityRef,
        profile: &Profile<'_>,
        election: ActivationElection,
    ) -> Result<Option<ActivationPlan>> {
        let spec = &profile.spec;
        if (!election.weaponmaster && !self.turn.priority().allows(actor, profile.timing()))
            || (profile.body == BodyProfile::ShowdownRecall && self.turn.active() != actor)
            || board.card_definition(source) != Some(spec.card)
            || board.controller(source) != Some(actor)
            || !board
                .entity_zone(source)
                .and_then(|zone| board.zone_kind(zone))
                .is_some_and(|kind| spec.active_zones.iter().any(|zone| zone.id == kind))
        {
            return Ok(None);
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
            && !eval.bool(condition.index).map_err(VmError::from)?
        {
            return Ok(None);
        }
        if let Some(limit) = spec.usage_limit
            && self.usage.remaining(
                self.world(),
                limit,
                UsageAttempt {
                    ability: self.attachment_copy_ability(source, u32::from(profile.slot)),
                    ..profile.usage_attempt(actor, source, self.turn.turn())
                },
            )? == 0
        {
            return Ok(None);
        }
        if let [target] = spec.targets.as_slice()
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
        let mut exhaust_host = None;
        let mut card_cost = None;
        let mut experience = None;
        for payment in &spec.cost.stages[0].payments {
            match payment {
                PaymentRef::Object {
                    action: ObjectCostActionRef::Exhaust,
                    candidates,
                    count: [1, 1],
                    bind: None,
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
                        && profile.body == BodyProfile::Equip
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
                } if disempower.is_none() => {
                    if board.counter(source, counter.id).unwrap_or_default() <= 0
                        || eval.int(amount.index).map_err(VmError::from)? != 1
                        || !eval
                            .filter(candidates.index, source)
                            .map_err(VmError::from)?
                    {
                        return Ok(None);
                    }
                    disempower = Some(candidates.index);
                }
                PaymentRef::Object {
                    action: ObjectCostActionRef::Exhaust,
                    candidates,
                    count: [0, 1],
                    bind: Some(bind),
                } if exhaust_host.is_none() => {
                    let selected = if election.equipment == Some(EquipPrice::Exhaust) {
                        let Some(host) = election.host else {
                            return Ok(None);
                        };
                        if !eval.filter(candidates.index, host).map_err(VmError::from)? {
                            return Ok(None);
                        }
                        exhaust_host = Some((candidates.index, host));
                        vec![host]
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
                } if profile.body == BodyProfile::ConsumeSource => {
                    if !eval
                        .filter(candidates.index, source)
                        .map_err(VmError::from)?
                    {
                        return Ok(None);
                    }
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
                            if profile.body == BodyProfile::BanishReplaySelf =>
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
                        origin,
                        destination,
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
            if candidates.is_empty() {
                return Ok(None);
            }
            Some(ActivationExhaust { filter, candidates })
        } else {
            None
        };
        let energy = energy.unwrap_or(0);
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
        } else if election.host.is_none() && pays_by_exhausting_host(spec) {
            let Some(hosts) = spec.targets.first() else {
                return Ok(None);
            };
            let mut legal_exhaust = false;
            for host in board.entities() {
                if hosts
                    .matches_announcement(&eval, host)
                    .map_err(VmError::from)?
                    && self
                        .gear_activation_plan(
                            board,
                            actor,
                            source,
                            profile,
                            ActivationElection {
                                host: Some(host),
                                equipment: Some(EquipPrice::Exhaust),
                                ..election
                            },
                        )?
                        .is_some()
                {
                    legal_exhaust = true;
                    break;
                }
            }
            if !legal_exhaust {
                return Ok(None);
            }
            play::CostBundle::default()
        } else {
            return Ok(None);
        };
        for (action, filter) in [(SELF_DISEMPOWER, disempower), (SELF_EXHAUST, exhaust)] {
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
        if let Some((filter, host)) = exhaust_host {
            costs.stages[0].push(Payment::Objects {
                action: EXHAUST_HOST,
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
        let grant = spec.payment_grant(0)?;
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
            BodyProfile::Equip | BodyProfile::BanishReplaySelf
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
        if profile.body.pays_target_deflect() {
            let mut payable = Vec::new();
            for target in candidates {
                if self.keyword_activation_tax(choice.actor, target)?.is_some() {
                    payable.push(target);
                }
            }
            return Ok(Some(payable));
        }
        if !pays_by_exhausting_host(&profile.spec) {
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
        let board = self.view();
        let deflect = pack_symbol(self.pack, "keyword", "Deflect");
        let funds = DeflectFunds {
            runes: &self.rules.runes,
            pools: &self.resources,
            effective_amount: &|_, target| board.effective_deflect(target, deflect?),
        };
        let amount = funds.amount(&self.rules.triggers, &board, actor, target)?;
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
        if !pays_by_exhausting_host(&profile.spec) {
            return Ok(None);
        }
        let board = self.view();
        let mut choices = Vec::new();
        for equipment in [EquipPrice::Power, EquipPrice::Exhaust] {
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
        Ok(pays_by_exhausting_host(&profile.spec))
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
        self.activate_equipment_payment(choice, target, elected, selected, None)
    }

    pub(super) fn activate_equipment_payment(
        &mut self,
        choice: GearActivationOption,
        target: Option<EntityRef>,
        elected: Option<ActivationPrice>,
        selected: &[EntityRef],
        equipment: Option<EquipPrice>,
    ) -> Result<ChainId> {
        if self.rules.gear_activations.profiles.iter().any(|profile| {
            profile.slot == choice.slot && profile.body == BodyProfile::ConsumeSource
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
    ) -> Result<ChainId> {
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
            || (fresh != choice && equipment != Some(EquipPrice::Exhaust))
            || (pays_by_exhausting_host(&profile.spec) != equipment.is_some())
        {
            return Err(BallotError::StaleRequest.into());
        }
        let mut targets = TargetBindings::new();
        match (profile.spec.targets.as_slice(), target) {
            ([], None) => {}
            ([rule], Some(target))
                if self
                    .activation_targets(choice)?
                    .is_some_and(|candidates| candidates.contains(&target)) =>
            {
                request.targets.push(TargetSelection {
                    spec: rule.into(),
                    objects: vec![target],
                });
                targets.insert(rule.bind.index, vec![target]);
                if profile.body.pays_target_deflect() {
                    let (_, cost) = self
                        .keyword_activation_tax(choice.actor, target)?
                        .ok_or(BallotError::InvalidOption)?;
                    request.costs.stages[0].splice(0..0, cost.stages.into_iter().flatten());
                }
            }
            _ => return Err(BallotError::InvalidOption.into()),
        }
        let mut donor = None;
        if let Some(exhaust) = exhaust {
            let [selected] = selected else {
                return Err(BallotError::InvalidOption.into());
            };
            if !exhaust.candidates.contains(selected) {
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
        } else if !selected.is_empty() {
            return Err(BallotError::InvalidOption.into());
        }
        let policy = ActivationPayment {
            actor: choice.actor,
            source: choice.source,
            timing: request.grant.timing,
            runes: &self.rules.runes,
            target,
            granted_targets: &[],
            card_cost: card_cost.as_ref(),
            donor,
            empowerment: matches!(
                profile.body,
                BodyProfile::GrantKeywords | BodyProfile::DiscardThenDraw
            )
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
                UsageAttempt {
                    ability: self.attachment_copy_ability(choice.source, u32::from(profile.slot)),
                    ..profile.usage_attempt(choice.actor, choice.source, self.turn.turn())
                },
            )?;
            Some(usage)
        } else {
            None
        };
        let mut paid = play::play_with_rng(
            &mut self.entry.world,
            &mut self.resources,
            &policy,
            &request,
            &mut self.entry.rng,
        )
        .map_err(DeploymentError::from)?;
        let destroy = profile.body == BodyProfile::ConsumeSource;
        let definition = profile.spec.card;
        let base_energy = super::activation_receipts::printed_activation_energy(
            &profile.spec,
            u32::from(self.rules.runes.energy().0),
        );
        let allows_concealed_targets = profile.body == BodyProfile::ReturnObject;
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
        let item = ActivatedGear {
            paid,
            definition,
            base_energy,
            slot: choice.slot,
            targets,
            declared: target.into_iter().collect(),
            allows_concealed_targets,
        };
        let id = self
            .turn
            .priority_mut()
            .announce(choice.actor, timing, Item::Activation(item))?;
        if let Some(usage) = usage {
            self.usage = usage;
        }
        if disempowered {
            self.refresh_witness_layers()?;
        }
        if let Some((_, donor)) = donor
            && donor != choice.source
        {
            self.capture_orientation_change(choice.actor, donor)?;
        }
        if !destroy
            && was_ready
            && self
                .entry
                .world
                .resolve_entity(choice.source)
                .is_some_and(|source| source.orientation == EXHAUSTED)
        {
            self.capture_orientation_change(choice.actor, choice.source)?;
        }
        if equipment == Some(EquipPrice::Exhaust)
            && let Some(host) = target
        {
            self.capture_orientation_change(choice.actor, host)?;
        }
        Ok(id)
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
        if pays_by_exhausting_host(&profile.spec) {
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
        if pays_by_exhausting_host(&profile.spec) != alternative.is_some() {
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
        if alternative == Some(EquipPrice::Exhaust) {
            self.capture_orientation_change(actor, host)?;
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
                    || self.granted_targets.contains(&target)
                    || self.donor == Some((filter, target))
                    || target == source && state.orientation == READY
                    || self.card_cost.is_some_and(|card_cost| {
                        card_cost.filter == filter
                            && state.owner == actor
                            && card_cost.candidates.contains(&target)
                            && world
                                .locate(target.entity)
                                .is_some_and(|location| location.zone == card_cost.origin)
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
                EXHAUST_HOST
                    if let Some(host) = self.target
                        && choices == [host]
                        && context
                            .world()
                            .resolve_entity(host)
                            .is_some_and(|state| state.orientation == READY) =>
                {
                    return context.set_orientation(host, EXHAUSTED);
                }
                DISCARD_HAND
                    if let Some(cost) = self.card_cost
                        && let [card] = choices =>
                {
                    context.move_to_end(*card, cost.destination)?;
                    return Ok(());
                }
                RECYCLE_TRASH if let Some(card_cost) = self.card_cost => {
                    context.append_shuffled(choices, card_cost.destination)?;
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
