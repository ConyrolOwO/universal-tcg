//! Native, deferred Gear abilities with a checked resource and optional self-exhaust cost.

use tcg_core::{
    derived::{LayerDuration, LayerOp, LayerPredicate},
    play::{
        self, Payment, PaymentContext, PlayError, PlayPolicy, PlayRequest, TargetSelection,
        TargetSpec,
    },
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
    legend_resources::{SpendContext, SpendPurpose},
    priority::Timing,
    resources::{BoxCost, PowerRequirement, RuneDomain},
    setup::READY,
    turn::EXHAUSTED,
};

const SELF_EXHAUST: u16 = 0x35;
static EMPTY_BINDINGS: Bindings = Bindings::new();
static EMPTY_TARGETS: TargetBindings = TargetBindings::new();

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ActivatedGear {
    pub paid: play::PaidPlay,
    pub definition: CardDefId,
    slot: u16,
}

impl ActivatedGear {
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
            TargetBindings::new(),
            Vec::new(),
        )?)
    }
}

#[derive(Clone)]
pub(super) struct GearActivations<'p> {
    profiles: Vec<Profile<'p>>,
}

#[derive(Clone)]
struct Profile<'p> {
    spec: ActivationSpecRef<'p>,
    slot: u16,
    aura: Option<StaticSpecRef<'p>>,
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
    let filter = filter.to_native();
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

fn body_profile(pack: &ArchivedGamePack, spec: &ActivationSpecRef<'_>) -> Option<bool> {
    let [index] = spec.body.as_slice() else {
        return None;
    };
    let program = spec.program();
    if program.opcode(*index).ok()? != Opcode::EmitIntent {
        return None;
    }
    let fields = program.instruction_fields(*index).ok()?;
    let ArchivedCellValue::Node(intent) = archived_field(fields, "intent")? else {
        return None;
    };
    let intent = intent.to_native();
    match program.node(intent).ok()?.tag.to_native() {
        tag if tag == symbol_tag("destroy") && matching_self(program, intent, "cards")? => {
            Some(false)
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
            .then_some(true)
        }
        _ => None,
    }
}

fn signature(spec: &ActivationSpecRef<'_>) -> bool {
    !spec.allow_consumed_source
        && !spec.objects_before_targets
        && spec.usage_limit.is_none()
        && spec.targets.is_empty()
        && spec.condition.is_some()
        && matches!(spec.timing, TimingRef::Named(timing) if timing.name == "own_main_priority")
        && spec
            .active_zones
            .iter()
            .all(|zone| matches!(zone.name, "base" | "battlefield"))
        && matches!(spec.cost.stages.as_slice(), [stage] if stage.payments.iter().all(|payment| {
            matches!(payment, PaymentRef::Resource { payer: None, .. }
                | PaymentRef::Object { action: ObjectCostActionRef::Exhaust, count: [1, 1], bind: None, .. })
        }))
}

impl<'p> GearActivations<'p> {
    pub(super) fn read(pack: &'p ArchivedGamePack) -> Result<Self> {
        let gear =
            pack_symbol(pack, "card_type", "gear").ok_or(MatchError::MissingSymbol("gear"))?;
        let mut profiles = Vec::new();
        for (index, card) in pack
            .cards
            .iter()
            .enumerate()
            .filter(|(_, card)| crate::has_type(card, gear))
        {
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
                let Some(spec) = spec.filter(signature) else {
                    continue;
                };
                let Some(empowers) = body_profile(pack, &spec) else {
                    continue;
                };
                let aura = if empowers {
                    read_might_aura(pack, definition, slots.clone())?
                } else {
                    None
                };
                profiles.push(Profile {
                    spec,
                    slot: u16::try_from(slot)?,
                    aura,
                });
            }
        }
        Ok(Self { profiles })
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
                    let VmModifier::AddStat { stat, amount } = modifier else {
                        return Err(
                            VmError::HostFailure("unsupported Gear aura modifier".into()).into(),
                        );
                    };
                    rules.push(LayerRule {
                        layer,
                        timestamp: 0,
                        source: Some(source),
                        duration: LayerDuration::Ongoing,
                        predicate: LayerPredicate::Entity(target),
                        operation: LayerOp::AddStat {
                            index: u8::try_from(stat)?,
                            amount,
                        },
                    });
                }
            }
        }
        Ok(rules)
    }

    pub(super) fn has_auras(&self) -> bool {
        self.profiles.iter().any(|profile| profile.aura.is_some())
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
        if !self.turn.priority().allows(actor, Timing::Main)
            || self.rules.gear_activations.profiles.is_empty()
        {
            return Ok(Vec::new());
        }
        let board = self.view();
        let mut options = Vec::new();
        for source in board.entities() {
            for profile in &self.rules.gear_activations.profiles {
                if let Some((option, _)) =
                    self.gear_activation_plan(&board, actor, source, profile)?
                {
                    options.push(option);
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
    ) -> Result<Option<(GearActivationOption, PlayRequest)>> {
        let spec = &profile.spec;
        if board.card_definition(source) != Some(spec.card)
            || board.controller(source) != Some(actor)
            || !board
                .entity_zone(source)
                .and_then(|zone| board.zone_kind(zone))
                .is_some_and(|kind| spec.active_zones.iter().any(|zone| zone.id == kind))
        {
            return Ok(None);
        }
        let eval = EvalContext {
            pack: self.pack,
            program: spec.program(),
            host: board,
            actor,
            source,
            registers: &EMPTY_BINDINGS,
            inputs: &EMPTY_BINDINGS,
            targets: &EMPTY_TARGETS,
        };
        if let Some(condition) = spec.condition
            && !eval.bool(condition.index).map_err(VmError::from)?
        {
            return Ok(None);
        }
        let mut energy = None;
        let mut power = None;
        let mut exhaust = None;
        for payment in &spec.cost.stages[0].payments {
            match payment {
                PaymentRef::Resource {
                    resource, amount, ..
                } if exhaust.is_none() => {
                    let amount = u32::try_from(eval.int(amount.index).map_err(VmError::from)?)?;
                    if resource.id == u32::from(self.rules.runes.energy().0)
                        && energy.is_none()
                        && power.is_none()
                    {
                        energy = Some(amount);
                    } else if power.is_none() {
                        let Some(domain) = RuneDomain::ALL.into_iter().find(|domain| {
                            resource.id == u32::from(self.rules.runes.power(*domain).0)
                        }) else {
                            return Ok(None);
                        };
                        power = Some((amount, domain));
                    } else {
                        return Ok(None);
                    }
                }
                PaymentRef::Object { candidates, .. } if exhaust.is_none() => {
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
                _ => return Ok(None),
            }
        }
        let energy = energy.unwrap_or(0);
        let cost = BoxCost {
            energy,
            power: power.map_or(PowerRequirement::None, |(amount, domain)| {
                PowerRequirement::OneOf {
                    amount,
                    domains: vec![domain],
                }
            }),
        };
        let Some(mut costs) = self.rules.deployment.legend_resources().quote_box(
            &self.rules.runes,
            &self.entry.world,
            &self.resources,
            actor,
            &cost,
            SpendContext::from_priority(SpendPurpose::GearAbility, self.turn.priority()),
        ) else {
            return Ok(None);
        };
        if let Some(filter) = exhaust {
            costs.stages[0].push(Payment::Objects {
                action: SELF_EXHAUST,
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
        let grant = spec.payment_grant(0)?;
        Ok(Some((
            GearActivationOption {
                actor,
                source,
                slot: profile.slot,
                energy,
                power: power.map_or(0, |(amount, _)| amount),
            },
            PlayRequest {
                actor,
                source,
                grant,
                modes: Vec::new(),
                targets: Vec::new(),
                costs,
            },
        )))
    }

    pub(super) fn activate_gear(&mut self, choice: GearActivationOption) -> Result<ChainId> {
        self.turn
            .priority()
            .check_announcement(choice.actor, Timing::Main)?;
        let profile = self
            .rules
            .gear_activations
            .profiles
            .iter()
            .find(|profile| profile.slot == choice.slot)
            .ok_or(BallotError::StaleRequest)?;
        let (fresh, request) = self
            .gear_activation_plan(&self.view(), choice.actor, choice.source, profile)?
            .ok_or(BallotError::StaleRequest)?;
        if fresh != choice {
            return Err(BallotError::StaleRequest.into());
        }
        let policy = ActivationPayment {
            actor: choice.actor,
            source: choice.source,
            timing: request.grant.timing,
            runes: &self.rules.runes,
        };
        let paid = play::play(
            &mut self.entry.world,
            &mut self.resources,
            &policy,
            &request,
        )
        .map_err(DeploymentError::from)?;
        let item = ActivatedGear {
            paid,
            definition: profile.spec.card,
            slot: choice.slot,
        };
        Ok(self
            .turn
            .priority_mut()
            .announce(choice.actor, Timing::Main, Item::Activation(item))?)
    }
}

struct ActivationPayment<'a> {
    actor: SeatId,
    source: EntityRef,
    timing: u16,
    runes: &'a RuneRules,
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
        _: u32,
        target: EntityRef,
    ) -> bool {
        actor == self.actor
            && source == self.source
            && target == source
            && world
                .resolve_entity(target)
                .is_some_and(|state| state.orientation == READY)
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
        if actor != self.actor || action != SELF_EXHAUST || choices != [self.source] {
            return Err(PlayError::UnsupportedPayment(action));
        }
        context.set_orientation(self.source, EXHAUSTED)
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
