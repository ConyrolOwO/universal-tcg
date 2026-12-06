//! One signed role per target selection and a single payment when all roles are set.

use tcg_core::play::{Payment, ResourceId};
use tcg_pack::game_pack::{
    ArchivedCardDef, ArchivedCellValue, ArchivedOperandCell, ArchivedSpan, PayloadTag,
};

use super::*;
use crate::{
    resources::{RuneActionKind, RuneDomain},
    setup::READY,
    turn::EXHAUSTED,
};

pub const ORDERED_DEFLECT_COMPONENT: u32 = symbol_tag("deflect");

static EMPTY_BINDINGS: Bindings = Bindings::new();
static EMPTY_TARGETS: TargetBindings = TargetBindings::new();

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct OrderedStrikeOption {
    pub deflect: u16,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct OrderedStrikeResponse {
    pub request: NonZeroU32,
    pub option: u16,
}

pub enum OrderedStrikeProgress {
    Targets(OrderedStrikeBallot),
    Ready(PreparedOrderedStrike),
}

pub struct PreparedOrderedStrike {
    spell: SpellOption,
    window: Window,
    chosen: Vec<StrikePick>,
}

impl PreparedOrderedStrike {
    pub const fn option(&self) -> SpellOption {
        self.spell
    }
}

#[derive(Clone)]
pub struct OrderedStrikeBallot {
    request: NonZeroU32,
    spell: SpellOption,
    window: Window,
    chosen: Vec<StrikePick>,
    role: String,
    candidates: Vec<StrikePick>,
    fees: Vec<OrderedStrikeOption>,
    actions: Vec<ActionSpec>,
}

impl OrderedStrikeBallot {
    pub(super) fn new(
        request: NonZeroU32,
        spell: SpellOption,
        window: Window,
        chosen: Vec<StrikePick>,
        step: OrderedStep,
    ) -> Self {
        let fees = step
            .candidates
            .iter()
            .map(|candidate| OrderedStrikeOption {
                deflect: candidate.deflect,
            })
            .collect();
        let actions = step
            .candidates
            .iter()
            .map(|candidate| ActionSpec {
                kind: SPELL_TARGET_ACTION,
                subject: Some(candidate.object),
                cost_ref: candidate.deflect,
                aux: (chosen.len() + 1) as u16,
                ..ActionSpec::default()
            })
            .collect();
        Self {
            request,
            spell,
            window,
            chosen,
            role: step.role,
            candidates: step.candidates,
            fees,
            actions,
        }
    }

    pub const fn request(&self) -> NonZeroU32 {
        self.request
    }

    pub const fn option(&self) -> SpellOption {
        self.spell
    }

    pub fn role(&self) -> &str {
        &self.role
    }

    /// Fees in projection order. The physical targets are visible only via handles.
    pub fn options_for(&self, seat: SeatId) -> &[OrderedStrikeOption] {
        if seat == self.spell.actor {
            &self.fees
        } else {
            &[]
        }
    }

    pub fn projection(&self) -> Ballot<'_> {
        Ballot {
            active: self.spell.actor,
            schema: ChoiceSchema::Option,
            actions: &self.actions,
        }
    }

    fn bind(
        &self,
        world: &WorldState,
        cache: &ObservationCache,
        response: OrderedStrikeResponse,
    ) -> Result<StrikePick, SpellError> {
        let view = cache.observe_view();
        if view.viewer != self.spell.actor {
            return Err(SpellError::WrongTargetSeat);
        }
        if response.request != self.request {
            return Err(SpellError::StaleDeclaration);
        }
        let index = usize::from(response.option);
        let expected = self
            .candidates
            .get(index)
            .ok_or(SpellError::WrongTargetShape)?;
        view.candidates
            .filter(|choices| {
                view.choice_schema == Some(ChoiceSchema::Option)
                    && choices.len() == self.candidates.len()
            })
            .and_then(|choices| choices.get(index))
            .filter(|choice| {
                choice.kind == SPELL_TARGET_ACTION
                    && choice.target.is_none()
                    && choice.cost_ref == expected.deflect
                    && choice.aux == self.actions[index].aux
                    && choice.flags == 0
            })
            .and_then(|choice| cache.resolve_handle(world, choice.subject?))
            .filter(|object| *object == expected.object)
            .map(|_| *expected)
            .ok_or(SpellError::StaleDeclaration)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct StrikePick {
    object: EntityRef,
    deflect: u16,
    waives: bool,
}

pub(super) struct OrderedStep {
    role: String,
    candidates: Vec<StrikePick>,
}

struct StrikeRole<'p> {
    name: &'p str,
    candidates: Vec<StrikePick>,
}

struct StrikeRoles<'p> {
    roles: Vec<StrikeRole<'p>>,
    distinct_pair: bool,
}

impl StrikeRoles<'_> {
    fn revalidate(&self, chosen: &[StrikePick]) -> Result<(), SpellError> {
        if chosen.len() > self.roles.len()
            || self
                .roles
                .iter()
                .zip(chosen)
                .any(|(role, target)| !role.candidates.contains(target))
        {
            return Err(SpellError::StaleDeclaration);
        }
        Ok(())
    }

    fn minimum_tax(&self, chosen: &[StrikePick]) -> Option<u32> {
        if self.distinct_pair {
            let [first, second] = self.roles.as_slice() else {
                return None;
            };
            let first = chosen
                .first()
                .map_or(first.candidates.as_slice(), std::slice::from_ref);
            let second = chosen
                .get(1)
                .map_or(second.candidates.as_slice(), std::slice::from_ref);
            return first
                .iter()
                .flat_map(|left| second.iter().map(move |right| (left, right)))
                .filter(|(left, right)| left.object.entity != right.object.entity)
                .map(|(left, right)| {
                    if left.waives || right.waives {
                        0
                    } else {
                        u32::from(left.deflect) + u32::from(right.deflect)
                    }
                })
                .min();
        }
        let remaining = &self.roles[chosen.len()..];
        if chosen.iter().any(|pick| pick.waives)
            || remaining
                .iter()
                .any(|role| role.candidates.iter().any(|pick| pick.waives))
        {
            return Some(0);
        }
        let chosen = chosen.iter().map(|pick| u32::from(pick.deflect));
        let remaining = remaining.iter().filter_map(|role| {
            role.candidates
                .iter()
                .map(|pick| u32::from(pick.deflect))
                .min()
        });
        Some(chosen.chain(remaining).sum())
    }

    fn step(&self, chosen: &[StrikePick], payable: impl Fn(u32) -> bool) -> Option<OrderedStep> {
        let role = self.roles.get(chosen.len())?;
        let mut prefix = chosen.to_vec();
        let candidates = role
            .candidates
            .iter()
            .copied()
            .filter(|pick| {
                prefix.push(*pick);
                let allowed = self.minimum_tax(&prefix).is_some_and(&payable);
                prefix.pop();
                allowed
            })
            .collect();
        Some(OrderedStep {
            role: role.name.to_owned(),
            candidates,
        })
    }
}

/// Signed pairs require distinct objects. The archived strike roles allow reuse.
pub(super) fn has_ordered_targets(spec: &PlaySpecRef<'_>) -> bool {
    const ROLES: [&str; 6] = [
        "strike_1", "strike_2", "strike_3", "strike_4", "strike_5", "strike_6",
    ];
    spec.repeat_costs.is_empty()
        && spec.chain_target.is_none()
        && spec
            .targets
            .iter()
            .all(|role| role.group_constraint.is_none())
        && (spec.ordered_pair.is_some()
            || (matches!(spec.targets.len(), 2 | 6)
                && spec
                    .targets
                    .iter()
                    .zip(ROLES)
                    .all(|(role, name)| role.bind.value == name && role.count == [1, 1])))
}

impl<'p> Spells<'p> {
    pub(super) fn preview_ordered_strikes(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        spec: &PlaySpecRef<'p>,
        eval: &EvalContext<'_, '_, impl ExprHost>,
        option: SpellOption,
        cost: &BoxCost,
    ) -> Result<SpellPreview, SpellError> {
        let roles = self.strike_roles(context, spec, eval)?;
        let spending = SpendContext::from_priority(SpendPurpose::Spell, priority);
        let quote = OrderedCost {
            spells: self,
            world: context.world,
            runes: context.rune_rules,
            actor: option.actor,
            base: cost,
            spending,
        };
        let tax = roles.minimum_tax(&[]).ok_or(SpellError::WrongTargetShape)?;
        let payment =
            self.preview_payment(context, priority, option.actor, cost, true, |pools| {
                quote.plan(pools, tax).is_some()
            })?;
        let step = roles
            .step(&[], |tax| quote.plan(context.pools, tax).is_some())
            .ok_or(SpellError::WrongTargetShape)?;
        Ok(SpellPreview {
            option,
            step: PreviewStep::Ordered(step),
            payment,
        })
    }

    /// Authenticate the seat-visible selection, then re-evaluate the complete
    /// reserved prefix before quoting the next role.
    pub fn declare_ordered_strike(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        ballot: &OrderedStrikeBallot,
        cache: &ObservationCache,
        response: OrderedStrikeResponse,
        next_request: NonZeroU32,
    ) -> Result<OrderedStrikeProgress, SpellError> {
        if ballot.window != priority.window() {
            return Err(SpellError::StaleDeclaration);
        }
        let selection = ballot.bind(context.world, cache, response)?;
        let (roles, cost) = self.recheck_strikes(context, priority, ballot.spell)?;
        let mut chosen = ballot.chosen.clone();
        chosen.push(selection);
        roles.revalidate(&chosen)?;
        let quote = OrderedCost {
            spells: self,
            world: context.world,
            runes: context.rune_rules,
            actor: ballot.spell.actor,
            base: &cost,
            spending: SpendContext::from_priority(SpendPurpose::Spell, priority),
        };
        if roles
            .minimum_tax(&chosen)
            .and_then(|tax| quote.plan(context.pools, tax))
            .is_none()
        {
            return Err(SpellError::StaleDeclaration);
        }
        match roles.step(&chosen, |tax| quote.plan(context.pools, tax).is_some()) {
            Some(step) => Ok(OrderedStrikeProgress::Targets(OrderedStrikeBallot::new(
                next_request,
                ballot.spell,
                ballot.window,
                chosen,
                step,
            ))),
            None => Ok(OrderedStrikeProgress::Ready(PreparedOrderedStrike {
                spell: ballot.spell,
                window: ballot.window,
                chosen,
            })),
        }
    }

    pub fn quote_ordered_strikes(
        &self,
        context: &mut SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        declaration: &PreparedOrderedStrike,
    ) -> Result<PaymentReceipt, SpellError> {
        let plan = self.prepare_ordered_strikes(context, priority, declaration)?;
        let policy = self.policy(context, &plan);
        Ok(play::quote_play(
            context.world,
            context.pools,
            &policy,
            &plan.request,
        )?)
    }

    /// Pay the printed cost and the total reserved Deflect as one play.
    pub fn cast_ordered_strikes(
        &self,
        context: &mut SpellContext<'_, impl SpellState>,
        priority: &mut Priority<impl SpellChainItem>,
        declaration: &PreparedOrderedStrike,
    ) -> Result<ChainId, SpellError> {
        let plan = self.prepare_ordered_strikes(context, priority, declaration)?;
        self.commit_cast(context, priority, &plan, 1)
    }

    fn prepare_ordered_strikes(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        declaration: &PreparedOrderedStrike,
    ) -> Result<SpellPlan<'p>, SpellError> {
        if priority.window() != declaration.window {
            return Err(SpellError::StaleDeclaration);
        }
        let option = declaration.spell;
        let (roles, cost) = self.recheck_strikes(context, priority, option)?;
        if declaration.chosen.len() != roles.roles.len() {
            return Err(SpellError::WrongTargetShape);
        }
        roles.revalidate(&declaration.chosen)?;
        let quote = OrderedCost {
            spells: self,
            world: context.world,
            runes: context.rune_rules,
            actor: option.actor,
            base: &cost,
            spending: SpendContext::from_priority(SpendPurpose::Spell, priority),
        };
        let costs = roles
            .minimum_tax(&declaration.chosen)
            .and_then(|tax| quote.plan(context.pools, tax))
            .ok_or(SpellError::Unaffordable)?;
        let targets: Vec<_> = declaration
            .chosen
            .iter()
            .map(|pick| vec![pick.object])
            .collect();
        self.prepare_with_costs(
            context,
            priority,
            SpellChoice {
                actor: option.actor,
                source: option.source,
                targets: &targets,
                chain_target: None,
            },
            super::object_cost::AdditionalChoice::Ordered(costs),
        )
    }

    fn recheck_strikes(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        option: SpellOption,
    ) -> Result<(StrikeRoles<'p>, BoxCost), SpellError> {
        let selected = self.select_spell(context, priority, option.actor, option.source)?;
        if !has_ordered_targets(&selected.spec)
            || selected.timing != option.timing
            || selected.origin != option.origin
        {
            return Err(SpellError::StaleDeclaration);
        }
        let route = selected.grant();
        let spec = &selected.spec;
        if !matches!(route.cost_override, CostOverrideRef::Base) {
            return Err(SpellError::StaleDeclaration);
        }
        let view = context.board.expressions(context.world);
        let eval = EvalContext {
            program: spec.program(),
            pack: self.pack,
            host: &view,
            registers: &EMPTY_BINDINGS,
            inputs: &EMPTY_BINDINGS,
            targets: &EMPTY_TARGETS,
            actor: option.actor,
            source: option.source,
        };
        let cost = self.box_cost(context, &eval, spec.card, &route.cost_override)?;
        self.check_payment_source(context, &eval, &cost, true)?;
        if cost.energy != option.energy || power_amount(&cost.power) != option.power {
            return Err(SpellError::StaleDeclaration);
        }
        Ok((self.strike_roles(context, spec, &eval)?, cost))
    }

    fn strike_roles(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        spec: &PlaySpecRef<'p>,
        eval: &EvalContext<'_, '_, impl ExprHost>,
    ) -> Result<StrikeRoles<'p>, SpellError> {
        let mut roles = Vec::with_capacity(spec.targets.len());
        for rule in &spec.targets {
            let candidates = self
                .matching_targets(context.world, eval, rule, None)?
                .into_iter()
                .map(|object| self.strike_pick(context, eval, object))
                .collect::<Result<Vec<_>, _>>()?;
            if candidates.is_empty() {
                return Err(SpellError::WrongTargetShape);
            }
            if candidates.len() > usize::from(u16::MAX) {
                return Err(SpellError::WrongTargetShape);
            }
            roles.push(StrikeRole {
                name: rule.bind.value,
                candidates,
            });
        }
        Ok(StrikeRoles {
            roles,
            distinct_pair: spec.ordered_pair.is_some(),
        })
    }

    fn strike_pick(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        eval: &EvalContext<'_, '_, impl ExprHost>,
        object: EntityRef,
    ) -> Result<StrikePick, SpellError> {
        let (deflect, waives) = self.target_deflect(context, eval, object)?;
        Ok(StrikePick {
            object,
            deflect,
            waives,
        })
    }

    pub(super) fn target_deflect(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        eval: &EvalContext<'_, '_, impl ExprHost>,
        object: EntityRef,
    ) -> Result<(u16, bool), SpellError> {
        let world = &*context.world;
        let state = world
            .resolve_entity(object)
            .ok_or(SpellError::StaleDeclaration)?;
        let enemy = eval.host.controller(object).unwrap_or(state.controller) != eval.actor;
        let keyword = u32::from(self.deflect_keyword);
        let active = eval
            .host
            .has_keyword(object, keyword)
            .unwrap_or_else(|| state.keywords.contains(self.deflect_keyword));
        let waives = context.board.waives_ordered_deflect(world, object);
        let deflect = if !enemy || waives {
            0
        } else if let Some(value) = context.board.effective_deflect(world, object, keyword) {
            value
        } else if active {
            let card = self
                .pack
                .cards
                .get(state.definition.0 as usize)
                .ok_or(SpellError::InvalidSource)?;
            printed_deflect(self.pack, card)
                .ok_or(SpellError::NeedsRule(SpellGapReason::TargetTax))?
        } else {
            0
        };
        Ok((deflect, waives))
    }
}

pub(super) struct OrderedCost<'a, 'p> {
    pub(super) spells: &'a Spells<'p>,
    pub(super) world: &'a WorldState,
    pub(super) runes: &'a RuneRules,
    pub(super) actor: SeatId,
    pub(super) base: &'a BoxCost,
    pub(super) spending: SpendContext,
}

impl OrderedCost<'_, '_> {
    pub(super) fn plan(&self, pools: &ResourcePools, tax: u32) -> Option<CostBundle> {
        let mut base = self.spells.legends.quote_box(
            self.runes,
            self.world,
            pools,
            self.actor,
            self.base,
            self.spending,
        )?;
        if tax != 0 {
            let tax = self.deflect(pools, &base, tax)?;
            base.stages.push(vec![Payment::Component {
                id: ORDERED_DEFLECT_COMPONENT,
                bundle: CostBundle { stages: vec![tax] },
            }]);
        }
        Some(base)
    }

    pub(super) fn deflect(
        &self,
        pools: &ResourcePools,
        base: &CostBundle,
        mut tax: u32,
    ) -> Option<Vec<Payment>> {
        let actor = self.actor;
        let mut result = Vec::new();
        let mut spend = Vec::<(ResourceId, u32)>::new();
        let reserved: Vec<_> = base.stages.iter().flatten().collect();
        let resources = self
            .spells
            .legends
            .resource_id(SpendingScope::Spell)
            .into_iter()
            .chain(RuneDomain::ALL.map(|domain| self.runes.power(domain)))
            .chain([self.runes.wild()]);
        for resource in resources {
            let spent: u32 = reserved
                .iter()
                .filter_map(|entry| match entry {
                    Payment::Spend {
                        resource: used,
                        amount,
                        ..
                    } if *used == resource => Some(*amount),
                    _ => None,
                })
                .sum();
            let taking = tax.min(pools.amount(actor, resource)?.saturating_sub(spent));
            if taking > 0 {
                spend.push((resource, taking));
                tax -= taking;
            }
        }
        let zone = self.spells.zones.owned(actor, SeatZone::Runes)?;
        let is_reserved = |source, kind: RuneActionKind| {
            reserved.iter().any(|entry| matches!(entry,
                Payment::Produce { ability, source: used } if *used == source && *ability == kind as u16))
        };
        let mut available = self
            .world
            .members(zone)?
            .iter()
            .filter_map(|&entity| {
                let source = self.world.bind_entity(entity)?;
                let state = self.world.resolve_entity(source)?;
                let domain = self.runes.domain(state.definition)?;
                if state.owner != actor
                    || state.controller != actor
                    || ![READY, EXHAUSTED].contains(&state.orientation)
                    || is_reserved(source, RuneActionKind::Recycle)
                {
                    return None;
                }
                let ready =
                    state.orientation == READY && !is_reserved(source, RuneActionKind::Exhaust);
                Some((ready, source, self.runes.power(domain)))
            })
            .collect::<Vec<_>>();
        available.sort_by_key(|rune| rune.0);
        if available.len() < tax as usize {
            return None;
        }
        for (_, source, resource) in available.into_iter().take(tax as usize) {
            result.push(Payment::Produce {
                ability: RuneActionKind::Recycle as u16,
                source,
            });
            if let Some((_, amount)) = spend.iter_mut().find(|(key, _)| *key == resource) {
                *amount += 1;
            } else {
                spend.push((resource, 1));
            }
        }
        result.extend(spend.into_iter().map(|(resource, amount)| Payment::Spend {
            payer: actor,
            resource,
            amount,
        }));
        Some(result)
    }
}

pub(crate) fn printed_deflect(pack: &ArchivedGamePack, card: &ArchivedCardDef) -> Option<u16> {
    PrintedDeflect { pack, card }.amount()
}

struct PrintedDeflect<'a> {
    pack: &'a ArchivedGamePack,
    card: &'a ArchivedCardDef,
}

impl<'a> PrintedDeflect<'a> {
    fn amount(&self) -> Option<u16> {
        let keywords = self.list(self.field(self.card.payload_root.to_native(), "keywords")?)?;
        let entry = keywords.iter().find_map(|entry| {
            let keyword = self.node(&entry.value)?;
            (self.text(self.field(keyword, "name")?)? == "Deflect").then_some(keyword)
        })?;
        self.list(self.field(entry, "occurrences")?)?
            .iter()
            .try_fold(0u16, |total, entry| {
                let occurrence = self.node(&entry.value)?;
                let quantity = match self.field(occurrence, "parameters")? {
                    ArchivedCellValue::Null => 1,
                    parameters => {
                        let arguments = self.node(parameters)?;
                        if self.text(self.field(arguments, "kind")?)? != "amount" {
                            return None;
                        }
                        match self.field(arguments, "value")? {
                            ArchivedCellValue::Int(value) => {
                                u16::try_from(value.to_native()).ok()?
                            }
                            ArchivedCellValue::Unsigned(value) => {
                                u16::try_from(value.to_native()).ok()?
                            }
                            _ => return None,
                        }
                    }
                };
                total.checked_add(quantity)
            })
    }

    fn node(&self, value: &ArchivedCellValue) -> Option<u32> {
        match value {
            ArchivedCellValue::Node(node) => Some(node.to_native()),
            _ => None,
        }
    }

    fn text(&self, value: &ArchivedCellValue) -> Option<&'a str> {
        match value {
            ArchivedCellValue::String(text) => self
                .pack
                .strings
                .get(text.to_native() as usize)
                .map(|text| text.as_str()),
            _ => None,
        }
    }

    fn field(&self, node: u32, name: &str) -> Option<&'a ArchivedCellValue> {
        let node = self.card.payload.nodes.get(node as usize)?;
        if node.tag.to_native() != PayloadTag::Object as u32 {
            return None;
        }
        self.values(&node.fields)?.iter().find_map(|entry| {
            let key = self.pack.strings.get(entry.key.to_native() as usize)?;
            (key.as_str() == name).then_some(&entry.value)
        })
    }

    fn list(&self, value: &ArchivedCellValue) -> Option<&'a [ArchivedOperandCell]> {
        match value {
            ArchivedCellValue::List(span) => self.values(span),
            _ => None,
        }
    }

    fn values(&self, span: &ArchivedSpan) -> Option<&'a [ArchivedOperandCell]> {
        let start = span.start.to_native();
        let end = start.checked_add(span.len.to_native())?;
        self.card.payload.operands.get(start as usize..end as usize)
    }
}
