//! One signed role per target selection and a single payment when all roles are set.

use tcg_core::play::{Payment, ResourceId};
use tcg_ir::{card_payload::CardPayload, play_spec::declared_zone::DeclaredZoneChoice};
use tcg_pack::game_pack::ArchivedCardDef;

use super::*;
use super::{
    repeat_choice::{RepeatQuote, mark_repeat_payment},
    target_payment::{TargetPrice, TargetedCosts, completions},
};
use crate::{
    resources::{RuneActionKind, RuneDomain},
    setup::READY,
    turn::EXHAUSTED,
};

pub const ORDERED_DEFLECT_COMPONENT: u32 = symbol_tag("deflect");
pub const SKIP_ORDERED_TARGET: u16 = 0x2b0;
pub const SELECT_ORDERED_DESTINATION: u16 = 0x2b1;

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

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct OrderedStrikeGroupResponse<'a> {
    pub request: NonZeroU32,
    pub options: &'a [u16],
}

pub enum OrderedStrikeProgress {
    Targets(OrderedStrikeBallot),
    Ready(PreparedOrderedStrike),
}

pub struct PreparedOrderedStrike {
    spell: SpellOption,
    window: Window,
    earlier: Vec<StrikeExecution>,
    chosen: Vec<StrikePick>,
    concealed: Option<ConcealedRecord>,
    optional_fee: Option<OrderedFee>,
    destination: Option<DeclaredZoneChoice>,
}

#[derive(Clone)]
struct StrikeExecution {
    chosen: Vec<StrikePick>,
    destination: Option<DeclaredZoneChoice>,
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
    earlier: Vec<StrikeExecution>,
    chosen: Vec<StrikePick>,
    concealed: Option<Box<ConcealedRecord>>,
    optional_fee: Option<OrderedFee>,
    fee_elected: bool,
    role: String,
    candidates: Vec<StrikePick>,
    fees: Vec<OrderedStrikeOption>,
    actions: Vec<ActionSpec>,
    schema: ChoiceSchema,
    destinations: Vec<DeclaredZoneChoice>,
    prior_destination: Option<DeclaredZoneChoice>,
}

impl OrderedStrikeBallot {
    pub(crate) fn selected_targets(&self) -> impl Iterator<Item = EntityRef> + '_ {
        self.earlier
            .iter()
            .flat_map(|execution| &execution.chosen)
            .chain(&self.chosen)
            .filter(|pick| !pick.skipped)
            .map(|pick| pick.object)
    }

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
                kind: if candidate.skipped {
                    SKIP_ORDERED_TARGET
                } else {
                    SPELL_TARGET_ACTION
                },
                subject: (!candidate.skipped).then_some(candidate.object),
                cost_ref: candidate.deflect,
                aux: (chosen.len() + 1) as u16,
                ..ActionSpec::default()
            })
            .collect();
        Self {
            request,
            spell,
            window,
            earlier: Vec::new(),
            chosen,
            concealed: None,
            optional_fee: None,
            fee_elected: false,
            role: step.role,
            candidates: step.candidates,
            fees,
            actions,
            schema: step.schema,
            destinations: Vec::new(),
            prior_destination: None,
        }
    }

    pub(super) fn with_concealed(mut self, record: Option<ConcealedRecord>) -> Self {
        self.concealed = record.map(Box::new);
        self
    }

    fn with_optional_fee(mut self, fee: Option<OrderedFee>) -> Self {
        self.optional_fee = fee;
        self.fee_elected = true;
        self
    }

    pub(crate) const fn fee_elected(&self) -> bool {
        self.fee_elected
    }

    fn with_destinations(mut self, bind: &str, destinations: Vec<DeclaredZoneChoice>) -> Self {
        self.role = bind.to_owned();
        self.actions = destinations
            .iter()
            .map(|destination| ActionSpec {
                kind: SELECT_ORDERED_DESTINATION,
                subject: Some(destination.target()),
                aux: u16::from(destination.destination().0),
                ..ActionSpec::default()
            })
            .collect();
        self.fees.clear();
        self.destinations = destinations;
        self.schema = ChoiceSchema::Option;
        self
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
            schema: self.schema,
            actions: &self.actions,
        }
    }

    fn bind(
        &self,
        world: &WorldState,
        cache: &ObservationCache,
        response: OrderedStrikeGroupResponse<'_>,
    ) -> Result<Vec<StrikePick>, SpellError> {
        let view = cache.observe_view();
        if view.viewer != self.spell.actor {
            return Err(SpellError::WrongTargetSeat);
        }
        if response.request != self.request {
            return Err(SpellError::StaleDeclaration);
        }
        let mut options = response.options.to_vec();
        options.sort_unstable();
        let indexes = (0..self.candidates.len() as u16).collect::<Vec<_>>();
        if !self.schema.accepts_selection(&indexes, &options) {
            return Err(SpellError::WrongTargetShape);
        }
        let candidates = view
            .candidates
            .filter(|choices| {
                cache.is_current(world)
                    && view.choice_schema == Some(self.schema)
                    && choices.len() == self.candidates.len()
            })
            .ok_or(SpellError::StaleDeclaration)?;
        options
            .into_iter()
            .map(|option| {
                let index = usize::from(option);
                let expected = self.candidates[index];
                let choice = &candidates[index];
                (choice.kind == self.actions[index].kind
                    && choice.target.is_none()
                    && choice.cost_ref == expected.deflect
                    && choice.aux == self.actions[index].aux
                    && choice.flags == 0
                    && if expected.skipped {
                        choice.subject.is_none()
                    } else {
                        choice
                            .subject
                            .and_then(|handle| cache.resolve_handle(world, handle))
                            == Some(expected.object)
                    })
                .then_some(expected)
                .ok_or(SpellError::StaleDeclaration)
            })
            .collect()
    }

    fn bind_destination(
        &self,
        world: &WorldState,
        cache: &ObservationCache,
        response: OrderedStrikeGroupResponse<'_>,
    ) -> Result<DeclaredZoneChoice, SpellError> {
        let view = cache.observe_view();
        if view.viewer != self.spell.actor {
            return Err(SpellError::WrongTargetSeat);
        }
        if response.request != self.request || !cache.is_current(world) {
            return Err(SpellError::StaleDeclaration);
        }
        let [index] = response.options else {
            return Err(SpellError::WrongTargetShape);
        };
        let index = usize::from(*index);
        let destination = *self
            .destinations
            .get(index)
            .ok_or(SpellError::WrongTargetShape)?;
        let action = view
            .candidates
            .and_then(|choices| choices.get(index))
            .ok_or(SpellError::StaleDeclaration)?;
        if view.choice_schema != Some(ChoiceSchema::Option)
            || action.kind != SELECT_ORDERED_DESTINATION
            || action.aux != u16::from(destination.destination().0)
            || action
                .subject
                .and_then(|handle| cache.resolve_handle(world, handle))
                != Some(destination.target())
            || action.target.is_some()
            || action.cost_ref != 0
            || action.flags != 0
        {
            return Err(SpellError::StaleDeclaration);
        }
        Ok(destination)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct StrikePick {
    controller: Option<SeatId>,
    object: EntityRef,
    deflect: u16,
    waives: bool,
    location: Option<ZoneId>,
    skipped: bool,
}

pub(super) struct OrderedStep {
    role: String,
    candidates: Vec<StrikePick>,
    schema: ChoiceSchema,
    pub(super) optional_cost: bool,
}

struct StrikeRole<'p> {
    name: &'p str,
    candidates: Vec<StrikePick>,
}

struct StrikeRoles<'p> {
    roles: Vec<StrikeRole<'p>>,
    /// Complete legal paths when later filters refer to earlier target roles.
    triples: Vec<[StrikePick; 3]>,
    distinct_pair: bool,
    same_controller: bool,
    same_location: bool,
    distinct_locations: bool,
    group_caps: Option<BTreeMap<EntityRef, u16>>,
}

struct StrikePrices<'a> {
    source: EntityRef,
    rebates: TargetedCosts<'a>,
    candidates: BTreeMap<EntityRef, usize>,
}

impl StrikePrices<'_> {
    fn pick_price(&self, pick: StrikePick) -> TargetPrice {
        TargetPrice {
            mask: self.candidates.get(&pick.object).copied().unwrap_or(0),
            tax: u32::from(pick.deflect),
            waived: pick.waives,
        }
    }

    fn combined(&self, picks: impl IntoIterator<Item = StrikePick>) -> TargetPrice {
        picks
            .into_iter()
            .fold(TargetPrice::default(), |price, pick| {
                price.combine(self.pick_price(pick))
            })
    }

    /// A location discount and a Deflect waiver both apply to the whole play.
    /// Preserve which ones can occur together in a legal future execution.
    fn repeat_reserve(
        &self,
        roles: &StrikeRoles<'_>,
        earlier: &[StrikeExecution],
        later: usize,
    ) -> Vec<TargetPrice> {
        let prior = self.combined(
            earlier
                .iter()
                .flat_map(|group| group.chosen.iter().copied()),
        );
        let mut options = Vec::new();
        if later > 0 {
            roles.find_price(&[], self, |price| -> Option<()> {
                options.push(price);
                None
            });
        }
        completions(prior, &options, later)
    }

    fn can_pay_price(
        &self,
        quote: &OrderedCost<'_, '_>,
        pools: &ResourcePools,
        summary: Option<&crate::resources::RuneSummary>,
        price: TargetPrice,
    ) -> bool {
        self.rebates
            .payment(price.mask, 0, price.tax, self.source, None, |cost| {
                quote
                    .can_pay_with_summary(pools, summary, cost, price.tax)
                    .then_some(())
            })
            .is_ok()
    }

    #[allow(clippy::too_many_arguments)]
    fn repeat_can_pay(
        &self,
        roles: &StrikeRoles<'_>,
        chosen: &[StrikePick],
        quote: &OrderedCost<'_, '_>,
        pools: &ResourcePools,
        summary: Option<&crate::resources::RuneSummary>,
        earlier: &[StrikeExecution],
        later: usize,
    ) -> bool {
        if earlier.is_empty() && later == 0 {
            return roles
                .find_price(chosen, self, |price| {
                    self.can_pay_price(quote, pools, summary, price)
                        .then_some(())
                })
                .is_some();
        }
        let reserve = self.repeat_reserve(roles, earlier, later);
        roles
            .find_price(chosen, self, |price| {
                reserve
                    .iter()
                    .any(|other| self.can_pay_price(quote, pools, summary, price.combine(*other)))
                    .then_some(())
            })
            .is_some()
    }
}

impl StrikeRoles<'_> {
    /// A waiver may come from any legal remaining role, including a later
    /// role in the final execution. Distinct pairs must still be completable.
    fn can_waive(&self, chosen: &[StrikePick]) -> bool {
        if chosen.iter().any(|pick| pick.waives) {
            return true;
        }
        if self.distinct_pair {
            let [first, second] = self.roles.as_slice() else {
                return false;
            };
            let first = chosen
                .first()
                .map_or(first.candidates.as_slice(), std::slice::from_ref);
            let second = chosen
                .get(1)
                .map_or(second.candidates.as_slice(), std::slice::from_ref);
            return first.iter().any(|left| {
                second
                    .iter()
                    .any(|right| (left.waives || right.waives) && self.distinct(left, right))
            });
        }
        if let (Some(caps), [dealer, target]) = (&self.group_caps, chosen) {
            return caps[&dealer.object] > 1
                && self.roles[1]
                    .candidates
                    .iter()
                    .any(|other| other.waives && other != target);
        }
        self.roles
            .iter()
            .skip(chosen.len())
            .any(|role| role.candidates.iter().any(|pick| pick.waives))
    }

    fn distinct(&self, left: &StrikePick, right: &StrikePick) -> bool {
        if right.skipped {
            return !left.skipped;
        }
        left.object.entity != right.object.entity
            && (!self.same_location || left.location.is_some() && left.location == right.location)
            && (!self.same_controller
                || (left.controller.is_some() && left.controller == right.controller))
            && (!self.distinct_locations
                || (left.location.is_some() && left.location != right.location))
    }

    fn revalidate(&self, chosen: &[StrikePick]) -> Result<(), SpellError> {
        if !self.triples.is_empty() && !self.triples.iter().any(|path| path.starts_with(chosen)) {
            return Err(SpellError::StaleDeclaration);
        }
        if let Some(caps) = &self.group_caps {
            let [dealer, targets @ ..] = chosen else {
                return Ok(());
            };
            if self.roles[0].candidates.contains(dealer)
                && caps
                    .get(&dealer.object)
                    .is_some_and(|&cap| targets.len() <= usize::from(cap))
                && targets.iter().enumerate().all(|(i, pick)| {
                    self.roles[1].candidates.contains(pick) && !targets[..i].contains(pick)
                })
            {
                return Ok(());
            }
            return Err(SpellError::StaleDeclaration);
        }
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
        if !self.triples.is_empty() {
            return self
                .triples
                .iter()
                .filter(|path| path.starts_with(chosen))
                .map(|path| {
                    if path.iter().any(|pick| pick.waives) {
                        0
                    } else {
                        path.iter().map(|pick| u32::from(pick.deflect)).sum()
                    }
                })
                .min();
        }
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
                .filter(|(left, right)| self.distinct(left, right))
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

    fn find_price<T>(
        &self,
        chosen: &[StrikePick],
        prices: &StrikePrices<'_>,
        mut quote: impl FnMut(TargetPrice) -> Option<T>,
    ) -> Option<T> {
        if !self.triples.is_empty() {
            return self
                .triples
                .iter()
                .filter(|path| path.starts_with(chosen))
                .find_map(|&path| quote(prices.combined(path)));
        }
        if let Some(caps) = &self.group_caps {
            let mut quote_set =
                |picks: &[StrikePick]| quote(prices.combined(picks.iter().copied()));
            return match chosen {
                [] => self.roles[0].candidates.iter().find_map(|&dealer| {
                    self.roles[1]
                        .candidates
                        .iter()
                        .find_map(|&target| quote_set(&[dealer, target]))
                }),
                [dealer] => self.roles[1]
                    .candidates
                    .iter()
                    .find_map(|&target| quote_set(&[*dealer, target])),
                [dealer, target] => quote_set(chosen).or_else(|| {
                    // While filtering candidates, an otherwise unaffordable target
                    // may be offered with a second target which waives its fee.
                    (caps[&dealer.object] >= 2)
                        .then(|| {
                            self.roles[1]
                                .candidates
                                .iter()
                                .filter(|other| other.waives && *other != target)
                                .find_map(|&other| quote_set(&[*dealer, *target, other]))
                        })
                        .flatten()
                }),
                _ => quote_set(chosen),
            };
        }
        if !prices.rebates.is_active() {
            let tax = self.minimum_tax(chosen)?;
            return quote(TargetPrice {
                mask: 0,
                tax,
                waived: tax == 0 && self.can_waive(chosen),
            });
        }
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
            return first.iter().find_map(|&left| {
                second.iter().find_map(|&right| {
                    self.distinct(&left, &right)
                        .then(|| quote(prices.combined([left, right])))
                        .flatten()
                })
            });
        }

        // Keep only the cheapest completion per site, chosen source and waiver set.
        let mut paths = vec![TargetPrice::default()];
        for (index, role) in self.roles.iter().enumerate() {
            let candidates = chosen
                .get(index)
                .map_or(role.candidates.as_slice(), std::slice::from_ref);
            let mut next = BTreeMap::new();
            for path in paths {
                for &pick in candidates {
                    let total = path.combine(prices.pick_price(pick));
                    let best = next.entry((total.mask, total.waived)).or_insert(total);
                    best.tax = best.tax.min(total.tax);
                }
            }
            paths = next.into_values().collect();
        }
        paths.into_iter().find_map(quote)
    }

    fn step(
        &self,
        chosen: &[StrikePick],
        payable: impl Fn(&[StrikePick]) -> bool,
    ) -> Option<OrderedStep> {
        let role = self.roles.get(chosen.len())?;
        let mut prefix = chosen.to_vec();
        let candidates: Vec<_> = role
            .candidates
            .iter()
            .copied()
            .filter(|pick| {
                prefix.push(*pick);
                let allowed = payable(&prefix);
                prefix.pop();
                allowed
            })
            .collect();
        Some(OrderedStep {
            optional_cost: false,
            role: role.name.to_owned(),
            schema: match (&self.group_caps, chosen) {
                (Some(caps), [dealer]) => ChoiceSchema::Set {
                    min: 1,
                    max: caps[&dealer.object].min(candidates.len() as u16),
                },
                _ => ChoiceSchema::Option,
            },
            candidates,
        })
    }
}

fn count_group<'p>(spec: &PlaySpecRef<'p>) -> Option<tcg_ir::play_spec::CountAtMostStatRef<'p>> {
    let [first, second] = spec.targets.as_slice() else {
        return None;
    };
    let group = second.count_at_most_stat?;
    (first.count == [1, 1]
        && first.group_constraint.is_none()
        && second.count[0] == 1
        && second.count[1] > 1
        && group.source_target == first.bind)
        .then_some(group)
}

fn three_required_roles(spec: &PlaySpecRef<'_>) -> bool {
    spec.targets.len() == 3
        && spec
            .targets
            .iter()
            .all(|role| role.count == [1, 1] && role.group_constraint.is_none())
}

/// Signed pairs require distinct objects. The archived strike roles allow reuse.
pub(super) fn has_ordered_targets(spec: &PlaySpecRef<'_>) -> bool {
    const ROLES: [&str; 6] = [
        "strike_1", "strike_2", "strike_3", "strike_4", "strike_5", "strike_6",
    ];
    (spec.repeat_costs.is_empty() || optional_component(spec).is_some())
        && spec.chain_target.is_none()
        && (count_group(spec).is_some()
            || (spec
                .targets
                .iter()
                .all(|role| role.group_constraint.is_none())
                && (spec.ordered_pair.is_some()
                    || three_required_roles(spec)
                    || (spec.declared_zone.is_some()
                        && spec
                            .targets
                            .iter()
                            .all(|role| matches!(role.count, [0, 1] | [1, 1])))
                    || (matches!(spec.targets.len(), 2 | 6)
                        && spec
                            .targets
                            .iter()
                            .zip(ROLES)
                            .all(|(role, name)| role.bind.value == name && role.count == [1, 1])))))
}

fn optional_component<'p, 'a>(
    spec: &'a PlaySpecRef<'p>,
) -> Option<&'a tcg_ir::play_spec::RepeatCostRef<'p>> {
    let [fee] = spec.repeat_costs.as_slice() else {
        return None;
    };
    (fee.max_repetitions == 1
        && fee.extra_mode_selections == 0
        && fee.extra_resolutions == 0
        && fee.condition.is_none())
    .then_some(fee)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct OrderedFee {
    component: u32,
    price: RepeatQuote,
}

impl OrderedFee {
    pub(crate) fn price(self) -> (u32, u32) {
        (self.price.energy, self.price.power)
    }
}

impl<'p> Spells<'p> {
    pub(crate) fn ordered_fee_quotes(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        ballot: &OrderedStrikeBallot,
    ) -> Result<Option<Vec<OrderedFee>>, SpellError> {
        let (roles, cost, selected) = self.recheck_strikes(
            context,
            priority,
            ballot.spell,
            ballot.concealed.as_deref().copied(),
        )?;
        let spec = &selected.spec;
        let Some(fee) = optional_component(spec) else {
            return Ok(None);
        };
        let [stage] = fee.cost.stages.as_slice() else {
            return Err(SpellError::NeedsRule(SpellGapReason::Declaration));
        };
        let view = context.board.expressions(context.world);
        let actor = ballot.spell.actor;
        let eval = EvalContext {
            program: spec.program(),
            pack: self.pack,
            host: &view,
            registers: &EMPTY_BINDINGS,
            inputs: &EMPTY_BINDINGS,
            targets: &EMPTY_TARGETS,
            actor,
            source: ballot.spell.source,
        };
        let mut original = RepeatQuote {
            energy: 0,
            power: 0,
            domain: None,
            payable: true,
        };
        for payment in &stage.payments {
            let tcg_ir::play_spec::PaymentRef::Resource {
                payer: None,
                resource,
                amount,
            } = payment
            else {
                return Err(SpellError::NeedsRule(SpellGapReason::Declaration));
            };
            let amount = u32::try_from(eval.int(amount.index).map_err(VmError::from)?)
                .map_err(|_| SpellError::NeedsRule(SpellGapReason::Declaration))?;
            if resource.id == self.energy {
                original.energy = original
                    .energy
                    .checked_add(amount)
                    .ok_or(SpellError::Unaffordable)?;
            } else {
                let domain = RuneDomain::ALL
                    .into_iter()
                    .find(|domain| resource.id == u32::from(context.rune_rules.power(*domain).0))
                    .ok_or(SpellError::NeedsRule(SpellGapReason::Declaration))?;
                if original.domain.is_some_and(|found| found != domain) {
                    return Err(SpellError::NeedsRule(SpellGapReason::Declaration));
                }
                original.domain = Some(domain);
                original.power = original
                    .power
                    .checked_add(amount)
                    .ok_or(SpellError::Unaffordable)?;
            }
        }
        original.energy = original
            .energy
            .saturating_sub(context.board.repeat_energy_rebates(context.world, actor));
        let reducers = context.board.optional_cost_rebates(context.world, actor);
        let spending = SpendContext::from_priority(SpendPurpose::Spell, priority);
        let mut possible = Vec::new();
        for energy_reduction in (0..=reducers).rev() {
            let price = RepeatQuote {
                energy: original.energy.saturating_sub(energy_reduction),
                power: original.power.saturating_sub(reducers - energy_reduction),
                ..original
            };
            let fee = OrderedFee {
                component: fee.id.index,
                price,
            };
            if possible.contains(&fee) {
                continue;
            }
            let combined = price.combined(&cost)?;
            let prices = self.strike_prices(
                context,
                (priority.active(), ballot.spell),
                &roles,
                &combined,
            )?;
            let quote = OrderedCost {
                spells: self,
                world: context.world,
                runes: context.rune_rules,
                actor,
                spending,
                base: &combined,
            };
            let later = usize::from(context.board.paid_base_repeats(ballot.spell.source));
            match self.preview_payment(context, priority, actor, &combined, true, |pools| {
                prices.repeat_can_pay(&roles, &[], &quote, pools, None, &[], later)
            }) {
                Ok(payment) => {
                    let mut play = resource_choice::SpellResourcePlay::new(
                        ballot.spell,
                        ballot.concealed.as_deref().copied(),
                    );
                    play.stage = resource_choice::SpellResourceStage::Ordered(Some(fee));
                    if self.can_finish_payment(context, priority, play, &payment)? {
                        possible.push(fee);
                    }
                }
                Err(SpellError::Unaffordable) => (),
                Err(error) => return Err(error),
            }
        }
        Ok(Some(possible))
    }

    pub(crate) fn elect_ordered_fee(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        ballot: &OrderedStrikeBallot,
        fee: Option<OrderedFee>,
        request: NonZeroU32,
    ) -> Result<SpellDeclaration, SpellError> {
        if fee.is_some_and(|fee| {
            !self
                .ordered_fee_quotes(context, priority, ballot)
                .is_ok_and(|quotes| quotes.is_some_and(|quotes| quotes.contains(&fee)))
        }) {
            return Err(SpellError::StaleDeclaration);
        }
        let origin = (ballot.spell, ballot.concealed.as_deref().copied());
        let (payment, targets) =
            self.ordered_election_payment(context, priority, origin, fee, request)?;
        if payment.relevant {
            let mut play = resource_choice::SpellResourcePlay::new(origin.0, origin.1);
            play.stage = resource_choice::SpellResourceStage::Ordered(fee);
            return Ok(SpellDeclaration::Resources(
                self.resource_ballot(context, priority, play, request, payment)?,
            ));
        }
        targets
            .map(SpellDeclaration::Ordered)
            .ok_or(SpellError::Unaffordable)
    }

    pub(super) fn ordered_election_payment(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        (spell, concealed): (SpellOption, Option<ConcealedRecord>),
        fee: Option<OrderedFee>,
        request: NonZeroU32,
    ) -> Result<
        (
            resource_choice::SpellPaymentPreview,
            Option<OrderedStrikeBallot>,
        ),
        SpellError,
    > {
        let (roles, cost, _) = self.recheck_strikes(context, priority, spell, concealed)?;
        let cost = if let Some(fee) = fee {
            fee.price.combined(&cost)?
        } else {
            cost
        };
        let quote = OrderedCost {
            spells: self,
            world: context.world,
            runes: context.rune_rules,
            actor: spell.actor,
            spending: SpendContext::from_priority(SpendPurpose::Spell, priority),
            base: &cost,
        };
        let prices = self.strike_prices(context, (priority.active(), spell), &roles, &cost)?;
        let later = usize::from(context.board.paid_base_repeats(spell.source));
        let base_summary = (!self
            .legends
            .has_any_restricted_credit(context.pools, spell.actor))
        .then(|| {
            crate::resources::RuneSummary::read(
                context.rune_rules,
                context.world,
                context.pools,
                spell.actor,
            )
        });
        let payment =
            self.preview_payment(context, priority, spell.actor, &cost, true, |pools| {
                let summary = std::ptr::eq(pools, context.pools)
                    .then_some(base_summary.as_ref())
                    .flatten();
                prices.repeat_can_pay(&roles, &[], &quote, pools, summary, &[], later)
            })?;
        let targets = roles.step(&[], |chosen| {
            prices.repeat_can_pay(
                &roles,
                chosen,
                &quote,
                context.pools,
                base_summary.as_ref(),
                &[],
                later,
            )
        });
        Ok((
            payment,
            targets.map(|step| {
                OrderedStrikeBallot::new(request, spell, priority.window(), Vec::new(), step)
                    .with_concealed(concealed)
                    .with_optional_fee(fee)
            }),
        ))
    }

    pub(super) fn preview_ordered_strikes(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        spec: &PlaySpecRef<'p>,
        eval: &EvalContext<'_, '_, impl ExprHost>,
        option: SpellOption,
        cost: &BoxCost,
    ) -> Result<SpellPreview, SpellError> {
        let roles = self.strike_roles(context, spec, eval, option.origin)?;
        let spending = SpendContext::from_priority(SpendPurpose::Spell, priority);
        let quote = OrderedCost {
            spells: self,
            world: context.world,
            runes: context.rune_rules,
            actor: option.actor,
            base: cost,
            spending,
        };
        if roles.group_caps.is_none() && roles.minimum_tax(&[]).is_none() {
            return Err(SpellError::WrongTargetShape);
        }
        let prices = self.strike_prices(context, (priority.active(), option), &roles, cost)?;
        let later = usize::from(context.board.paid_base_repeats(option.source));
        let base_summary = (!self
            .legends
            .has_any_restricted_credit(context.pools, option.actor))
        .then(|| {
            crate::resources::RuneSummary::read(
                context.rune_rules,
                context.world,
                context.pools,
                option.actor,
            )
        });
        let payment =
            self.preview_payment(context, priority, option.actor, cost, true, |pools| {
                let summary = std::ptr::eq(pools, context.pools)
                    .then_some(base_summary.as_ref())
                    .flatten();
                prices.repeat_can_pay(&roles, &[], &quote, pools, summary, &[], later)
            })?;
        let mut step = roles
            .step(&[], |prefix| {
                prices.repeat_can_pay(
                    &roles,
                    prefix,
                    &quote,
                    context.pools,
                    base_summary.as_ref(),
                    &[],
                    later,
                )
            })
            .ok_or(SpellError::WrongTargetShape)?;
        step.optional_cost = optional_component(spec).is_some();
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
        self.declare_ordered_strike_group(
            context,
            priority,
            ballot,
            cache,
            OrderedStrikeGroupResponse {
                request: response.request,
                options: &[response.option],
            },
            next_request,
        )
    }

    pub fn declare_ordered_strike_group(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        ballot: &OrderedStrikeBallot,
        cache: &ObservationCache,
        response: OrderedStrikeGroupResponse<'_>,
        next_request: NonZeroU32,
    ) -> Result<OrderedStrikeProgress, SpellError> {
        let step =
            self.declare_strike_step(context, priority, ballot, cache, response, next_request)?;
        let OrderedStrikeProgress::Ready(mut prepared) = step else {
            return Ok(step);
        };
        prepared.earlier = ballot.earlier.clone();
        let count = usize::from(context.board.paid_base_repeats(ballot.spell.source));
        if prepared.earlier.len() == count {
            return Ok(OrderedStrikeProgress::Ready(prepared));
        }
        let (roles, base, _) =
            self.recheck_strikes(context, priority, ballot.spell, prepared.concealed)?;
        let cost = if let Some(fee) = prepared.optional_fee {
            fee.price.combined(&base)?
        } else {
            base
        };
        prepared.earlier.push(StrikeExecution {
            chosen: prepared.chosen,
            destination: prepared.destination,
        });
        let later = count
            .checked_sub(prepared.earlier.len())
            .ok_or(SpellError::StaleDeclaration)?;
        let prices =
            self.strike_prices(context, (priority.active(), ballot.spell), &roles, &cost)?;
        let quote = self.deflect_quote(context, priority, ballot.spell.actor, &cost);
        let base_summary = (!self
            .legends
            .has_any_restricted_credit(context.pools, ballot.spell.actor))
        .then(|| {
            crate::resources::RuneSummary::read(
                context.rune_rules,
                context.world,
                context.pools,
                ballot.spell.actor,
            )
        });
        let step = roles
            .step(&[], |prefix| {
                prices.repeat_can_pay(
                    &roles,
                    prefix,
                    &quote,
                    context.pools,
                    base_summary.as_ref(),
                    &prepared.earlier,
                    later,
                )
            })
            .ok_or(SpellError::WrongTargetShape)?;
        let mut next =
            OrderedStrikeBallot::new(next_request, ballot.spell, ballot.window, Vec::new(), step)
                .with_concealed(prepared.concealed)
                .with_optional_fee(prepared.optional_fee);
        next.earlier = prepared.earlier;
        Ok(OrderedStrikeProgress::Targets(next))
    }

    fn declare_strike_step(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        ballot: &OrderedStrikeBallot,
        cache: &ObservationCache,
        response: OrderedStrikeGroupResponse<'_>,
        next_request: NonZeroU32,
    ) -> Result<OrderedStrikeProgress, SpellError> {
        if ballot.window != priority.window() {
            return Err(SpellError::StaleDeclaration);
        }
        if !ballot.destinations.is_empty() {
            let mut destination = ballot.bind_destination(context.world, cache, response)?;
            if let Some(first) = ballot.prior_destination {
                destination = first
                    .followed_by(destination)
                    .ok_or(SpellError::StaleDeclaration)?;
            } else {
                let (_, _, selected) = self.recheck_strikes(
                    context,
                    priority,
                    ballot.spell,
                    ballot.concealed.as_deref().copied(),
                )?;
                if let Some(other) = selected
                    .spec
                    .declared_zone
                    .as_ref()
                    .and_then(|zone| zone.next_role())
                {
                    let host = context.board.expressions(context.world);
                    let targets = ordered_target_bindings(&selected.spec, &ballot.chosen);
                    let options = other
                        .options(context.world, &host, &targets)
                        .into_iter()
                        .filter(|&z| {
                            self.zones.is_battlefield(context.world, z)
                                || context
                                    .world
                                    .zone(z)
                                    .is_some_and(|zone| zone.owner.is_some())
                        })
                        .filter_map(|z| other.choose(context.world, &host, &targets, z))
                        .collect::<Vec<_>>();
                    if options.is_empty() {
                        return Err(SpellError::WrongTargetShape);
                    }
                    let mut next = ballot.clone();
                    next.prior_destination = Some(destination);
                    next.request = next_request;
                    return Ok(OrderedStrikeProgress::Targets(
                        next.with_destinations(other.bind.value, options),
                    ));
                }
            }
            return Ok(OrderedStrikeProgress::Ready(PreparedOrderedStrike {
                spell: ballot.spell,
                earlier: Vec::new(),
                window: ballot.window,
                chosen: ballot.chosen.clone(),
                concealed: ballot.concealed.as_deref().copied(),
                optional_fee: ballot.optional_fee,
                destination: Some(destination),
            }));
        }
        let selection = ballot.bind(context.world, cache, response)?;
        let (roles, cost, selected) = self.recheck_strikes(
            context,
            priority,
            ballot.spell,
            ballot.concealed.as_deref().copied(),
        )?;
        let cost = if let Some(fee) = ballot.optional_fee {
            fee.price.combined(&cost)?
        } else {
            cost
        };
        let mut chosen = ballot.chosen.clone();
        chosen.extend(selection);
        roles.revalidate(&chosen)?;
        let quote = OrderedCost {
            spells: self,
            world: context.world,
            runes: context.rune_rules,
            actor: ballot.spell.actor,
            base: &cost,
            spending: SpendContext::from_priority(SpendPurpose::Spell, priority),
        };
        let prices =
            self.strike_prices(context, (priority.active(), ballot.spell), &roles, &cost)?;
        let later = usize::from(context.board.paid_base_repeats(ballot.spell.source))
            .checked_sub(ballot.earlier.len())
            .ok_or(SpellError::StaleDeclaration)?;
        let base_summary = (!self
            .legends
            .has_any_restricted_credit(context.pools, ballot.spell.actor))
        .then(|| {
            crate::resources::RuneSummary::read(
                context.rune_rules,
                context.world,
                context.pools,
                ballot.spell.actor,
            )
        });
        let payable = |prefix: &[StrikePick]| {
            prices.repeat_can_pay(
                &roles,
                prefix,
                &quote,
                context.pools,
                base_summary.as_ref(),
                &ballot.earlier,
                later,
            )
        };
        let can_complete = if roles.group_caps.is_some() && chosen.len() >= 2 {
            // A submitted set is complete. Only a later execution may still
            // supply a waiver or a discount.
            let current = prices.combined(chosen.iter().copied());
            prices
                .repeat_reserve(&roles, &ballot.earlier, later)
                .into_iter()
                .any(|other| {
                    prices.can_pay_price(
                        &quote,
                        context.pools,
                        base_summary.as_ref(),
                        current.combine(other),
                    )
                })
        } else {
            payable(&chosen)
        };
        if !can_complete {
            return Err(SpellError::StaleDeclaration);
        }
        if let Some(declared) = selected.spec.declared_zone.as_ref()
            && chosen.len() == roles.roles.len()
        {
            let host = context.board.expressions(context.world);
            let targets = ordered_target_bindings(&selected.spec, &chosen);
            let destinations = declared
                .options(context.world, &host, &targets)
                .into_iter()
                .filter(|&zone| {
                    context.world.zone(zone).is_some_and(|spec| {
                        Some(spec.kind)
                            != context
                                .world
                                .zone(self.zones.fields[0])
                                .map(|field| field.kind)
                            || self.zones.is_battlefield(context.world, zone)
                    })
                })
                .filter_map(|zone| declared.choose(context.world, &host, &targets, zone))
                .collect::<Vec<_>>();
            if destinations.is_empty() {
                return Err(SpellError::StaleDeclaration);
            }
            let mut next = ballot.clone();
            next.request = next_request;
            next.chosen = chosen;
            return Ok(OrderedStrikeProgress::Targets(
                next.with_destinations(declared.bind.value, destinations),
            ));
        }
        match roles.step(&chosen, payable) {
            Some(step) => {
                let mut next = OrderedStrikeBallot::new(
                    next_request,
                    ballot.spell,
                    ballot.window,
                    chosen,
                    step,
                )
                .with_concealed(ballot.concealed.as_deref().copied())
                .with_optional_fee(ballot.optional_fee);
                next.earlier = ballot.earlier.clone();
                Ok(OrderedStrikeProgress::Targets(next))
            }
            None => Ok(OrderedStrikeProgress::Ready(PreparedOrderedStrike {
                spell: ballot.spell,
                earlier: Vec::new(),
                window: ballot.window,
                chosen,
                concealed: ballot.concealed.as_deref().copied(),
                optional_fee: ballot.optional_fee,
                destination: None,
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
        let (roles, cost, selected) =
            self.recheck_strikes(context, priority, option, declaration.concealed)?;
        let cost = if let Some(fee) = declaration.optional_fee {
            fee.price.combined(&cost)?
        } else {
            cost
        };
        if declaration.earlier.len() != usize::from(context.board.paid_base_repeats(option.source))
        {
            return Err(SpellError::StaleDeclaration);
        }
        let groups = declaration
            .earlier
            .iter()
            .map(|g| (g.chosen.as_slice(), g.destination))
            .chain([(declaration.chosen.as_slice(), declaration.destination)]);
        for (chosen, destination) in groups.clone() {
            if chosen.len() < roles.roles.len()
                || (roles.group_caps.is_none() && chosen.len() != roles.roles.len())
                || (roles.distinct_pair && !roles.distinct(&chosen[0], &chosen[1]))
            {
                return Err(SpellError::WrongTargetShape);
            }
            roles.revalidate(chosen)?;
            if let Some(declared) = selected.spec.declared_zone.as_ref() {
                let host = context.board.expressions(context.world);
                let declared_targets = ordered_target_bindings(&selected.spec, chosen);
                let zone = destination.ok_or(SpellError::WrongTargetShape)?;
                let mut expected =
                    declared.choose(context.world, &host, &declared_targets, zone.destination());
                if let Some(next) = declared.next_role() {
                    let other = zone
                        .second_destination()
                        .and_then(|z| next.choose(context.world, &host, &declared_targets, z))
                        .ok_or(SpellError::StaleDeclaration)?;
                    expected = expected.and_then(|first| first.followed_by(other));
                }
                if expected != Some(zone) {
                    return Err(SpellError::StaleDeclaration);
                }
            }
        }
        let all: Vec<_> = groups
            .clone()
            .flat_map(|(group, _)| group.iter().copied())
            .collect();
        let quote = OrderedCost {
            spells: self,
            world: context.world,
            runes: context.rune_rules,
            actor: option.actor,
            base: &cost,
            spending: SpendContext::from_priority(SpendPurpose::Spell, priority),
        };
        let prices = self.strike_prices(context, (priority.active(), option), &roles, &cost)?;
        let price = prices.combined(all.iter().copied());
        let mut costs = prices.rebates.payment(
            price.mask,
            0,
            price.tax,
            option.source,
            Some(context.board.target_discount(option.source)),
            |cost| quote.plan_for_base(context.pools, cost, price.tax),
        )?;
        if let Some(fee) = declaration.optional_fee {
            // A target-based rebate can cover part or all of the elected Power cost.
            // Record the election even when the combined payment uses no Power for it.
            let price = RepeatQuote {
                power: fee
                    .price
                    .power
                    .min(prices.rebates.price(price.mask).power.printed().0),
                ..fee.price
            };
            let has_deflect = costs.stages.last().is_some_and(|stage| {
                matches!(
                    stage.as_slice(),
                    [Payment::Component {
                        id: ORDERED_DEFLECT_COMPONENT,
                        ..
                    }]
                )
            });
            let deflect = has_deflect.then(|| costs.stages.pop()).flatten();
            mark_repeat_payment(
                &mut costs,
                fee.component,
                price,
                context.rune_rules,
                &self.legends,
            )?;
            if let Some(deflect) = deflect {
                costs.stages.push(deflect);
            }
        }
        let targets = |chosen: &[StrikePick]| -> Vec<Vec<EntityRef>> {
            if roles.group_caps.is_some() {
                vec![
                    vec![chosen[0].object],
                    chosen[1..].iter().map(|pick| pick.object).collect(),
                ]
            } else {
                chosen
                    .iter()
                    .map(|pick| (!pick.skipped).then_some(pick.object).into_iter().collect())
                    .collect()
            }
        };
        let mut groups = groups;
        let (first, destination) = groups.next().ok_or(SpellError::WrongTargetShape)?;
        let mut plan = self.prepare_selected(
            context,
            priority,
            SpellChoice {
                actor: option.actor,
                source: option.source,
                targets: &targets(first),
                chain_target: None,
            },
            super::object_cost::AdditionalChoice::Ordered(costs),
            selected,
        )?;
        plan.declared_zone = destination;
        for (group, destination) in groups {
            if let Some(zone) = destination {
                plan.extra_zones.push(ExecutionZone::Declared(zone));
            }
            plan.request
                .targets
                .extend(
                    plan.spec
                        .targets
                        .iter()
                        .zip(targets(group))
                        .map(|(role, objects)| TargetSelection {
                            spec: role.into(),
                            objects,
                        }),
                );
        }
        Ok(plan)
    }

    fn strike_prices<'a>(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        (active, option): (SeatId, SpellOption),
        roles: &StrikeRoles<'_>,
        cost: &'a BoxCost,
    ) -> Result<StrikePrices<'a>, SpellError> {
        let host = context.board.expressions(context.world);
        let rebates =
            self.targeted_costs(context, &host, (option.actor, active, option.source), cost)?;
        let candidates = if rebates.is_active() {
            roles
                .roles
                .iter()
                .flat_map(|role| role.candidates.iter())
                .map(|pick| {
                    (
                        pick.object,
                        self.rebate_mask(&host, option.actor, &rebates, [pick.object]),
                    )
                })
                .collect()
        } else {
            BTreeMap::new()
        };
        Ok(StrikePrices {
            source: option.source,
            rebates,
            candidates,
        })
    }

    fn recheck_strikes(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        option: SpellOption,
        concealed: Option<ConcealedRecord>,
    ) -> Result<(StrikeRoles<'p>, BoxCost, SelectedSpell<'p>), SpellError> {
        let selected = if let Some(record) = concealed {
            if record.actor != option.actor || record.source != option.source {
                return Err(SpellError::StaleDeclaration);
            }
            self.select_concealed(context, priority, record)?
        } else {
            self.select_spell(context, priority, option.actor, option.source)?
        };
        if !has_ordered_targets(&selected.spec)
            || selected.timing != option.timing
            || selected.origin != option.origin
        {
            return Err(SpellError::StaleDeclaration);
        }
        let spec = &selected.spec;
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
        let cost = self.box_cost(context, &eval, spec.card, selected.cost_override())?;
        self.check_payment_source(context, &eval, &cost, true)?;
        if cost.energy != option.energy || power_amount(&cost.power) != option.power {
            return Err(SpellError::StaleDeclaration);
        }
        Ok((
            self.strike_roles(context, spec, &eval, option.origin)?,
            cost,
            selected,
        ))
    }

    fn strike_roles(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        spec: &PlaySpecRef<'p>,
        eval: &EvalContext<'_, '_, impl ExprHost>,
        origin: SpellOrigin,
    ) -> Result<StrikeRoles<'p>, SpellError> {
        let mut roles = Vec::with_capacity(spec.targets.len());
        if three_required_roles(spec) {
            // Do not form a cross product of independently legal candidates.
            // A role can reference any earlier binding, including an attachment
            // whose host was selected before the intervening damage target.
            let options = |prefix: &[StrikePick]| -> Result<Vec<StrikePick>, SpellError> {
                let bound = ordered_target_bindings(spec, prefix);
                let ctx = EvalContext {
                    targets: &bound,
                    ..*eval
                };
                self.matching_targets(context.world, &ctx, &spec.targets[prefix.len()], None)?
                    .into_iter()
                    .map(|object| self.strike_pick(context, &ctx, object, false))
                    .collect()
            };
            let mut triples = Vec::new();
            for first in options(&[])? {
                for second in options(&[first])? {
                    for third in options(&[first, second])? {
                        triples.push([first, second, third]);
                    }
                }
            }
            if triples.is_empty() {
                return Err(SpellError::WrongTargetShape);
            }
            for (i, rule) in spec.targets.iter().enumerate() {
                let mut seen = std::collections::BTreeSet::new();
                let candidates = triples
                    .iter()
                    .map(|path| path[i])
                    .filter(|pick| seen.insert(pick.object))
                    .collect::<Vec<_>>();
                if candidates.len() > usize::from(u16::MAX) {
                    return Err(SpellError::WrongTargetShape);
                }
                roles.push(StrikeRole {
                    name: rule.bind.value,
                    candidates,
                });
            }
            return Ok(StrikeRoles {
                roles,
                triples,
                distinct_pair: false,
                same_controller: false,
                same_location: false,
                distinct_locations: false,
                group_caps: None,
            });
        }
        let distinct_locations = spec
            .ordered_pair
            .is_some_and(|pair| pair.distinct_locations);
        for rule in &spec.targets {
            // The first role of a concealed cross-location pair stays at its locked site.
            let site = match origin {
                SpellOrigin::Concealed { site, .. } if distinct_locations && roles.is_empty() => {
                    Some(site)
                }
                _ => None,
            };
            let mut candidates = self
                .matching_targets(context.world, eval, rule, site)?
                .into_iter()
                .map(|object| {
                    self.strike_pick(
                        context,
                        eval,
                        object,
                        distinct_locations
                            || spec.ordered_pair.is_some_and(|pair| pair.same_location),
                    )
                })
                .collect::<Result<Vec<_>, _>>()?;
            let required = !candidates.is_empty()
                && spec
                    .declared_zone
                    .as_ref()
                    .and_then(|zone| zone.required_if_available)
                    == Some(rule.bind);
            if rule.count == [0, 1]
                && !required
                && (spec.declared_zone.is_some() || spec.ordered_pair.is_some())
            {
                candidates.push(StrikePick {
                    controller: None,
                    object: eval.source,
                    deflect: 0,
                    waives: false,
                    location: None,
                    skipped: true,
                });
            }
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
        let group_caps = if let Some(group) = count_group(spec) {
            let limit = spec.targets[1].count[1];
            let caps: BTreeMap<_, _> = roles[0]
                .candidates
                .iter()
                .filter_map(|pick| {
                    let amount = eval.host.derived_stat(pick.object, group.stat.id)?;
                    let max = u16::try_from(amount)
                        .unwrap_or(if amount > 0 { u16::MAX } else { 0 })
                        .min(limit);
                    (max > 0).then_some((pick.object, max))
                })
                .collect();
            roles[0]
                .candidates
                .retain(|pick| caps.contains_key(&pick.object));
            if caps.is_empty() {
                return Err(SpellError::WrongTargetShape);
            }
            Some(caps)
        } else {
            None
        };
        Ok(StrikeRoles {
            roles,
            triples: Vec::new(),
            distinct_pair: spec.ordered_pair.is_some(),
            same_controller: spec.ordered_pair.is_some_and(|pair| pair.same_controller),
            same_location: spec.ordered_pair.is_some_and(|pair| pair.same_location),
            distinct_locations,
            group_caps,
        })
    }

    fn strike_pick(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        eval: &EvalContext<'_, '_, impl ExprHost>,
        object: EntityRef,
        locate: bool,
    ) -> Result<StrikePick, SpellError> {
        let (deflect, waives) = self.target_deflect(context, eval, object)?;
        Ok(StrikePick {
            controller: eval.host.controller(object),
            object,
            deflect,
            waives,
            skipped: false,
            location: if locate {
                eval.host.entity_zone(object)
            } else {
                None
            },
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
        let waives = context.board.waives_ordered_deflect(world, object)
            || context
                .board
                .waives_source_deflect(world, eval.actor, eval.source);
        if !enemy || waives {
            return Ok((0, waives));
        }
        let keyword = u32::from(self.deflect_keyword);
        let deflect = if let Some(value) =
            context
                .board
                .effective_deflect_with_pools(world, context.pools, object, keyword)
        {
            value
        } else {
            let active = eval
                .host
                .has_keyword(object, keyword)
                .unwrap_or_else(|| state.keywords.contains(self.deflect_keyword));
            if active {
                let card = self
                    .pack
                    .cards
                    .get(state.definition.0 as usize)
                    .ok_or(SpellError::InvalidSource)?;
                printed_deflect(self.pack, card)
                    .ok_or(SpellError::NeedsRule(SpellGapReason::TargetTax))?
            } else {
                0
            }
        };
        Ok((deflect, false))
    }
}

fn ordered_target_bindings(spec: &PlaySpecRef<'_>, chosen: &[StrikePick]) -> TargetBindings {
    spec.targets
        .iter()
        .zip(chosen)
        .map(|(rule, pick)| {
            (
                rule.bind.index,
                (!pick.skipped).then_some(pick.object).into_iter().collect(),
            )
        })
        .collect()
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
    pub(super) fn can_pay(&self, pools: &ResourcePools, tax: u32) -> bool {
        self.can_pay_for_base(pools, self.base, tax)
    }

    pub(super) fn can_pay_for_base(&self, pools: &ResourcePools, base: &BoxCost, tax: u32) -> bool {
        let effective_tax = tax.saturating_sub(base.power.deflect_credit());
        if effective_tax == 0 {
            self.spells.legends.can_afford_box_for(
                self.runes,
                self.world,
                pools,
                self.actor,
                base,
                self.spending,
            )
        } else if !self
            .spells
            .legends
            .has_any_restricted_credit(pools, self.actor)
        {
            crate::resources::RuneSummary::read(self.runes, self.world, pools, self.actor)
                .can_afford_with_tax(base, tax)
        } else {
            self.plan_for_base(pools, base, tax).is_some()
        }
    }

    pub(super) fn can_pay_with_summary(
        &self,
        pools: &ResourcePools,
        summary: Option<&crate::resources::RuneSummary>,
        base: &BoxCost,
        tax: u32,
    ) -> bool {
        if let Some(summary) = summary {
            return summary.can_afford_with_tax(base, tax);
        }
        self.can_pay_for_base(pools, base, tax)
    }

    pub(super) fn plan(&self, pools: &ResourcePools, tax: u32) -> Option<CostBundle> {
        self.plan_for_base(pools, self.base, tax)
    }

    fn plan_for_base(&self, pools: &ResourcePools, base: &BoxCost, tax: u32) -> Option<CostBundle> {
        let tax = tax.saturating_sub(base.power.deflect_credit());
        let mut base = self.spells.legends.quote_box(
            self.runes,
            self.world,
            pools,
            self.actor,
            base,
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
        if tax != 0 && self.runes.payment_version() == crate::resources::PaymentVersion::Auto {
            result = self.runes.auto_flex(self.world, actor, &reserved, tax)?;
            tax = 0;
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
    let payload = CardPayload::new(pack, card);
    let entry = payload
        .field_opt(payload.root(), "keywords")?
        .list_items()
        .ok()?
        .find_map(|entry| {
            let keyword = entry.as_object()?;
            (payload.field_opt(keyword, "name")?.as_str()? == "Deflect").then_some(keyword)
        })?;
    payload
        .field_opt(entry, "occurrences")?
        .list_items()
        .ok()?
        .try_fold(0u16, |total, entry| {
            let occurrence = entry.as_object()?;
            let parameters = payload.field_opt(occurrence, "parameters")?;
            let quantity = if parameters.is_null() {
                1
            } else {
                let arguments = parameters.as_object()?;
                if payload.field_opt(arguments, "kind")?.as_str()? != "amount" {
                    return None;
                }
                payload.field_opt(arguments, "value")?.as_u16()?
            };
            total.checked_add(quantity)
        })
}
