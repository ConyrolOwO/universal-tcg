//! PlaySpec and resumable VM host for Items and Supporters.

use std::num::NonZeroU16;

use tcg_core::{
    Incarnation,
    play::{
        CostBundle, Delivery, Payment, PaymentContext, PlayGrant, PlayPolicy, PlayRequest,
        ResourcePools, TargetSelection, TargetSpec, play,
    },
};
use tcg_ir::{
    RuleProgram,
    eval::{EvalContext, ExprHost},
    play_spec::{CostOverrideRef, ObjectCostActionRef, PaymentRef, TimingRef, read_play_spec},
    vm::{
        AttachmentEligibility, Audience, ChoiceAnswer, ChoiceKind, HostStep, Origin, OutcomeStatus,
        Placement, Progress, SelectionVisibility, VmHost, VmIntent, VmOutcome,
    },
};
use tcg_pack::{ArchivedSlotKind, game_pack::ArchivedSlotStatus};

use super::*;
use crate::RandomAction;
mod questions;
use questions::Question;

#[cfg(test)]
mod tests;

const DISCARD: u16 = 1;

#[derive(Clone, Copy, Default)]
pub(super) struct TrainerEffects {
    pub(super) no_attack: u16,
    pub(super) guard: u16,
    pub(super) bonus: Option<(u16, u16)>,
    pub(super) discard_end: u16,
    pub(super) tera_prize: u16,
    switched: bool,
    other_heads: Option<u16>,
    question: Option<Question>,
    blocked: u128,
    copied: Option<EntityId>,
}

const ZONES: [(ZoneKind, &str); 9] = [
    (ZoneKind::Deck, "deck"),
    (ZoneKind::Hand, "hand"),
    (ZoneKind::Active, "active"),
    (ZoneKind::Bench, "bench"),
    (ZoneKind::Prize, "prize"),
    (ZoneKind::Discard, "discard"),
    (ZoneKind::Attached, "attached"),
    (ZoneKind::Resolving, "resolving"),
    (ZoneKind::Stadium, "stadium"),
];

#[derive(Clone, Copy)]
pub(super) struct ZoneSymbols {
    zones: [u32; ZONES.len()],
    damage: u32,
    energy: Option<u32>,
    evolution: Option<u32>,
    direct_evolution: Option<u32>,
    status: Option<u32>,
    turn: Option<u32>,
    heads: Option<u32>,
    bench_limit: Option<u32>,
    tool: Option<u32>,
    from_bottom: Option<u32>,
    inspected: Option<u32>,
    exchange: Option<u32>,
}

impl ZoneSymbols {
    pub(super) fn from_archive(pack: &ArchivedGamePack) -> Result<Self, DuelError> {
        let lookup = |dimension: &str, label: &str| {
            pack.schema.symbols.iter().find_map(|symbol| {
                let kind = pack.strings.get(symbol.kind.to_native() as usize)?;
                let name = pack.strings.get(symbol.name.to_native() as usize)?;
                (kind.as_str() == dimension && name.as_str() == label)
                    .then(|| symbol.id.to_native())
            })
        };
        let mut zones = [0; ZONES.len()];
        for (kind, name) in ZONES {
            zones[kind as usize] = match lookup("zone", name) {
                Some(symbol) => symbol,
                None if kind == ZoneKind::Stadium => u32::MAX,
                None => return Err(DuelError::IncorrectPack),
            };
        }
        Ok(Self {
            zones,
            damage: lookup("counter", "damage").ok_or(DuelError::IncorrectPack)?,
            // The frozen replay pack predates the Standard action vocabulary.
            energy: lookup("relation", "energy"),
            evolution: lookup("relation", "evolution"),
            direct_evolution: lookup("relation", "direct_evolution"),
            status: lookup("counter", "status"),
            turn: lookup("metric", "turn"),
            heads: lookup("metric", "heads"),
            bench_limit: lookup("metric", "bench_limit"),
            tool: lookup("relation", "tool"),
            from_bottom: lookup("counter", "from_bottom"),
            inspected: lookup("counter", "inspected"),
            exchange: lookup("relation", "exchange"),
        })
    }
}

#[derive(Clone, Copy)]
pub(super) struct ItemProgram<'p> {
    pub(super) card: CardDefId,
    effect: u32,
    program: RuleProgram<'p>,
    timing: u16,
    condition: u32,
    cost: Option<DiscardCost>,
    flips: u8,
    first_turn: bool,
    after_knockout: bool,
    rocket_knockout: bool,
    return_attachments: bool,
    second_turn_only: bool,
    end_turn: bool,
}

#[derive(Clone, Copy)]
struct DiscardCost {
    candidates: u32,
    count: [u16; 2],
    bind: bool,
}

impl<'p> ItemProgram<'p> {
    pub(super) fn load(pack: &'p ArchivedGamePack, card: CardDefId) -> Result<Self, DuelError> {
        let invalid = || DuelError::InvalidCard(card);
        let spec = read_play_spec(pack, card)
            .map_err(|_| invalid())?
            .ok_or_else(invalid)?;
        let route = spec.default.as_ref().ok_or_else(invalid)?;
        let [zone] = route.origin_zones.as_slice() else {
            return Err(invalid());
        };
        let TimingRef::Named(timing) = route.timing else {
            return Err(invalid());
        };
        if zone.name != "hand"
            || timing.name != "own_main"
            || !matches!(route.cost_override, CostOverrideRef::Base)
            || route.target_filter.is_some()
            || route.exit_replacement.is_some()
            || !spec.targets.is_empty()
            || !spec.repeat_costs.is_empty()
            || spec.modes.is_some()
            || !spec.alt_routes.is_empty()
        {
            return Err(invalid());
        }
        let cost = if let Some(cost) = &spec.additional_cost {
            let [stage] = cost.stages.as_slice() else {
                return Err(invalid());
            };
            let [
                PaymentRef::Object {
                    action: ObjectCostActionRef::Discard,
                    candidates,
                    count,
                    bind,
                },
            ] = stage.payments.as_slice()
            else {
                return Err(invalid());
            };
            if count[0] == 0 || count[0] != count[1] {
                return Err(invalid());
            }
            Some(DiscardCost {
                candidates: candidates.index,
                count: *count,
                bind: bind.is_some(),
            })
        } else {
            None
        };
        let slots = &spec.card_definition().slots;
        let start = slots.start.to_native();
        let end = start
            .checked_add(slots.len.to_native())
            .ok_or_else(invalid)?;
        let mut effects = (start..end).filter(|&index| {
            pack.bytecode.slots.get(index as usize).is_some_and(|slot| {
                matches!(slot.status, ArchivedSlotStatus::Executable)
                    && matches!(slot.kind, ArchivedSlotKind::Effect)
            })
        });
        let effect = effects.next().ok_or_else(invalid)?;
        if effects.next().is_some() {
            return Err(invalid());
        }
        // Validate the archived frame before a payment can take effect.
        Vm::new(
            pack,
            card,
            effect,
            Origin {
                actor: A,
                source: EntityRef {
                    entity: EntityId(0),
                    incarnation: Incarnation(0),
                },
                chain_item: None,
            },
            Default::default(),
            Vec::new(),
        )?;
        Ok(Self {
            card,
            effect,
            program: spec.program(),
            timing: u16::try_from(timing.id).map_err(|_| invalid())?,
            condition: route.condition.ok_or_else(invalid)?.index,
            cost,
            flips: if crate::pool::has_subtype(pack, spec.card_definition(), "FlipTwice") {
                2
            } else {
                u8::from(crate::pool::has_subtype(
                    pack,
                    spec.card_definition(),
                    "FlipOnce",
                ))
            },
            first_turn: crate::pool::has_subtype(pack, spec.card_definition(), "FirstTurn"),
            after_knockout: crate::pool::has_subtype(pack, spec.card_definition(), "AfterKnockout"),
            rocket_knockout: crate::pool::has_subtype(
                pack,
                spec.card_definition(),
                "RocketKnockout",
            ),
            return_attachments: crate::pool::has_subtype(
                pack,
                spec.card_definition(),
                "ReturnAttachments",
            ),
            second_turn_only: crate::pool::has_subtype(
                pack,
                spec.card_definition(),
                "SecondTurnOnly",
            ),
            end_turn: crate::pool::has_subtype(pack, spec.card_definition(), "EndTurn"),
        })
    }
}

/// Read-only state shared by the pre-payment policy and the resolving VM.
/// WorldState is supplied separately by the core payment transaction.
#[derive(Clone, Copy)]
struct TrainerState<'a> {
    known: &'a [SeatMask; CARDS],
    damage: &'a [u16; CARDS],
    energy: &'a [EnergyEdge; CARDS],
    tools: &'a [Option<EntityId>; CARDS],
    extra_tools: &'a [[Option<EntityId>; 3]; CARDS],
    blocked: u128,
    virtual_source: Option<(EntityId, SeatId)>,
    evolution: &'a evolution::EvolutionState,
    conditions: &'a [crate::combat::Condition; CARDS],
    turn: u16,
    bench_limit: [usize; 2],
    rules: &'a BTreeMap<CardDefId, CardRules<'a>>,
    pool: &'a ReproductionPool<'a>,
}

struct View<'a> {
    pack: &'a ArchivedGamePack,
    world: &'a WorldState,
    state: TrainerState<'a>,
    zones: Zones,
    symbols: ZoneSymbols,
}

impl View<'_> {
    fn can_reclaim(&self, id: EntityId) -> bool {
        if self.state.blocked & (1 << entity_index(id)) != 0 {
            return false;
        }
        let Some(loc) = self.world.locate(id) else {
            return false;
        };
        if !SEATS
            .into_iter()
            .any(|seat| self.zones.get(seat, ZoneKind::Discard) == Some(loc.zone))
        {
            return true;
        }
        self.world.entity(id).is_some_and(|e| {
            !crate::pool::has_subtype(
                self.pack,
                &self.pack.cards[e.definition.0 as usize],
                "LockedDiscard",
            )
        })
    }
}

impl ExprHost for View<'_> {
    fn entities(&self) -> Vec<EntityRef> {
        self.world
            .entities()
            .filter(|(id, _)| self.can_reclaim(*id))
            .filter_map(|(id, _)| self.world.bind_entity(id))
            .collect()
    }

    fn entity_zone(&self, entity: EntityRef) -> Option<ZoneId> {
        self.world.resolve_entity(entity)?;
        if let Some((card, seat)) = self.state.virtual_source
            && entity.entity == card
        {
            return self.zones.get(seat, ZoneKind::Hand);
        }
        Some(self.world.locate(entity.entity)?.zone)
    }

    fn zone(&self, kind: u32, owner: Option<SeatId>) -> Option<ZoneId> {
        let &(zone, _) = ZONES
            .iter()
            .find(|(zone, _)| self.symbols.zones[*zone as usize] == kind)?;
        self.zones.get(owner?, zone)
    }

    fn zone_members(&self, zone: ZoneId) -> Option<Vec<EntityRef>> {
        let mut cards: Vec<_> = self
            .world
            .members(zone)?
            .iter()
            .filter(|&&id| self.can_reclaim(id))
            .map(|&id| self.world.bind_entity(id))
            .collect::<Option<_>>()?;
        if let Some((card, seat)) = self.state.virtual_source
            && Some(zone) == self.zones.get(seat, ZoneKind::Hand)
        {
            cards.push(self.world.bind_entity(card)?);
        }
        Some(cards)
    }

    fn opponent(&self, player: SeatId) -> Option<SeatId> {
        SEATS.contains(&player).then(|| opponent(player))
    }

    fn card_definition(&self, entity: EntityRef) -> Option<CardDefId> {
        Some(self.world.resolve_entity(entity)?.definition)
    }

    fn counter(&self, entity: EntityRef, counter: u32) -> Option<i32> {
        self.world.resolve_entity(entity)?;
        let index = entity_index(entity.entity);
        if Some(counter) == self.symbols.inspected {
            return Some(i32::from(self.state.known[index] != SeatMask::EMPTY));
        }
        if Some(counter) == self.symbols.status {
            return Some(i32::from(self.state.conditions[index].flags));
        }
        if Some(counter) == self.symbols.from_bottom {
            let loc = self.world.locate(entity.entity)?;
            return Some(self.world.members(loc.zone)?.len() as i32 - i32::from(loc.slot));
        }
        (counter == self.symbols.damage).then(|| i32::from(self.state.damage[index]))
    }

    fn player_metric(&self, player: SeatId, metric: u32) -> Option<i32> {
        if Some(metric) == self.symbols.bench_limit {
            return Some(self.state.bench_limit[index(player)] as i32);
        }
        (Some(metric) == self.symbols.turn).then_some(i32::from(self.state.turn))
    }

    fn related(&self, relation: u32, from: EntityRef, to: EntityRef) -> Option<bool> {
        let candidate = self.card_definition(from)?;
        let host = self.card_definition(to)?;
        if Some(relation) == self.symbols.energy {
            return Some(self.state.energy[entity_index(from.entity)].host() == Some(to.entity));
        }
        if Some(relation) == self.symbols.tool {
            let host = entity_index(to.entity);
            return Some(
                self.state.tools[host] == Some(from.entity)
                    || self.state.extra_tools[host].contains(&Some(from.entity)),
            );
        }
        if Some(relation) == self.symbols.direct_evolution {
            return Some(
                matches!(self.state.rules.get(&candidate)?, CardRules::Pokemon(rule)
                if rule.ability_name.is_none() && rule.evolves_from.is_some_and(|name| self.state.pool.name(host)==Some(name))),
            );
        }
        if Some(relation) == self.symbols.evolution {
            let CardRules::Pokemon(rule) = self.state.rules.get(&candidate)? else {
                return Some(false);
            };
            return Some(
                (self.state.pool.is_basic_pokemon(host)
                    || matches!(self.state.rules.get(&host), Some(CardRules::Fossil(_))))
                    && rule
                        .evolves_from_basic
                        .is_some_and(|name| self.state.pool.name(host) == Some(name))
                    && self.state.evolution.ready(to.entity, self.state.turn),
            );
        }
        None
    }

    fn has_card_type(&self, entity: EntityRef, kind: u32) -> Option<bool> {
        let id = self.world.resolve_entity(entity)?.definition;
        let card = self.pack.cards.get(id.0 as usize)?;
        Some(
            card.card_type_mask
                .get(kind as usize / 64)
                .is_some_and(|word| word.to_native() & (1 << (kind % 64)) != 0),
        )
    }
}

#[derive(Clone, Copy)]
struct Policy<'a> {
    pack: &'a ArchivedGamePack,
    item: ItemProgram<'a>,
    state: TrainerState<'a>,
    zones: Zones,
    symbols: ZoneSymbols,
}

impl Policy<'_> {
    fn eval<T>(
        self,
        world: &WorldState,
        actor: SeatId,
        source: EntityRef,
        read: impl FnOnce(&EvalContext<'_, '_, View<'_>>) -> T,
    ) -> T {
        let host = View {
            pack: self.pack,
            world,
            state: self.state,
            zones: self.zones,
            symbols: self.symbols,
        };
        read(&EvalContext {
            program: self.item.program,
            pack: self.pack,
            host: &host,
            registers: &Default::default(),
            inputs: &Default::default(),
            targets: &Default::default(),
            actor,
            source,
        })
    }
}

impl PlayPolicy for Policy<'_> {
    fn timing_allows(
        &self,
        world: &WorldState,
        seat: SeatId,
        source: EntityRef,
        timing: u16,
    ) -> bool {
        timing == self.item.timing
            && self.eval(world, seat, source, |ctx| ctx.bool(self.item.condition)) == Ok(true)
    }

    fn modes_allow(&self, _: &WorldState, _: SeatId, _: EntityRef, modes: &[u16]) -> bool {
        modes.is_empty()
    }

    fn matches_target(
        &self,
        world: &WorldState,
        seat: SeatId,
        source: EntityRef,
        filter: u32,
        candidate: EntityRef,
    ) -> bool {
        self.eval(world, seat, source, |ctx| ctx.filter(filter, candidate)) == Ok(true)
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
        payment: &mut PaymentContext<'_>,
        seat: SeatId,
        action: u16,
        choices: &[EntityRef],
    ) -> Result<(), PlayError> {
        if action != DISCARD
            || self
                .item
                .cost
                .is_none_or(|cost| usize::from(cost.count[0]) != choices.len())
        {
            return Err(PlayError::UnsupportedPayment(action));
        }
        let discard = self
            .zones
            .get(seat, ZoneKind::Discard)
            .ok_or(PlayError::Origin)?;
        for &card in choices {
            payment.move_to_end(card, discard)?;
        }
        Ok(())
    }
}

impl<'p, R: SetupRandom> Duel<'p, R> {
    fn item_program(&self, id: EntityId) -> Result<ItemProgram<'p>, DuelError> {
        let definition = self.definition(id)?;
        self.item_programs
            .get(&definition)
            .copied()
            .ok_or(DuelError::InvalidCard(definition))
    }

    pub(super) fn item_requires_payment(&self, id: EntityId) -> Result<bool, DuelError> {
        Ok(self.item_program(id)?.cost.is_some())
    }

    fn item_policy(&self, id: EntityId) -> Result<Policy<'_>, DuelError> {
        let item = self.item_program(id)?;
        let mut state = self.trainer_state();
        state.blocked = self.trainer_guards(item.card, false);
        Ok(Policy {
            pack: self.pack,
            item,
            state,
            zones: self.zones,
            symbols: self.zone_symbols,
        })
    }

    fn trainer_state(&self) -> TrainerState<'_> {
        TrainerState {
            known: &self.known,
            damage: &self.damage,
            energy: &self.energy,
            tools: &self.tools,
            extra_tools: &self.extra_tools,
            blocked: self.turn.trainer.blocked,
            virtual_source: None,
            evolution: &self.evolution,
            conditions: &self.combat.conditions,
            turn: self.turn.number,
            bench_limit: SEATS.map(|seat| self.bench_limit(seat)),
            rules: &self.rules,
            pool: &self.pool,
        }
    }

    fn lookup(&self) -> View<'_> {
        View {
            pack: self.pack,
            world: &self.world,
            state: self.trainer_state(),
            zones: self.zones,
            symbols: self.zone_symbols,
        }
    }

    pub(super) fn legal_item(&self, actor: SeatId, id: EntityId) -> bool {
        let Ok(policy) = self.item_policy(id) else {
            return false;
        };
        if policy.item.second_turn_only && self.turn.number != 2 {
            return false;
        }
        if self.trainer_tag(policy.item.card, "InspectSwap")
            && !self
                .members(opponent(actor), ZoneKind::Prize)
                .iter()
                .any(|&id| self.known[entity_index(id)] != ALL)
        {
            return false;
        }
        if policy.item.after_knockout || policy.item.rocket_knockout {
            let last = if policy.item.rocket_knockout {
                self.turn.last_rocket_knockout[index(actor)]
            } else {
                self.turn.last_knockout[index(actor)]
            };
            if last == 0 || self.turn.number.checked_sub(1) != Some(last) {
                return false;
            }
        }
        if self.combat.item_lock == self.turn.number
            && matches!(
                self.card_rule(id),
                Ok(CardRules::Item | CardRules::Fossil(_))
            )
        {
            return false;
        }
        if matches!(
            self.card_rule(id),
            Ok(CardRules::Item | CardRules::Fossil(_))
        ) && self
            .active(opponent(actor))
            .and_then(|id| self.pokemon(id))
            .is_ok_and(|p| p.ability == abilities::Ability::ItemLock)
        {
            return false;
        }
        if matches!(self.card_rule(id), Ok(CardRules::Supporter))
            && (self.turn.supported
                || self.combat.history.no_support == self.turn.number
                || (self.turn.number == 1 && !policy.item.first_turn))
        {
            return false;
        }
        let Some(source) = self.world.bind_entity(id) else {
            return false;
        };
        policy.timing_allows(&self.world, actor, source, policy.item.timing)
            && policy.item.cost.is_none_or(|cost| {
                self.item_payment_options(actor, source, policy, cost).len()
                    >= usize::from(cost.count[0])
            })
    }

    fn item_payment_options(
        &self,
        seat: SeatId,
        source: EntityRef,
        policy: Policy<'_>,
        cost: DiscardCost,
    ) -> Vec<Decision> {
        self.members(seat, ZoneKind::Hand)
            .iter()
            .filter_map(|&card| self.world.bind_entity(card))
            .filter(|&reference| {
                reference != source
                    && policy.matches_target(&self.world, seat, source, cost.candidates, reference)
            })
            .map(Decision::ItemPayment)
            .collect()
    }

    pub(super) fn open_item_cost(
        &mut self,
        seat: SeatId,
        source: EntityRef,
    ) -> Result<(), DuelError> {
        let policy = self.item_policy(source.entity)?;
        let cost = policy.item.cost.ok_or(DuelError::IncorrectPack)?;
        let choices = self.item_payment_options(seat, source, policy, cost);
        let [min, max] = cost.count;
        if choices.len() < usize::from(min) {
            return Err(DuelError::InvalidChoice);
        }
        self.offer(
            seat,
            DuelWindow::ItemCost,
            ChoiceSchema::Set { min, max },
            choices,
        )
    }

    pub(super) fn pay_item(
        &mut self,
        seat: SeatId,
        source: EntityRef,
        decisions: &[Decision],
    ) -> Result<(), DuelError> {
        if !self.legal_item(seat, source.entity) {
            return Err(DuelError::InvalidChoice);
        }
        let supporter = matches!(self.card_rule(source.entity)?, CardRules::Supporter);
        let item = self.item_program(source.entity)?;
        let policy = Policy {
            pack: self.pack,
            item,
            state: TrainerState {
                known: &self.known,
                damage: &self.damage,
                energy: &self.energy,
                tools: &self.tools,
                extra_tools: &self.extra_tools,
                blocked: self.trainer_guards(item.card, false),
                virtual_source: None,
                evolution: &self.evolution,
                conditions: &self.combat.conditions,
                turn: self.turn.number,
                bench_limit: SEATS.map(|seat| self.bench_limit(seat)),
                rules: &self.rules,
                pool: &self.pool,
            },
            zones: self.zones,
            symbols: self.zone_symbols,
        };
        let objects = decisions
            .iter()
            .map(|decision| match *decision {
                Decision::ItemPayment(reference) => Ok(reference),
                _ => Err(DuelError::InvalidChoice),
            })
            .collect::<Result<Vec<_>, _>>()?;
        let paid_cards = objects
            .iter()
            .map(|reference| self.definition(reference.entity))
            .collect::<Result<Vec<_>, _>>()?;
        let discard_count = paid_cards.len() as u16;
        let resolving = self
            .zones
            .get(seat, ZoneKind::Resolving)
            .ok_or(DuelError::InvalidWorld)?;
        if !self.members(seat, ZoneKind::Resolving).is_empty()
            || self.definition(source.entity)? != item.card
        {
            return Err(DuelError::InvalidWorld);
        }
        // The play lane advances the resolving object's incarnation. Allocate
        // the VM before any public movement or payment is committed.
        let advanced = |reference: EntityRef| -> Result<EntityRef, DuelError> {
            Ok(EntityRef {
                entity: reference.entity,
                incarnation: Incarnation(
                    reference
                        .incarnation
                        .0
                        .checked_add(1)
                        .ok_or(DuelError::CounterExhausted)?,
                ),
            })
        };
        let next = advanced(source)?;
        let origin = Origin {
            actor: seat,
            source: next,
            chain_item: None,
        };
        let vm = if item.cost.is_some_and(|cost| cost.bind) {
            // Bound payments are compared with post-payment discard references.
            let paid = objects
                .iter()
                .copied()
                .map(advanced)
                .collect::<Result<Vec<_>, _>>()?;
            Vm::new_with_object_payment(
                self.pack,
                item.card,
                item.effect,
                origin,
                Default::default(),
                paid,
            )?
        } else {
            Vm::new(
                self.pack,
                item.card,
                item.effect,
                origin,
                Default::default(),
                Vec::new(),
            )?
        };
        let request = PlayRequest {
            actor: seat,
            source,
            grant: PlayGrant {
                origin_kinds: vec![ZoneKind::Hand as u8],
                timing: policy.item.timing,
                delivery: Delivery::Immediate {
                    zone: Some(resolving),
                },
            },
            modes: Vec::new(),
            targets: Vec::new(),
            costs: if let Some(cost) = item.cost {
                CostBundle {
                    stages: vec![vec![Payment::Objects {
                        action: DISCARD,
                        selection: TargetSelection {
                            spec: TargetSpec {
                                count: cost.count,
                                filter: cost.candidates,
                                group_constraint: None,
                            },
                            objects,
                        },
                    }]],
                }
            } else {
                if !objects.is_empty() {
                    return Err(DuelError::InvalidChoice);
                }
                CostBundle::default()
            },
        };
        let paid = play(
            &mut self.world,
            &mut ResourcePools::default(),
            &policy,
            &request,
        )?;
        debug_assert_eq!(paid.source, next);
        self.turn.trainer.blocked = policy.state.blocked;
        self.turn.supported |= supporter;
        if supporter {
            self.combat.history.supporter = Some((self.turn.number, item.card));
        }
        self.turn.rocket_supporter |= supporter && self.trainer_tag(item.card, "火箭队");
        self.turn.trainer.switched = false;
        self.turn.trainer.other_heads = None;
        self.turn.trainer_heads = None;
        if discard_count != 0 {
            self.emit(DuelEvent::ZoneMoved {
                seat,
                from: ZoneKind::Hand,
                to: ZoneKind::Discard,
                count: discard_count,
                cards: paid_cards,
            });
        }
        self.emit(DuelEvent::ZoneMoved {
            seat,
            from: ZoneKind::Hand,
            to: ZoneKind::Resolving,
            count: 1,
            cards: vec![item.card],
        });
        for decision in decisions {
            if let Decision::ItemPayment(reference) = decision {
                self.known[entity_index(reference.entity)] = SeatMask::EMPTY;
            }
        }
        self.known[entity_index(source.entity)] = SeatMask::EMPTY;
        self.turn.trainer.question = self
            .trainer_tag(item.card, "InspectSwap")
            .then_some(Question::Prize);
        self.item = Some(vm);
        self.pending = None;
        self.turn.phase = Phase::ResolveItem;
        self.refresh()
    }

    pub(super) fn resolve_item(&mut self) -> Result<(), DuelError> {
        if let Some(question) = self.turn.trainer.question {
            return self.offer_question(question);
        }
        let program = self.item_program(self.trainer_source()?)?;
        // Resuming a choice reuses the already committed coin results.
        if program.flips != 0 && self.turn.trainer_heads.is_none() {
            let mut heads = 0;
            for _ in 0..program.flips {
                heads += u16::from(self.flip(self.turn.actor)?);
            }
            self.turn.trainer_heads = Some(heads);
        }
        let mut vm = self.item.take().ok_or(DuelError::InvalidWorld)?;
        match vm.advance(self, 64)? {
            Progress::Complete(None) => {
                if !self
                    .members(self.turn.actor, ZoneKind::Resolving)
                    .is_empty()
                {
                    return Err(DuelError::InvalidWorld);
                }
                self.turn.trainer_heads = None;
                self.turn.trainer.blocked = 0;
                self.apply_turn_effect(program.card);
                if self.turn.trainer.copied.take().is_some() {
                    return self.knockouts(false);
                }
                if self.field_cards(self.turn.actor).next().is_none() {
                    self.finish(opponent(self.turn.actor), WinReason::NoPokemon);
                    return Ok(());
                }
                self.turn.phase = if program.end_turn {
                    Phase::Checkup
                } else {
                    Phase::Main
                };
            }
            Progress::NeedChoice(ballot) => {
                let actor = self.turn.actor;
                let ChoiceKind::Entities {
                    candidates,
                    min,
                    max,
                    visibility,
                } = ballot.request.kind
                else {
                    return Err(DuelError::IncorrectPack);
                };
                let chooser = ballot.request.player;
                if candidates.iter().any(|candidate| {
                    let zone = self.entity_zone(*candidate);
                    match visibility {
                        SelectionVisibility::PrivateSearch => {
                            let hand = zone == self.zones.get(chooser, ZoneKind::Hand);
                            let revealed = chooser == actor
                                && self.known[entity_index(candidate.entity)].contains(actor)
                                && (zone == self.zones.get(opponent(actor), ZoneKind::Hand)
                                    || SEATS
                                        .into_iter()
                                        .any(|seat| zone == self.zones.get(seat, ZoneKind::Deck)));
                            !(hand || revealed)
                        }
                        SelectionVisibility::Public => !SEATS.into_iter().any(|seat| {
                            [
                                ZoneKind::Active,
                                ZoneKind::Bench,
                                ZoneKind::Discard,
                                ZoneKind::Attached,
                            ]
                            .into_iter()
                            .any(|kind| self.zones.get(seat, kind) == zone)
                        }),
                    }
                }) {
                    return Err(DuelError::IncorrectPack);
                }
                let decisions: Vec<_> = candidates.into_iter().map(Decision::Search).collect();
                self.turn.phase = Phase::ItemSearch(ballot.ticket);
                self.offer(
                    ballot.request.player,
                    DuelWindow::ItemSearch,
                    ChoiceSchema::Set {
                        min,
                        max: max.min(decisions.len() as u16),
                    },
                    decisions,
                )?;
                self.item = Some(vm);
            }
            _ => return Err(DuelError::IncorrectPack),
        }
        Ok(())
    }

    pub(super) fn resume_item(
        &mut self,
        actor: SeatId,
        ticket: u64,
        choices: &[Decision],
    ) -> Result<(), DuelError> {
        let objects = choices
            .iter()
            .map(|choice| match *choice {
                Decision::Search(reference) => Ok(reference),
                _ => Err(DuelError::InvalidChoice),
            })
            .collect::<Result<_, _>>()?;
        let mut vm = self.item.take().ok_or(DuelError::InvalidWorld)?;
        vm.resume(self, ticket, actor, &ChoiceAnswer::Entities(objects))?;
        if let [Decision::Search(card)] = choices
            && self.trainer_tag(self.definition(self.trainer_source()?)?, "GuessHp")
        {
            self.turn.trainer.question = Some(Question::Guess(card.entity));
        }
        self.item = Some(vm);
        self.turn.phase = Phase::ResolveItem;
        self.resolve_item()
    }

    pub(super) fn can_reclaim(&self, id: EntityId) -> bool {
        self.lookup().can_reclaim(id)
    }

    fn trainer_source(&self) -> Result<EntityId, DuelError> {
        if let Some(card) = self.turn.trainer.copied {
            return Ok(card);
        }
        match self.members(self.turn.actor, ZoneKind::Resolving) {
            [source] => Ok(*source),
            _ => Err(DuelError::InvalidWorld),
        }
    }

    // Snapshot restrictions before paying. The same set is used in preflight,
    // the VM's candidate lists and each move, including resumed selections.
    fn trainer_guards(&self, source: CardDefId, copied: bool) -> u128 {
        let actor = self.turn.actor;
        let other = opponent(actor);
        let tag = |name| self.trainer_tag(source, name);
        let mut blocked = 0u128;
        let mut block = |id| blocked |= 1u128 << entity_index(id);
        if !copied && tag("RecoverHand") && self.blocks_recovery(actor) {
            self.members(actor, ZoneKind::Discard)
                .iter()
                .copied()
                .for_each(&mut block);
        }
        if !copied && tag("RecycleDeck") {
            for &id in self.members(actor, ZoneKind::Discard) {
                if self.blocks_trainer_recycle(actor, id) {
                    block(id);
                }
            }
        }
        if tag("ReturnPokemon") && self.blocks_return(actor) {
            self.field_cards(actor).for_each(&mut block);
        }
        if tag("ReturnEnemyEnergy") && self.blocks_return(other) {
            self.members(other, ZoneKind::Attached)
                .iter()
                .copied()
                .for_each(&mut block);
        }
        let switching = tag("ForceSwitch");
        if switching || tag("AffectPokemon") {
            let supporter = matches!(self.rules.get(&source), Some(CardRules::Supporter));
            let immune = |id| {
                if copied {
                    self.active(actor)
                        .and_then(|a| self.guard_effects(a, id))
                        .unwrap_or(true)
                } else {
                    self.trainer_immune(actor, id, supporter)
                }
            };
            let active_locked = switching && self.active(other).is_ok_and(immune);
            for id in self.field_cards(other) {
                if active_locked || immune(id) {
                    block(id);
                }
            }
        }
        blocked
    }

    fn trainer_tag(&self, id: CardDefId, tag: &str) -> bool {
        crate::pool::has_subtype(self.pack, &self.pack.cards[id.0 as usize], tag)
    }

    fn apply_turn_effect(&mut self, id: CardDefId) {
        let turn = self.turn.number;
        if self.trainer_tag(id, "Bonus40") {
            self.turn.trainer.bonus = Some((turn, 40));
        } else if self.trainer_tag(id, "BonusOrSwitch") && !self.turn.trainer.switched {
            self.turn.trainer.bonus = Some((turn, 30));
        } else if self.trainer_tag(id, "NoAttack") {
            self.turn.trainer.no_attack = turn;
        } else if self.trainer_tag(id, "GuardNextTurn") {
            self.turn.trainer.guard = turn.saturating_add(1);
        } else if self.trainer_tag(id, "TeraPrize") {
            self.turn.trainer.tera_prize = turn;
        } else if self.trainer_tag(id, "DiscardAtEnd") {
            self.turn.trainer.discard_end = turn;
        }
    }

    fn trainer_zone(&self, zone: ZoneId) -> Result<(SeatId, ZoneKind), DuelError> {
        for seat in SEATS {
            for (kind, _) in ZONES {
                if self.zones.get(seat, kind) == Some(zone) {
                    return Ok((seat, kind));
                }
            }
        }
        Err(DuelError::InvalidWorld)
    }

    pub(super) fn trainer_shuffle(&mut self, zone: ZoneId) -> Result<usize, DuelError> {
        let (seat, kind) = self.trainer_zone(zone)?;
        let event = match kind {
            ZoneKind::Deck => DuelEvent::DeckShuffled(seat),
            ZoneKind::Hand => DuelEvent::HandShuffled(seat),
            _ => return Err(DuelError::IncorrectPack),
        };
        let mut cards = self.members(seat, kind).to_vec();
        if cards.is_empty() {
            return Ok(0);
        }
        for tail in (1..cards.len()).rev() {
            let upper = NonZeroU16::new(tail as u16 + 1).expect("bounded deck");
            let pick = self
                .random
                .choose(RandomAction::ShuffleAfterSearch(seat), upper)?;
            if pick >= upper.get() {
                return Err(DuelError::InvalidWorld);
            }
            cards.swap(tail, usize::from(pick));
        }
        for (slot, &card) in cards.iter().enumerate() {
            self.known[entity_index(card)] = SeatMask::EMPTY;
            self.world.move_entity(
                card,
                Location {
                    zone,
                    slot: slot as u16,
                },
                IncarnationChange::Preserve,
            )?;
        }
        self.emit(event);
        Ok(cards.len())
    }

    fn collect_pokemon(&mut self, origin: Origin, top: EntityId) -> Result<(), DuelError> {
        let seat = origin.actor;
        let mut layers = self.take_underneath(top);
        let energy = self.attached(seat, top);
        if self.item_program(origin.source.entity)?.return_attachments {
            for &id in &energy {
                self.energy[entity_index(id)] = EnergyEdge::default();
            }
            layers.extend(energy);
            layers.extend(self.tools[entity_index(top)].take());
            layers.extend(
                std::mem::take(&mut self.extra_tools[entity_index(top)])
                    .into_iter()
                    .flatten(),
            );
        } else {
            self.discard_energy(seat, &energy)?;
            self.discard_tool(seat, top)?;
        }
        for &id in &layers {
            self.known[entity_index(id)] = ALL;
        }
        self.damage[entity_index(top)] = 0;
        self.combat.conditions[entity_index(top)] = Default::default();
        self.move_cards(seat, ZoneKind::Attached, ZoneKind::Hand, &layers)
    }

    fn trainer_move(
        &mut self,
        origin: Origin,
        cards: &[EntityRef],
        to: ZoneId,
    ) -> Result<usize, DuelError> {
        let Some(&first) = cards.first() else {
            return Ok(0);
        };
        let (seat, destination) = self.trainer_zone(to)?;
        if self.turn.trainer.copied.is_some()
            && cards == [origin.source]
            && seat == origin.actor
            && matches!(destination, ZoneKind::Discard | ZoneKind::Deck)
        {
            // The VM's normal supporter exit does not move a borrowed card.
            return Ok(0);
        }
        let source = self.entity_zone(first).ok_or(DuelError::InvalidWorld)?;
        let (owner, from) = self.trainer_zone(source)?;
        if seat != owner
            || cards
                .iter()
                .any(|&reference| self.entity_zone(reference) != Some(source))
        {
            return Err(DuelError::InvalidWorld);
        }
        let mut ids: Vec<_> = cards.iter().map(|reference| reference.entity).collect();
        if ids
            .iter()
            .any(|&id| self.turn.trainer.blocked & (1 << entity_index(id)) != 0)
        {
            return Ok(0);
        }
        // Each allowed route has an explicit visibility contract. Playing a
        // switch moves two field cards and never spends the normal retreat.
        match (from, destination) {
            (ZoneKind::Resolving, ZoneKind::Discard) if cards == [origin.source] => {}
            (ZoneKind::Resolving, ZoneKind::Bench)
                if cards == [origin.source]
                    && self.is_fossil(first.entity)
                    && self.members(seat, ZoneKind::Bench).len() < self.bench_limit(seat) => {}
            (ZoneKind::Hand, ZoneKind::Discard | ZoneKind::Deck) => {}
            (ZoneKind::Prize, ZoneKind::Deck)
                if seat == origin.actor
                    && ids.len() == self.members(seat, ZoneKind::Prize).len() =>
            {
                for tail in (1..ids.len()).rev() {
                    let upper = NonZeroU16::new(tail as u16 + 1).ok_or(DuelError::InvalidWorld)?;
                    let n = self
                        .random
                        .choose(RandomAction::ShuffleAfterSearch(seat), upper)?;
                    if n >= upper.get() {
                        return Err(DuelError::InvalidWorld);
                    }
                    ids.swap(tail, usize::from(n));
                }
            }
            (ZoneKind::Deck, ZoneKind::Prize)
                if seat == origin.actor
                    && self.members(seat, ZoneKind::Prize).is_empty()
                    && ids.len() <= 6 => {}
            (ZoneKind::Hand, ZoneKind::Bench)
                if seat != origin.actor
                    && self.members(seat, ZoneKind::Bench).len() + ids.len()
                        <= self.bench_limit(seat)
                    && ids.iter().all(|&id| {
                        self.known[entity_index(id)].contains(origin.actor)
                            && self
                                .definition(id)
                                .is_ok_and(|def| self.pool.is_basic_pokemon(def))
                    }) => {}
            (ZoneKind::Deck, ZoneKind::Hand | ZoneKind::Discard | ZoneKind::Bench)
                if seat == origin.actor || destination == ZoneKind::Bench =>
            {
                if ids
                    .iter()
                    .any(|&card| !self.known[entity_index(card)].contains(origin.actor))
                {
                    return Err(DuelError::IncorrectPack);
                }
                if destination == ZoneKind::Bench
                    && (self.members(seat, destination).len() + ids.len() > self.bench_limit(seat)
                        || ids.iter().any(|&card| {
                            !self
                                .definition(card)
                                .is_ok_and(|id| self.pool.is_basic_pokemon(id))
                        }))
                {
                    return Err(DuelError::InvalidChoice);
                }
            }
            (ZoneKind::Discard, ZoneKind::Hand | ZoneKind::Deck)
                if seat == origin.actor && ids.iter().all(|&id| self.can_reclaim(id)) => {}
            (ZoneKind::Resolving, ZoneKind::Deck) if cards == [origin.source] => {}
            (ZoneKind::Active | ZoneKind::Bench, ZoneKind::Hand)
                if seat == origin.actor && ids.len() == 1 =>
            {
                self.collect_pokemon(origin, ids[0])?;
            }
            (ZoneKind::Attached, ZoneKind::Discard | ZoneKind::Hand | ZoneKind::Deck) => {
                if destination == ZoneKind::Discard
                    && let [tool] = ids.as_slice()
                {
                    let host = self
                        .field_cards(seat)
                        .find(|&host| self.equipped(host).any(|t| t == *tool));
                    if let Some(host) = host {
                        self.discard_single_tool(seat, host, *tool)?;
                        return Ok(1);
                    }
                }
                for &card in &ids {
                    self.release_energy(seat, card)?;
                }
            }
            (ZoneKind::Active, ZoneKind::Bench) if ids.len() == 1 => {
                self.turn.trainer.switched |= seat == origin.actor;
            }
            (ZoneKind::Bench, ZoneKind::Active)
                if ids.len() == 1 && self.members(seat, ZoneKind::Active).is_empty() => {}
            _ => return Err(DuelError::IncorrectPack),
        }
        for &id in &ids {
            if destination != ZoneKind::Hand {
                self.known[entity_index(id)] = SeatMask::EMPTY;
            } else if matches!(
                from,
                ZoneKind::Discard | ZoneKind::Attached | ZoneKind::Bench | ZoneKind::Active
            ) {
                self.known[entity_index(id)] = ALL;
            }
        }
        self.move_cards(seat, from, destination, &ids)?;
        Ok(cards.len())
    }

    fn release_energy(&mut self, seat: SeatId, card: EntityId) -> Result<EntityId, DuelError> {
        let host = self.energy[entity_index(card)]
            .host()
            .ok_or(DuelError::InvalidChoice)?;
        self.energy[entity_index(card)] = EnergyEdge::default();
        for (order, id) in self.attached(seat, host).into_iter().enumerate() {
            self.energy[entity_index(id)] = EnergyEdge::new(host, order);
        }
        Ok(host)
    }

    fn trainer_attach(
        &mut self,
        seat: SeatId,
        relation: u32,
        attachment: EntityRef,
        host: EntityRef,
    ) -> Result<usize, DuelError> {
        let card = attachment.entity;
        let target = host.entity;
        let zone = self
            .entity_zone(attachment)
            .ok_or(DuelError::InvalidWorld)?;
        let (owner, from) = self.trainer_zone(zone)?;
        let field = self.entity_zone(host).ok_or(DuelError::InvalidWorld)?;
        if owner != seat
            || ![ZoneKind::Active, ZoneKind::Bench]
                .into_iter()
                .any(|kind| self.zones.get(seat, kind) == Some(field))
        {
            return Err(DuelError::InvalidChoice);
        }
        if Some(relation) == self.zone_symbols.exchange {
            if from != ZoneKind::Discard
                || self.pokemon(card)?.stage != 0
                || self.pokemon(target)?.stage != 0
            {
                return Err(DuelError::InvalidChoice);
            }
            let slot = self.world.locate(target).ok_or(DuelError::InvalidWorld)?;
            let kind = self.trainer_zone(field)?.1;
            let old = entity_index(target);
            let new = entity_index(card);
            let status = self.combat.conditions[old];
            self.move_cards(seat, kind, ZoneKind::Discard, &[target])?;
            self.move_cards(seat, ZoneKind::Discard, kind, &[card])?;
            self.world
                .move_entity(card, slot, IncarnationChange::Preserve)?;
            self.combat.conditions[old] = Default::default();
            self.combat.conditions[new] = status;
            self.damage[new] = std::mem::take(&mut self.damage[old]);
            self.tools[new] = self.tools[old].take();
            self.extra_tools[new] = std::mem::take(&mut self.extra_tools[old]);
            self.ability_turn[new] = self.ability_turn[old];
            for edge in &mut self.energy {
                if edge.host() == Some(target) {
                    *edge = EnergyEdge::new(card, usize::from(edge.order()));
                }
            }
        } else if Some(relation) == self.zone_symbols.evolution
            || Some(relation) == self.zone_symbols.direct_evolution
        {
            let permitted = if Some(relation) == self.zone_symbols.evolution {
                from == ZoneKind::Hand
            } else {
                from == ZoneKind::Deck && self.known[entity_index(card)].contains(seat)
            };
            if !permitted || self.related(relation, attachment, host) != Some(true) {
                return Err(DuelError::InvalidChoice);
            }
            self.place_evolution(seat, from, card, target)?;
        } else if Some(relation) == self.zone_symbols.energy {
            match from {
                ZoneKind::Attached => {
                    if self.release_energy(seat, card)? == target {
                        return Err(DuelError::InvalidChoice);
                    }
                    self.energy[entity_index(card)] =
                        EnergyEdge::new(target, self.attached(seat, target).len());
                    self.emit(DuelEvent::EnergyAttached {
                        seat,
                        energy: self.definition(card)?,
                        target: self.definition(target)?,
                    });
                    self.on_special_attachment(seat, from, card, target)?;
                }
                ZoneKind::Hand | ZoneKind::Discard => {
                    self.attach_energy(seat, from, card, target)?
                }
                ZoneKind::Deck if self.known[entity_index(card)].contains(seat) => {
                    self.attach_basic(seat, from, card, target)?;
                }
                _ => return Err(DuelError::IncorrectPack),
            }
        } else {
            return Err(DuelError::IncorrectPack);
        }
        self.known[entity_index(card)] = SeatMask::EMPTY;
        Ok(1)
    }

    fn trainer_counter(
        &mut self,
        target: EntityRef,
        counter: u32,
        amount: i32,
    ) -> Result<usize, DuelError> {
        let zone = self.entity_zone(target).ok_or(DuelError::InvalidWorld)?;
        let (_, kind) = self.trainer_zone(zone)?;
        if !matches!(kind, ZoneKind::Bench | ZoneKind::Active) {
            return Err(DuelError::IncorrectPack);
        }
        let amount = u16::try_from(amount).map_err(|_| DuelError::IncorrectPack)?;
        if Some(counter) == self.zone_symbols.status {
            match amount {
                0 => self.combat.conditions[entity_index(target.entity)].flags = 0,
                crate::combat::CONFUSION | crate::combat::POISON | 18
                    if kind == ZoneKind::Active =>
                {
                    self.inflict_status(target.entity, amount)?
                }
                _ => return Err(DuelError::IncorrectPack),
            }
            return Ok(1);
        }
        let old = self.damage[entity_index(target.entity)];
        if counter != self.zone_symbols.damage || amount > old {
            return Err(DuelError::IncorrectPack);
        }
        if old == amount || !self.heal_allowed(target.entity)? {
            return Ok(0);
        }
        self.damage[entity_index(target.entity)] = amount;
        self.emit(DuelEvent::Healed {
            target: self.definition(target.entity)?,
            amount: old - amount,
        });
        Ok(usize::from(old - amount))
    }

    fn apply_item_intent(&mut self, origin: Origin, intent: VmIntent) -> Result<usize, DuelError> {
        let seat = origin.actor;
        let deck = self
            .zones
            .get(seat, ZoneKind::Deck)
            .ok_or(DuelError::InvalidWorld)?;
        let count = match intent {
            VmIntent::Reveal { cards, audience } => {
                if cards.iter().any(|&card| {
                    let zone = self.entity_zone(card);
                    zone != Some(deck)
                        && zone != self.zones.get(opponent(seat), ZoneKind::Hand)
                        && !(matches!(audience, Audience::All)
                            && (zone == self.zones.get(opponent(seat), ZoneKind::Deck)
                                || zone == self.zones.get(seat, ZoneKind::Hand)))
                        && !(matches!(audience, Audience::Players(_))
                            && zone == self.zones.get(seat, ZoneKind::Prize))
                }) {
                    return Err(DuelError::InvalidWorld);
                }
                let viewers = match audience {
                    Audience::All => ALL,
                    Audience::Players(seats) if seats == [seat] => SeatMask::one(seat),
                    _ => return Err(DuelError::IncorrectPack),
                };
                let mut visible = [Vec::new(), Vec::new()];
                let count = cards.len();
                for card in cards {
                    let definition = self.definition(card.entity)?;
                    let known = &mut self.known[entity_index(card.entity)];
                    for viewer in SEATS {
                        if viewers.contains(viewer) && !known.contains(viewer) {
                            visible[index(viewer)].push(definition);
                        }
                    }
                    *known = known.union(viewers);
                }
                for (viewer, mut cards) in SEATS.into_iter().zip(visible) {
                    if !cards.is_empty() {
                        cards.sort_by_key(|&definition| self.pool.key(definition));
                        self.events.push(Notice {
                            event: DuelEvent::CardsRevealed { cards },
                            viewers: SeatMask::one(viewer),
                        });
                    }
                }
                count
            }
            VmIntent::Draw { player, count } => {
                let count = usize::try_from(count).map_err(|_| DuelError::IncorrectPack)?;
                let source = self.members(player, ZoneKind::Deck);
                let drawn = source[..source.len().min(count)].to_vec();
                self.move_cards(player, ZoneKind::Deck, ZoneKind::Hand, &drawn)?;
                drawn.len()
            }
            VmIntent::Move {
                cards,
                to,
                position: Some(Placement::Bottom),
                reason: None,
                preserve_orientation: false,
            } => {
                if to == deck
                    && !cards.is_empty()
                    && cards.iter().all(|&id| self.entity_zone(id) == Some(to))
                {
                    let mut rest = cards.clone();
                    for i in (1..rest.len()).rev() {
                        let upper = NonZeroU16::new(i as u16 + 1).unwrap();
                        let j = self
                            .random
                            .choose(RandomAction::ShuffleAfterSearch(seat), upper)?;
                        if j >= upper.get() {
                            return Err(DuelError::InvalidWorld);
                        }
                        rest.swap(i, usize::from(j));
                    }
                    let slot = self.members(seat, ZoneKind::Deck).len() as u16 - 1;
                    for id in rest {
                        self.known[entity_index(id.entity)] = SeatMask::EMPTY;
                        self.world.move_entity(
                            id.entity,
                            Location { zone: to, slot },
                            IncarnationChange::Preserve,
                        )?;
                    }
                    cards.len()
                } else {
                    let n = self.trainer_move(origin, &cards, to)?;
                    if Some(to) == self.zones.get(opponent(seat), ZoneKind::Deck)
                        && self.trainer_tag(
                            self.definition(origin.source.entity)?,
                            "FlipBothAfterHands",
                        )
                    {
                        self.turn.trainer_heads = Some(u16::from(self.flip(seat)?));
                        self.turn.trainer.other_heads = Some(u16::from(self.flip(opponent(seat))?));
                    }
                    n
                }
            }
            VmIntent::Move {
                cards,
                to,
                position: Some(Placement::Top),
                reason: None,
                preserve_orientation: false,
            } if cards.len() == 1 && self.trainer_zone(to)?.1 == ZoneKind::Deck => {
                if self.entity_zone(cards[0]) != Some(to) {
                    self.trainer_move(origin, &cards, to)?;
                }
                self.known[entity_index(cards[0].entity)] = SeatMask::EMPTY;
                self.world.move_entity(
                    cards[0].entity,
                    Location { zone: to, slot: 0 },
                    IncarnationChange::Preserve,
                )?;
                1
            }
            VmIntent::MoveToOwner { cards, zone_kind }
                if zone_kind == self.zone_symbols.zones[ZoneKind::Discard as usize] =>
            {
                for &card in &cards {
                    let zone = self.entity_zone(card).ok_or(DuelError::InvalidWorld)?;
                    let (owner, kind) = self.trainer_zone(zone)?;
                    match kind {
                        ZoneKind::Stadium => self.discard_stadium()?,
                        ZoneKind::Attached => {
                            let to = self
                                .zones
                                .get(owner, ZoneKind::Discard)
                                .ok_or(DuelError::InvalidWorld)?;
                            self.trainer_move(origin, &[card], to)?;
                        }
                        _ => return Err(DuelError::IncorrectPack),
                    }
                }
                cards.len()
            }
            VmIntent::AddCounters {
                targets,
                counter,
                amount,
            } if counter == self.zone_symbols.damage => {
                for &target in &targets {
                    let zone = self.entity_zone(target).ok_or(DuelError::InvalidWorld)?;
                    if !matches!(
                        self.trainer_zone(zone)?.1,
                        ZoneKind::Active | ZoneKind::Bench
                    ) {
                        return Err(DuelError::IncorrectPack);
                    }
                    self.hit(target.entity, amount)?;
                }
                targets.len()
            }
            VmIntent::Attach {
                relation,
                attachment,
                host,
                eligibility: AttachmentEligibility::Eligible,
            } => self.trainer_attach(seat, relation, attachment, host)?,
            VmIntent::SetCounter {
                target,
                counter,
                amount,
            } => self.trainer_counter(target, counter, amount)?,
            VmIntent::Shuffle { zone } => {
                let shuffled = self.trainer_shuffle(zone)?;
                let source = self.definition(origin.source.entity)?;
                if (zone == deck && self.trainer_tag(source, "FlipAfterDeck"))
                    || (Some(zone) == self.zones.get(opponent(seat), ZoneKind::Deck)
                        && self.trainer_tag(source, "FlipAfterBothDecks"))
                {
                    self.turn.trainer_heads = Some(u16::from(self.flip(seat)?));
                }
                shuffled
            }
            _ => return Err(DuelError::IncorrectPack),
        };
        Ok(count)
    }
}

impl<R> ExprHost for Duel<'_, R>
where
    R: SetupRandom,
{
    fn entities(&self) -> Vec<EntityRef> {
        self.lookup().entities()
    }
    fn entity_zone(&self, entity: EntityRef) -> Option<ZoneId> {
        self.lookup().entity_zone(entity)
    }
    fn zone(&self, kind: u32, owner: Option<SeatId>) -> Option<ZoneId> {
        self.lookup().zone(kind, owner)
    }
    fn zone_members(&self, zone: ZoneId) -> Option<Vec<EntityRef>> {
        self.lookup().zone_members(zone)
    }
    fn has_card_type(&self, entity: EntityRef, kind: u32) -> Option<bool> {
        self.lookup().has_card_type(entity, kind)
    }

    fn card_definition(&self, entity: EntityRef) -> Option<CardDefId> {
        self.lookup().card_definition(entity)
    }

    fn counter(&self, entity: EntityRef, counter: u32) -> Option<i32> {
        self.lookup().counter(entity, counter)
    }

    fn player_metric(&self, player: SeatId, metric: u32) -> Option<i32> {
        if Some(metric) == self.zone_symbols.heads {
            if player != self.turn.actor {
                return self.turn.trainer.other_heads.map(i32::from);
            }
            return self.turn.trainer_heads.map(i32::from);
        }
        self.lookup().player_metric(player, metric)
    }

    fn related(&self, relation: u32, from: EntityRef, to: EntityRef) -> Option<bool> {
        self.lookup().related(relation, from, to)
    }

    fn opponent(&self, player: SeatId) -> Option<SeatId> {
        self.lookup().opponent(player)
    }
}

impl<R: SetupRandom> VmHost for Duel<'_, R> {
    fn emit(&mut self, origin: Origin, intent: VmIntent) -> Result<HostStep<VmOutcome>, VmError> {
        let count = self
            .apply_item_intent(origin, intent)
            .map_err(|error| VmError::HostFailure(error.to_string()))?;
        Ok(HostStep::Complete(VmOutcome {
            status: OutcomeStatus::Applied,
            actual_count: count as i32,
            excess: 0,
            destination: None,
            lki: None,
        }))
    }
}
