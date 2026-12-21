//! Native host for the archived Item payment and one resumable effect.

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
        Audience, ChoiceAnswer, ChoiceKind, HostStep, Origin, OutcomeStatus, Placement, Progress,
        SelectionVisibility, VmHost, VmIntent, VmOutcome,
    },
};
use tcg_pack::{ArchivedSlotKind, game_pack::ArchivedSlotStatus};

use super::*;
use crate::RandomAction;

const DISCARD: u16 = 1;

const ZONES: [(ZoneKind, &str); 8] = [
    (ZoneKind::Deck, "deck"),
    (ZoneKind::Hand, "hand"),
    (ZoneKind::Active, "active"),
    (ZoneKind::Bench, "bench"),
    (ZoneKind::Prize, "prize"),
    (ZoneKind::Discard, "discard"),
    (ZoneKind::Attached, "attached"),
    (ZoneKind::Resolving, "resolving"),
];

#[derive(Clone, Copy)]
pub(super) struct ZoneSymbols([u32; ZONES.len()]);

impl ZoneSymbols {
    pub(super) fn from_archive(pack: &ArchivedGamePack) -> Result<Self, DuelError> {
        let mut ids = [0; ZONES.len()];
        for (kind, name) in ZONES {
            ids[kind as usize] = pack
                .schema
                .symbols
                .iter()
                .find_map(|symbol| {
                    let dimension = pack.strings.get(symbol.kind.to_native() as usize)?;
                    let label = pack.strings.get(symbol.name.to_native() as usize)?;
                    (dimension.as_str() == "zone" && label.as_str() == name)
                        .then(|| symbol.id.to_native())
                })
                .ok_or(DuelError::IncorrectPack)?;
        }
        Ok(Self(ids))
    }
}

#[derive(Clone, Copy)]
pub(super) struct ItemProgram<'p> {
    pub(super) card: CardDefId,
    effect: u32,
    program: RuleProgram<'p>,
    timing: u16,
    condition: u32,
    payment_candidates: u32,
    payment_count: [u16; 2],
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
        let [stage] = spec
            .additional_cost
            .as_ref()
            .ok_or_else(invalid)?
            .stages
            .as_slice()
        else {
            return Err(invalid());
        };
        let [
            PaymentRef::Object {
                action: ObjectCostActionRef::Discard,
                candidates,
                count,
                ..
            },
        ] = stage.payments.as_slice()
        else {
            return Err(invalid());
        };
        if *count != [2, 2] {
            return Err(invalid());
        }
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
            payment_candidates: candidates.index,
            payment_count: *count,
        })
    }
}

struct View<'a> {
    pack: &'a ArchivedGamePack,
    world: &'a WorldState,
    zones: Zones,
    symbols: ZoneSymbols,
}

impl ExprHost for View<'_> {
    fn entities(&self) -> Vec<EntityRef> {
        self.world
            .entities()
            .filter_map(|(id, _)| self.world.bind_entity(id))
            .collect()
    }

    fn entity_zone(&self, entity: EntityRef) -> Option<ZoneId> {
        self.world.resolve_entity(entity)?;
        Some(self.world.locate(entity.entity)?.zone)
    }

    fn zone(&self, kind: u32, owner: Option<SeatId>) -> Option<ZoneId> {
        let &(zone, _) = ZONES
            .iter()
            .find(|(zone, _)| self.symbols.0[*zone as usize] == kind)?;
        self.zones.get(owner?, zone)
    }

    fn zone_members(&self, zone: ZoneId) -> Option<Vec<EntityRef>> {
        self.world
            .members(zone)?
            .iter()
            .map(|&id| self.world.bind_entity(id))
            .collect()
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
        if action != DISCARD || choices.len() != 2 {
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
    fn item_policy(&self) -> Result<Policy<'p>, DuelError> {
        Ok(Policy {
            pack: self.pack,
            item: self.item_program.ok_or(DuelError::IncorrectPack)?,
            zones: self.zones,
            symbols: self.zone_symbols,
        })
    }

    fn lookup(&self) -> View<'_> {
        View {
            pack: self.pack,
            world: &self.world,
            zones: self.zones,
            symbols: self.zone_symbols,
        }
    }

    pub(super) fn legal_item(&self, actor: SeatId, id: EntityId) -> bool {
        let Ok(policy) = self.item_policy() else {
            return false;
        };
        let Some(source) = self.world.bind_entity(id) else {
            return false;
        };
        self.definition(id).is_ok_and(|id| id == policy.item.card)
            && policy.timing_allows(&self.world, actor, source, policy.item.timing)
            && self.members(actor, ZoneKind::Hand).len() > usize::from(policy.item.payment_count[0])
    }

    pub(super) fn open_item_cost(
        &mut self,
        seat: SeatId,
        source: EntityRef,
    ) -> Result<(), DuelError> {
        let policy = self.item_policy()?;
        let mut choices = Vec::new();
        for &card in self.members(seat, ZoneKind::Hand) {
            let reference = self
                .world
                .bind_entity(card)
                .ok_or(DuelError::InvalidWorld)?;
            if policy.matches_target(
                &self.world,
                seat,
                source,
                policy.item.payment_candidates,
                reference,
            ) {
                choices.push(Decision::ItemPayment(reference));
            }
        }
        let [min, max] = policy.item.payment_count;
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
        let policy = self.item_policy()?;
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
            || self.definition(source.entity)? != policy.item.card
        {
            return Err(DuelError::InvalidWorld);
        }
        // The play lane advances the resolving object's incarnation. Allocate
        // the VM before any public movement or payment is committed.
        let next = EntityRef {
            entity: source.entity,
            incarnation: Incarnation(
                source
                    .incarnation
                    .0
                    .checked_add(1)
                    .ok_or(DuelError::CounterExhausted)?,
            ),
        };
        let vm = Vm::new(
            self.pack,
            policy.item.card,
            policy.item.effect,
            Origin {
                actor: seat,
                source: next,
                chain_item: None,
            },
            Default::default(),
            Vec::new(),
        )?;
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
            costs: CostBundle {
                stages: vec![vec![Payment::Objects {
                    action: DISCARD,
                    selection: TargetSelection {
                        spec: TargetSpec {
                            count: policy.item.payment_count,
                            filter: policy.item.payment_candidates,
                            group_constraint: None,
                        },
                        objects,
                    },
                }]],
            },
        };
        let paid = play(
            &mut self.world,
            &mut ResourcePools::default(),
            &policy,
            &request,
        )?;
        debug_assert_eq!(paid.source, next);
        self.emit(DuelEvent::ZoneMoved {
            seat,
            from: ZoneKind::Hand,
            to: ZoneKind::Discard,
            count: discard_count,
            cards: paid_cards,
        });
        self.emit(DuelEvent::ZoneMoved {
            seat,
            from: ZoneKind::Hand,
            to: ZoneKind::Resolving,
            count: 1,
            cards: vec![policy.item.card],
        });
        for decision in decisions {
            if let Decision::ItemPayment(reference) = decision {
                self.known[entity_index(reference.entity)] = SeatMask::EMPTY;
            }
        }
        self.known[entity_index(source.entity)] = SeatMask::EMPTY;
        self.item = Some(vm);
        self.pending = None;
        self.turn.phase = Phase::ResolveItem;
        self.refresh()
    }

    pub(super) fn resolve_item(&mut self) -> Result<(), DuelError> {
        let mut vm = self.item.take().ok_or(DuelError::InvalidWorld)?;
        match vm.advance(self, 64)? {
            Progress::Complete(None) => {
                if !self
                    .members(self.turn.actor, ZoneKind::Resolving)
                    .is_empty()
                {
                    return Err(DuelError::InvalidWorld);
                }
                self.turn.phase = Phase::Main;
            }
            Progress::NeedChoice(ballot) => {
                let actor = self.turn.actor;
                let ChoiceKind::Entities {
                    candidates,
                    min: 0,
                    max: 1,
                    visibility: SelectionVisibility::PrivateSearch,
                } = ballot.request.kind
                else {
                    return Err(DuelError::IncorrectPack);
                };
                if ballot.request.player != actor {
                    return Err(DuelError::IncorrectPack);
                }
                let decisions = candidates.into_iter().map(Decision::Search).collect();
                self.turn.phase = Phase::ItemSearch(ballot.ticket);
                self.offer(
                    actor,
                    DuelWindow::ItemSearch,
                    ChoiceSchema::Set { min: 0, max: 1 },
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
        self.item = Some(vm);
        self.turn.phase = Phase::ResolveItem;
        self.resolve_item()
    }

    fn shuffle_after_search(&mut self, seat: SeatId) -> Result<u16, DuelError> {
        let mut cards = self.members(seat, ZoneKind::Deck).to_vec();
        if cards.is_empty() {
            return Err(DuelError::InvalidWorld);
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
        let zone = self
            .zones
            .get(seat, ZoneKind::Deck)
            .ok_or(DuelError::InvalidWorld)?;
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
        self.emit(DuelEvent::DeckShuffled(seat));
        Ok(cards.len() as u16)
    }

    fn apply_item_intent(&mut self, origin: Origin, intent: VmIntent) -> Result<usize, DuelError> {
        let seat = origin.actor;
        let deck = self
            .zones
            .get(seat, ZoneKind::Deck)
            .ok_or(DuelError::InvalidWorld)?;
        let count = match intent {
            VmIntent::Reveal { cards, audience } => {
                if cards
                    .iter()
                    .any(|&card| self.entity_zone(card) != Some(deck))
                {
                    return Err(DuelError::InvalidWorld);
                }
                let viewers = match audience {
                    Audience::All if cards.len() == 1 => ALL,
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
            VmIntent::Move {
                cards,
                to,
                position: Some(Placement::Bottom),
                ..
            } => {
                let [card] = cards.as_slice() else {
                    return Err(DuelError::IncorrectPack);
                };
                if Some(to) == self.zones.get(seat, ZoneKind::Hand)
                    && self.entity_zone(*card) == Some(deck)
                    && self.known[entity_index(card.entity)] == ALL
                {
                    self.move_cards(seat, ZoneKind::Deck, ZoneKind::Hand, &[card.entity])?;
                } else if Some(to) == self.zones.get(seat, ZoneKind::Discard)
                    && self.entity_zone(*card) == self.zones.get(seat, ZoneKind::Resolving)
                    && *card == origin.source
                {
                    self.move_cards(seat, ZoneKind::Resolving, ZoneKind::Discard, &[card.entity])?;
                } else {
                    return Err(DuelError::IncorrectPack);
                }
                1
            }
            VmIntent::Shuffle { zone } if zone == deck => self.shuffle_after_search(seat)? as usize,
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
