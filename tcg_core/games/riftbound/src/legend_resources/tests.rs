use std::fs;

use tcg_core::{
    EntityState, Location, ZoneId,
    play::{PaymentFact, TriggerPaymentRequest, pay_trigger_payment},
    random::Xoshiro256PlusPlus,
};
use tcg_ir::eval::ExprHost;
use tcg_pack::{
    DeckSpec, PackView,
    game_pack::{PackBytes, read_pack},
};

use super::*;
use crate::{
    board_view::{BoardFacts, BoardModel, BoardServices},
    history::TurnHistory,
    priority::Window,
    resources::{RuneDomain, printed_box},
    setup::Opening,
};

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const SNAPSHOT: &str = "6fb29fefb7c5c3370b143f515fb5c676ca52ef8f023cd3a84f3587a9a6b15b5f";

fn archive() -> PackBytes {
    let file = std::env::var_os("TCG_RIFTBOUND_LEGEND_RESOURCES_PACK")
        .expect("set TCG_RIFTBOUND_LEGEND_RESOURCES_PACK to the real V136 candidate");
    let bytes = fs::read(file).unwrap();
    let mut archive = PackBytes::with_capacity(bytes.len());
    archive.extend_from_slice(&bytes);
    archive
}

fn card(pack: &ArchivedGamePack, key: &str) -> CardDefId {
    CardDefId(
        pack.cards
            .iter()
            .position(|card| pack.strings[card.card_id.to_native() as usize].as_str() == key)
            .unwrap() as u32,
    )
}

struct Board<'p> {
    model: BoardModel<'p>,
    facts: BoardFacts,
    history: TurnHistory,
}

impl DeploymentState for Board<'_> {
    fn expressions<'s>(&'s self, world: &'s WorldState) -> impl ExprHost + 's {
        self.model.view(
            world,
            BoardServices {
                facts: &self.facts,
                history: &self.history,
                resources: None,
            },
        )
    }

    fn battlefield_controller(&self, _: &WorldState, _: ZoneId) -> Option<SeatId> {
        None
    }
}

struct Fixture<'p> {
    world: WorldState,
    zones: Zones,
    rules: LegendResources<'p>,
    runes: RuneRules,
    board: Board<'p>,
    pools: ResourcePools,
    priority: Priority<()>,
}

impl<'p> Fixture<'p> {
    fn new(pack: &PackView<'p>) -> Self {
        let raw: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../tcg_database/games/riftbound/decks/tournament/budapest-ornn.json"
        ))
        .unwrap();
        let deck: DeckSpec = serde_json::from_value(raw["deck"].clone()).unwrap();
        let mut opening = Opening::new(
            pack,
            [&deck, &deck],
            Some(A),
            Xoshiro256PlusPlus::from_seed(17),
        )
        .unwrap();
        for actor in [A, B] {
            let request = opening.observe(actor).unwrap().request_id.unwrap();
            opening.submit_mulligan(actor, request, &[]).unwrap();
        }
        let opened = opening.into_beginning().unwrap();
        let mut world = WorldState::new(2).unwrap();
        for id in 0..opened.world.zone_count() {
            world
                .add_zone(opened.world.zone(ZoneId(id)).unwrap())
                .unwrap();
        }
        let zones = opened.zones;
        Self {
            world,
            zones,
            rules: LegendResources::from_archive(pack.body, zones).unwrap(),
            runes: RuneRules::read(pack, zones).unwrap(),
            board: Board {
                model: BoardModel::from_archive(pack.body).unwrap(),
                history: TurnHistory::from_pack(pack.body, 2).unwrap(),
                facts: BoardFacts::default(),
            },
            pools: ResourcePools::default(),
            priority: Priority::new(A).unwrap(),
        }
    }

    fn place(&mut self, key: &str, seat: SeatId, role: SeatZone) -> EntityRef {
        let definition = card(self.rules.pack, key);
        let zone = self.zones.owned(seat, role).unwrap();
        let slot = self.world.members(zone).unwrap().len() as u16;
        let object = self
            .world
            .add_entity(
                EntityState {
                    definition,
                    owner: seat,
                    controller: seat,
                    orientation: READY,
                    ..EntityState::default()
                },
                Location { zone, slot },
            )
            .unwrap();
        self.world.bind_entity(object).unwrap()
    }

    fn options(&self, seat: SeatId, payment: Option<SpendPurpose>) -> Vec<LegendResourceAction> {
        self.rules
            .options(
                &self.world,
                &self.priority,
                seat,
                &self.board,
                payment.map(|purpose| SpendContext::from_priority(purpose, &self.priority)),
            )
            .unwrap()
    }

    fn commit(
        &mut self,
        action: LegendResourceAction,
    ) -> Result<AddedLegendResource, LegendResourceError> {
        self.rules.commit(
            &mut self.world,
            &mut self.pools,
            &mut self.priority,
            A,
            action,
            &self.board,
        )
    }

    fn quote(&self, cost: &BoxCost, purpose: SpendPurpose) -> Option<CostBundle> {
        self.rules.quote_box(
            &self.runes,
            &self.world,
            &self.pools,
            A,
            cost,
            SpendContext::from_priority(purpose, &self.priority),
        )
    }

    fn pay(&mut self, source: EntityRef, costs: &CostBundle) -> PaymentReceipt {
        pay_trigger_payment(
            &mut self.world,
            &mut self.pools,
            &RunePayments(&self.runes),
            &TriggerPaymentRequest {
                actor: A,
                source,
                targets: &[],
                costs,
            },
        )
        .unwrap()
    }
}

struct RunePayments<'a>(&'a RuneRules);
impl PlayPolicy for RunePayments<'_> {
    fn timing_allows(&self, _: &WorldState, _: SeatId, _: EntityRef, _: u16) -> bool {
        false
    }
    fn modes_allow(&self, _: &WorldState, _: SeatId, _: EntityRef, _: &[u16]) -> bool {
        false
    }
    fn matches_target(
        &self,
        _: &WorldState,
        _: SeatId,
        _: EntityRef,
        _: u32,
        _: EntityRef,
    ) -> bool {
        false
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
    fn produce(
        &self,
        context: &mut PaymentContext<'_>,
        actor: SeatId,
        ability: u16,
        source: EntityRef,
    ) -> Result<(), PlayError> {
        self.0
            .produce(context, actor, ability, source)
            .unwrap_or(Err(PlayError::UnsupportedPayment(ability)))
    }
}

#[test]
#[ignore = "requires the real V136 491 candidate at TCG_RIFTBOUND_LEGEND_RESOURCES_PACK"]
fn actual_legend_activations_exhaust_preserve_priority_and_rollback_overflow() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    assert_eq!(pack.header.snapshot_id, SNAPSHOT);
    for scope in [
        SpendingScope::Spell,
        SpendingScope::Gear,
        SpendingScope::Showdown,
    ] {
        let mut fixture = Fixture::new(&pack);
        let card = scope.card().unwrap();
        let source = fixture.place(card, A, SeatZone::Legend);
        fixture.place(card, B, SeatZone::Legend);
        fixture.place(card, A, SeatZone::Base);
        let action = LegendResourceAction {
            source,
            scope,
            credit: ActivationCredit::Fixed(1),
            banish: None,
        };
        assert_eq!(fixture.options(A, None), [action]);
        assert!(fixture.options(B, None).is_empty());
        assert_eq!(action.projection().aux, scope as u16);

        fixture
            .priority
            .open_showdown(fixture.zones.fields[0], B, false)
            .unwrap();
        fixture.priority.pass(B).unwrap();
        assert_eq!(fixture.priority.window(), Window::ShowdownFocus(A));
        assert_eq!(fixture.priority.consecutive_passes(), 1);
        let resource = fixture.rules.resource_id(scope).unwrap();
        fixture.pools.set(A, resource, u32::MAX).unwrap();
        assert!(matches!(fixture.commit(action),
            Err(LegendResourceError::Payment(PlayError::ResourceOverflow { seat: A, resource: id })) if id == resource));
        assert_eq!(
            fixture.world.resolve_entity(source).unwrap().orientation,
            READY
        );
        assert_eq!(fixture.pools.amount(A, resource), Some(u32::MAX));
        assert_eq!(fixture.priority.consecutive_passes(), 1);
        fixture.pools.set(A, resource, 0).unwrap();
        let added = fixture.commit(action).unwrap();
        assert_eq!(
            added.receipt.stages,
            [vec![
                PaymentFact::Objects {
                    action: LEGEND_RESOURCE_ACTION,
                    selected: vec![source]
                },
                PaymentFact::Produced {
                    seat: A,
                    resource,
                    amount: 1
                },
            ]]
        );
        assert_eq!(
            fixture.world.resolve_entity(source).unwrap().orientation,
            EXHAUSTED
        );
        assert_eq!(fixture.pools.amount(A, resource), Some(1));
        assert_eq!(fixture.pools.amount(B, resource), Some(0));
        assert!(fixture.options(A, None).is_empty());
        assert_eq!(fixture.priority.consecutive_passes(), 1);
        assert!(fixture.priority.chain().is_empty());
        assert_eq!(fixture.priority.pass(A).unwrap(), Window::FinishShowdown);
    }
}

#[test]
#[ignore = "requires the signed 689-slot tournament pack at TCG_RIFTBOUND_LEGEND_RESOURCES_PACK"]
fn signed_board_credits_require_a_ready_controlled_source_in_play() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut fixture = Fixture::new(&pack);
    let source = fixture.place("riftbound:seal-of-discord", A, SeatZone::Base);
    fixture.place("riftbound:seal-of-discord", A, SeatZone::Hand);
    fixture.place("riftbound:seal-of-focus", B, SeatZone::Base);
    let action = LegendResourceAction {
        source,
        scope: SpendingScope::Board,
        credit: ActivationCredit::Fixed(1),
        banish: None,
    };
    assert_eq!(fixture.options(A, None), [action]);
    assert!(fixture.options(B, None).is_empty());

    let credit = fixture.commit(action).unwrap();
    let chaos = ResourceId(
        u8::try_from(pack_symbol(pack.body, "resource", "power_chaos").unwrap()).unwrap(),
    );
    assert_eq!(credit.resource, chaos);
    assert_eq!(fixture.pools.amount(A, chaos), Some(1));
    assert_eq!(
        fixture.world.resolve_entity(source).unwrap().orientation,
        EXHAUSTED
    );
    assert!(fixture.options(A, None).is_empty());
    assert!(fixture.commit(action).is_err());

    let gold = fixture.place("riftbound:gold", A, SeatZone::Base);
    let action = LegendResourceAction {
        source: gold,
        scope: SpendingScope::Board,
        credit: ActivationCredit::Fixed(1),
        banish: None,
    };
    let wild = ResourceId(
        u8::try_from(pack_symbol(pack.body, "resource", "power_wild").unwrap()).unwrap(),
    );
    fixture.pools.set(A, wild, u32::MAX).unwrap();
    assert!(fixture.commit(action).is_err());
    assert_eq!(
        fixture.world.resolve_entity(gold).unwrap().orientation,
        READY
    );
    fixture.pools.set(A, wild, 0).unwrap();
    assert_eq!(fixture.commit(action).unwrap().resource, wild);
    assert_eq!(fixture.world.resolve_entity(gold), None);
    assert_eq!(fixture.pools.amount(A, wild), Some(1));
}

#[test]
#[ignore = "requires the real V136 491 candidate at TCG_RIFTBOUND_LEGEND_RESOURCES_PACK"]
fn actual_scopes_pay_only_the_matching_printed_spell_gear_or_showdown_price() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let smite = printed_box(pack.body, card(pack.body, "riftbound:smite")).unwrap();
    let henge = printed_box(pack.body, card(pack.body, "riftbound:ancient-henge")).unwrap();
    let incinerate = printed_box(pack.body, card(pack.body, "riftbound:incinerate")).unwrap();
    assert_eq!(
        smite.power,
        PowerRequirement::OneOf {
            amount: 1,
            domains: crate::resources::DomainList::single(RuneDomain::Fury)
        }
    );
    assert_eq!(
        henge.power,
        PowerRequirement::OneOf {
            amount: 1,
            domains: crate::resources::DomainList::single(RuneDomain::Body)
        }
    );
    let dirk = card(pack.body, "riftbound:serrated-dirk");
    let slots = &pack.body.cards[dirk.0 as usize].slots;
    let first = slots.start.to_native();
    let equip = (first..first + slots.len.to_native())
        .filter_map(|slot| read_activation_spec(pack.body, dirk, slot).ok().flatten())
        .find(|activation| activation.id.value == "rules-equip")
        .unwrap();
    let [stage] = equip.cost.stages.as_slice() else {
        panic!("expected one Equip payment stage")
    };
    let [
        PaymentRef::Resource {
            resource: equip_resource,
            amount,
            ..
        },
    ] = stage.payments.as_slice()
    else {
        panic!("expected the archived Fury Equip fee");
    };
    assert_eq!(equip_resource.name, "power_fury");

    for (scope, purpose, cost, count) in [
        (SpendingScope::Spell, SpendPurpose::Spell, &smite, 3),
        (SpendingScope::Gear, SpendPurpose::GearPlay, &henge, 3),
        (SpendingScope::Gear, SpendPurpose::GearAbility, &smite, 0),
        (SpendingScope::Showdown, SpendPurpose::Spell, &incinerate, 1),
    ] {
        let mut fixture = Fixture::new(&pack);
        let source = fixture.place(scope.card().unwrap(), A, SeatZone::Legend);
        for _ in 0..count {
            fixture.place("riftbound:mind-rune", A, SeatZone::Runes);
        }
        let actual_equip_fee;
        let cost = if purpose == SpendPurpose::GearAbility {
            let view = fixture.board.expressions(&fixture.world);
            let eval = EvalContext {
                program: equip.program(),
                pack: pack.body,
                host: &view,
                registers: &EMPTY_BINDINGS,
                inputs: &EMPTY_BINDINGS,
                targets: &EMPTY_TARGETS,
                actor: A,
                source,
            };
            actual_equip_fee = BoxCost {
                energy: 0,
                power: PowerRequirement::OneOf {
                    amount: u32::try_from(eval.int(amount.index).unwrap()).unwrap(),
                    domains: crate::resources::DomainList::single(RuneDomain::Fury),
                },
            };
            &actual_equip_fee
        } else {
            cost
        };
        let action = LegendResourceAction {
            source,
            scope,
            credit: ActivationCredit::Fixed(1),
            banish: None,
        };
        assert!(fixture.quote(cost, purpose).is_none());
        if scope == SpendingScope::Showdown {
            assert!(fixture.options(A, Some(purpose)).is_empty());
        } else {
            assert_eq!(fixture.options(A, Some(purpose)), [action]);
        }
        let resource = fixture.commit(action).unwrap().resource;
        assert_eq!(fixture.pools.amount(A, resource), Some(1));
        let wrong = if scope == SpendingScope::Spell {
            SpendPurpose::GearPlay
        } else {
            SpendPurpose::Spell
        };
        if scope == SpendingScope::Showdown {
            assert!(fixture.quote(cost, purpose).is_none());
            fixture
                .priority
                .open_showdown(fixture.zones.fields[0], A, false)
                .unwrap();
            assert!(fixture.quote(cost, SpendPurpose::Other).is_some());
        } else {
            assert!(fixture.quote(cost, wrong).is_none());
        }
        let pooled_before_quote = fixture.pools.clone();
        let quote = fixture.quote(cost, purpose).unwrap();
        assert_eq!(fixture.pools, pooled_before_quote);
        let receipt = fixture.pay(source, &quote);
        assert_eq!(receipt.spent_amount(A, resource), 1);
        assert_eq!(fixture.pools.amount(A, resource), Some(0));
        let zone = fixture.zones.owned(A, SeatZone::Runes).unwrap();
        assert_eq!(fixture.world.members(zone).unwrap().len(), count);

        let experience =
            ResourceId(pack_symbol(pack.body, "resource", "experience").unwrap() as u8);
        fixture.pools.set(A, experience, 7).unwrap();
        fixture.pools.set(B, resource, 1).unwrap();
        fixture.rules.clear_turn(&mut fixture.pools).unwrap();
        assert_eq!(fixture.pools.amount(A, experience), Some(7));
        assert_eq!(fixture.pools.amount(B, resource), Some(0));
    }
}
