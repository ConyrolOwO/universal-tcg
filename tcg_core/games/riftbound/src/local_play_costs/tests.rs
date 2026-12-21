use std::fs;

use tcg_core::{
    EntityState, Location, WorldState, play::ResourcePools, random::Xoshiro256PlusPlus,
};
use tcg_pack::{
    DeckSpec, PackView,
    game_pack::{PackBytes, read_pack},
};

use crate::{
    board_view::{BoardFacts, BoardModel, BoardServices},
    deployment::{
        AnnouncedDeployment, DeploymentChoice, DeploymentContext, DeploymentState, Deployments,
    },
    history::TurnHistory,
    priority::Priority,
    resources::{RuneDomain, RuneRules, printed_box},
    setup::{Opening, READY, SeatZone},
};

use super::*;

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();

fn put(
    pack: &ArchivedGamePack,
    world: &mut WorldState,
    key: &str,
    owner: SeatId,
    zone: ZoneId,
) -> EntityRef {
    let key = format!("riftbound:{key}");
    let definition = pack
        .cards
        .iter()
        .position(|card| pack.strings[card.card_id.to_native() as usize].as_str() == key)
        .map(|index| CardDefId(index as u32))
        .unwrap();
    let location = Location {
        zone,
        slot: world.members(zone).unwrap().len() as u16,
    };
    let entity = world
        .add_entity(
            EntityState {
                definition,
                owner,
                controller: owner,
                orientation: READY,
                ..EntityState::default()
            },
            location,
        )
        .unwrap();
    world.bind_entity(entity).unwrap()
}

struct DeploymentBoard<'p> {
    model: BoardModel<'p>,
    facts: BoardFacts,
    history: TurnHistory,
}

impl DeploymentState for DeploymentBoard<'_> {
    fn expressions<'a>(&'a self, world: &'a WorldState) -> impl ExprHost + 'a {
        self.model.view(
            world,
            BoardServices {
                history: &self.history,
                resources: None,
                facts: &self.facts,
            },
        )
    }

    fn battlefield_controller(&self, _world: &WorldState, _zone: ZoneId) -> Option<SeatId> {
        Some(A)
    }

    fn has_played_permanent_at(&self, actor: SeatId, source: EntityRef) -> bool {
        self.history.has_played_permanent_at(actor, source)
    }
}

fn live_layout(pack: &PackView<'_>) -> (WorldState, Zones) {
    let raw: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../../tcg_database/games/riftbound/decks/tournament/manila-05.json"
    ))
    .unwrap();
    let deck: DeckSpec = serde_json::from_value(raw["deck"].clone()).unwrap();
    let mut opening = Opening::new(
        pack,
        [&deck, &deck],
        Some(A),
        Xoshiro256PlusPlus::from_seed(1),
    )
    .unwrap();
    for seat in [A, B] {
        let id = opening.observe(seat).unwrap().request_id.unwrap();
        opening.submit_mulligan(seat, id, &[]).unwrap();
    }
    opening.finish_empty_beginning().unwrap();
    let entry = opening.into_first_main().unwrap();
    let mut world = WorldState::new(2).unwrap();
    for id in 0..entry.world.zone_count() {
        world
            .add_zone(entry.world.zone(ZoneId(id)).unwrap())
            .unwrap();
    }
    (world, entry.zones)
}

#[test]
#[ignore = "requires the signed V136 destination price at TCG_RIFTBOUND_LOCAL_COST_PACK"]
fn archive_hunters_circle_shares_first_play_between_units_and_gear_at_its_site() {
    let file = std::env::var_os("TCG_RIFTBOUND_LOCAL_COST_PACK").unwrap();
    let data = fs::read(file).unwrap();
    let mut bytes = PackBytes::with_capacity(data.len());
    bytes.extend_from_slice(&data);
    let pack = read_pack(&bytes).unwrap();
    assert_eq!(
        pack.header.snapshot_id,
        "6fb29fefb7c5c3370b143f515fb5c676ca52ef8f023cd3a84f3587a9a6b15b5f"
    );
    for first_is_gear in [false, true] {
        let (mut world, zones) = live_layout(&pack);
        let [other, site] = zones.fields;
        let marker = put(
            pack.body,
            &mut world,
            "hunters-circle",
            B,
            zones.battlefield_cards,
        );
        put(
            pack.body,
            &mut world,
            "ornn-s-forge",
            A,
            zones.battlefield_cards,
        );
        let hand = zones.owned(A, SeatZone::Hand).unwrap();
        let unit = put(pack.body, &mut world, "navori-scout", A, hand);
        let gear = put(pack.body, &mut world, "blossoming-dreamroot", A, hand);
        let token = put(pack.body, &mut world, "recruit", A, site);
        for _ in 0..6 {
            for slug in ["mind-rune", "order-rune", "body-rune"] {
                put(
                    pack.body,
                    &mut world,
                    slug,
                    A,
                    zones.owned(A, SeatZone::Runes).unwrap(),
                );
            }
        }
        let mut facts = BoardFacts::default();
        let relation = pack_symbol(pack.body, "relation", "site").unwrap();
        facts.set_associated_zone(marker, relation, Some(site));
        // A public marker with no controller still gives either active player the rule.
        facts.set_site_controller(marker, None);
        let mut board = DeploymentBoard {
            model: BoardModel::from_archive(pack.body).unwrap(),
            facts,
            history: TurnHistory::from_pack(pack.body, 2).unwrap(),
        };
        let runes = RuneRules::read(&pack, zones).unwrap();
        let deployments = Deployments::from_pack(pack.body, zones).unwrap();
        let local = deployments.local_play_costs();
        let mut pools = ResourcePools::default();
        let mut priority = Priority::<AnnouncedDeployment>::new(A).unwrap();
        let price = |object: EntityRef| {
            printed_box(pack.body, world.resolve_entity(object).unwrap().definition)
                .unwrap()
                .energy
        };
        let (unit_price, gear_price) = (price(unit), price(gear));
        assert_eq!(gear_price, 2);

        let taxable_gear = PlayCostDestination {
            actor: A,
            active: A,
            object: gear,
            destination: site,
        };
        let token_play = PlayCostDestination {
            object: token,
            ..taxable_gear
        };
        {
            let view = board.expressions(&world);
            assert_eq!(
                local
                    .matching_first_play_sources(&view, taxable_gear)
                    .unwrap(),
                [marker]
            );
            assert_eq!(
                local
                    .matching_first_play_sources(&view, token_play)
                    .unwrap(),
                [marker]
            );
            assert_eq!(
                local
                    .quote(&view, token_play, u32::from(runes.energy().0), 0, |_| false)
                    .unwrap(),
                0
            );
            for request in [
                PlayCostDestination {
                    active: B,
                    ..taxable_gear
                },
                PlayCostDestination {
                    destination: other,
                    ..taxable_gear
                },
            ] {
                assert!(
                    local
                        .matching_first_play_sources(&view, request)
                        .unwrap()
                        .is_empty()
                );
            }
            assert_eq!(
                local
                    .matching_first_play_sources(
                        &view,
                        PlayCostDestination {
                            actor: B,
                            active: B,
                            ..taxable_gear
                        }
                    )
                    .unwrap(),
                [marker]
            );
        }
        assert!(!board.history.has_played_permanent_at(A, marker));

        let (first, first_price, second, second_price) = if first_is_gear {
            (gear, gear_price, unit, unit_price)
        } else {
            (unit, unit_price, gear, gear_price)
        };
        let choice = |source, destination| DeploymentChoice {
            actor: A,
            source,
            destination,
            accelerate: false,
        };
        let recorded = {
            let mut context = DeploymentContext {
                world: &mut world,
                pools: &mut pools,
                runes: &runes,
                board: &board,
            };
            for (source, price) in [(unit, unit_price), (gear, gear_price)] {
                let receipt = deployments
                    .quote(&mut context, &priority, choice(source, site))
                    .unwrap();
                assert_eq!(
                    receipt.spent_amount(A, runes.energy()),
                    price.saturating_sub(1)
                );
                let offsite = deployments
                    .quote(&mut context, &priority, choice(source, other))
                    .unwrap();
                assert_eq!(offsite.spent_amount(A, runes.energy()), price);
            }
            assert_eq!(context.world.locate(first.entity).unwrap().zone, hand);
            assert!(!board.history.has_played_permanent_at(A, marker));
            let id = deployments
                .announce(&mut context, &mut priority, choice(first, site))
                .unwrap();
            let paid = &priority.chain()[0].payload.paid;
            assert_eq!(
                paid.receipt.spent_amount(A, runes.energy()),
                first_price.saturating_sub(1)
            );
            // Signed Gear prices have no Power and the Energy discount leaves it so.
            if first_is_gear {
                assert_eq!(
                    paid.receipt.spent_amount(A, runes.power(RuneDomain::Mind)),
                    0
                );
            }
            let recorded = local
                .matching_first_play_sources(
                    &board.expressions(context.world),
                    PlayCostDestination {
                        object: paid.source,
                        ..taxable_gear
                    },
                )
                .unwrap();
            priority.begin_resolution(id).unwrap();
            deployments
                .finish_entry(&mut context, &priority, id, &priority.chain()[0].payload)
                .unwrap();
            priority.finish_resolution(id).unwrap();
            priority.finish_cleanup(id).unwrap();
            recorded
        };
        assert_eq!(recorded, [marker]);
        board.history.record_permanent_at(A, marker).unwrap();
        assert!(!board.history.has_played_permanent_at(B, marker));
        let price_now =
            |board: &DeploymentBoard<'_>, world: &mut WorldState, pools: &mut ResourcePools| {
                let mut context = DeploymentContext {
                    world,
                    pools,
                    runes: &runes,
                    board,
                };
                deployments
                    .quote(&mut context, &priority, choice(second, site))
                    .unwrap()
                    .spent_amount(A, runes.energy())
            };
        assert_eq!(price_now(&board, &mut world, &mut pools), second_price);
        board.history.start_turn();
        assert_eq!(
            price_now(&board, &mut world, &mut pools),
            second_price.saturating_sub(1)
        );
        // A completed token is a first permanent at the same site even when its own cost is zero.
        board.history.record_permanent_at(A, marker).unwrap();
        assert_eq!(price_now(&board, &mut world, &mut pools), second_price);
    }
}
