use std::fs;

use tcg_core::{EntityState, play::PaymentFact, random::Xoshiro256PlusPlus};
use tcg_pack::{
    DeckSpec, PackView,
    game_pack::{PackBytes, read_pack},
};

use crate::{
    setup::{Opening, READY},
    turn::EXHAUSTED,
};

use super::*;

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();

fn put(
    pack: &ArchivedGamePack,
    world: &mut WorldState,
    zone: ZoneId,
    slug: &str,
    orientation: u8,
) -> EntityRef {
    let id = format!("riftbound:{slug}");
    let definition = pack
        .cards
        .iter()
        .position(|card| pack.strings[card.card_id.to_native() as usize].as_str() == id)
        .map(|index| tcg_core::CardDefId(index as u32))
        .unwrap();
    let location = Location {
        zone,
        slot: world.members(zone).unwrap().len() as u16,
    };
    let entity = world
        .add_entity(
            EntityState {
                owner: A,
                controller: A,
                definition,
                orientation,
                ..EntityState::default()
            },
            location,
        )
        .unwrap();
    world.bind_entity(entity).unwrap()
}

fn actual_layout(pack: &PackView<'_>) -> (WorldState, Zones) {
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
        let request = opening.observe(seat).unwrap().request_id.unwrap();
        opening.submit_mulligan(seat, request, &[]).unwrap();
    }
    opening.finish_empty_beginning().unwrap();
    let played = opening.into_first_main().unwrap();
    let mut world = WorldState::new(2).unwrap();
    for id in 0..played.world.zone_count() {
        world
            .add_zone(played.world.zone(ZoneId(id)).unwrap())
            .unwrap();
    }
    (world, played.zones)
}

fn archive() -> PackBytes {
    let path = std::env::var_os("TCG_RIFTBOUND_HIDDEN_PACK").unwrap();
    let file = fs::read(path).unwrap();
    let mut bytes = PackBytes::with_capacity(file.len());
    bytes.extend_from_slice(&file);
    bytes
}

fn sites(zones: Zones, controllers: [Option<SeatId>; 2]) -> [HiddenSite; 2] {
    std::array::from_fn(|i| {
        BattlefieldControl {
            site: zones.fields[i],
            controller: controllers[i],
        }
        .into()
    })
}

fn observe(hidden: &HiddenCards<'_>, world: &WorldState, cache: &mut ObservationCache) {
    cache
        .rebuild(world, None, |viewer, source, location, zone| {
            hidden.visibility(viewer, source, location, zone)
        })
        .unwrap();
}

#[test]
#[ignore = "requires the signed V136 candidate at TCG_RIFTBOUND_HIDDEN_PACK"]
fn v136_paid_placement_preserves_owner_and_opponent_back_handles() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    assert_eq!(
        pack.header.snapshot_id,
        "6fb29fefb7c5c3370b143f515fb5c676ca52ef8f023cd3a84f3587a9a6b15b5f"
    );
    for (slug, origin) in [
        ("pakaa-cub", SeatZone::Hand),
        ("teemo-scout", SeatZone::Champion),
    ] {
        let (mut world, zones) = actual_layout(&pack);
        let origin = zones.owned(A, origin).unwrap();
        let source = put(pack.body, &mut world, origin, slug, READY);
        let runes_zone = zones.owned(A, SeatZone::Runes).unwrap();
        let rune_deck = zones.owned(A, SeatZone::RuneDeck).unwrap();
        let ready = put(pack.body, &mut world, runes_zone, "mind-rune", READY);
        let used = put(pack.body, &mut world, runes_zone, "order-rune", EXHAUSTED);
        let hand = zones.owned(A, SeatZone::Hand).unwrap();
        let ordinary = put(pack.body, &mut world, hand, "veteran-poro", READY);
        let other_hidden = put(pack.body, &mut world, hand, "consult-the-past", READY);
        let priority = Priority::<()>::new(A).unwrap();
        let [site, enemy] = zones.fields;
        let controlled = sites(zones, [Some(A), Some(B)]);
        let window = HideWindow {
            priority: &priority,
            turn: 17,
            sites: &controlled,
        };
        let mut hidden = HiddenCards::from_pack(pack.body, zones).unwrap();
        let mut owner = ObservationCache::new(A);
        let mut opponent = ObservationCache::new(B);
        observe(&hidden, &world, &mut owner);
        observe(&hidden, &world, &mut opponent);
        let owner_handle = previous_handle(&owner, &world, source).unwrap();
        let previous = previous_handle(&opponent, &world, source);
        assert_eq!(previous.is_some(), slug == "teemo-scout");

        let mut pools = ResourcePools::default();
        let runes = RuneRules::read(&pack, zones).unwrap();
        let mut context = HideContext {
            world: &mut world,
            pools: &mut pools,
            runes: &runes,
        };
        let choice = HideChoice {
            actor: A,
            source,
            site,
        };
        let options = hidden.options(&context, &window, A);
        let all_from_hand = if slug == "pakaa-cub" {
            [source, other_hidden]
        } else {
            [other_hidden, source]
        };
        assert_eq!(
            options,
            all_from_hand.map(|source| HideOption {
                choice: HideChoice { source, ..choice },
                power: 1
            })
        );
        assert!(hidden.options(&context, &window, B).is_empty());
        assert!(matches!(
            hidden.quote(
                &context,
                &window,
                HideChoice {
                    site: enemy,
                    ..choice
                }
            ),
            Err(HideError::Site)
        ));
        assert!(matches!(
            hidden.quote(
                &context,
                &window,
                HideChoice {
                    source: ordinary,
                    ..choice
                }
            ),
            Err(HideError::Source)
        ));
        assert_eq!(hidden.quote(&context, &window, choice).unwrap().power, 1);
        assert_eq!(
            owner.resolve_handle(context.world, owner_handle),
            Some(source)
        );
        assert_eq!(previous_handle(&opponent, context.world, source), previous);
        let paid = hidden
            .commit(&mut context, &window, choice, Some(&opponent))
            .unwrap();
        assert_eq!(paid.record.source, source);
        assert_eq!(
            paid.record.placement,
            Placement {
                locked_zone: site,
                turn: 17
            }
        );
        assert_eq!(
            paid.payment.spent_amount(A, runes.power(RuneDomain::Order)),
            1
        );
        assert_eq!(context.world.locate(used.entity).unwrap().zone, rune_deck);
        assert_eq!(
            context.world.resolve_entity(ready).unwrap().orientation,
            READY
        );
        assert!(
            paid.payment
                .stages
                .iter()
                .flatten()
                .any(|fact| matches!(fact,
            PaymentFact::Activated { source, .. } if *source == used))
        );
        assert_eq!(
            context.world.resolve_entity(source).unwrap().orientation,
            FACE_DOWN
        );
        assert!(matches!(
            hidden.commit(
                &mut context,
                &window,
                HideChoice {
                    source: other_hidden,
                    ..choice
                },
                None
            ),
            Err(HideError::Occupied)
        ));
        assert_eq!(priority.window(), Window::Main(A));
        assert!(priority.chain().is_empty());
        assert!(
            hidden
                .ready_to_reveal(context.world, &window, A)
                .next()
                .is_none()
        );

        let private = zones.concealed[0];
        observe(&hidden, context.world, &mut owner);
        observe(&hidden, context.world, &mut opponent);
        assert_eq!(
            owner.observe_view().cards_in(private).unwrap()[0].handle,
            owner_handle
        );
        assert!(hidden.observed_backs(context.world, A).next().is_none());
        assert_eq!(
            opponent.observe_view().zones[usize::from(private.0)].total,
            1
        );
        assert!(
            opponent
                .observe_view()
                .cards_in(private)
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            hidden.observed_backs(context.world, B).collect::<Vec<_>>(),
            [HiddenBack {
                actor: A,
                site,
                private_zone: private,
                handle: previous.map_or(
                    HiddenBackHandle::Placed(NonZeroU32::MIN),
                    HiddenBackHandle::Prior
                ),
            }]
        );
        if let Some(handle) = previous {
            assert!(opponent.resolve_handle(context.world, handle).is_none());
        }

        let mut enemy_turn = Priority::<()>::new(B).unwrap();
        enemy_turn.open_showdown(site, B, false).unwrap();
        let focus = HideWindow {
            priority: &enemy_turn,
            turn: 18,
            sites: &controlled,
        };
        assert!(
            hidden
                .ready_to_reveal(context.world, &focus, A)
                .next()
                .is_none()
        );
        assert!(hidden.options(&context, &focus, B).is_empty());
        enemy_turn.pass(B).unwrap();
        let focus = HideWindow {
            priority: &enemy_turn,
            turn: 18,
            sites: &controlled,
        };
        assert_eq!(
            hidden.ready_to_reveal(context.world, &focus, A).next(),
            Some(paid.record)
        );
        enemy_turn.announce(A, Timing::Reaction, ()).unwrap();
        let reaction = HideWindow {
            priority: &enemy_turn,
            turn: 18,
            sites: &controlled,
        };
        assert_eq!(
            hidden.ready_to_reveal(context.world, &reaction, A).next(),
            Some(paid.record)
        );
        assert!(hidden.options(&context, &reaction, A).is_empty());
        let blocked = [
            HiddenSite {
                can_reveal: false,
                ..controlled[0]
            },
            controlled[1],
        ];
        let unavailable = HideWindow {
            sites: &blocked,
            ..reaction
        };
        assert!(
            hidden
                .ready_to_reveal(context.world, &unavailable, A)
                .next()
                .is_none()
        );

        context
            .world
            .move_entity(
                source.entity,
                Location {
                    zone: hand,
                    slot: 0,
                },
                IncarnationChange::Advance,
            )
            .unwrap();
        hidden.prune_moved(context.world);
        assert!(hidden.observed_backs(context.world, B).next().is_none());
        assert!(matches!(
            hidden.commit(&mut context, &window, choice, None),
            Err(HideError::Source)
        ));
        assert_eq!(
            context.world.resolve_entity(ready).unwrap().orientation,
            READY
        );
    }
}
