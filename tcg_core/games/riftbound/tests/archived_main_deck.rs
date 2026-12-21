use std::{env, error::Error, fs, num::NonZeroU32};

use tcg_core::{
    IncarnationChange, Location, SeatId,
    random::{ScriptedRng, Xoshiro256PlusPlus},
};
use tcg_pack::{DeckSpec, read_pack};
use tcg_riftbound::{
    main_deck::{DeckAction, DeckEvent, DeckRequest, VisibleDeckEvent, take},
    points::{PointAward, PointOutcome, PointReason, ScoreTrack},
    setup::{Opening, OpeningProgress, SeatZone},
};

#[test]
#[ignore = "requires the actual frozen Standard candidate at TCG_RIFTBOUND_PACK"]
fn main_deck_recycles_atomically_and_repeated_burn_out_cannot_be_prevented()
-> Result<(), Box<dyn Error>> {
    let bytes = fs::read(env::var_os("TCG_RIFTBOUND_PACK").expect("set TCG_RIFTBOUND_PACK"))?;
    let pack = read_pack(&bytes)?;
    let raw: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../tcg_database/games/riftbound/decks/tournament/budapest-ornn.json"
    ))?;
    let deck: DeckSpec = serde_json::from_value(raw["deck"].clone())?;
    let [a, b] = [0, 1].map(|index| SeatId::new(index).unwrap());
    let mut opening = Opening::new(
        &pack,
        [&deck, &deck],
        Some(a),
        Xoshiro256PlusPlus::from_seed(2402),
    )?;
    for seat in [a, b] {
        let OpeningProgress::Mulligan { actor, request_id } = opening.advance() else {
            panic!("expected the corresponding setup choice")
        };
        assert_eq!(actor, seat);
        opening.submit_mulligan(seat, request_id, &[])?;
    }
    let entry = opening.into_beginning().expect("opening reached Beginning");
    let zones = entry.zones;
    let mut world = entry.world;
    let [main, trash, banish, hand] = [
        SeatZone::Deck,
        SeatZone::Trash,
        SeatZone::Banish,
        SeatZone::Hand,
    ]
    .map(|role| zones.owned(a, role).unwrap());
    let physical = world.members(main).unwrap().to_vec();
    let first = physical[0];

    for (index, &entity) in physical.iter().enumerate().skip(1) {
        let to = if index <= 3 { trash } else { banish };
        let slot = world.members(to).unwrap().len() as u16;
        world.move_entity(
            entity,
            Location { zone: to, slot },
            IncarnationChange::Advance,
        )?;
    }
    let request = DeckRequest {
        player: a,
        action: DeckAction::Burn,
        count: 2,
        check_victory_after: false,
        victory_threshold: NonZeroU32::new(8).unwrap(),
        prevent_burn_out_points: false,
    };
    let mut scores = ScoreTrack::new(2, &zones.fields)?;
    let mut exhausted_rng = ScriptedRng::new(&[]);
    let original_trash = world.members(trash).unwrap().to_vec();
    let old_reference = world.bind_entity(first);
    assert!(take(&mut world, &mut scores, &mut exhausted_rng, zones, request).is_err());
    assert_eq!(world.members(main).unwrap(), &[first]);
    assert_eq!(world.members(trash).unwrap(), original_trash);
    assert_eq!(world.bind_entity(first), old_reference);
    assert_eq!(scores.points(b)?, 0);
    assert_eq!(exhausted_rng.cursor(), 0);

    let tape = [u64::MAX; 4];
    let mut rng = ScriptedRng::new(&tape);
    let outcome = take(&mut world, &mut scores, &mut rng, zones, request)?;
    assert_eq!(outcome.count, 2);
    assert_eq!(outcome.winner, None);
    let [
        DeckEvent::Taken { cards: initial, .. },
        DeckEvent::Shuffled,
        DeckEvent::BurnOut { recycled: 4 },
        DeckEvent::Recycled(recycled),
        DeckEvent::Points(PointOutcome::Gained { total: 1, .. }),
        DeckEvent::Taken { cards: second, .. },
    ] = outcome.events.as_slice()
    else {
        panic!("unexpected Burn Out order: {:?}", outcome.events)
    };
    assert_eq!(initial[0].object.entity, first);
    assert_eq!(
        recycled
            .iter()
            .map(|card| card.object.entity)
            .collect::<Vec<_>>(),
        [physical[1], physical[2], physical[3], first]
    );
    assert_eq!(second[0].object.entity, physical[1]);
    assert_eq!(
        world.members(main).unwrap(),
        &[physical[2], physical[3], first]
    );
    assert_eq!(rng.cursor(), 3);
    assert_eq!(
        outcome.visible_to(b).next(),
        Some(VisibleDeckEvent::Taken {
            action: DeckAction::Burn,
            count: 1,
            cards: vec![initial[0].definition],
        })
    );

    let draw = take(
        &mut world,
        &mut scores,
        &mut rng,
        zones,
        DeckRequest {
            action: DeckAction::Draw,
            count: 1,
            ..request
        },
    )?;
    let card = world
        .entity(*world.members(hand).unwrap().last().unwrap())
        .unwrap();
    assert_eq!(
        draw.visible_to(a).next(),
        Some(VisibleDeckEvent::Taken {
            action: DeckAction::Draw,
            count: 1,
            cards: vec![card.definition],
        })
    );
    assert_eq!(
        draw.visible_to(b).next(),
        Some(VisibleDeckEvent::Taken {
            action: DeckAction::Draw,
            count: 1,
            cards: Vec::new(),
        })
    );

    for zone in [main, trash] {
        for entity in world.members(zone).unwrap().to_vec() {
            let slot = world.members(banish).unwrap().len() as u16;
            world.move_entity(
                entity,
                Location { zone: banish, slot },
                IncarnationChange::Advance,
            )?;
        }
    }
    scores.gain_points(
        PointAward {
            actor: b,
            amount: 5,
            reason: PointReason::CardEffect,
            site: None,
        },
        false,
        false,
    )?;
    let before_cursor = rng.cursor();
    let outcome = take(
        &mut world,
        &mut scores,
        &mut rng,
        zones,
        DeckRequest {
            prevent_burn_out_points: true,
            ..request
        },
    )?;
    assert_eq!(outcome.winner, Some(b));
    assert_eq!(outcome.count, 0);
    assert!(matches!(
        outcome.events.as_slice(),
        [
            DeckEvent::BurnOut { recycled: 0 },
            DeckEvent::Points(PointOutcome::Prevented(_)),
            DeckEvent::BurnOut { recycled: 0 },
            DeckEvent::Points(PointOutcome::Gained { total: 7, .. }),
            DeckEvent::BurnOut { recycled: 0 },
            DeckEvent::Points(PointOutcome::Gained { total: 8, .. }),
        ]
    ));
    assert_eq!(rng.cursor(), before_cursor);
    Ok(())
}
