use std::fs;

#[path = "unit_destinations_tests/ambush_tests.rs"]
mod ambush_tests;

use tcg_core::{EntityState, IncarnationChange, random::Xoshiro256PlusPlus};
use tcg_pack::{
    DeckSpec,
    game_pack::{PackBytes, read_pack},
};

use crate::{
    ballots::PriorityActionKind,
    predict::PredictActionKind,
    resources::RuneDomain,
    setup::{Opening, READY},
    turn::EXHAUSTED,
};

use super::*;

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const POLICY: FizzlePolicy = FizzlePolicy::KeepIndependentEffects;

fn archive() -> PackBytes {
    let path = std::env::var_os("TCG_RIFTBOUND_UNIT_DESTINATION_PACK").unwrap();
    let file = fs::read(path).unwrap();
    let mut bytes = PackBytes::with_capacity(file.len());
    bytes.extend_from_slice(&file);
    bytes
}

fn make_duel<'a>(pack: &tcg_pack::PackView<'a>) -> Duel<'a, Xoshiro256PlusPlus> {
    assert_eq!(
        pack.header.snapshot_id,
        "6fb29fefb7c5c3370b143f515fb5c676ca52ef8f023cd3a84f3587a9a6b15b5f"
    );
    let raw: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-ornn.json"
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
    for player in [A, B] {
        let request = opening.observe(player).unwrap().request_id.unwrap();
        opening.submit_mulligan(player, request, &[]).unwrap();
    }
    opening.finish_empty_beginning().unwrap();
    Duel::from_opening(pack, opening.into_first_main().unwrap()).unwrap()
}

fn place(
    duel: &mut Duel<'_, Xoshiro256PlusPlus>,
    slug: &str,
    owner: SeatId,
    zone: ZoneId,
) -> EntityRef {
    let key = format!("riftbound:{slug}");
    let definition = CardDefId(
        duel.pack
            .cards
            .iter()
            .position(|card| duel.pack.strings[card.card_id.to_native() as usize].as_str() == key)
            .unwrap() as u32,
    );
    let world = &mut duel.entry.world;
    let object = world
        .add_entity(
            EntityState {
                definition,
                owner,
                controller: owner,
                orientation: READY,
                keywords: duel.board.printed_keywords(definition).unwrap(),
                ..Default::default()
            },
            Location {
                zone,
                slot: world.members(zone).unwrap().len() as u16,
            },
        )
        .unwrap();
    world.bind_entity(object).unwrap()
}

fn fund(duel: &mut Duel<'_, Xoshiro256PlusPlus>, domain: RuneDomain) {
    duel.resources
        .set(A, duel.rules.runes.energy(), 12)
        .unwrap();
    duel.resources
        .set(A, duel.rules.runes.power(domain), 5)
        .unwrap();
}

fn normal_route(_: &WorldState, _: MoveRoute) -> RouteRule {
    RouteRule::default()
}

fn options(duel: &mut Duel<'_, Xoshiro256PlusPlus>, source: EntityRef) -> Vec<(u16, ZoneId)> {
    duel.invalidate_priority_ballot();
    duel.open_priority(normal_route, &[]).unwrap();
    let observer = &duel.entry.observers[0];
    observer
        .observe_view()
        .candidates
        .unwrap()
        .iter()
        .enumerate()
        .filter_map(|(index, candidate)| {
            let subject = candidate
                .subject
                .and_then(|handle| observer.resolve_handle(duel.world(), handle));
            (candidate.kind == PriorityActionKind::PlayUnit as u16 && subject == Some(source))
                .then_some((index as u16, ZoneId(candidate.aux as u8)))
        })
        .collect()
}

fn destinations(duel: &mut Duel<'_, Xoshiro256PlusPlus>, source: EntityRef) -> Vec<ZoneId> {
    options(duel, source)
        .into_iter()
        .map(|(_, zone)| zone)
        .collect()
}

fn play(
    duel: &mut Duel<'_, Xoshiro256PlusPlus>,
    source: EntityRef,
    site: ZoneId,
) -> (ChainId, EnteredDeployment) {
    let option = options(duel, source)
        .into_iter()
        .find(|&(_, zone)| zone == site)
        .unwrap()
        .0;
    let request = duel.priority_ballot().unwrap().request();
    let PrioritySubmission::Deployment(chain) = duel
        .submit_priority(A, PriorityResponse { request, option }, normal_route)
        .unwrap()
    else {
        panic!("the signed unit should announce through its ordinary choice");
    };
    let ChainProgress::CleaningUp {
        id,
        entered: Some(entered),
    } = duel.begin_chain_resolution(POLICY).unwrap()
    else {
        panic!("the signed unit should land at its declared destination");
    };
    assert_eq!(
        (
            chain,
            entered.object.entity,
            entered.destination,
            entered.orientation
        ),
        (id, source.entity, site, EXHAUSTED)
    );
    assert!(duel.turn.priority().showdown().is_none());
    (chain, entered)
}

#[test]
#[ignore = "requires the signed special destinations at TCG_RIFTBOUND_UNIT_DESTINATION_PACK"]
fn v136_default_open_placement_ignores_gear_but_checks_control_and_unit_occupancy() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = make_duel(&pack);
    fund(&mut duel, RuneDomain::Chaos);
    let zones = duel.zones();
    let [open, friendly] = zones.fields;
    let hand = zones.owned(A, SeatZone::Hand).unwrap();
    let base = zones.owned(A, SeatZone::Base).unwrap();
    let sneaky = place(&mut duel, "sneaky-deckhand", A, hand);
    let ordinary = place(&mut duel, "soaring-scout", A, hand);
    let gear = place(&mut duel, "blossoming-dreamroot", B, open);
    place(&mut duel, "veteran-poro", A, friendly);
    duel.fields[1].controller = Some(A);
    assert_eq!(destinations(&mut duel, sneaky), [base, friendly, open]);
    assert_eq!(destinations(&mut duel, ordinary), [base, friendly]);
    let (chain, _) = play(&mut duel, sneaky, open);
    assert_eq!(
        duel.finish_chain_cleanup(chain).unwrap(),
        Window::ShowdownFocus(A)
    );
    assert!(
        duel.turn
            .priority()
            .showdown()
            .is_some_and(|showdown| showdown.battlefield == open)
    );
    assert_eq!(duel.world().locate(gear.entity).unwrap().zone, open);
    assert_eq!(duel.battlefield_control()[0].controller, None);

    let mut duel = make_duel(&pack);
    fund(&mut duel, RuneDomain::Chaos);
    let source = place(&mut duel, "sneaky-deckhand", A, hand);
    duel.fields[0].controller = Some(B);
    assert_eq!(destinations(&mut duel, source), [base, friendly]);
    let defender = place(&mut duel, "veteran-poro", B, friendly);
    assert_eq!(destinations(&mut duel, source), [base]);
    let owner_base = zones.owned(B, SeatZone::Base).unwrap();
    let slot = duel.entry.world.members(owner_base).unwrap().len() as u16;
    duel.entry
        .world
        .move_entity(
            defender.entity,
            Location {
                zone: owner_base,
                slot,
            },
            IncarnationChange::Preserve,
        )
        .unwrap();
    assert_eq!(destinations(&mut duel, source), [base, friendly]);
}

#[test]
#[ignore = "requires the signed special destinations at TCG_RIFTBOUND_UNIT_DESTINATION_PACK"]
fn v136_occupied_enemy_placement_requires_a_unit_and_opens_combat() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    for slug in ["dauntless-vanguard", "deadbloom-predator"] {
        let mut duel = make_duel(&pack);
        fund(&mut duel, RuneDomain::Body);
        let zones = duel.zones();
        let [enemy, friendly] = zones.fields;
        let hand = zones.owned(A, SeatZone::Hand).unwrap();
        let base = zones.owned(A, SeatZone::Base).unwrap();
        let source = place(&mut duel, slug, A, hand);
        duel.fields[0].controller = Some(B);
        duel.fields[1].controller = Some(A);
        place(&mut duel, "blossoming-dreamroot", B, enemy);
        assert_eq!(destinations(&mut duel, source), [base, friendly]);
        let defender = place(&mut duel, "veteran-poro", B, enemy);
        assert_eq!(destinations(&mut duel, source), [base, friendly, enemy]);
        let (chain, entered) = play(&mut duel, source, enemy);
        assert!(
            duel.rules
                .movement
                .showdown_at(duel.world(), &duel.fields, A, enemy)
                .unwrap()
                .combat
        );
        assert_eq!(
            duel.finish_chain_cleanup(chain).unwrap(),
            Window::ShowdownFocus(A)
        );
        assert_eq!(duel.world().locate(defender.entity).unwrap().zone, enemy);
        let deflect = pack_symbol(duel.pack, "keyword", "Deflect").unwrap();
        assert_eq!(
            duel.view().has_keyword(entered.object, deflect),
            Some(slug == "deadbloom-predator")
        );
    }
}

#[test]
#[ignore = "requires signed Sai Scout at TCG_RIFTBOUND_UNIT_DESTINATION_PACK"]
fn v136_sai_scout_resolves_private_vision_before_opening_contest() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = make_duel(&pack);
    fund(&mut duel, RuneDomain::Chaos);
    let zones = duel.zones();
    let [enemy, open] = zones.fields;
    duel.fields[0].controller = Some(B);
    place(&mut duel, "veteran-poro", B, enemy);
    let hand = zones.owned(A, SeatZone::Hand).unwrap();
    let deck = zones.owned(A, SeatZone::Deck).unwrap();
    let before = duel.world().members(deck).unwrap().to_vec();
    let scout = place(&mut duel, "sai-scout", A, hand);
    let (_, entered) = play(&mut duel, scout, open);
    assert_eq!(duel.pending_triggers()[0].origin.source, entered.object);
    duel.begin_trigger_placement().unwrap();
    let vision = duel
        .place_trigger(
            A,
            0,
            Announcement {
                accepted: true,
                targets: Default::default(),
                payment: None,
            },
        )
        .unwrap()
        .unwrap();
    assert_eq!(
        duel.finish_trigger_placement().unwrap(),
        Window::SpellPriority(A)
    );
    duel.pass(A).unwrap();
    assert_eq!(duel.pass(B).unwrap(), Window::ReadyToResolve(vision));
    assert_eq!(
        duel.begin_chain_resolution(POLICY).unwrap(),
        ChainProgress::Effect(Progress::Running)
    );
    assert!(matches!(
        duel.advance_effect(32).unwrap(),
        ChainProgress::Effect(Progress::NeedChoice(_))
    ));
    let PriorityPrompt::Predict { request, actor } = duel.open_priority(normal_route, &[]).unwrap()
    else {
        panic!("the signed Vision must finish privately")
    };
    assert_eq!(actor, A);
    let own = duel.observe(A).unwrap();
    let options = own.candidates().unwrap();
    assert_eq!(
        options
            .iter()
            .map(|candidate| candidate.kind)
            .collect::<Vec<_>>(),
        [
            PredictActionKind::Keep as u16,
            PredictActionKind::Recycle as u16
        ]
    );
    assert_eq!(own.known_deck_positions()[0].slot, 0);
    let other = duel.observe(B).unwrap();
    assert!(other.candidates().is_none());
    assert!(other.known_deck_positions().is_empty());
    assert!(duel.turn.priority().showdown().is_none());
    let answer = PriorityResponse { request, option: 1 };
    assert!(duel.submit_predict(B, answer).is_err());
    let mut progress = duel.submit_predict(A, answer).unwrap();
    while progress == ChainProgress::Effect(Progress::Running) {
        progress = duel.advance_effect(32).unwrap();
    }
    assert_eq!(
        progress,
        ChainProgress::CleaningUp {
            id: vision,
            entered: None
        }
    );
    assert_eq!(
        duel.world().members(deck).unwrap(),
        [&before[1..], &before[..1]].concat()
    );
    assert_eq!(
        duel.finish_chain_cleanup(vision).unwrap(),
        Window::ShowdownFocus(A)
    );
    assert!(
        duel.turn
            .priority()
            .showdown()
            .is_some_and(|showdown| showdown.battlefield == open)
    );
}
