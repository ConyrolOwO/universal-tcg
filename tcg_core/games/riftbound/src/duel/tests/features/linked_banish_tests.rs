use tcg_pack::game_pack::PackBytes;

use super::*;
use crate::{resources::RuneDomain, setup::READY, turn::EXHAUSTED};

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const SARCOPHAGUS: &str = "riftbound:cursed-sarcophagus";
const DECK: &str = include_str!(
    "../../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-ornn.json"
);

fn resolve_ability(duel: &mut Duel<'_, Xoshiro256PlusPlus>, id: ChainId) {
    assert_eq!(submit_pass(duel, A), Window::SpellPriority(B));
    assert_eq!(submit_pass(duel, B), Window::ReadyToResolve(id));
    assert_eq!(
        duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
            .unwrap(),
        ChainProgress::Effect(Progress::Running),
    );
    assert_eq!(
        duel.advance_effect(32).unwrap(),
        ChainProgress::CleaningUp { id, entered: None },
    );
}

fn deploy_sarcophagus(duel: &mut Duel<'_, Xoshiro256PlusPlus>, source: EntityRef) -> EntityRef {
    let destination = duel.zones().owned(A, SeatZone::Base).unwrap();
    duel.resources.set(A, duel.rules.runes.energy(), 7).unwrap();
    duel.resources
        .set(A, duel.rules.runes.power(RuneDomain::Chaos), 1)
        .unwrap();
    let id = duel
        .deploy(DeploymentChoice {
            actor: A,
            source,
            destination,
            accelerate: false,
        })
        .unwrap();
    let ChainProgress::CleaningUp {
        id: entry,
        entered: Some(entered),
    } = duel
        .begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
        .unwrap()
    else {
        panic!("Sarcophagus should enter as Gear");
    };
    assert_eq!(id, entry);
    assert_eq!(duel.pending_triggers().len(), 1);
    duel.begin_trigger_placement().unwrap();
    let trigger = duel
        .place_trigger(
            A,
            0,
            Announcement {
                accepted: true,
                targets: TargetBindings::new(),
                payment: None,
            },
        )
        .unwrap()
        .unwrap();
    assert_eq!(
        duel.finish_trigger_placement().unwrap(),
        Window::SpellPriority(A)
    );
    resolve_ability(duel, trigger);
    assert_eq!(duel.finish_chain_cleanup(trigger).unwrap(), Window::Main(A));
    entered.object
}

fn activate(duel: &mut Duel<'_, Xoshiro256PlusPlus>, gear: EntityRef) -> ChainId {
    let routes = |_: &WorldState, _: MoveRoute| RouteRule::default();
    let PriorityPrompt::Choice { request, actor: A } = duel.open_priority(routes, &[]).unwrap()
    else {
        panic!("the ready Sarcophagus should offer its declared activation");
    };
    let observation = duel.observe(A).unwrap();
    let option = observation
        .candidates()
        .unwrap()
        .iter()
        .position(|option| {
            option.kind == PriorityActionKind::ActivateGear as u16
                && option
                    .subject
                    .and_then(|handle| duel.entry.observers[0].resolve_handle(duel.world(), handle))
                    == Some(gear)
        })
        .unwrap();
    let PrioritySubmission::Activation(id) = duel
        .submit_priority(
            A,
            PriorityResponse {
                request,
                option: u16::try_from(option).unwrap(),
            },
            routes,
        )
        .unwrap()
    else {
        panic!("linked activation should open a reaction window");
    };
    assert_eq!(
        duel.world().resolve_entity(gear).unwrap().orientation,
        EXHAUSTED
    );
    resolve_ability(duel, id);
    id
}

fn request(
    duel: &Duel<'_, Xoshiro256PlusPlus>,
    step: LinkedReplayStep,
    option: u16,
) -> PriorityResponse {
    let (request, actual) = duel.observe(A).unwrap().linked_replay().unwrap();
    assert_eq!(actual, step);
    assert!(duel.observe(B).unwrap().linked_replay().is_none());
    assert!(duel.observe(B).unwrap().candidates().is_none());
    PriorityResponse { request, option }
}

fn archive() -> PackBytes {
    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_V136_PACK").unwrap()).unwrap();
    let mut aligned = PackBytes::with_capacity(bytes.len());
    aligned.extend_from_slice(&bytes);
    aligned
}

#[test]
#[ignore = "requires signed V136 Cursed Sarcophagus at TCG_RIFTBOUND_V136_PACK"]
fn v136_sarcophagus_banishes_only_trash_units_and_replays_a_linked_object_at_its_cost() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel(&pack, DECK);
    let zones = duel.zones();
    let a_zone = |kind| zones.owned(A, kind).unwrap();
    let source = place(&mut duel, SARCOPHAGUS, A, a_zone(SeatZone::Hand));
    let first = place(
        &mut duel,
        "riftbound:eager-drakehound",
        A,
        a_zone(SeatZone::Trash),
    );
    let second = place(
        &mut duel,
        "riftbound:navori-scout",
        A,
        a_zone(SeatZone::Trash),
    );
    let spell = place(&mut duel, "riftbound:vengeance", A, a_zone(SeatZone::Trash));
    let unlinked = place(
        &mut duel,
        "riftbound:eager-drakehound",
        A,
        a_zone(SeatZone::Banish),
    );
    let gear = deploy_sarcophagus(&mut duel, source);
    assert_eq!(
        duel.world().members(a_zone(SeatZone::Trash)).unwrap(),
        &[spell.entity]
    );
    assert_eq!(
        duel.world().members(a_zone(SeatZone::Banish)).unwrap(),
        &[unlinked.entity, first.entity, second.entity],
    );
    let fury = duel.rules.runes.power(RuneDomain::Fury);
    duel.resources.set(A, fury, 1).unwrap();
    let first_id = activate(&mut duel, gear);
    assert_eq!(
        duel.finish_chain_cleanup(first_id).unwrap(),
        Window::CleaningUp(first_id)
    );
    let observation = duel.observe(A).unwrap();
    let links = observation
        .candidates()
        .unwrap()
        .iter()
        .map(|option| {
            duel.entry.observers[0]
                .resolve_handle(duel.world(), option.subject.unwrap())
                .unwrap()
                .entity
        })
        .collect::<Vec<_>>();
    assert_eq!(links, [first.entity, second.entity]);
    let select_first = request(&duel, LinkedReplayStep::Card, 0);
    assert!(duel.submit_linked_replay(B, select_first).is_err());
    assert_eq!(duel.submit_linked_replay(A, select_first).unwrap(), None);
    assert_eq!(
        duel.world().locate(first.entity).unwrap().zone,
        a_zone(SeatZone::Chain)
    );
    assert!(duel.submit_linked_replay(A, select_first).is_err());
    let decline = request(&duel, LinkedReplayStep::Confirm, 1);
    let energy = duel.rules.runes.energy();
    assert_eq!(duel.submit_linked_replay(A, decline).unwrap(), None);
    assert_eq!(
        duel.finish_chain_cleanup(first_id).unwrap(),
        Window::Main(A)
    );
    assert_eq!(
        duel.world().locate(first.entity).unwrap().zone,
        a_zone(SeatZone::Banish)
    );
    assert_eq!(duel.resources.amount(A, energy), Some(3));
    assert_eq!(duel.resources.amount(A, fury), Some(1));
    duel.entry
        .world
        .set_orientation(gear.entity, READY)
        .unwrap();
    let next = activate(&mut duel, gear);
    assert_eq!(
        duel.finish_chain_cleanup(next).unwrap(),
        Window::CleaningUp(next)
    );
    let select = request(&duel, LinkedReplayStep::Card, 0);
    duel.submit_linked_replay(A, select).unwrap();
    let complete = request(&duel, LinkedReplayStep::Confirm, 0);
    duel.submit_linked_replay(A, complete).unwrap();
    let place_at_base = request(&duel, LinkedReplayStep::Destination, 0);
    let entered_id = duel
        .submit_linked_replay(A, place_at_base)
        .unwrap()
        .unwrap();
    let Item::Deployment(announced) = &duel.turn.priority().chain().last().unwrap().payload else {
        panic!("the linked Unit follows the normal physical deployment pipeline");
    };
    assert_eq!(announced.paid.source.entity, first.entity);
    assert_eq!(announced.paid.receipt.spent_amount(A, energy), 3);
    assert_eq!(announced.paid.receipt.spent_amount(A, fury), 1);
    assert_eq!(announced.placement.origin, a_zone(SeatZone::Banish));
    let ChainProgress::CleaningUp {
        entered: Some(entered),
        ..
    } = duel
        .begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
        .unwrap()
    else {
        panic!("paid linked Unit must enter immediately");
    };
    assert_eq!(
        (entered.object.entity, entered.orientation),
        (first.entity, READY)
    );
    assert_eq!(
        duel.finish_chain_cleanup(entered_id).unwrap(),
        Window::Main(A)
    );
    assert_eq!(
        duel.world().locate(first.entity).unwrap().zone,
        a_zone(SeatZone::Base)
    );
    assert_eq!(
        duel.world().locate(second.entity).unwrap().zone,
        a_zone(SeatZone::Banish)
    );
}

#[test]
#[ignore = "requires signed V136 Cursed Sarcophagus at TCG_RIFTBOUND_V136_PACK"]
fn v136_sarcophagus_cannot_reclaim_links_after_gear_or_unit_reenters() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    for bounce_gear in [false, true] {
        let mut duel = setup_duel(&pack, DECK);
        let zones = duel.zones();
        let hand = zones.owned(A, SeatZone::Hand).unwrap();
        let trash = zones.owned(A, SeatZone::Trash).unwrap();
        let banish = zones.owned(A, SeatZone::Banish).unwrap();
        let source = place(&mut duel, SARCOPHAGUS, A, hand);
        let card = place(&mut duel, "riftbound:navori-scout", A, trash);
        let mut gear = deploy_sarcophagus(&mut duel, source);
        if bounce_gear {
            let slot = duel.world().members(hand).unwrap().len() as u16;
            duel.entry
                .world
                .move_entity(
                    gear.entity,
                    Location { zone: hand, slot },
                    IncarnationChange::Advance,
                )
                .unwrap();
            let returned = duel.world().bind_entity(gear.entity).unwrap();
            gear = deploy_sarcophagus(&mut duel, returned);
        } else {
            for zone in [hand, banish] {
                let slot = duel.world().members(zone).unwrap().len() as u16;
                duel.entry
                    .world
                    .move_entity(
                        card.entity,
                        Location { zone, slot },
                        IncarnationChange::Advance,
                    )
                    .unwrap();
            }
        }
        let id = activate(&mut duel, gear);
        assert_eq!(duel.finish_chain_cleanup(id).unwrap(), Window::Main(A));
        assert!(duel.observe(A).unwrap().linked_replay().is_none());
        assert_eq!(duel.world().locate(card.entity).unwrap().zone, banish);
    }
}
