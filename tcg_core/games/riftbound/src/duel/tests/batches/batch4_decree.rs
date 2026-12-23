//! Effects and combat use the same delayed trigger after damage prevention.
use super::*;
use crate::resources::RuneDomain;

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const DECK: &str = include_str!(
    "../../../../../../../tcg_database/games/riftbound/decks/tournament-ood/major/baltimore-10k-08-nasus.json"
);
type Session<'p> = RiftboundSession<'p, Xoshiro256PlusPlus>;

fn next(session: &mut Session<'_>) -> SessionRequest {
    let SessionProgress::Choice(request) = session.advance().unwrap() else {
        panic!("expected a match decision")
    };
    request
}

fn choose(session: &mut Session<'_>, predicate: impl Fn(&CandidateAction) -> bool) {
    let request = next(session);
    let view = session.observe(request.actor).unwrap();
    let candidates = view.candidates().unwrap();
    let index = candidates
        .iter()
        .position(predicate)
        .unwrap_or_else(|| panic!("missing action at {request:?}: {candidates:?}"))
        as u16;
    let answer = match view.choice_schema().unwrap() {
        ChoiceSchema::Option => SessionInput::Option(index),
        ChoiceSchema::Set { .. } => SessionInput::Set(vec![index]),
        other => panic!("{other:?}"),
    };
    session
        .submit(request.actor, request.request, &answer)
        .unwrap();
}

fn select(session: &mut Session<'_>, object: EntityRef) {
    let request = next(session);
    let handle = public_projection_tests::handle(session.duel(), request.actor, object);
    choose(session, |choice| choice.subject == Some(handle));
}

fn pass(session: &mut Session<'_>) {
    choose(session, |choice| {
        choice.kind == PriorityActionKind::Pass as u16
    });
}

fn resolve(session: &mut Session<'_>) {
    for _ in 0..12 {
        let request = next(session);
        if request.phase == SessionPhase::TriggerOrder {
            choose(session, |_| true);
        } else if session.duel().turn.priority().chain().is_empty() {
            return;
        } else {
            pass(session);
        }
    }
    panic!("chain failed to settle");
}

fn start<'p>(mut duel: Duel<'p, Xoshiro256PlusPlus>) -> (Session<'p>, EntityRef) {
    let hand = duel.zones().owned(A, SeatZone::Hand).unwrap();
    let decree = place(&mut duel, "riftbound:imperial-decree", A, hand);
    for player in [A, B] {
        duel.resources
            .set(player, duel.rules.runes.energy(), 15)
            .unwrap();
        for domain in [RuneDomain::Order, RuneDomain::Fury] {
            duel.resources
                .set(player, duel.rules.runes.power(domain), 4)
                .unwrap();
        }
    }
    let mut session = Session::new(duel);
    select(&mut session, decree);
    resolve(&mut session);
    assert_eq!(session.duel().reflexive_play.queue.delayed_len(), 1);
    (session, decree)
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn imperial_decree_kills_either_sides_damaged_unit_with_the_original_spell_controller() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for owner in [A, B] {
        let mut duel = setup_duel(&pack, DECK);
        let zones = duel.zones();
        let ray = place(
            &mut duel,
            "riftbound:hextech-ray",
            A,
            zones.owned(A, SeatZone::Hand).unwrap(),
        );
        let victim = place(
            &mut duel,
            "riftbound:tryndamere-barbarian",
            owner,
            zones.fields[0],
        );
        let (mut session, decree) = start(duel);
        select(&mut session, ray);
        select(&mut session, victim);
        pass(&mut session);
        pass(&mut session);
        next(&mut session);
        let game = session.duel();
        let item = game.turn.priority().chain().last().unwrap();
        let Item::Trigger { prepared, .. } = &item.payload else {
            panic!("delayed trigger must use the chain")
        };
        assert_eq!(item.controller, A);
        assert_eq!(prepared.capture.origin.actor, A);
        assert_eq!(prepared.capture.origin.source.entity, decree.entity);
        assert_eq!(
            game.counter(victim, game.rules.combat.damage_counter()),
            Some(3)
        );
        resolve(&mut session);
        assert_eq!(
            session.duel().world().locate(victim.entity).unwrap().zone,
            zones.owned(owner, SeatZone::Trash).unwrap()
        );
        assert_eq!(session.duel().reflexive_play.queue.delayed_len(), 1);
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn opposing_damage_does_not_transfer_the_kill_and_the_trigger_can_be_answered() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for save in [false, true] {
        let mut duel = setup_duel(&pack, DECK);
        let zones = duel.zones();
        let site = zones.fields[0];
        let hand = zones.owned(B, SeatZone::Hand).unwrap();
        let ray = place(&mut duel, "riftbound:hextech-ray", B, hand);
        let retreat = place(&mut duel, "riftbound:retreat", B, hand);
        let attacker = place(
            &mut duel,
            "riftbound:veteran-poro",
            A,
            zones.owned(A, SeatZone::Base).unwrap(),
        );
        let defender = place(&mut duel, "riftbound:tryndamere-barbarian", B, site);
        duel.fields[0].controller = Some(B);
        duel.sync_site_controllers();
        let (mut session, decree) = start(duel);
        choose(&mut session, |a| {
            a.kind == PriorityActionKind::Move as u16 && a.aux == u16::from(site.0)
        });
        select(&mut session, attacker);
        pass(&mut session);
        assert_eq!(next(&mut session).actor, B);
        select(&mut session, ray);
        select(&mut session, defender);
        pass(&mut session);
        pass(&mut session);
        next(&mut session);
        let trigger = session.duel().turn.priority().chain().last().unwrap();
        let Item::Trigger { prepared, .. } = &trigger.payload else {
            panic!("missing delayed trigger")
        };
        assert_eq!(prepared.capture.origin.source.entity, decree.entity);
        assert_eq!(trigger.controller, A);
        if save {
            if next(&mut session).actor == A {
                pass(&mut session);
            }
            select(&mut session, retreat);
            select(&mut session, defender);
        }
        resolve(&mut session);
        let expected = if save {
            hand
        } else {
            zones.owned(B, SeatZone::Trash).unwrap()
        };
        assert_eq!(
            session.duel().world().locate(defender.entity).unwrap().zone,
            expected
        );
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn imperial_decree_ignores_prevented_damage_and_expires_at_turn_end() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel(&pack, DECK);
    let zones = duel.zones();
    let hand = zones.owned(A, SeatZone::Hand).unwrap();
    let shield = place(&mut duel, "riftbound:ki-barrier", A, hand);
    let ray = place(&mut duel, "riftbound:hextech-ray", A, hand);
    let unit = place(
        &mut duel,
        "riftbound:tryndamere-barbarian",
        B,
        zones.fields[0],
    );
    let (mut session, _) = start(duel);
    for spell in [shield, ray] {
        select(&mut session, spell);
        select(&mut session, unit);
        resolve(&mut session);
    }
    let mut game = session.duel().clone();
    assert!(game.is_live(unit));
    assert_eq!(
        game.counter(unit, game.rules.combat.damage_counter()),
        Some(0)
    );
    game.begin_ending(A).unwrap();
    game.finish_ending().unwrap();
    assert_eq!(game.reflexive_play.queue.delayed_len(), 0);
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn imperial_decree_kills_a_survivor_after_normal_combat_damage_assignment() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel(&pack, DECK);
    let zones = duel.zones();
    let attacker = place(
        &mut duel,
        "riftbound:veteran-poro",
        A,
        zones.owned(A, SeatZone::Base).unwrap(),
    );
    let defender = place(
        &mut duel,
        "riftbound:tryndamere-barbarian",
        B,
        zones.fields[0],
    );
    duel.fields[0].controller = Some(B);
    duel.sync_site_controllers();
    let (mut session, decree) = start(duel);
    choose(&mut session, |a| {
        a.kind == PriorityActionKind::Move as u16 && a.aux == u16::from(zones.fields[0].0)
    });
    select(&mut session, attacker);
    let mut captured = false;
    for _ in 0..24 {
        let request = next(&mut session);
        let game = session.duel();
        if let Some(item) = game.turn.priority().chain().last()
            && let Item::Trigger { prepared, .. } = &item.payload
            && prepared.capture.origin.source.entity == decree.entity
        {
            captured |= game.is_live(defender);
            assert_eq!(item.controller, A);
        }
        if request.phase == SessionPhase::TriggerOrder {
            choose(&mut session, |_| true);
        } else if game.turn.priority().window() == Window::Main(A) {
            break;
        } else {
            pass(&mut session);
        }
    }
    assert!(captured, "a nonlethal hit must produce a separate trigger");
    for (unit, player) in [(attacker, A), (defender, B)] {
        assert_eq!(
            session.duel().world().locate(unit.entity).unwrap().zone,
            zones.owned(player, SeatZone::Trash).unwrap()
        );
    }
}
