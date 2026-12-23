//! Passive combat and Empower conditions exercised through session choices.

use super::batch4_burrow::{A, Game, Session, next, zone};
use super::*;
use crate::resources::RuneDomain;

pub(super) const B: SeatId = SeatId::new(1).unwrap();
const DECK: &str = include_str!(
    "../../../../../../../tcg_database/games/riftbound/decks/tournament-ood/major/baltimore-10k-08-nasus.json"
);

pub(super) fn funded<'p>(pack: &PackView<'p>) -> Game<'p> {
    let mut duel = setup_duel(
        pack,
        &DECK.replace("riftbound:sigil-of-the-storm", "riftbound:kinkou-temple"),
    );
    fund(&mut duel);
    duel
}

pub(super) fn fund(duel: &mut Game<'_>) {
    for player in [A, B] {
        duel.resources
            .set(player, duel.rules.runes.energy(), 20)
            .unwrap();
        for color in RuneDomain::ALL {
            duel.resources
                .set(player, duel.rules.runes.power(color), 4)
                .unwrap();
        }
    }
}

pub(super) fn choose(session: &mut Session<'_>, test: impl Fn(&CandidateAction) -> bool) {
    let request = next(session);
    let view = session.observe(request.actor).unwrap();
    let choices = view.candidates().unwrap();
    let index = choices
        .iter()
        .position(test)
        .unwrap_or_else(|| panic!("missing action at {request:?}: {choices:?}"))
        as u16;
    let answer = match view.choice_schema().unwrap() {
        ChoiceSchema::Option => SessionInput::Option(index),
        ChoiceSchema::Set { .. } => SessionInput::Set(vec![index]),
        other => panic!("unexpected choice {other:?}"),
    };
    session
        .submit(request.actor, request.request, &answer)
        .unwrap();
}

pub(super) fn select(session: &mut Session<'_>, object: EntityRef) {
    let request = next(session);
    let handle = public_projection_tests::handle(session.duel(), request.actor, object);
    choose(session, |choice| choice.subject == Some(handle));
}

pub(super) fn act(
    session: &mut Session<'_>,
    object: EntityRef,
    kind: PriorityActionKind,
    destination: Option<ZoneId>,
) {
    let request = next(session);
    let handle = public_projection_tests::handle(session.duel(), request.actor, object);
    choose(session, |choice| {
        choice.kind == kind as u16
            && choice.subject == Some(handle)
            && destination.is_none_or(|zone| choice.aux == u16::from(zone.0))
    });
}

pub(super) fn pass(session: &mut Session<'_>) {
    choose(session, |choice| {
        choice.kind == PriorityActionKind::Pass as u16
    });
}

pub(super) fn settle(session: &mut Session<'_>) -> SessionRequest {
    for _ in 0..24 {
        let request = next(session);
        match request.phase {
            SessionPhase::TriggerOrder => choose(session, |_| true),
            SessionPhase::Priority(PriorityPrompt::Choice { .. })
                if matches!(
                    session.duel().turn.priority().window(),
                    Window::SpellPriority(_)
                ) =>
            {
                pass(session)
            }
            _ => return request,
        }
    }
    panic!("chain did not settle")
}

pub(super) fn might(duel: &Game<'_>, source: EntityRef) -> i32 {
    duel.derived_stat(source, pack_symbol(duel.pack, "stat", "might").unwrap())
        .unwrap()
}

fn battle(duel: &mut Game<'_>) {
    duel.fields[0].controller = Some(B);
    duel.sync_site_controllers();
    duel.open_showdown_members(
        ShowdownStart {
            battlefield: duel.zones().fields[0],
            attacker: A,
            previous_controller: Some(B),
            combat: true,
        },
        false,
    )
    .unwrap();
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn mel_protects_disarm_and_strengthens_the_declared_might_penalty() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for empower in [false, true] {
        let (mut duel, _) = mel(&pack, empower);
        let hand = duel.zones().owned(B, SeatZone::Hand).unwrap();
        let counter = place(&mut duel, "riftbound:not-so-fast", B, hand);
        let site = duel.zones().fields[0];
        place(&mut duel, "riftbound:kai-sa-rebel", A, site);
        let victim = place(&mut duel, "riftbound:tryndamere-barbarian", B, site);
        let before = might(&duel, victim);
        duel.invalidate_priority_ballot();
        battle(&mut duel);
        let mut session = Session::new(duel);
        select(&mut session, victim);
        pass(&mut session);
        let mut game = session.duel().clone();
        let lower = game.turn.priority().chain().last().unwrap().id;
        game.cast(SpellChoice {
            actor: B,
            source: counter,
            targets: &[],
            chain_target: Some(lower),
        })
        .unwrap();
        let mut session = Session::new(game);
        settle(&mut session);
        assert_eq!(
            might(session.duel(), victim),
            before - if empower { 2 } else { 0 }
        );
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn wielder_of_water_requires_a_solo_combat_role_on_either_side() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for player in [A, B] {
        for together in [false, true] {
            let mut duel = funded(&pack);
            let site = duel.zones().fields[0];
            let unit = place(&mut duel, "riftbound:wielder-of-water", player, site);
            let enemy = if player == A { B } else { A };
            place(&mut duel, "riftbound:recruit", enemy, site);
            if together {
                place(&mut duel, "riftbound:veteran-poro", player, site);
            }
            assert_eq!(might(&duel, unit), 2);
            battle(&mut duel);
            let mut session = Session::new(duel);
            pass(&mut session);
            assert_eq!(next(&mut session).actor, B);
            let roster = session.duel().combat_roster().unwrap();
            assert_eq!(roster[0].might, if together { 2 } else { 4 });
            if !together {
                pass(&mut session);
                settle(&mut session);
                assert_eq!(might(session.duel(), unit), 2);
            }
        }
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn ambessa_rejects_damage_only_when_empowered_and_outside_combat() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (empowered, in_combat, at_base) in [
        (false, false, true),
        (true, false, true),
        (true, false, false),
        (true, true, false),
    ] {
        let mut duel = funded(&pack);
        let hand = zone(&duel, SeatZone::Hand);
        let site = duel.zones().fields[0];
        let board = if at_base {
            zone(&duel, SeatZone::Base)
        } else {
            site
        };
        let ambessa = place(&mut duel, "riftbound:ambessa-the-wolf", A, board);
        let decree = place(&mut duel, "riftbound:imperial-decree", A, hand);
        let damage = if at_base {
            "riftbound:avalanche"
        } else {
            "riftbound:hextech-ray"
        };
        let ray = place(&mut duel, damage, A, hand);
        let mut session = Session::new(duel);
        assert_eq!(might(session.duel(), ambessa), 4);
        if empowered {
            act(
                &mut session,
                ambessa,
                PriorityActionKind::ActivateGear,
                None,
            );
            settle(&mut session);
            assert_eq!(might(session.duel(), ambessa), 7);
            assert_eq!(
                session
                    .duel()
                    .resources
                    .amount(A, session.duel().rules.runes.energy()),
                Some(17)
            );
        }
        select(&mut session, decree);
        settle(&mut session);
        if in_combat {
            let mut game = session.duel().clone();
            place(&mut game, "riftbound:recruit", B, site);
            battle(&mut game);
            session = Session::new(game);
        }
        select(&mut session, ray);
        if !at_base {
            select(&mut session, ambessa);
        }
        settle(&mut session);
        let game = session.duel();
        assert_eq!(game.is_live(ambessa), empowered && !in_combat);
        if game.is_live(ambessa) {
            assert_eq!(
                game.counter(ambessa, game.rules.combat.damage_counter()),
                Some(0)
            );
        }
    }
}

fn mel<'p>(pack: &PackView<'p>, empower: bool) -> (Game<'p>, EntityRef) {
    let mut duel = funded(pack);
    let base = zone(&duel, SeatZone::Base);
    let hand = zone(&duel, SeatZone::Hand);
    let before = duel.world().members(hand).unwrap().len();
    let unit = place(&mut duel, "riftbound:mel-newly-awakened", A, hand);
    let mut session = Session::new(duel);
    act(&mut session, unit, PriorityActionKind::PlayUnit, Some(base));
    settle(&mut session);
    assert_eq!(
        session.duel().world().members(hand).unwrap().len(),
        before + 1
    );
    let unit = session.duel().world().bind_entity(unit.entity).unwrap();
    if empower {
        act(&mut session, unit, PriorityActionKind::ActivateGear, None);
        settle(&mut session);
        assert_eq!(
            session
                .duel()
                .resources
                .amount(A, session.duel().rules.runes.energy()),
            Some(13)
        );
    }
    (session.duel().clone(), unit)
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn mel_increases_only_friendly_chosen_penalties_while_empowered_and_present() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (empower, leaves, caster) in [
        (false, false, A),
        (true, false, A),
        (true, true, A),
        (true, false, B),
    ] {
        let (mut duel, unit) = mel(&pack, empower);
        let base = zone(&duel, SeatZone::Base);
        let hand = duel.zones().owned(caster, SeatZone::Hand).unwrap();
        let victim = place(&mut duel, "riftbound:tryndamere-barbarian", A, base);
        let before = might(&duel, victim);
        if leaves {
            let hand_kind = pack_symbol(duel.pack, "zone", "hand").unwrap();
            duel.return_to_owners(A, &[unit], hand_kind).unwrap();
        }
        if caster == B {
            let hand = zone(&duel, SeatZone::Hand);
            let lower = place(&mut duel, "riftbound:consult-the-past", A, hand);
            duel.cast(SpellChoice {
                actor: A,
                source: lower,
                targets: &[],
                chain_target: None,
            })
            .unwrap();
            submit_pass(&mut duel, A);
        }
        let spell = place(&mut duel, "riftbound:frigid-touch", caster, hand);
        duel.cast(SpellChoice {
            actor: caster,
            source: spell,
            targets: &[vec![victim]],
            chain_target: None,
        })
        .unwrap();
        let mut session = Session::new(duel);
        settle(&mut session);
        let extra = i32::from(empower && !leaves && caster == A);
        assert_eq!(might(session.duel(), victim), before - 2 - extra);
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn mel_protects_against_direct_unless_paid_and_spell_lock_counters() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for counter in [
        "riftbound:defy",
        "riftbound:hard-bargain",
        "riftbound:lilting-lullaby",
    ] {
        let (mut duel, _) = mel(&pack, true);
        let hand = zone(&duel, SeatZone::Hand);
        let other = duel.zones().owned(B, SeatZone::Hand).unwrap();
        let spell = place(&mut duel, "riftbound:consult-the-past", A, hand);
        let counter = place(&mut duel, counter, B, other);
        let before = duel.world().members(hand).unwrap().len();
        let mut session = Session::new(duel);
        select(&mut session, spell);
        pass(&mut session);
        let mut game = session.duel().clone();
        let lower = game.turn.priority().chain().last().unwrap().id;
        game.cast(SpellChoice {
            actor: B,
            source: counter,
            targets: &[],
            chain_target: Some(lower),
        })
        .unwrap();
        let mut session = Session::new(game);
        settle(&mut session);
        assert_eq!(
            session.duel().world().members(hand).unwrap().len(),
            before + 1
        );
        assert!(!session.duel().facts.spell_locks[0]);
    }
}
