use super::*;
use crate::{deployment::DeploymentAcceleration, resources::RuneDomain, turn::EXHAUSTED};

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const DECK: &str = include_str!(
    "../../../../../../../tcg_database/games/riftbound/decks/tournament-ood/major/budapest-lunar-06-azir.json"
);
const AZIR: &str = "riftbound:azir-sovereign";
type Session<'p> = RiftboundSession<'p, Xoshiro256PlusPlus>;

fn next(session: &mut Session<'_>) -> SessionRequest {
    let SessionProgress::Choice(request) = session.advance().unwrap() else {
        panic!("expected a live match");
    };
    request
}

fn choose(session: &mut Session<'_>, matches: impl Fn(&CandidateAction) -> bool) {
    let request = next(session);
    let view = session.observe(request.actor).unwrap();
    let index = view
        .candidates()
        .unwrap()
        .iter()
        .position(matches)
        .unwrap_or_else(|| panic!("missing option in {:?}", request.phase));
    session
        .submit(
            request.actor,
            request.request,
            &SessionInput::Option(index as u16),
        )
        .unwrap();
}

fn select_units(session: &mut Session<'_>, wanted: &[EntityRef]) {
    let request = next(session);
    assert_eq!(request.actor, A);
    let view = session.observe(A).unwrap();
    let mut indices: Vec<_> = wanted
        .iter()
        .map(|&unit| {
            let handle = public_projection_tests::handle(session.duel(), A, unit);
            view.candidates()
                .unwrap()
                .iter()
                .position(|choice| choice.subject == Some(handle))
                .unwrap() as u16
        })
        .collect();
    indices.sort_unstable();
    session
        .submit(A, request.request, &SessionInput::Set(indices))
        .unwrap();
}

fn pass(session: &mut Session<'_>) {
    choose(session, |action| {
        action.kind == PriorityActionKind::Pass as u16
    });
}

fn resolve(session: &mut Session<'_>) {
    for _ in 0..10 {
        next(session);
        if session.duel().turn().priority().chain().is_empty() {
            return;
        }
        pass(session);
    }
    panic!("chain failed to settle");
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn azir_accelerate_is_optional_from_hand_and_chosen_champion() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for origin in [SeatZone::Hand, SeatZone::Champion] {
        for paid in [false, true] {
            let mut duel = setup_duel(&pack, DECK);
            let zones = duel.zones();
            let base = zones.owned(A, SeatZone::Base).unwrap();
            let source = zones.owned(A, origin).unwrap();
            let azir = if origin == SeatZone::Hand {
                place(&mut duel, AZIR, A, source)
            } else {
                duel.world()
                    .bind_entity(duel.world().members(source).unwrap()[0])
                    .unwrap()
            };
            let energy = duel.rules.runes.energy();
            let order = duel.rules.runes.power(RuneDomain::Order);
            duel.resources.set(A, energy, 5).unwrap();
            duel.resources.set(A, order, 1).unwrap();
            let mut session = Session::new(duel);
            let request = next(&mut session);
            let handle = public_projection_tests::handle(session.duel(), A, azir);
            let view = session.observe(A).unwrap();
            let offered: Vec<_> = view
                .candidates()
                .unwrap()
                .iter()
                .enumerate()
                .filter(|(_, action)| {
                    action.kind == PriorityActionKind::PlayUnit as u16
                        && action.aux == u16::from(base.0)
                        && action.subject == Some(handle)
                })
                .map(|(index, action)| {
                    (
                        index as u16,
                        DeploymentAcceleration::from_flags(action.flags).unwrap(),
                    )
                })
                .collect();
            assert_eq!(offered.len(), 2);
            let expected = if paid {
                DeploymentAcceleration::Printed
            } else {
                DeploymentAcceleration::Declined
            };
            let option = offered
                .iter()
                .find(|(_, cost)| *cost == expected)
                .unwrap()
                .0;
            session
                .submit(A, request.request, &SessionInput::Option(option))
                .unwrap();
            resolve(&mut session);
            let duel = session.duel();
            assert_eq!(duel.resources.amount(A, energy), Some(u32::from(!paid)));
            assert_eq!(duel.resources.amount(A, order), Some(u32::from(!paid)));
            assert_eq!(duel.world().locate(azir.entity).unwrap().zone, base);
            let entered = duel.world().bind_entity(azir.entity).unwrap();
            assert_eq!(
                duel.world().resolve_entity(entered).unwrap().orientation,
                if paid { READY } else { EXHAUSTED }
            );
        }
    }
}

fn contested<'p>(pack: &PackView<'p>) -> (Duel<'p, Xoshiro256PlusPlus>, EntityRef) {
    let mut duel = setup_duel(pack, DECK);
    let zones = duel.zones();
    let base = zones.owned(A, SeatZone::Base).unwrap();
    let azir = place(&mut duel, AZIR, A, base);
    place(&mut duel, "riftbound:veteran-poro", B, zones.fields[0]);
    place(&mut duel, "riftbound:veteran-poro", A, zones.fields[1]);
    duel.fields[0].controller = Some(B);
    duel.fields[1].controller = Some(A);
    duel.sync_site_controllers();
    (duel, azir)
}

fn attack(session: &mut Session<'_>, attackers: &[EntityRef], candidates: &[EntityRef]) {
    let site = session.duel().zones().fields[0];
    choose(session, |action| {
        action.kind == PriorityActionKind::Move as u16 && action.aux == u16::from(site.0)
    });
    assert_eq!(next(session).phase, SessionPhase::Move);
    select_units(session, attackers);
    let request = next(session);
    assert!(
        matches!(
            request.phase,
            SessionPhase::Priority(PriorityPrompt::TriggerTarget(_))
        ),
        "{request:?}"
    );
    assert!(session.observe(B).unwrap().candidates().is_none());
    let view = session.observe(A).unwrap();
    assert_eq!(
        view.choice_schema(),
        Some(ChoiceSchema::Set {
            min: 0,
            max: candidates.len() as u16
        })
    );
    let available = view.candidates().unwrap();
    assert_eq!(available.len(), candidates.len());
    for &unit in candidates {
        let handle = public_projection_tests::handle(session.duel(), A, unit);
        assert!(
            available
                .iter()
                .any(|action| action.subject == Some(handle))
        );
    }
    assert!(
        session
            .submit(B, request.request, &SessionInput::Set(Vec::new()))
            .is_err()
    );
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn azir_moves_only_selected_friendly_token_units_and_they_join_combat() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for count in [0, 1, 3] {
        let (mut duel, azir) = contested(&pack);
        let zones = duel.zones();
        let site = zones.fields[0];
        let base = zones.owned(A, SeatZone::Base).unwrap();
        let enemy_base = zones.owned(B, SeatZone::Base).unwrap();
        let accompanying = place(&mut duel, "riftbound:recruit", A, base);
        let soldier = place(&mut duel, "riftbound:sand-soldier", A, base);
        duel.entry
            .world
            .set_orientation(soldier.entity, EXHAUSTED)
            .unwrap();
        let tentacle = place(&mut duel, "riftbound:tentacle", A, zones.fields[1]);
        let copy = place(&mut duel, "riftbound:veteran-poro", A, base);
        duel.facts.mark_copied_token(copy);
        place(&mut duel, "riftbound:veteran-poro", A, base);
        place(&mut duel, "riftbound:gold", A, base);
        place(&mut duel, "riftbound:sand-soldier", B, enemy_base);
        let candidates = [soldier, tentacle, copy];
        let mut session = Session::new(duel);
        attack(&mut session, &[azir, accompanying], &candidates);
        select_units(&mut session, &candidates[..count]);
        resolve(&mut session);
        let duel = session.duel();
        let roster = duel.combat_roster().unwrap();
        let attackers: Vec<_> = roster
            .iter()
            .filter(|unit| unit.controller == A && unit.contributes)
            .map(|unit| unit.unit)
            .collect();
        assert_eq!(attackers.len(), count + 2);
        assert!(attackers.contains(&azir) && attackers.contains(&accompanying));
        for (index, unit) in candidates.into_iter().enumerate() {
            let initial = if unit == tentacle {
                zones.fields[1]
            } else {
                base
            };
            assert_eq!(
                duel.entity_zone(unit),
                Some(if index < count { site } else { initial })
            );
            assert_eq!(attackers.contains(&unit), index < count);
            let orientation = if unit == soldier { EXHAUSTED } else { READY };
            assert_eq!(
                duel.world().resolve_entity(unit).unwrap().orientation,
                orientation
            );
        }
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn azir_can_attack_without_available_token_units() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let (duel, azir) = contested(&pack);
    let mut session = Session::new(duel);
    attack(&mut session, &[azir], &[]);
    select_units(&mut session, &[]);
    resolve(&mut session);
    assert_eq!(session.duel().combat_roster().unwrap().len(), 2);
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn azir_checks_his_current_battlefield_after_reactions_resolve() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for response in [
        "riftbound:retreat",
        "riftbound:flash",
        "riftbound:resonating-strike",
    ] {
        let (mut duel, azir) = contested(&pack);
        let zones = duel.zones();
        let base = zones.owned(A, SeatZone::Base).unwrap();
        let hand = zones.owned(A, SeatZone::Hand).unwrap();
        let ally = place(&mut duel, "riftbound:veteran-poro", A, base);
        let token = place(&mut duel, "riftbound:sand-soldier", A, base);
        let spell = place(&mut duel, response, A, hand);
        duel.resources.set(A, duel.rules.runes.energy(), 2).unwrap();
        duel.resources
            .set(A, duel.rules.runes.power(RuneDomain::Calm), 1)
            .unwrap();
        let mut session = Session::new(duel);
        attack(&mut session, &[azir, ally], &[token]);
        select_units(&mut session, &[token]);
        if next(&mut session).actor == B {
            pass(&mut session);
        }
        assert_eq!(next(&mut session).actor, A);
        assert_eq!(session.duel().turn().priority().chain().len(), 1);
        let handle = public_projection_tests::handle(session.duel(), A, spell);
        choose(&mut session, |action| {
            action.kind == PriorityActionKind::PlaySpell as u16 && action.subject == Some(handle)
        });
        if response == "riftbound:resonating-strike" {
            choose(&mut session, |action| {
                action.aux == u16::from(zones.fields[1].0)
            });
        }
        select_units(&mut session, &[azir]);
        assert_eq!(session.duel().turn().priority().chain().len(), 2);
        resolve(&mut session);
        let expected = match response {
            "riftbound:retreat" => hand,
            "riftbound:flash" => base,
            _ => zones.fields[1],
        };
        let duel = session.duel();
        assert_eq!(duel.world().locate(azir.entity).unwrap().zone, expected);
        let destination = if expected == zones.fields[1] {
            expected
        } else {
            base
        };
        assert_eq!(duel.entity_zone(token), Some(destination), "{response}");
    }
}
