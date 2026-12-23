//! Once-per-turn sacrifice payments and last-known Empower status in a real session.

use super::*;
use crate::{
    battlefield_effects::ReplacementKind, deployment::DeploymentAcceleration,
    resources::RuneDomain, turn::EXHAUSTED,
};

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const DECK: &str = include_str!(
    "../../../../../../../tcg_database/games/riftbound/decks/tournament-ood/major/budapest-lunar-05-mordekaiser.json"
);
const MORDE: &str = "riftbound:mordekaiser-twice-slain";
const EMISSARY: &str = "riftbound:noxian-emissary";
const KILL: &str = "riftbound:vengeance";
type Game<'p> = Duel<'p, Xoshiro256PlusPlus>;
type Session<'p> = RiftboundSession<'p, Xoshiro256PlusPlus>;

fn funded<'p>(pack: &PackView<'p>) -> Game<'p> {
    let mut duel = setup_duel(pack, DECK);
    duel.resources
        .set(A, duel.rules.runes.energy(), 15)
        .unwrap();
    duel.resources
        .set(A, duel.rules.runes.power(RuneDomain::Order), 6)
        .unwrap();
    duel
}

fn next(session: &mut Session<'_>) -> SessionRequest {
    let SessionProgress::Choice(request) = session.advance().unwrap() else {
        panic!("expected a pending choice")
    };
    request
}

fn submit(session: &mut Session<'_>, input: SessionInput) {
    let request = next(session);
    session
        .submit(request.actor, request.request, &input)
        .unwrap();
}

fn index(session: &Session<'_>, actor: SeatId, matches: impl Fn(&CandidateAction) -> bool) -> u16 {
    session
        .observe(actor)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .position(matches)
        .expect("requested action must be offered") as u16
}

fn action(session: &mut Session<'_>, kind: PriorityActionKind, card: Option<EntityRef>) {
    let request = next(session);
    let option = index(session, request.actor, |action| {
        action.kind == kind as u16
            && card.is_none_or(|source| {
                action
                    .subject
                    .and_then(|handle| session.duel().visible_choice_entity(request.actor, handle))
                    == Some(source)
            })
    });
    submit(session, SessionInput::Option(option));
}

fn select(session: &mut Session<'_>, cards: &[EntityRef]) {
    let request = next(session);
    assert_eq!(request.actor, A);
    let mut indices: Vec<_> = cards
        .iter()
        .map(|&card| {
            let handle = public_projection_tests::handle(session.duel(), A, card);
            index(session, A, |action| action.subject == Some(handle))
        })
        .collect();
    indices.sort_unstable();
    submit(session, SessionInput::Set(indices));
}

fn settle(session: &mut Session<'_>) -> SessionPhase {
    for _ in 0..48 {
        let request = next(session);
        match request.phase {
            SessionPhase::Priority(PriorityPrompt::Choice { .. })
                if !matches!(session.duel().turn().priority().window(), Window::Main(_)) =>
            {
                action(session, PriorityActionKind::Pass, None)
            }
            SessionPhase::TriggerOrder | SessionPhase::Combat => {
                submit(session, SessionInput::Option(0))
            }
            SessionPhase::Priority(PriorityPrompt::SpellResources { .. }) => {
                let option = index(session, request.actor, |action| {
                    action.kind == crate::spells::CONTINUE_SPELL_PAYMENT
                });
                submit(session, SessionInput::Option(option));
            }
            _ => return request.phase,
        }
    }
    panic!("priority did not settle")
}

fn finish(session: &mut Session<'_>) {
    let phase = settle(session);
    assert!(
        matches!(phase, SessionPhase::Priority(PriorityPrompt::Choice { .. })),
        "{phase:?}"
    );
    assert!(session.duel().turn().priority().chain().is_empty());
}

fn cast_at(session: &mut Session<'_>, spell: EntityRef, target: EntityRef) {
    action(session, PriorityActionKind::PlaySpell, Some(spell));
    settle(session);
    select(session, &[target]);
}

fn recruits(duel: &Game<'_>) -> usize {
    let base = duel.zones().owned(A, SeatZone::Base).unwrap();
    duel.world()
        .members(base)
        .unwrap()
        .iter()
        .filter(|&&id| {
            let state = duel.world().entity(id).unwrap();
            let card = &duel.pack.cards[state.definition.0 as usize];
            let recruit = duel.pack.strings[card.card_id.to_native() as usize].as_str()
                == "riftbound:recruit";
            if recruit {
                let might = pack_symbol(duel.pack, "stat", "might").unwrap();
                assert_eq!(
                    duel.derived_stat(duel.world().bind_entity(id).unwrap(), might),
                    Some(1)
                );
            }
            recruit
        })
        .count()
}

fn saved(session: &mut Session<'_>, unit: EntityRef, payment: Option<EntityRef>) {
    let phase = settle(session);
    assert!(
        matches!(
            phase,
            SessionPhase::Priority(
                PriorityPrompt::DeathReplacement { .. }
                    | PriorityPrompt::CombatDeathReplacement { .. }
            )
        ),
        "{phase:?}"
    );
    assert!(session.observe(B).unwrap().death_replacement().is_none());
    let view = session.observe(A).unwrap();
    let (_, choices) = view.death_replacement().unwrap();
    assert!(
        choices
            .iter()
            .all(|option| option.target == unit && option.sacrifice != Some(unit))
    );
    assert!(
        choices
            .iter()
            .any(|option| option.kind == ReplacementKind::DeclineSacrificeRecall)
    );
    let option = choices
        .iter()
        .position(|option| match payment {
            Some(ally) => option.sacrifice == Some(ally),
            None => option.kind == ReplacementKind::DeclineSacrificeRecall,
        })
        .unwrap();
    let req = next(session);
    assert!(
        session
            .submit(B, req.request, &SessionInput::Option(option as u16))
            .is_err()
    );
    submit(session, SessionInput::Option(option as u16));
    finish(session);
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn emissary_only_recruits_if_empowered_at_death_and_karthus_repeats_it() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (empower, karthus, count) in [(false, true, 0), (true, false, 2), (true, true, 4)] {
        let mut duel = funded(&pack);
        let base = duel.zones().owned(A, SeatZone::Base).unwrap();
        let hand = duel.zones().owned(A, SeatZone::Hand).unwrap();
        let unit = place(&mut duel, EMISSARY, A, base);
        let spell = place(&mut duel, KILL, A, hand);
        if karthus {
            place(&mut duel, "riftbound:karthus-eternal", A, base);
        }
        let energy = duel.rules.runes.energy();
        let order = duel.rules.runes.power(RuneDomain::Order);
        let empowered = duel.rules.showdown_members.empowered_counter();
        let mut session = Session::new(duel);
        if empower {
            action(&mut session, PriorityActionKind::ActivateGear, Some(unit));
            finish(&mut session);
            let duel = session.duel();
            assert_eq!(duel.resources.amount(A, energy), Some(14));
            assert_eq!(duel.resources.amount(A, order), Some(5));
            assert_eq!(duel.counter(unit, empowered), Some(1));
            let handle = public_projection_tests::handle(duel, A, unit);
            assert!(
                session
                    .observe(A)
                    .unwrap()
                    .candidates()
                    .unwrap()
                    .iter()
                    .all(|action| {
                        action.kind != PriorityActionKind::ActivateGear as u16
                            || action.subject != Some(handle)
                    })
            );
        }
        cast_at(&mut session, spell, unit);
        finish(&mut session);
        assert!(!session.duel().is_live(unit));
        assert_eq!(recruits(session.duel()), count);
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn mordekaiser_accelerates_from_champion_or_enters_exhausted() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for paid in [false, true] {
        let mut duel = setup_duel(&pack, DECK);
        let zones = duel.zones();
        let base = zones.owned(A, SeatZone::Base).unwrap();
        let champion = zones.owned(A, SeatZone::Champion).unwrap();
        let unit = duel
            .world()
            .bind_entity(duel.world().members(champion).unwrap()[0])
            .unwrap();
        let energy = duel.rules.runes.energy();
        let fury = duel.rules.runes.power(RuneDomain::Fury);
        duel.resources.set(A, energy, 8).unwrap();
        duel.resources.set(A, fury, 2).unwrap();
        let mut session = Session::new(duel);
        next(&mut session);
        let handle = public_projection_tests::handle(session.duel(), A, unit);
        let option = index(&session, A, |action| {
            action.kind == PriorityActionKind::PlayUnit as u16
                && action.subject == Some(handle)
                && action.aux == u16::from(base.0)
                && DeploymentAcceleration::from_flags(action.flags)
                    == Some(if paid {
                        DeploymentAcceleration::Printed
                    } else {
                        DeploymentAcceleration::Declined
                    })
        });
        submit(&mut session, SessionInput::Option(option));
        finish(&mut session);
        let duel = session.duel();
        assert_eq!(duel.resources.amount(A, energy), Some(u32::from(!paid)));
        assert_eq!(duel.resources.amount(A, fury), Some(u32::from(!paid)));
        assert_eq!(
            duel.world().entity(unit.entity).unwrap().orientation,
            if paid { READY } else { EXHAUSTED }
        );
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn mordekaiser_requires_another_friendly_unit_and_may_decline() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for has_ally in [false, true] {
        let mut duel = funded(&pack);
        let zones = duel.zones();
        let base = zones.owned(A, SeatZone::Base).unwrap();
        let target = place(&mut duel, MORDE, A, base);
        place(&mut duel, "riftbound:gold", A, base);
        place(
            &mut duel,
            "riftbound:recruit",
            B,
            zones.owned(B, SeatZone::Base).unwrap(),
        );
        let ally = has_ally.then(|| place(&mut duel, EMISSARY, A, base));
        let spell = place(&mut duel, KILL, A, zones.owned(A, SeatZone::Hand).unwrap());
        let mut session = Session::new(duel);
        cast_at(&mut session, spell, target);
        if let Some(ally) = ally {
            saved(&mut session, target, None);
            assert!(session.duel().is_live(ally));
        } else {
            finish(&mut session);
        }
        assert!(!session.duel().is_live(target));
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn mordekaiser_sacrifices_empowered_emissary_heals_and_can_only_replace_once() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = funded(&pack);
    let zones = duel.zones();
    let base = zones.owned(A, SeatZone::Base).unwrap();
    let hand = zones.owned(A, SeatZone::Hand).unwrap();
    let unit = place(&mut duel, MORDE, A, zones.fields[0]);
    duel.fields[0].controller = Some(A);
    duel.sync_site_controllers();
    let damage = duel.rules.combat.damage_counter();
    duel.facts.set_counter(unit, damage, 4);
    let ally = place(&mut duel, EMISSARY, A, base);
    let first = place(&mut duel, KILL, A, hand);
    let second = place(&mut duel, KILL, A, hand);
    let mut session = Session::new(duel);
    action(&mut session, PriorityActionKind::ActivateGear, Some(ally));
    finish(&mut session);
    cast_at(&mut session, first, unit);
    saved(&mut session, unit, Some(ally));
    let duel = session.duel();
    assert_eq!(duel.entity_zone(unit), Some(base));
    assert_eq!(duel.counter(unit, damage), Some(0));
    assert_eq!(
        duel.world().resolve_entity(unit).unwrap().orientation,
        EXHAUSTED
    );
    assert!(!duel.is_live(ally));
    assert_eq!(recruits(duel), 2);
    let mut following_turn = session.clone();
    action(&mut following_turn, PriorityActionKind::EndTurn, None);
    assert_eq!(next(&mut following_turn).actor, B);
    assert!(
        !following_turn
            .duel()
            .facts
            .sacrifice_recalls_this_turn
            .contains(&unit)
    );
    cast_at(&mut session, second, unit);
    finish(&mut session);
    assert!(!session.duel().is_live(unit));
    assert_eq!(recruits(session.duel()), 2);
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn mordekaiser_attacks_for_eight_and_can_sacrifice_an_ally_from_the_same_lethal_wave() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = funded(&pack);
    let zones = duel.zones();
    let base = zones.owned(A, SeatZone::Base).unwrap();
    let site = zones.fields[0];
    let unit = place(&mut duel, MORDE, A, base);
    let ally = place(&mut duel, EMISSARY, A, base);
    let drake = place(&mut duel, "riftbound:mountain-drake", B, site);
    duel.fields[0].controller = Some(B);
    duel.sync_site_controllers();
    let mut session = Session::new(duel);
    action(&mut session, PriorityActionKind::ActivateGear, Some(ally));
    finish(&mut session);
    let option = index(&session, A, |action| {
        action.kind == PriorityActionKind::Move as u16 && action.aux == u16::from(site.0)
    });
    submit(&mut session, SessionInput::Option(option));
    select(&mut session, &[unit, ally]);
    next(&mut session);
    let roster = session.duel().combat_roster().unwrap();
    assert_eq!(
        roster
            .iter()
            .find(|member| member.unit == unit)
            .unwrap()
            .might,
        8
    );
    saved(&mut session, unit, Some(ally));
    let duel = session.duel();
    assert_eq!(duel.entity_zone(unit), Some(base));
    assert!(!duel.is_live(ally));
    assert!(!duel.is_live(drake));
    assert_eq!(recruits(duel), 2);
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn simultaneous_destroy_cannot_consume_the_same_friendly_unit_twice() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = funded(&pack);
    let zones = duel.zones();
    let base = zones.owned(A, SeatZone::Base).unwrap();
    let first = place(&mut duel, MORDE, A, base);
    let second = place(&mut duel, MORDE, A, base);
    let ally = place(&mut duel, EMISSARY, A, base);
    let spell = place(
        &mut duel,
        "riftbound:the-ruination",
        A,
        zones.owned(A, SeatZone::Hand).unwrap(),
    );
    let mut session = Session::new(duel);
    action(&mut session, PriorityActionKind::PlaySpell, Some(spell));
    assert!(matches!(
        settle(&mut session),
        SessionPhase::Priority(PriorityPrompt::DeathReplacement { .. })
    ));
    let view = session.observe(A).unwrap();
    let (_, options) = view.death_replacement().unwrap();
    let index = options
        .iter()
        .position(|choice| choice.target == first && choice.sacrifice == Some(ally))
        .unwrap();
    assert!(
        options
            .iter()
            .any(|choice| choice.target == second && choice.sacrifice == Some(ally))
    );
    submit(&mut session, SessionInput::Option(index as u16));
    settle(&mut session);
    let view = session.observe(A).unwrap();
    let (_, options) = view.death_replacement().unwrap();
    assert_eq!(options.len(), 2);
    assert!(options.iter().all(|choice| choice.sacrifice != Some(ally)));
    for payment in [None, Some(first)] {
        let mut branch = session.clone();
        saved(&mut branch, second, payment);
        let duel = branch.duel();
        let (survivor, victim) = if payment.is_some() {
            (second, first)
        } else {
            (first, second)
        };
        assert_eq!(duel.entity_zone(survivor), Some(base));
        assert_eq!(
            duel.world().resolve_entity(survivor).unwrap().orientation,
            EXHAUSTED
        );
        assert!(!duel.is_live(victim));
        assert!(!duel.is_live(ally));
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn mordekaiser_can_choose_recall_or_let_smite_banish_him() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = funded(&pack);
    let zones = duel.zones();
    let base = zones.owned(A, SeatZone::Base).unwrap();
    let hand = zones.owned(A, SeatZone::Hand).unwrap();
    let unit = place(&mut duel, MORDE, A, zones.fields[0]);
    duel.fields[0].controller = Some(A);
    duel.sync_site_controllers();
    let ally = place(&mut duel, EMISSARY, A, base);
    let smite = place(&mut duel, "riftbound:smite", A, hand);
    let kill = place(&mut duel, KILL, A, hand);
    duel.resources
        .set(A, duel.rules.runes.power(RuneDomain::Fury), 1)
        .unwrap();
    let mut session = Session::new(duel);
    cast_at(&mut session, smite, unit);
    finish(&mut session);
    cast_at(&mut session, kill, unit);
    settle(&mut session);
    let view = session.observe(A).unwrap();
    let (_, options) = view.death_replacement().unwrap();
    assert!(
        options
            .iter()
            .any(|choice| choice.kind == ReplacementKind::Banish)
    );
    let mut decline = session.clone();
    saved(&mut decline, unit, None);
    assert_eq!(
        decline.duel().world().locate(unit.entity).unwrap().zone,
        zones.owned(A, SeatZone::Banish).unwrap()
    );
    assert!(decline.duel().is_live(ally));
    saved(&mut session, unit, Some(ally));
    assert_eq!(session.duel().entity_zone(unit), Some(base));
    assert!(!session.duel().is_live(ally));
}
