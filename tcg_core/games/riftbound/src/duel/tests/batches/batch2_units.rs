use super::batch2_archive as archive;

use super::*;
use crate::{resources::RuneDomain, turn::EXHAUSTED};

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const DECK: &str = include_str!(
    "../../../../../../../tcg_database/games/riftbound/decks/tournament-ood/city/shanghai-1212-01-fiora.json"
);
const RENGAR: &str = "riftbound:rengar-pouncing";
const SHEN: &str = "riftbound:shen-kinkou";

type Session<'p> = RiftboundSession<'p, Xoshiro256PlusPlus>;

fn fixture<'p>(pack: &PackView<'p>, defended: bool) -> Duel<'p, Xoshiro256PlusPlus> {
    let mut duel = setup_duel(pack, DECK);
    let zones = duel.zones();
    let site = zones.fields[0];
    place(
        &mut duel,
        "riftbound:veteran-poro",
        A,
        zones.owned(A, SeatZone::Base).unwrap(),
    );
    if defended {
        place(&mut duel, "riftbound:veteran-poro", B, site);
        duel.fields[0].controller = Some(B);
        duel.sync_site_controllers();
    }
    for actor in [A, B] {
        duel.resources
            .set(actor, duel.rules.runes.energy(), 12)
            .unwrap();
        for domain in [RuneDomain::Fury, RuneDomain::Order] {
            duel.resources
                .set(actor, duel.rules.runes.power(domain), 2)
                .unwrap();
        }
    }
    duel
}

fn next(session: &mut Session<'_>, actor: SeatId) -> SessionRequest {
    let SessionProgress::Choice(request) = session.advance().unwrap() else {
        panic!("expected another decision");
    };
    assert_eq!(request.actor, actor, "{:?}", request.phase);
    request
}

fn select(session: &mut Session<'_>, request: SessionRequest, option: u16) {
    session
        .submit(
            request.actor,
            request.request,
            &SessionInput::Option(option),
        )
        .unwrap();
}

fn choose(session: &mut Session<'_>, actor: SeatId, matches: impl Fn(&CandidateAction) -> bool) {
    let request = next(session, actor);
    let view = session.observe(actor).unwrap();
    let index = view.candidates().unwrap().iter().position(matches).unwrap();
    select(session, request, index.try_into().unwrap());
}

fn enter_showdown(session: &mut Session<'_>) {
    let site = session.duel().zones().fields[0];
    choose(session, A, |action| {
        action.kind == PriorityActionKind::Move as u16 && action.aux == u16::from(site.0)
    });
    let moving = next(session, A);
    assert_eq!(moving.phase, SessionPhase::Move);
    session
        .submit(A, moving.request, &SessionInput::Set(vec![0]))
        .unwrap();
    next(session, A);
    assert_eq!(
        session.duel().turn().priority().window(),
        Window::ShowdownFocus(A)
    );
}

fn destinations(session: &Session<'_>, actor: SeatId, source: EntityRef) -> Vec<(u16, ZoneId)> {
    let handle = public_projection_tests::handle(session.duel(), actor, source);
    session
        .observe(actor)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .enumerate()
        .filter(|(_, action)| {
            action.kind == PriorityActionKind::PlayUnit as u16 && action.subject == Some(handle)
        })
        .map(|(index, action)| {
            (
                index.try_into().unwrap(),
                ZoneId(action.aux.try_into().unwrap()),
            )
        })
        .collect()
}

fn decline_grand_duelist(session: &mut Session<'_>, actor: SeatId) {
    // The fixture legend may channel a rune whenever a unit becomes Mighty.
    choose(session, actor, |action| action.kind == SKIP_TRIGGER_FEE);
}

fn pass(session: &mut Session<'_>, actor: SeatId) {
    choose(session, actor, |action| {
        action.kind == PriorityActionKind::Pass as u16
    });
}

#[test]
#[ignore = "requires Batch 2 candidate at TCG_RIFTBOUND_V136_PACK"]
fn rengar_joins_only_an_attacked_site_and_gains_assault() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    for defended in [false, true] {
        let mut duel = fixture(&pack, defended);
        let zones = duel.zones();
        let base = zones.owned(A, SeatZone::Base).unwrap();
        let hand = zones.owned(A, SeatZone::Hand).unwrap();
        let site = zones.fields[0];
        let rengar = place(&mut duel, RENGAR, A, hand);
        let shen = place(&mut duel, SHEN, A, hand);
        let mut session = RiftboundSession::new(duel);
        next(&mut session, A);
        assert!(matches!(destinations(&session, A, rengar).as_slice(), [(_, at)] if *at == base));
        enter_showdown(&mut session);
        assert!(matches!(destinations(&session, A, shen).as_slice(), [(_, at)] if *at == base));
        let options = destinations(&session, A, rengar);
        assert_eq!(options[0].1, base);
        if !defended {
            // Friendly presence in an uncontested showdown would enable Ambush only.
            assert_eq!(options.len(), 1);
            continue;
        }
        assert_eq!(options.len(), 2);
        assert_eq!(options[1].1, site);
        let request = session.request(A).unwrap();
        select(&mut session, request, options[1].0);
        decline_grand_duelist(&mut session, A);
        next(&mut session, B);
        let duel = session.duel();
        assert_eq!(duel.turn().priority().window(), Window::ShowdownFocus(B));
        assert!(duel.turn().priority().chain().is_empty());
        assert_eq!(duel.world().locate(rengar.entity).unwrap().zone, site);
        let roster = duel.combat_roster().unwrap();
        let joined = roster
            .iter()
            .find(|u| u.unit.entity == rengar.entity)
            .unwrap();
        assert_eq!(joined.might, 5);
        assert_eq!(
            duel.world()
                .resolve_entity(joined.unit)
                .unwrap()
                .orientation,
            EXHAUSTED
        );
        assert_eq!(
            duel.resources
                .amount(A, duel.rules.runes.power(RuneDomain::Fury)),
            Some(1)
        );
    }
}

#[test]
#[ignore = "requires Batch 2 candidate at TCG_RIFTBOUND_V136_PACK"]
fn defending_player_cannot_deploy_rengar_to_an_uncontrolled_site() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = fixture(&pack, false);
    let zones = duel.zones();
    place(&mut duel, "riftbound:veteran-poro", B, zones.fields[0]);
    let rengar = place(
        &mut duel,
        RENGAR,
        B,
        zones.owned(B, SeatZone::Hand).unwrap(),
    );
    let mut session = RiftboundSession::new(duel);
    enter_showdown(&mut session);
    pass(&mut session, A);
    next(&mut session, B);
    let options = destinations(&session, B, rengar);
    assert_eq!(options.len(), 1);
    assert_eq!(options[0].1, zones.owned(B, SeatZone::Base).unwrap());
}

#[test]
#[ignore = "requires Batch 2 candidate at TCG_RIFTBOUND_V136_PACK"]
fn shen_resolves_above_a_spell_and_tanks_for_the_other_defender() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = fixture(&pack, true);
    let zones = duel.zones();
    let site = zones.fields[0];
    let shen = place(&mut duel, SHEN, B, zones.owned(B, SeatZone::Hand).unwrap());
    let spell = place(
        &mut duel,
        "riftbound:grand-strategem",
        A,
        zones.owned(A, SeatZone::Hand).unwrap(),
    );
    let mut session = RiftboundSession::new(duel);
    enter_showdown(&mut session);
    let handle = public_projection_tests::handle(session.duel(), A, spell);
    choose(&mut session, A, |action| action.subject == Some(handle));
    pass(&mut session, A);
    let request = next(&mut session, B);
    let lower = session.duel().turn().priority().chain()[0].id;
    let options = destinations(&session, B, shen);
    assert_eq!(options.len(), 2);
    assert_eq!(options[0].1, zones.owned(B, SeatZone::Base).unwrap());
    assert_eq!(options[1].1, site);
    select(&mut session, request, options[1].0);
    decline_grand_duelist(&mut session, B);
    next(&mut session, A);
    let duel = session.duel();
    let priority = duel.turn().priority();
    assert_eq!(priority.window(), Window::SpellPriority(A));
    assert_eq!(priority.consecutive_passes(), 0);
    assert_eq!(priority.chain().len(), 1);
    assert_eq!(priority.chain()[0].id, lower);
    let roster = duel.combat_roster().unwrap();
    let defender = roster
        .iter()
        .find(|u| u.unit.entity == shen.entity)
        .unwrap();
    assert_eq!((defender.might, defender.tank), (5, true));
    pass(&mut session, A);
    pass(&mut session, B);
    // Resolving the lower spell makes the attacking Poro Mighty.
    decline_grand_duelist(&mut session, A);
    pass(&mut session, B);
    pass(&mut session, A);
    assert_eq!(next(&mut session, A).phase, SessionPhase::Combat);
    let view = session.observe(A).unwrap();
    let [only] = view.candidates().unwrap() else {
        panic!("Tank must be assigned lethal damage before the other defender");
    };
    assert_eq!(only.aux, 5);
    assert_eq!(
        only.subject,
        Some(public_projection_tests::handle(
            session.duel(),
            A,
            defender.unit
        ))
    );
}
