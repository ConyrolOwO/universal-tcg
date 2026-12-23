use super::*;
use crate::{
    resources::RuneDomain,
    spells::{ORDERED_DEFLECT_COMPONENT, RepeatDecision},
    turn::EXHAUSTED,
};
pub(super) const A: SeatId = SeatId::new(0).unwrap();
pub(super) const B: SeatId = SeatId::new(1).unwrap();
pub(super) const DECK: &str = include_str!(
    "../../../../../../../tcg_database/games/riftbound/decks/tournament-ood/major/baltimore-10k-08-nasus.json"
);
pub(super) type Session<'p> = RiftboundSession<'p, Xoshiro256PlusPlus>;
pub(super) type Game<'p> = Duel<'p, Xoshiro256PlusPlus>;

pub(super) fn next(session: &mut Session<'_>) -> SessionRequest {
    let SessionProgress::Choice(request) = session.advance().unwrap() else {
        panic!("expected decision")
    };
    request
}

pub(super) fn choose(session: &mut Session<'_>, choose: impl Fn(&CandidateAction) -> bool) {
    let request = next(session);
    let view = session.observe(request.actor).unwrap();
    let options = view.candidates().unwrap();
    let idx = options
        .iter()
        .position(choose)
        .unwrap_or_else(|| panic!("{request:?}: {options:?}")) as u16;
    let input = match view.choice_schema().unwrap() {
        ChoiceSchema::Option => SessionInput::Option(idx),
        ChoiceSchema::Set { .. } => SessionInput::Set(vec![idx]),
        other => panic!("{other:?}"),
    };
    session
        .submit(request.actor, request.request, &input)
        .unwrap();
}

pub(super) fn select(session: &mut Session<'_>, object: EntityRef) {
    let request = next(session);
    let handle = public_projection_tests::handle(session.duel(), request.actor, object);
    choose(session, |c| c.subject == Some(handle));
}

pub(super) fn offered(session: &mut Session<'_>, object: EntityRef) -> bool {
    let request = next(session);
    let handle = public_projection_tests::handle(session.duel(), request.actor, object);
    session
        .observe(request.actor)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .any(|c| c.subject == Some(handle) && c.kind == PriorityActionKind::PlaySpell as u16)
}

pub(super) fn pass(session: &mut Session<'_>) {
    choose(session, |c| c.kind == PriorityActionKind::Pass as u16);
}

pub(super) fn settle(session: &mut Session<'_>) {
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
    panic!("chain did not settle");
}

pub(super) fn attack(game: &mut Game<'_>, n: u16) {
    let routes = |_: &WorldState, _: MoveRoute| RouteRule::default();
    let site = game.zones().fields[0];
    game.fields[0].controller = Some(B);
    game.sync_site_controllers();
    let mut group = game
        .prepare_move(
            MoveCommand {
                actor: A,
                destination: site,
            },
            routes,
        )
        .unwrap();
    let MoveCommit::Applied(moved) = game
        .commit_move(&mut group, &(0..n).collect::<Vec<_>>(), routes)
        .unwrap()
    else {
        panic!("attack failed")
    };
    game.capture_moved(moved).unwrap();
    assert!(game.open_move_showdown(moved, false).unwrap());
}

fn repeat_choice(session: &mut Session<'_>, pay: bool) {
    let request = next(session);
    let (_, choices) = session
        .observe(request.actor)
        .unwrap()
        .spell_repeat()
        .unwrap();
    let choose = if pay {
        RepeatDecision::Pay {
            energy: 2,
            power: 0,
        }
    } else {
        RepeatDecision::Skip
    };
    let index = choices.iter().position(|c| *c == choose).unwrap();
    session
        .submit(
            request.actor,
            request.request,
            &SessionInput::Option(index as u16),
        )
        .unwrap();
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn meditation_exhausts_as_a_cost_before_priority_or_draws_one_without_a_ready_ally() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (available, pay) in [(false, false), (true, false), (true, true)] {
        let mut game = setup_duel(&pack, DECK);
        let zones = game.zones();
        let hand = zones.owned(A, SeatZone::Hand).unwrap();
        let base = zones.owned(A, SeatZone::Base).unwrap();
        let spell = place(&mut game, "riftbound:meditation", A, hand);
        let ally = place(&mut game, "riftbound:pouty-poro", A, base);
        place(&mut game, "riftbound:spirit-wheel", A, base);
        place(&mut game, "riftbound:pouty-poro", B, zones.fields[1]);
        if !available {
            game.entry
                .world
                .set_orientation(ally.entity, EXHAUSTED)
                .unwrap();
        }
        let before = game.world().members(hand).unwrap().len();
        let energy = game.rules.runes.energy();
        game.resources.set(A, energy, 3).unwrap();
        let mut session = Session::new(game);
        select(&mut session, spell);
        if available {
            let q = next(&mut session);
            assert!(matches!(
                q.phase,
                SessionPhase::Priority(PriorityPrompt::SpellObject { .. })
            ));
            assert_eq!(session.observe(A).unwrap().candidates().unwrap().len(), 2);
            assert!(session.observe(B).unwrap().candidates().is_none());
            choose(&mut session, |c| c.subject.is_some() == pay);
        }
        let game = session.duel();
        let Item::Spell(cast) = &game.turn.priority().chain()[0].payload else {
            panic!()
        };
        assert!(cast.paid.targets.is_empty());
        assert!(!cast.paid.receipt.paid_component(ORDERED_DEFLECT_COMPONENT));
        assert!(
            game.pending_triggers().is_empty(),
            "Spirit Wheel listens to targeting only"
        );
        assert_eq!(cast.object_cost().map(|p| p.object), pay.then_some(ally));
        assert_eq!(
            game.world().resolve_entity(ally).unwrap().orientation,
            if pay || !available { EXHAUSTED } else { READY }
        );
        assert_eq!(game.resources.amount(A, energy), Some(1));
        settle(&mut session);
        assert_eq!(
            session.duel().world().members(hand).unwrap().len(),
            before + usize::from(pay)
        );
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn the_academy_repeats_meditation_without_a_second_exhaust_or_draw_bonus() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut game = batch2_battlefields::held(&pack);
    let hand = game.zones().owned(A, SeatZone::Hand).unwrap();
    let site = game.zones().fields[0];
    let ally = place(&mut game, "riftbound:pouty-poro", A, site);
    let spell = place(&mut game, "riftbound:meditation", A, hand);
    let before = game.world().members(hand).unwrap().len();
    let mut session = Session::new(game);
    select(&mut session, spell);
    repeat_choice(&mut session, true);
    select(&mut session, ally);
    settle(&mut session);
    let game = session.duel();
    assert_eq!(game.resources.amount(A, game.rules.runes.energy()), Some(4));
    assert_eq!(game.world().members(hand).unwrap().len(), before - 1 + 3);
    assert_eq!(
        game.world().resolve_entity(ally).unwrap().orientation,
        EXHAUSTED
    );
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn thwonk_requires_attackers_and_stuns_only_the_selected_ones_taxed_per_execution() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for repeat in [false, true] {
        let mut game = setup_duel(&pack, DECK);
        let zones = game.zones();
        let base = zones.owned(A, SeatZone::Base).unwrap();
        let attackers = [0, 1].map(|_| place(&mut game, "riftbound:pouty-poro", A, base));
        place(&mut game, "riftbound:veteran-poro", B, zones.fields[0]);
        place(&mut game, "riftbound:pouty-poro", A, zones.fields[1]);
        let [own, enemy] = [A, B].map(|p| {
            game.resources.set(p, game.rules.runes.energy(), 4).unwrap();
            game.resources
                .set(p, game.rules.runes.power(RuneDomain::Order), 2)
                .unwrap();
            place(
                &mut game,
                "riftbound:thwonk",
                p,
                zones.owned(p, SeatZone::Hand).unwrap(),
            )
        });
        assert!(!offered(&mut Session::new(game.clone()), own));
        attack(&mut game, 2);
        let mut session = Session::new(game);
        assert!(offered(&mut session, own), "no enemy-only restriction");
        pass(&mut session);
        select(&mut session, enemy);
        repeat_choice(&mut session, repeat);
        let executions = 1 + usize::from(repeat);
        for &unit in &attackers[..executions] {
            assert_eq!(next(&mut session).actor, B);
            let opts = session.observe(B).unwrap().candidates().unwrap();
            assert_eq!(opts.len(), 2);
            assert!(opts.iter().all(|c| c.cost_ref == 1));
            select(&mut session, unit);
        }
        let game = session.duel();
        let Item::Spell(cast) = &game.turn.priority().chain()[0].payload else {
            panic!()
        };
        assert_eq!(
            cast.paid
                .receipt
                .spent_amount(B, game.rules.runes.power(RuneDomain::Order)),
            executions as u32
        );
        assert_eq!(
            cast.paid.receipt.spent_amount(B, game.rules.runes.energy()),
            executions as u32 * 2
        );
        settle(&mut session);
        let game = session.duel();
        let roster = game.combat_roster().unwrap();
        for (i, &unit) in attackers.iter().enumerate() {
            let attacker = roster.iter().find(|fighter| fighter.unit == unit).unwrap();
            assert_eq!(attacker.contributes, i >= executions);
            assert_eq!(
                game.counter(unit, pack_symbol(pack.body, "counter", "stunned").unwrap()),
                Some(i32::from(i < executions))
            );
        }
        let hits: u32 = roster
            .iter()
            .filter(|u| u.controller == A && u.contributes)
            .map(|u| u.might)
            .sum();
        assert_eq!(hits == 0, repeat);
    }
}
