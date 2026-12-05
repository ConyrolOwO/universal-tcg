use std::fs;

use tcg_core::{EntityState, random::Xoshiro256PlusPlus};
use tcg_ir::vm::TargetBindings;
use tcg_pack::{DeckSpec, read_pack};

use super::*;
use crate::{
    ballots::PriorityActionKind,
    combat::{AssignmentRules, Combat, CombatCatalog, CombatProgress},
    combat_apply::OrdinaryCombat,
    movement::ShowdownStart,
    setup::{Opening, OpeningProgress, READY},
};

fn submit_pass(duel: &mut Duel<'_, Xoshiro256PlusPlus>, seat: SeatId) -> Window {
    let routes = |_: &WorldState, _: MoveRoute| RouteRule::default();
    let PriorityPrompt::Choice { request, actor } = duel.open_priority(routes, &[]).unwrap() else {
        panic!("the active window must offer a pass");
    };
    assert_eq!(actor, seat);
    let view = duel.observe(seat).unwrap();
    let option = view
        .candidates()
        .unwrap()
        .iter()
        .position(|action| action.kind == PriorityActionKind::Pass as u16)
        .unwrap();
    let response = PriorityResponse {
        request,
        option: u16::try_from(option).unwrap(),
    };
    let PrioritySubmission::Passed(window) = duel.submit_priority(seat, response, routes).unwrap()
    else {
        panic!("the seat's projected pass must advance priority");
    };
    window
}

fn place(
    duel: &mut Duel<'_, Xoshiro256PlusPlus>,
    key: &str,
    owner: SeatId,
    zone: ZoneId,
) -> EntityRef {
    let index = duel
        .pack
        .cards
        .iter()
        .position(|card| duel.pack.strings[card.card_id.to_native() as usize].as_str() == key)
        .unwrap();
    let definition = CardDefId(index as u32);
    let slot = duel.entry.world.members(zone).unwrap().len() as u16;
    let id = duel
        .entry
        .world
        .add_entity(
            EntityState {
                definition,
                owner,
                controller: owner,
                orientation: READY,
                keywords: duel.board.printed_keywords(definition).unwrap(),
                ..EntityState::default()
            },
            Location { zone, slot },
        )
        .unwrap();
    duel.entry.world.bind_entity(id).unwrap()
}

#[test]
#[ignore = "requires the real frozen V136 Constructed candidate at TCG_RIFTBOUND_V136_PACK"]
fn v136_native_showdown_runs_deathknell_before_conquer() {
    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_V136_PACK").unwrap()).unwrap();
    let pack = read_pack(&bytes).unwrap();
    let source: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../decks/reference/tournament/budapest-ornn.json"
    ))
    .unwrap();
    let deck: DeckSpec = serde_json::from_value(source["deck"].clone()).unwrap();
    let a = SeatId::new(0).unwrap();
    let b = SeatId::new(1).unwrap();
    let mut setup = Opening::new(
        &pack,
        [&deck, &deck],
        Some(a),
        Xoshiro256PlusPlus::from_seed(1),
    )
    .unwrap();
    for seat in [a, b] {
        let OpeningProgress::Mulligan { actor, request_id } = setup.advance() else {
            panic!("expected mulligan")
        };
        assert_eq!(actor, seat);
        setup.submit_mulligan(seat, request_id, &[]).unwrap();
    }
    setup.finish_empty_beginning().unwrap();
    let mut duel = Duel::from_opening(&pack, setup.into_first_main().unwrap()).unwrap();
    let zones = duel.zones();
    let battlefield = zones.fields[0];
    let base = zones.owned(a, SeatZone::Base).unwrap();
    let trash = zones.owned(b, SeatZone::Trash).unwrap();
    let b_runes = zones.owned(b, SeatZone::Runes).unwrap();
    let stronger = place(&mut duel, "riftbound:navori-scout", a, base);
    let defeated = place(&mut duel, "riftbound:soaring-scout", b, battlefield);
    duel.fields[0].controller = Some(b);
    let routes = |_: &WorldState, _: MoveRoute| RouteRule::default();
    let PriorityPrompt::Choice { request, actor } = duel.open_priority(routes, &[]).unwrap() else {
        panic!("the attacker must choose a main action");
    };
    assert_eq!(actor, a);
    let option = duel
        .observe(a)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .position(|action| {
            action.kind == PriorityActionKind::Move as u16 && action.aux == u16::from(battlefield.0)
        })
        .unwrap();
    let response = PriorityResponse {
        request,
        option: u16::try_from(option).unwrap(),
    };
    let PrioritySubmission::Move(mut move_request) =
        duel.submit_priority(a, response, routes).unwrap()
    else {
        panic!("a movement option continues with the eligible unit group");
    };
    assert_eq!(move_request.candidates().len(), 1);
    assert_eq!(move_request.candidates()[0].unit, stronger);
    assert_eq!(duel.world().locate(stronger.entity).unwrap().zone, base);
    let MoveCommit::Applied(moved) = duel
        .commit_move(&mut move_request, &[0], |_, _| RouteRule::default())
        .unwrap()
    else {
        panic!("first commit must move")
    };
    duel.capture_moved(moved).unwrap();
    assert!(duel.open_move_showdown(moved, false).unwrap());
    assert_eq!(submit_pass(&mut duel, a), Window::ShowdownFocus(b));
    assert_eq!(submit_pass(&mut duel, b), Window::FinishShowdown);

    let catalog = CombatCatalog::from_archive(pack.body).unwrap();
    let roster = [(defeated, b), (stronger, a)].map(|(entity, owner)| {
        let definition = duel.world().resolve_entity(entity).unwrap().definition;
        catalog
            .read(definition)
            .unwrap()
            .unit(entity, owner, a, 0)
            .unwrap()
    });
    let rules = AssignmentRules::default();
    let mut combat = Combat::new(a, Some(b), true, roster, rules).unwrap();
    let CombatProgress::Resolved(outcome) = combat.advance().unwrap() else {
        panic!("each side has only one candidate")
    };
    let showdown = ShowdownStart {
        battlefield,
        attacker: a,
        previous_controller: Some(b),
        combat: true,
    };
    let receipt = duel
        .apply_combat(
            CombatInput {
                showdown,
                roster: &roster,
                outcome,
                rules,
            },
            &OrdinaryCombat,
        )
        .unwrap();
    assert_eq!(receipt.deaths.len(), 1);
    assert_eq!(receipt.deaths[0].before.lki.entity, defeated);
    assert_eq!(duel.world().locate(defeated.entity).unwrap().zone, trash);
    duel.capture_combat_deaths(&receipt).unwrap();
    assert_eq!(duel.pending_triggers().len(), 1);
    assert_eq!(duel.pending_triggers()[0].origin.actor, b);
    assert_eq!(duel.pending_triggers()[0].origin.source, defeated);
    assert!(duel.update_showdown_control().is_err());
    duel.begin_trigger_placement().unwrap();
    let id = duel
        .place_trigger(
            b,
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
        Window::SpellPriority(b)
    );
    assert_eq!(submit_pass(&mut duel, b), Window::SpellPriority(a));
    assert_eq!(submit_pass(&mut duel, a), Window::ReadyToResolve(id));
    assert_eq!(
        duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
            .unwrap(),
        ChainProgress::Effect(Progress::Running)
    );
    assert_eq!(
        duel.advance_effect(20).unwrap(),
        ChainProgress::CleaningUp { id, entered: None }
    );
    let channels = duel.world().members(b_runes).unwrap();
    assert_eq!(channels.len(), 1);
    assert_eq!(
        duel.world().entity(channels[0]).unwrap().orientation,
        crate::turn::EXHAUSTED
    );
    assert_eq!(
        duel.finish_chain_cleanup(id).unwrap(),
        Window::FinishShowdown
    );
    assert_eq!(
        duel.combat_victory(&receipt).unwrap().unwrap().winner,
        Some(a)
    );
    let control = duel.update_showdown_control().unwrap();
    assert_eq!(control.next.controller, Some(a));
    let score = duel
        .score(
            control.conquer.unwrap(),
            ScorePolicy {
                threshold: THRESHOLD,
                battlefield_prevented: false,
                point_gain_prevented: false,
                replace_point_with_draw: None,
            },
        )
        .unwrap();
    assert!(matches!(score, BattlefieldOutcome::Scored { .. }));
    duel.finish_showdown().unwrap();
    assert_eq!(duel.turn().scores().points(a).unwrap(), 1);
    assert_eq!(duel.turn().priority().window(), Window::Main(a));
}
