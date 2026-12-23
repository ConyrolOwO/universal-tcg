//! Defense triggers belong to the defending player, once per combat.

use super::*;
use crate::combat::{Allocation, AssignmentAnswer, AssignmentChoice, CombatUnit};

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const DECK: &str = include_str!(
    "../../../../../../../tcg_database/games/riftbound/decks/tournament-ood/major/baltimore-10k-08-nasus.json"
);
type Game<'p> = Duel<'p, Xoshiro256PlusPlus>;

fn site_duel<'p>(pack: &PackView<'p>, card: &str) -> Game<'p> {
    let selected = setup_duel(pack, DECK).entry.battlefields[0].definition;
    let index = pack.body.cards[selected.0 as usize].card_id.to_native();
    let mut duel = setup_duel(
        pack,
        &DECK.replace(pack.body.strings[index as usize].as_str(), card),
    );
    duel.fields[0].controller = Some(B);
    duel.sync_site_controllers();
    duel
}

fn start(duel: &mut Game<'_>, attacker: EntityRef) -> ShowdownStart {
    let battlefield = duel.zones().fields[0];
    let opened = ShowdownStart {
        attacker: A,
        previous_controller: Some(B),
        combat: true,
        battlefield,
    };
    assert_eq!(duel.entity_zone(attacker), Some(battlefield));
    duel.open_showdown_members(opened, false).unwrap();
    assert!(!duel.capture_showdown_role_gains().unwrap());
    let [capture] = duel.pending_triggers() else {
        panic!("a battlefield triggers once even with two defenders")
    };
    assert_eq!(Some(capture.event), duel.event_kind("battlefield_defend"));
    assert_eq!(capture.origin.actor, B);
    assert_eq!(capture.origin.source, duel.entry.battlefields[0].card);
    opened
}

fn choose(duel: &mut Game<'_>, target: EntityRef, expected: &[EntityRef]) {
    let mut session = RiftboundSession::new(duel.clone());
    let request = super::batch4_burrow::next(&mut session);
    let SessionPhase::Priority(PriorityPrompt::TriggerTarget(_)) = request.phase else {
        panic!("the defender chooses the beneficiary")
    };
    assert_eq!(request.actor, B);
    assert!(session.observe(A).unwrap().candidates().is_none());
    let view = session.observe(B).unwrap();
    let choices: Vec<_> = view
        .candidates()
        .unwrap()
        .iter()
        .map(|choice| {
            session
                .duel()
                .visible_choice_entity(B, choice.subject.unwrap())
                .unwrap()
        })
        .collect();
    assert_eq!(choices.len(), expected.len());
    assert!(expected.iter().all(|unit| choices.contains(unit)));
    let response =
        SessionInput::Option(choices.iter().position(|unit| *unit == target).unwrap() as u16);
    assert!(session.submit(A, request.request, &response).is_err());
    session.submit(B, request.request, &response).unwrap();
    *duel = session.duel().clone();
    let id = duel.turn.priority().chain().last().unwrap().id;
    while let Window::SpellPriority(seat) = duel.turn.priority().window() {
        submit_pass(duel, seat);
    }
    assert_eq!(duel.turn.priority().window(), Window::ReadyToResolve(id));
    duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
        .unwrap();
    assert_eq!(
        duel.advance_effect(64).unwrap(),
        ChainProgress::CleaningUp { id, entered: None }
    );
    duel.finish_chain_cleanup(id).unwrap();
}

fn finish(duel: &mut Game<'_>, opened: ShowdownStart, roster: &[CombatUnit], combat: &mut Combat) {
    while let Window::ShowdownFocus(seat) = duel.turn.priority().window() {
        submit_pass(duel, seat);
    }
    assert_eq!(duel.turn.priority().window(), Window::FinishShowdown);
    let CombatProgress::Resolved(outcome) = combat.advance().unwrap() else {
        panic!("the defender hits the only attacker")
    };
    let receipt = duel
        .apply_combat(
            CombatInput {
                showdown: opened,
                roster,
                outcome,
                rules: AssignmentRules::default(),
            },
            &OrdinaryCombat,
        )
        .unwrap();
    duel.capture_combat_deaths(&receipt).unwrap();
    duel.combat_victory(&receipt).unwrap();
    duel.update_showdown_control().unwrap();
    duel.finish_showdown().unwrap();
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn fortified_position_can_choose_any_unit_and_stacks_shield_until_combat_ends() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = site_duel(&pack, "riftbound:fortified-position");
    let fields = duel.zones().fields;
    let base = duel.zones().owned(B, SeatZone::Base).unwrap();
    let defender = place(&mut duel, "riftbound:stalwart-poro", B, fields[0]);
    let attacker = place(&mut duel, "riftbound:recruit", A, fields[0]);
    let absent = place(&mut duel, "riftbound:veteran-poro", B, base);
    let away = place(&mut duel, "riftbound:veteran-poro", A, fields[1]);
    let opened = start(&mut duel, attacker);
    let shield = pack_symbol(duel.pack, "keyword", "Shield").unwrap();
    let might = pack_symbol(duel.pack, "stat", "might").unwrap();
    let base_might = duel.derived_stat(defender, might).unwrap() as u32;
    let before = duel.combat_roster().unwrap();
    assert_eq!(before[0].might, base_might + 1);
    let candidates = [attacker, defender, absent, away];
    let mut branch = duel.clone();
    choose(&mut branch, attacker, &candidates);
    assert_eq!(
        branch.view().extra_keyword_amount(attacker, shield),
        Some(2)
    );
    assert_eq!(branch.combat_roster().unwrap(), before);

    choose(&mut duel, defender, &candidates);
    let roster = duel.combat_roster().unwrap();
    assert_eq!(roster[0].might, base_might + 3);
    let mut combat = Combat::new(
        A,
        Some(B),
        true,
        roster.iter().copied(),
        AssignmentRules::default(),
    )
    .unwrap();
    finish(&mut duel, opened, &roster, &mut combat);
    assert_eq!(duel.view().extra_keyword_amount(defender, shield), Some(0));
    assert_eq!(duel.view().has_keyword(defender, shield), Some(true));
    assert_eq!(duel.derived_stat(defender, might), Some(base_might as i32));
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn durand_memorial_only_grants_a_local_ally_tank_and_forces_damage_priority() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = site_duel(&pack, "riftbound:durand-memorial");
    let fields = duel.zones().fields;
    let base = duel.zones().owned(B, SeatZone::Base).unwrap();
    let other = place(&mut duel, "riftbound:veteran-poro", B, fields[0]);
    let chosen = place(&mut duel, "riftbound:stalwart-poro", B, fields[0]);
    let attacker = place(&mut duel, "riftbound:recruit", A, fields[0]);
    place(&mut duel, "riftbound:veteran-poro", B, base);
    place(&mut duel, "riftbound:veteran-poro", B, fields[1]);
    let opened = start(&mut duel, attacker);
    let tank = pack_symbol(duel.pack, "keyword", "Tank").unwrap();
    assert_eq!(duel.view().has_keyword(chosen, tank), Some(false));
    choose(&mut duel, chosen, &[other, chosen]);
    let roster = duel.combat_roster().unwrap();
    assert!(roster[1].tank);
    let mut combat = Combat::new(
        A,
        Some(B),
        true,
        roster.iter().copied(),
        AssignmentRules::default(),
    )
    .unwrap();
    let CombatProgress::Awaiting(request) = combat.advance().unwrap() else {
        panic!("two defenders require an assignment")
    };
    let hit = Allocation {
        target: chosen,
        amount: 1,
    };
    let id = request.id;
    assert_eq!(request.choice, AssignmentChoice::Allocate(vec![hit]));
    assert!(
        combat
            .submit(
                A,
                id,
                AssignmentAnswer::Allocate(Allocation {
                    target: other,
                    amount: 1
                })
            )
            .is_err()
    );
    combat
        .submit(A, id, AssignmentAnswer::Allocate(hit))
        .unwrap();
    finish(&mut duel, opened, &roster, &mut combat);
    assert_eq!(duel.view().has_keyword(chosen, tank), Some(false));
}
