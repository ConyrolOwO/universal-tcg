use std::fs;

#[path = "batches/batch10_spells.rs"]
mod batch10_spells;

#[path = "regression/audit_regression_tests.rs"]
mod audit_regression_tests;
#[path = "regression/core_bugfix_tests.rs"]
mod core_bugfix_tests;
#[path = "batches/batch10_auras.rs"]
mod batch10_auras;
#[path = "batches/batch10_movement.rs"]
mod batch10_movement;
#[path = "batches/batch10_orientation.rs"]
mod batch10_orientation;
#[path = "batches/batch10_sites.rs"]
mod batch10_sites;
#[path = "batches/batch1_combat_and_choice_tests.rs"]
mod batch1_combat_and_choice_tests;
#[path = "batches/batch2_battlefields.rs"]
mod batch2_battlefields;
#[path = "batches/batch2_sites.rs"]
mod batch2_sites;
#[path = "batches/batch2_spells.rs"]
mod batch2_spells;
#[path = "batches/batch2_units.rs"]
mod batch2_units;
#[path = "batches/batch3_azir.rs"]
mod batch3_azir;
#[path = "batches/batch3_emperor.rs"]
mod batch3_emperor;
#[path = "batches/batch3_spells.rs"]
mod batch3_spells;
#[path = "batches/batch4_burrow.rs"]
mod batch4_burrow;
#[path = "batches/batch4_death.rs"]
mod batch4_death;
#[path = "batches/batch4_decree.rs"]
mod batch4_decree;
#[path = "batches/batch4_matron.rs"]
mod batch4_matron;
#[path = "batches/batch4_mortality.rs"]
mod batch4_mortality;
#[path = "batches/batch4_revealed_spell.rs"]
mod batch4_revealed_spell;
#[path = "batches/batch4_revenant.rs"]
mod batch4_revenant;
#[path = "batches/batch4_token.rs"]
mod batch4_token;
#[path = "batches/batch5a_battlefields.rs"]
mod batch5a_battlefields;
#[path = "batches/batch5a_lucian.rs"]
mod batch5a_lucian;
#[path = "batches/batch5a_mindsplitter.rs"]
mod batch5a_mindsplitter;
#[path = "batches/batch5a_spells.rs"]
mod batch5a_spells;
#[path = "batches/batch5a_units.rs"]
mod batch5a_units;
#[path = "batches/batch5b_ezreal.rs"]
mod batch5b_ezreal;
#[path = "batches/batch5b_flow.rs"]
mod batch5b_flow;
#[path = "batches/batch5b_zed.rs"]
mod batch5b_zed;
#[path = "batches/batch6_recycle.rs"]
mod batch6_recycle;
#[path = "batches/batch6_replay.rs"]
mod batch6_replay;
#[path = "batches/batch6_spells.rs"]
mod batch6_spells;
#[path = "batches/batch6_units.rs"]
mod batch6_units;
#[path = "batches/batch7a_costs.rs"]
mod batch7a_costs;
#[path = "batches/batch7a_deaths.rs"]
mod batch7a_deaths;
#[path = "batches/batch7a_entry.rs"]
mod batch7a_entry;
#[path = "batches/batch7a_spells.rs"]
mod batch7a_spells;
#[path = "batches/batch7a_units.rs"]
mod batch7a_units;
#[path = "batches/batch7a_weapons.rs"]
mod batch7a_weapons;
#[path = "batches/batch8_accelerate.rs"]
mod batch8_accelerate;
#[path = "batches/batch8_auras.rs"]
mod batch8_auras;
#[path = "batches/batch8_costs.rs"]
mod batch8_costs;
#[path = "batches/batch8_entry.rs"]
mod batch8_entry;
#[path = "batches/batch8_hidden.rs"]
mod batch8_hidden;
#[path = "batches/batch8_triggers.rs"]
mod batch8_triggers;
#[path = "batches/batch9_empower.rs"]
mod batch9_empower;
#[path = "batches/batch9_equipment.rs"]
mod batch9_equipment;
#[path = "batches/batch9_grants.rs"]
mod batch9_grants;
#[path = "batches/batch9_misc.rs"]
mod batch9_misc;
#[path = "batches/batch9_weapons.rs"]
mod batch9_weapons;
#[path = "features/battlefield_exchange_tests.rs"]
mod battlefield_exchange_tests;
#[path = "batches/cards_batch1_cost_recall_tests.rs"]
mod cards_batch1_cost_recall_tests;
#[path = "features/combat_role_receipts_tests.rs"]
mod combat_role_receipts_tests;
#[path = "features/controlled_unit_tests.rs"]
mod controlled_unit_tests;
#[path = "features/death_from_below_tests.rs"]
mod death_from_below_tests;
#[path = "features/death_site_tests.rs"]
mod death_site_tests;
#[path = "features/decree_tests.rs"]
mod decree_tests;
#[path = "features/dynamic_battlefield_tests.rs"]
mod dynamic_battlefield_tests;
#[path = "batches/equipment_batch1_tests.rs"]
mod equipment_batch1_tests;
#[path = "features/gear_activation_tests.rs"]
mod gear_activation_tests;
#[path = "features/hand_spell_tests.rs"]
mod hand_spell_tests;
#[path = "features/hidden_reveal_tests.rs"]
mod hidden_reveal_tests;
#[path = "features/linked_banish_tests.rs"]
mod linked_banish_tests;
#[path = "features/mask_of_foresight_tests.rs"]
mod mask_of_foresight_tests;
#[path = "features/morbid_return_tests.rs"]
mod morbid_return_tests;
#[path = "features/ordinary_deflect_tests.rs"]
mod ordinary_deflect_tests;
#[path = "features/player_information_tests.rs"]
mod player_information_tests;
#[path = "features/public_projection_tests.rs"]
pub(super) mod public_projection_tests;
#[path = "features/ravenbloom_tests.rs"]
mod ravenbloom_tests;
#[path = "regression/rb_ours_wave3_cards_tests.rs"]
mod rb_ours_wave3_cards_tests;
#[path = "regression/rb_ours_wave3_states.rs"]
mod rb_ours_wave3_states;
#[path = "regression/rb_ours_wave4_cards_tests.rs"]
mod rb_ours_wave4_cards_tests;
#[path = "regression/rb_ours_wave4_states_tests.rs"]
mod rb_ours_wave4_states_tests;
#[path = "regression/rb_ours_wave4_tests.rs"]
mod rb_ours_wave4_tests;
#[path = "regression/rb_ours_wave5_tests.rs"]
mod rb_ours_wave5_tests;
#[path = "regression/rb_ours_wave6_tests.rs"]
mod rb_ours_wave6_tests;
#[path = "features/rule_receipt_tests.rs"]
mod rule_receipt_tests;
#[path = "features/spell_modal_tests.rs"]
mod spell_modal_tests;
#[path = "regression/stage_two_witnesses.rs"]
mod stage_two_witnesses;
#[path = "features/temporary_control_tests.rs"]
mod temporary_control_tests;
#[path = "features/time_warp_tests.rs"]
mod time_warp_tests;
#[path = "features/token_destination_integration_tests.rs"]
mod token_destination_integration_tests;
#[path = "tournament/tournament_action_observer_tests.rs"]
mod tournament_action_observer_tests;
#[path = "tournament/tournament_combat_context_tests.rs"]
mod tournament_combat_context_tests;
#[path = "tournament/tournament_combat_tests.rs"]
mod tournament_combat_tests;
#[path = "tournament/tournament_consequence_tests.rs"]
mod tournament_consequence_tests;
#[path = "tournament/tournament_cost_tests.rs"]
mod tournament_cost_tests;
#[path = "tournament/tournament_damage_tests.rs"]
mod tournament_damage_tests;
#[path = "tournament/tournament_death_cost_tests.rs"]
mod tournament_death_cost_tests;
#[path = "tournament/tournament_equipment_death_tests.rs"]
mod tournament_equipment_death_tests;
#[path = "tournament/tournament_followup_tests.rs"]
mod tournament_followup_tests;
#[path = "tournament/tournament_instructed_tests.rs"]
mod tournament_instructed_tests;
#[path = "tournament/tournament_legend_tests.rs"]
mod tournament_legend_tests;
#[path = "tournament/tournament_movement_tests.rs"]
mod tournament_movement_tests;
#[path = "tournament/tournament_rune_tests.rs"]
mod tournament_rune_tests;
#[path = "tournament/tournament_sideboard_rules_tests.rs"]
mod tournament_sideboard_rules_tests;

#[path = "tournament/tournament_board_tests.rs"]
mod tournament_board_tests;
#[path = "tournament/tournament_combat_price_tests.rs"]
mod tournament_combat_price_tests;
#[path = "tournament/tournament_forge_tests.rs"]
mod tournament_forge_tests;
#[path = "tournament/tournament_placement_tests.rs"]
mod tournament_placement_tests;
#[path = "tournament/tournament_reflection_tests.rs"]
mod tournament_reflection_tests;
#[path = "tournament/tournament_sideboard_effects_tests.rs"]
mod tournament_sideboard_effects_tests;
#[path = "tournament/tournament_sideboard_tests.rs"]
mod tournament_sideboard_tests;
#[path = "tournament/tournament_site_tests.rs"]
mod tournament_site_tests;
#[path = "tournament/tournament_visibility_tests.rs"]
mod tournament_visibility_tests;
#[path = "features/zone_trigger_integration_tests.rs"]
mod zone_trigger_integration_tests;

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

use candidate_archive as batch2_archive;

fn candidate_archive() -> tcg_pack::game_pack::PackBytes {
    let path = std::env::var_os("TCG_RIFTBOUND_V136_PACK").expect("V136 candidate pack path");
    let bytes = fs::read(path).expect("read the V136 candidate pack");
    let mut pack = tcg_pack::game_pack::PackBytes::with_capacity(bytes.len());
    pack.extend_from_slice(&bytes);
    pack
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

fn setup_duel<'p>(pack: &PackView<'p>, fixture: &str) -> Duel<'p, Xoshiro256PlusPlus> {
    let source: serde_json::Value = serde_json::from_str(fixture).unwrap();
    let deck: DeckSpec = serde_json::from_value(source["deck"].clone()).unwrap();
    let a = SeatId::new(0).unwrap();
    let b = SeatId::new(1).unwrap();
    let mut setup = Opening::new(
        pack,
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
    Duel::from_opening(pack, setup.into_first_main().unwrap()).unwrap()
}

fn setup_duel_without_abandoned_hall<'p>(
    pack: &PackView<'p>,
    fixture: &str,
) -> Duel<'p, Xoshiro256PlusPlus> {
    // Keep the seeded deck and sites while isolating tests from Hall's spell observer.
    setup_duel(
        pack,
        &fixture.replace("riftbound:abandoned-hall", "riftbound:seat-of-power"),
    )
}

fn decline_optional_fixture_trigger(duel: &mut Duel<'_, Xoshiro256PlusPlus>, donor: &str) {
    let capture = match duel.pending_triggers() {
        [] => return,
        [capture] => capture,
        captures => panic!("expected only the optional {donor} fixture trigger, got {captures:?}"),
    };
    let card = &duel.pack.cards[capture.donor_definition.0 as usize];
    assert_eq!(
        duel.pack.strings[card.card_id.to_native() as usize].as_str(),
        donor
    );
    assert!(capture.optional);
    let chooser = capture.chooser;
    let already_placing = duel.turn.priority().window() == Window::PlacingTriggers;
    if !already_placing {
        duel.begin_trigger_placement().unwrap();
    }
    assert!(
        duel.place_trigger(
            chooser,
            0,
            Announcement {
                accepted: false,
                targets: TargetBindings::new(),
                payment: None,
            }
        )
        .unwrap()
        .is_none()
    );
    if !already_placing {
        duel.finish_trigger_placement().unwrap();
    }
}

#[test]
#[ignore = "requires the real frozen V136 Constructed candidate at TCG_RIFTBOUND_V136_PACK"]
fn v136_native_showdown_runs_deathknell_before_conquer() {
    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_V136_PACK").unwrap()).unwrap();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel(
        &pack,
        include_str!(
            "../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-ornn.json"
        ),
    );
    let a = SeatId::new(0).unwrap();
    let b = SeatId::new(1).unwrap();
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
    decline_optional_fixture_trigger(&mut duel, "riftbound:veiled-temple");
    duel.finish_showdown().unwrap();
    assert_eq!(duel.turn().scores().points(a).unwrap(), 1);
    assert_eq!(duel.turn().priority().window(), Window::Main(a));
}

#[test]
#[ignore = "requires the real frozen V136 Constructed candidate at TCG_RIFTBOUND_V136_PACK"]
fn v136_gust_uses_private_target_ballot_and_returns_the_declared_unit() {
    use crate::spells::{SPELL_TARGET_ACTION, SpellTargetResponse};

    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_V136_PACK").unwrap()).unwrap();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel_without_abandoned_hall(
        &pack,
        include_str!(
            "../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-04.json"
        ),
    );
    let a = SeatId::new(0).unwrap();
    let b = SeatId::new(1).unwrap();
    let zones = duel.zones();
    let hand = zones.owned(a, SeatZone::Hand).unwrap();
    let opponent_hand = zones.owned(b, SeatZone::Hand).unwrap();
    let gust_id = duel
        .world()
        .entities()
        .find(|(_, state)| {
            state.owner == a
                && pack.body.strings[pack.body.cards[state.definition.0 as usize]
                    .card_id
                    .to_native() as usize]
                    .as_str()
                    == "riftbound:gust"
        })
        .unwrap()
        .0;
    if duel.world().locate(gust_id).unwrap().zone != hand {
        let slot = duel.world().members(hand).unwrap().len() as u16;
        duel.entry
            .world
            .move_entity(
                gust_id,
                Location { zone: hand, slot },
                IncarnationChange::Advance,
            )
            .unwrap();
    }
    let first = place(&mut duel, "riftbound:watchful-sentry", b, zones.fields[0]);
    let second = place(&mut duel, "riftbound:apprentice-smith", a, zones.fields[1]);
    let routes = |_: &WorldState, _: MoveRoute| RouteRule::default();
    let PriorityPrompt::Choice { request, actor } = duel.open_priority(routes, &[]).unwrap() else {
        panic!("expected Main");
    };
    assert_eq!(actor, a);
    let choices = duel.observe(a).unwrap();
    let option = choices
        .candidates()
        .unwrap()
        .iter()
        .position(|action| {
            action.kind == PriorityActionKind::PlaySpell as u16
                && action
                    .subject
                    .and_then(|handle| duel.entry.observers[0].resolve_handle(duel.world(), handle))
                    == duel.world().bind_entity(gust_id)
        })
        .unwrap();
    let option = option as u16;
    let cost = choices.priority_cost(choices.candidates().unwrap()[usize::from(option)].cost_ref);
    assert_eq!(
        cost,
        Some(ActionCost {
            energy: 1,
            power: 0
        })
    );
    let response = PriorityResponse { request, option };
    let PrioritySubmission::SpellTarget(request) =
        duel.submit_priority(a, response, routes).unwrap()
    else {
        panic!("Gust asks for the announced target before payment");
    };
    let view = duel.observe(a).unwrap();
    assert_eq!(view.spell_target_request(), Some(request));
    assert_eq!(
        view.choice_schema(),
        Some(ChoiceSchema::Set { min: 1, max: 1 })
    );
    assert_eq!(duel.observe(b).unwrap().spell_target_request(), None);
    assert!(duel.observe(b).unwrap().candidates().is_none());
    assert!(duel.turn.priority().chain().is_empty());
    assert_eq!(duel.world().locate(gust_id).unwrap().zone, hand);
    let actual: Vec<_> = view
        .candidates()
        .unwrap()
        .iter()
        .map(|option| {
            assert_eq!(option.kind, SPELL_TARGET_ACTION);
            duel.entry.observers[0]
                .resolve_handle(duel.world(), option.subject.unwrap())
                .unwrap()
        })
        .collect();
    assert_eq!(actual, [first, second]);
    assert!(
        duel.submit_spell_target(
            b,
            SpellTargetResponse {
                request,
                options: &[0]
            }
        )
        .is_err()
    );
    assert!(duel.turn.priority().chain().is_empty());
    let id = duel
        .submit_spell_target(
            a,
            SpellTargetResponse {
                request,
                options: &[0],
            },
        )
        .unwrap();
    assert_eq!(
        duel.world().locate(gust_id).unwrap().zone,
        zones.owned(a, SeatZone::Chain).unwrap()
    );
    submit_pass(&mut duel, a);
    submit_pass(&mut duel, b);
    duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
        .unwrap();
    assert_eq!(
        duel.advance_effect(16).unwrap(),
        ChainProgress::CleaningUp { id, entered: None }
    );
    assert_eq!(duel.finish_chain_cleanup(id).unwrap(), Window::Main(a));
    assert_eq!(
        duel.world().locate(first.entity).unwrap().zone,
        opponent_hand
    );
    assert!(duel.world().resolve_entity(first).is_none());
    assert_eq!(
        duel.world().locate(second.entity).unwrap().zone,
        zones.fields[1]
    );
    assert_eq!(
        duel.world().locate(gust_id).unwrap().zone,
        zones.owned(a, SeatZone::Trash).unwrap()
    );
}

#[test]
#[ignore = "requires the real frozen V136 Constructed candidate at TCG_RIFTBOUND_V136_PACK"]
fn v136_hidden_blade_resumes_on_the_protected_units_controller() {
    use crate::{battlefield_effects::ReplacementKind, resources::RuneDomain};

    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_V136_PACK").unwrap()).unwrap();
    let pack = read_pack(&bytes).unwrap();
    let a = SeatId::new(0).unwrap();
    let b = SeatId::new(1).unwrap();
    let routes = |_: &WorldState, _: MoveRoute| RouteRule::default();
    for (hourglass, smite, chose_banish) in [
        (false, false, false),
        (true, false, false),
        (true, true, false),
        (true, true, true),
    ] {
        let mut duel = setup_duel(
            &pack,
            include_str!(
                "../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-04.json"
            ),
        );
        let zones = duel.zones();
        let field = zones.fields[0];
        let hand = zones.owned(a, SeatZone::Hand).unwrap();
        let recipient = zones.owned(b, SeatZone::Hand).unwrap();
        let base = zones.owned(b, SeatZone::Base).unwrap();
        let target = place(&mut duel, "riftbound:harnessed-dragon", a, field);
        duel.entry.world.set_controller(target.entity, b).unwrap();
        let gear = hourglass.then(|| place(&mut duel, "riftbound:zhonya-s-hourglass", b, base));
        duel.resources
            .set(a, duel.rules.runes.energy(), 18)
            .unwrap();
        for domain in RuneDomain::ALL {
            duel.resources
                .set(a, duel.rules.runes.power(domain), 4)
                .unwrap();
        }
        let protected = [vec![target]];
        if smite {
            // This signed reproduction specifically exercises Smite, which is
            // banned for Constructed deck registration in the frozen format.
            let spell = place(&mut duel, "riftbound:smite", a, hand);
            let chain = duel
                .cast(SpellChoice {
                    actor: a,
                    source: spell,
                    targets: &protected,
                    chain_target: None,
                })
                .unwrap();
            submit_pass(&mut duel, a);
            submit_pass(&mut duel, b);
            duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
                .unwrap();
            assert_eq!(
                duel.advance_effect(32).unwrap(),
                ChainProgress::CleaningUp {
                    id: chain,
                    entered: None
                }
            );
            assert_eq!(duel.finish_chain_cleanup(chain).unwrap(), Window::Main(a));
            assert_eq!(duel.world().locate(target.entity).unwrap().zone, field);
        }
        let spell = place(&mut duel, "riftbound:hidden-blade", a, hand);
        let chain = duel
            .cast(SpellChoice {
                actor: a,
                source: spell,
                targets: &protected,
                chain_target: None,
            })
            .unwrap();
        let hand_before = duel.world().members(recipient).unwrap().to_vec();
        submit_pass(&mut duel, a);
        submit_pass(&mut duel, b);
        duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
            .unwrap();
        let mut progress = duel.advance_effect(64).unwrap();
        if smite {
            assert!(matches!(
                progress,
                ChainProgress::Effect(Progress::NeedChoice(_))
            ));
            let PriorityPrompt::DeathReplacement { request, actor } =
                duel.open_priority(routes, &[]).unwrap()
            else {
                panic!("both applicable replacements must be offered");
            };
            assert_eq!(actor, b);
            assert!(duel.observe(a).unwrap().death_replacement().is_none());
            let view = duel.observe(b).unwrap();
            let (ticket, options) = view.death_replacement().unwrap();
            assert_eq!(ticket, request);
            assert_eq!(
                options
                    .iter()
                    .map(|choice| (choice.target, choice.kind))
                    .collect::<Vec<_>>(),
                [
                    (target, ReplacementKind::Banish),
                    (target, ReplacementKind::Hourglass)
                ]
            );
            let response = PriorityResponse {
                request,
                option: u16::from(!chose_banish),
            };
            assert!(duel.submit_death_replacement(a, response).is_err());
            assert_eq!(duel.world().locate(target.entity).unwrap().zone, field);
            assert_eq!(duel.world().members(recipient).unwrap(), hand_before);
            progress = duel.submit_death_replacement(b, response).unwrap();
            assert!(duel.submit_death_replacement(b, response).is_err());
            if progress == ChainProgress::Effect(Progress::Running) {
                progress = duel.advance_effect(64).unwrap();
            }
        }
        assert_eq!(
            progress,
            ChainProgress::CleaningUp {
                id: chain,
                entered: None
            }
        );
        assert_eq!(duel.finish_chain_cleanup(chain).unwrap(), Window::Main(a));
        let opponent_cards = duel.world().members(recipient).unwrap();
        assert_eq!(
            opponent_cards.len(),
            hand_before.len() + if chose_banish { 0 } else { 2 }
        );
        assert_eq!(&opponent_cards[..hand_before.len()], hand_before);
        let destination = if chose_banish {
            zones.owned(a, SeatZone::Banish).unwrap()
        } else if hourglass {
            base
        } else {
            zones.owned(a, SeatZone::Trash).unwrap()
        };
        assert_eq!(
            duel.world().locate(target.entity).unwrap().zone,
            destination
        );
        assert_eq!(
            duel.world().resolve_entity(target).is_some(),
            hourglass && !chose_banish
        );
        if let Some(gear) = gear {
            let gear_zone = if chose_banish {
                base
            } else {
                zones.owned(b, SeatZone::Trash).unwrap()
            };
            assert_eq!(duel.world().locate(gear.entity).unwrap().zone, gear_zone);
        }
    }
}

#[test]
#[ignore = "requires the real frozen V136 Constructed candidate at TCG_RIFTBOUND_V136_PACK"]
fn v136_avalanche_defers_simultaneous_deaths_until_hourglass_choice() {
    use crate::resources::RuneDomain;

    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_V136_PACK").unwrap()).unwrap();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel(
        &pack,
        include_str!(
            "../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-04.json"
        ),
    );
    let a = SeatId::new(0).unwrap();
    let b = SeatId::new(1).unwrap();
    let base_a = duel.zones().owned(a, SeatZone::Base).unwrap();
    let base_b = duel.zones().owned(b, SeatZone::Base).unwrap();
    let hand = duel.zones().owned(a, SeatZone::Hand).unwrap();
    let own = place(&mut duel, "riftbound:veteran-poro", a, base_a);
    let first = place(&mut duel, "riftbound:veteran-poro", b, base_b);
    let second = place(&mut duel, "riftbound:veteran-poro", b, base_b);
    let gear = place(&mut duel, "riftbound:zhonya-s-hourglass", b, base_b);
    let card = place(&mut duel, "riftbound:avalanche", a, hand);
    duel.resources
        .set(a, duel.rules.runes.energy(), 10)
        .unwrap();
    for domain in RuneDomain::ALL {
        duel.resources
            .set(a, duel.rules.runes.power(domain), 2)
            .unwrap();
    }
    let id = duel
        .cast(SpellChoice {
            actor: a,
            source: card,
            targets: &[],
            chain_target: None,
        })
        .unwrap();
    submit_pass(&mut duel, a);
    submit_pass(&mut duel, b);
    duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
        .unwrap();
    let cleaning_up = ChainProgress::CleaningUp { id, entered: None };
    assert_eq!(duel.advance_effect(32).unwrap(), cleaning_up);
    assert_eq!(
        duel.finish_chain_cleanup(id).unwrap(),
        Window::CleaningUp(id)
    );
    let view = duel.observe(b).unwrap();
    let (request, candidates) = view.death_replacement().unwrap();
    assert_eq!(
        candidates
            .iter()
            .map(|choice| (choice.target, choice.source))
            .collect::<Vec<_>>(),
        [(first, gear), (second, gear)]
    );
    assert!(duel.observe(a).unwrap().death_replacement().is_none());
    assert!(duel.world().resolve_entity(own).is_some());
    assert!(duel.world().resolve_entity(first).is_some());
    assert!(duel.world().resolve_entity(second).is_some());
    let chosen = PriorityResponse { request, option: 1 };
    assert!(duel.submit_death_replacement(a, chosen).is_err());
    assert!(duel.begin_trigger_placement().is_err());
    assert_eq!(
        duel.submit_death_replacement(b, chosen).unwrap(),
        cleaning_up
    );
    assert_eq!(duel.finish_chain_cleanup(id).unwrap(), Window::Main(a));
    assert_eq!(duel.world().locate(second.entity).unwrap().zone, base_b);
    assert!(duel.world().resolve_entity(second).is_some());
    for (owner, casualty) in [(a, own), (b, first), (b, gear)] {
        let trash = duel.zones().owned(owner, SeatZone::Trash).unwrap();
        assert_eq!(duel.world().locate(casualty.entity).unwrap().zone, trash);
        assert!(duel.world().resolve_entity(casualty).is_none());
    }
}

#[test]
#[ignore = "requires the real V136 candidate with Mournful Witness at TCG_RIFTBOUND_V136_PACK"]
fn v136_showdown_end_preserves_a_relocated_witness_and_drops_a_returned_one() {
    use crate::resources::RuneDomain;

    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_V136_PACK").unwrap()).unwrap();
    let pack = read_pack(&bytes).unwrap();
    let a = SeatId::new(0).unwrap();
    let b = SeatId::new(1).unwrap();
    let routes = |_: &WorldState, _: MoveRoute| RouteRule::default();
    let might = pack_symbol(pack.body, "stat", "might").unwrap();
    for (card, caster, on_board) in [
        ("riftbound:fight-or-flight", a, true),
        ("riftbound:gust", b, false),
    ] {
        let mut duel = setup_duel_without_abandoned_hall(
            &pack,
            include_str!(
                "../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-04.json"
            ),
        );
        let zones = duel.zones();
        let field = zones.fields[0];
        let base = zones.owned(a, SeatZone::Base).unwrap();
        let witness = place(&mut duel, "riftbound:mournful-witness", a, base);
        let guard = place(&mut duel, "riftbound:veteran-poro", b, field);
        let followup = place(
            &mut duel,
            card,
            caster,
            zones.owned(caster, SeatZone::Hand).unwrap(),
        );
        duel.fields[0].controller = Some(b);
        duel.resources
            .set(caster, duel.rules.runes.energy(), 10)
            .unwrap();
        for domain in RuneDomain::ALL {
            duel.resources
                .set(caster, duel.rules.runes.power(domain), 2)
                .unwrap();
        }
        let mut movement = duel
            .prepare_move(
                MoveCommand {
                    actor: a,
                    destination: field,
                },
                routes,
            )
            .unwrap();
        let MoveCommit::Applied(moved) = duel.commit_move(&mut movement, &[0], routes).unwrap()
        else {
            panic!("first move");
        };
        duel.capture_moved(moved).unwrap();
        assert!(duel.open_move_showdown(moved, false).unwrap());
        if caster == b {
            assert_eq!(submit_pass(&mut duel, a), Window::ShowdownFocus(b));
        }
        let id = duel
            .cast(SpellChoice {
                actor: caster,
                source: followup,
                targets: &[vec![witness]],
                chain_target: None,
            })
            .unwrap();
        decline_optional_fixture_trigger(&mut duel, "riftbound:blade-dancer");
        submit_pass(&mut duel, caster);
        submit_pass(&mut duel, SeatId::new(caster.index() ^ 1).unwrap());
        duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
            .unwrap();
        assert_eq!(
            duel.advance_effect(32).unwrap(),
            ChainProgress::CleaningUp { id, entered: None }
        );
        let Window::ShowdownFocus(resumed) = duel.finish_chain_cleanup(id).unwrap() else {
            panic!("effect returns original Focus");
        };
        assert_eq!(duel.world().resolve_entity(witness).is_some(), on_board);
        let destination = if on_board {
            base
        } else {
            zones.owned(a, SeatZone::Hand).unwrap()
        };
        assert_eq!(
            duel.world().locate(witness.entity).unwrap().zone,
            destination
        );
        assert!(matches!(
            submit_pass(&mut duel, resumed),
            Window::ShowdownFocus(_)
        ));
        assert_eq!(
            submit_pass(&mut duel, SeatId::new(resumed.index() ^ 1).unwrap()),
            Window::FinishShowdown
        );
        let catalog = CombatCatalog::from_archive(pack.body).unwrap();
        let guard_id = duel.world().resolve_entity(guard).unwrap().definition;
        let roster = [catalog
            .read(guard_id)
            .unwrap()
            .unit(guard, b, a, 0)
            .unwrap()];
        let rules = AssignmentRules::default();
        let mut combat = Combat::new(a, Some(b), true, roster, rules).unwrap();
        let CombatProgress::Resolved(outcome) = combat.advance().unwrap() else {
            panic!("no attackers remain in the field");
        };
        let input = CombatInput {
            showdown: ShowdownStart {
                battlefield: field,
                attacker: a,
                previous_controller: Some(b),
                combat: true,
            },
            roster: &roster,
            outcome,
            rules,
        };
        duel.apply_combat(input, &OrdinaryCombat).unwrap();
        assert_eq!(
            duel.update_showdown_control().unwrap().next.controller,
            Some(b)
        );
        duel.finish_showdown().unwrap();
        assert_eq!(duel.pending_triggers().len(), usize::from(on_board));
        if on_board {
            assert_eq!(duel.derived_stat(witness, might), Some(2));
            duel.begin_trigger_placement().unwrap();
            let trigger = duel
                .place_trigger(
                    a,
                    0,
                    Announcement {
                        accepted: true,
                        targets: TargetBindings::new(),
                        payment: None,
                    },
                )
                .unwrap()
                .unwrap();
            duel.finish_trigger_placement().unwrap();
            submit_pass(&mut duel, a);
            submit_pass(&mut duel, b);
            duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
                .unwrap();
            assert_eq!(
                duel.advance_effect(32).unwrap(),
                ChainProgress::CleaningUp {
                    id: trigger,
                    entered: None
                }
            );
            assert_eq!(duel.finish_chain_cleanup(trigger).unwrap(), Window::Main(a));
            assert_eq!(duel.derived_stat(witness, might), Some(4));
            assert!(duel.finish_showdown().is_err());
        }
        assert!(duel.pending_triggers().is_empty());
    }
}

#[test]
#[ignore = "requires the actual V136 Constructed candidate at TCG_RIFTBOUND_V136_PACK"]
fn v136_reaction_gear_skips_unannouncable_quick_draw() {
    use crate::{ballots::GEAR_REACTION, resources::RuneDomain};

    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_V136_PACK").unwrap()).unwrap();
    let pack = read_pack(&bytes).unwrap();
    let a = SeatId::new(0).unwrap();
    let routes = |_: &WorldState, _: MoveRoute| RouteRule::default();
    for legal_target in [false, true] {
        let mut duel = setup_duel(
            &pack,
            include_str!(
                "../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-04.json"
            ),
        );
        let zones = duel.zones();
        let hand = zones.owned(a, SeatZone::Hand).unwrap();
        let base = zones.owned(a, SeatZone::Base).unwrap();
        if legal_target {
            place(&mut duel, "riftbound:veteran-poro", a, base);
        }
        let sword = place(&mut duel, "riftbound:long-sword", a, hand);
        duel.resources.set(a, duel.rules.runes.energy(), 2).unwrap();
        duel.resources
            .set(a, duel.rules.runes.power(RuneDomain::Fury), 1)
            .unwrap();
        let PriorityPrompt::Choice { request, actor } = duel.open_priority(routes, &[]).unwrap()
        else {
            panic!("the turn is in Main");
        };
        assert_eq!(actor, a);
        let view = duel.observe(a).unwrap();
        let option = view
            .candidates()
            .unwrap()
            .iter()
            .position(|candidate| {
                candidate.kind == PriorityActionKind::PlayGear as u16
                    && candidate.flags == GEAR_REACTION
                    && candidate.subject.and_then(|handle| {
                        duel.entry.observers[0].resolve_handle(duel.world(), handle)
                    }) == Some(sword)
            })
            .unwrap();
        let PrioritySubmission::Deployment(chain) = duel
            .submit_priority(
                a,
                PriorityResponse {
                    request,
                    option: option as u16,
                },
                routes,
            )
            .unwrap()
        else {
            panic!("Reaction Gear follows the native deployment path");
        };
        assert_eq!(duel.turn.priority().window(), Window::ReadyToResolve(chain));
        duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
            .unwrap();
        assert_eq!(duel.pending_triggers().len(), 1);
        assert_eq!(duel.world().locate(sword.entity).unwrap().zone, base);
        if legal_target {
            assert!(duel.finish_chain_cleanup(chain).is_err());
            assert_eq!(duel.pending_triggers().len(), 1);
            duel.begin_trigger_placement().unwrap();
        } else {
            assert_eq!(duel.finish_chain_cleanup(chain).unwrap(), Window::Main(a));
            assert!(duel.pending_triggers().is_empty());
        }
    }
}

#[test]
#[ignore = "requires the actual V136 candidate translating Stupefy at TCG_RIFTBOUND_V136_PACK"]
fn v136_stupefy_keeps_a_real_unit_at_the_might_floor_until_the_turn_ends() {
    use crate::resources::RuneDomain;

    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_V136_PACK").unwrap()).unwrap();
    let pack = read_pack(&bytes).unwrap();
    let a = SeatId::new(0).unwrap();
    let b = SeatId::new(1).unwrap();
    let mut duel = setup_duel(
        &pack,
        include_str!(
            "../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-04.json"
        ),
    );
    let zones = duel.zones();
    let hand = zones.owned(a, SeatZone::Hand).unwrap();
    let base = zones.owned(b, SeatZone::Base).unwrap();
    let victim = place(&mut duel, "riftbound:veteran-poro", b, base);
    let might = pack_symbol(pack.body, "stat", "might").unwrap();
    assert_eq!(duel.derived_stat(victim, might), Some(2));
    duel.resources
        .set(a, duel.rules.runes.energy(), 10)
        .unwrap();
    for domain in RuneDomain::ALL {
        duel.resources
            .set(a, duel.rules.runes.power(domain), 2)
            .unwrap();
    }
    let top: Vec<_> = duel
        .world()
        .members(zones.owned(a, SeatZone::Deck).unwrap())
        .unwrap()[..2]
        .to_vec();
    for drawn in top {
        let source = place(&mut duel, "riftbound:stupefy", a, hand);
        let id = duel
            .cast(SpellChoice {
                actor: a,
                source,
                targets: &[vec![victim]],
                chain_target: None,
            })
            .unwrap();
        submit_pass(&mut duel, a);
        submit_pass(&mut duel, b);
        duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
            .unwrap();
        assert_eq!(
            duel.advance_effect(100).unwrap(),
            ChainProgress::CleaningUp { id, entered: None }
        );
        assert_eq!(duel.finish_chain_cleanup(id).unwrap(), Window::Main(a));
        assert_eq!(duel.derived_stat(victim, might), Some(1));
        assert_eq!(
            duel.world().members(hand).unwrap().last().copied(),
            Some(drawn)
        );
        assert_eq!(
            duel.world().locate(source.entity).unwrap().zone,
            zones.owned(a, SeatZone::Trash).unwrap()
        );
    }
    duel.begin_ending(a).unwrap();
    assert_eq!(duel.finish_ending().unwrap(), b);
    assert_eq!(duel.derived_stat(victim, might), Some(2));
}

#[test]
#[ignore = "requires the real V136 Constructed candidate at TCG_RIFTBOUND_V136_PACK"]
fn v136_paid_bellows_uses_two_target_requests_and_one_chain_item() {
    use crate::{resources::RuneDomain, spells::SpellRepeatResponse, spells::SpellTargetResponse};

    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_V136_PACK").unwrap()).unwrap();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel(
        &pack,
        include_str!(
            "../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-04.json"
        ),
    );
    let a = SeatId::new(0).unwrap();
    let b = SeatId::new(1).unwrap();
    let zones = duel.zones();
    let hand = zones.owned(a, SeatZone::Hand).unwrap();
    let base = zones.owned(b, SeatZone::Base).unwrap();
    let source = place(&mut duel, "riftbound:bellows-breath", a, hand);
    let target = place(&mut duel, "riftbound:veteran-poro", b, base);
    let energy = duel.rules.runes.energy();
    let mind = duel.rules.runes.power(RuneDomain::Mind);
    duel.resources.set(a, energy, 2).unwrap();
    duel.resources.set(a, mind, 2).unwrap();
    let route = |_: &WorldState, _: MoveRoute| RouteRule::default();
    let PriorityPrompt::Choice { request, .. } = duel.open_priority(route, &[]).unwrap() else {
        panic!("first Main");
    };
    let view = duel.observe(a).unwrap();
    let option =
        view.candidates()
            .unwrap()
            .iter()
            .position(|candidate| {
                candidate.kind == PriorityActionKind::PlaySpell as u16
                    && candidate.subject.and_then(|handle| {
                        duel.entry.observers[0].resolve_handle(duel.world(), handle)
                    }) == Some(source)
            })
            .unwrap() as u16;
    let PrioritySubmission::SpellRepeat(request) = duel
        .submit_priority(a, PriorityResponse { request, option }, route)
        .unwrap()
    else {
        panic!("Bellows requires its actual Repeat fee choice");
    };
    let fee = duel.observe(a).unwrap();
    assert_eq!(
        fee.spell_repeat(),
        Some((
            request,
            &[
                RepeatDecision::Pay {
                    energy: 1,
                    power: 1
                },
                RepeatDecision::Skip
            ][..]
        ))
    );
    assert!(duel.observe(b).unwrap().spell_repeat().is_none());
    let pay = SpellRepeatResponse { request, option: 0 };
    assert!(duel.submit_spell_repeat(b, pay).is_err());
    let PrioritySubmission::SpellTarget(first) = duel.submit_spell_repeat(a, pay).unwrap() else {
        panic!("payment intent opens the first target group");
    };
    assert_eq!(
        duel.observe(a).unwrap().spell_repeat_target_request(),
        Some(first)
    );
    assert_eq!(
        duel.observe(a).unwrap().choice_schema(),
        Some(ChoiceSchema::Set { min: 0, max: 1 })
    );
    assert_eq!(duel.resources.amount(a, energy), Some(2));
    assert_eq!(duel.resources.amount(a, mind), Some(2));
    assert!(duel.turn.priority().chain().is_empty());
    let first_group = SpellTargetResponse {
        request: first,
        options: &[0],
    };
    let SpellRepeatSubmission::Target(second) =
        duel.submit_spell_repeat_target(a, first_group).unwrap()
    else {
        panic!("the second group has its own request");
    };
    assert_ne!(first, second);
    assert!(
        duel.submit_spell_repeat_target(
            a,
            SpellTargetResponse {
                request: first,
                options: &[0]
            }
        )
        .is_err()
    );
    assert!(duel.turn.priority().chain().is_empty());
    let SpellRepeatSubmission::Spell(id) = duel
        .submit_spell_repeat_target(
            a,
            SpellTargetResponse {
                request: second,
                options: &[0],
            },
        )
        .unwrap()
    else {
        panic!("the two groups are now committed in one Chain item");
    };
    assert_eq!(duel.turn.priority().chain().len(), 1);
    assert_eq!(duel.resources.amount(a, energy), Some(0));
    assert_eq!(duel.resources.amount(a, mind), Some(0));
    assert_eq!(
        duel.world().locate(source.entity).unwrap().zone,
        zones.owned(a, SeatZone::Chain).unwrap()
    );
    submit_pass(&mut duel, a);
    submit_pass(&mut duel, b);
    duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
        .unwrap();
    let damage = pack_symbol(pack.body, "counter", "damage").unwrap();
    assert_eq!(
        duel.advance_effect(32).unwrap(),
        ChainProgress::Effect(Progress::Running)
    );
    assert_eq!(duel.counter(target, damage), Some(1));
    assert_eq!(duel.turn.priority().window(), Window::Resolving(id));
    assert_eq!(
        duel.advance_effect(32).unwrap(),
        ChainProgress::CleaningUp { id, entered: None }
    );
    assert_eq!(duel.counter(target, damage), Some(2));
    assert_eq!(duel.finish_chain_cleanup(id).unwrap(), Window::Main(a));
    assert_eq!(
        duel.world().locate(target.entity).unwrap().zone,
        zones.owned(b, SeatZone::Trash).unwrap()
    );
}

#[test]
#[ignore = "requires the signed V136 502+ candidate at TCG_RIFTBOUND_V136_PACK"]
fn v136_daughter_activates_before_flash_targets_without_reopening_the_chain() {
    use crate::{
        legend_resources::{LEGEND_RESOURCE_ACTION, SpendingScope},
        resources::RuneDomain,
        spells::{CONTINUE_SPELL_PAYMENT, SpellResourceResponse, SpellTargetResponse},
    };

    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_V136_PACK").unwrap()).unwrap();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel(
        &pack,
        include_str!(
            "../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-08.json"
        ),
    );
    let a = SeatId::new(0).unwrap();
    let b = SeatId::new(1).unwrap();
    let zones = duel.zones();
    let progress = place(
        &mut duel,
        "riftbound:progress-day",
        a,
        zones.owned(a, SeatZone::Hand).unwrap(),
    );
    let flash = place(
        &mut duel,
        "riftbound:flash",
        b,
        zones.owned(b, SeatZone::Hand).unwrap(),
    );
    let energy = duel.rules.runes.energy();
    duel.resources.set(a, energy, 6).unwrap();
    duel.resources
        .set(a, duel.rules.runes.power(RuneDomain::Mind), 1)
        .unwrap();
    duel.resources.set(b, energy, 2).unwrap();
    let lower = duel
        .cast(SpellChoice {
            actor: a,
            source: progress,
            targets: &[],
            chain_target: None,
        })
        .unwrap();
    assert_eq!(submit_pass(&mut duel, a), Window::SpellPriority(b));

    let PrioritySubmission::SpellResources(request) = choose_visible_spell(&mut duel, b, flash)
    else {
        panic!("Daughter may add scoped Power before Flash's targets");
    };
    let view = duel.observe(b).unwrap();
    assert_eq!(view.spell_resources_request(), Some(request));
    assert_eq!(
        view.candidates()
            .unwrap()
            .iter()
            .map(|action| action.kind)
            .collect::<Vec<_>>(),
        [LEGEND_RESOURCE_ACTION, CONTINUE_SPELL_PAYMENT]
    );
    assert!(duel.observe(a).unwrap().candidates().is_none());
    let add = SpellResourceResponse { request, option: 0 };
    assert!(duel.submit_spell_resources(a, add).is_err());
    let PrioritySubmission::LegendResource(credit) = duel.submit_spell_resources(b, add).unwrap()
    else {
        panic!("the Add activates immediately");
    };
    assert_eq!(credit.scope, SpendingScope::Spell);
    assert_eq!(duel.resources.amount(b, credit.resource), Some(1));
    assert_eq!(duel.turn.priority().window(), Window::SpellPriority(b));
    assert_eq!(duel.turn.priority().chain().len(), 1);
    assert!(duel.submit_spell_resources(b, add).is_err());

    let continued = duel.observe(b).unwrap().spell_resources_request().unwrap();
    let PrioritySubmission::SpellTarget(targets) = duel
        .submit_spell_resources(
            b,
            SpellResourceResponse {
                request: continued,
                option: 0,
            },
        )
        .unwrap()
    else {
        panic!("Continue publishes Flash's distinct target request");
    };
    assert_eq!(
        duel.observe(b).unwrap().choice_schema(),
        Some(ChoiceSchema::Set { min: 0, max: 0 })
    );
    let upper = duel
        .submit_spell_target(
            b,
            SpellTargetResponse {
                request: targets,
                options: &[],
            },
        )
        .unwrap();
    assert_eq!(duel.resources.amount(b, credit.resource), Some(1));
    assert_eq!(duel.turn.priority().chain()[0].id, lower);
    assert_eq!(submit_pass(&mut duel, b), Window::SpellPriority(a));
    assert_eq!(submit_pass(&mut duel, a), Window::ReadyToResolve(upper));
}

#[test]
#[ignore = "requires the 689-slot V136 tournament pack at TCG_RIFTBOUND_V136_PACK"]
fn v136_offer_resource_ballot_preserves_a_gear_target() {
    use crate::{
        legend_resources::{LEGEND_RESOURCE_ACTION, SpendingScope},
        spells::{CONTINUE_SPELL_PAYMENT, SpellResourceResponse, SpellTargetResponse},
    };

    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_V136_PACK").unwrap()).unwrap();
    let pack = read_pack(&bytes).unwrap();
    let a = SeatId::new(0).unwrap();
    let b = SeatId::new(1).unwrap();
    for (fixture, can_spend_gold) in [
        (
            include_str!(
                "../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-15.json"
            ),
            false,
        ),
        (
            include_str!(
                "../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-08.json"
            ),
            true,
        ),
    ] {
        let mut duel = setup_duel(&pack, fixture);
        let zones = duel.zones();
        let spell = place(
            &mut duel,
            "riftbound:an-offer-you-can-t-refuse",
            a,
            zones.owned(a, SeatZone::Hand).unwrap(),
        );
        let gold = place(
            &mut duel,
            "riftbound:gold",
            a,
            zones.owned(a, SeatZone::Base).unwrap(),
        );
        let gear = if can_spend_gold {
            place(
                &mut duel,
                "riftbound:long-sword",
                b,
                zones.owned(b, SeatZone::Base).unwrap(),
            )
        } else {
            gold
        };
        let energy = duel.rules.runes.energy();
        let wild = duel.rules.runes.wild();
        duel.resources.set(a, energy, 8).unwrap();
        duel.resources.set(a, wild, 4).unwrap();
        assert!(matches!(
            choose_visible_spell(&mut duel, a, spell),
            PrioritySubmission::SpellResources(_)
        ));
        let choose = |duel: &Duel<'_, Xoshiro256PlusPlus>, kind, scope: Option<SpendingScope>| {
            let view = duel.observe(a).unwrap();
            assert!(duel.observe(b).unwrap().candidates().is_none());
            let index = view.candidates().unwrap().iter().position(|action| {
                action.kind == kind && scope.is_none_or(|scope| action.aux == scope as u16)
            });
            index.map(|option| SpellResourceResponse {
                request: view.spell_resources_request().unwrap(),
                option: u16::try_from(option).unwrap(),
            })
        };
        let use_gold = choose(&duel, LEGEND_RESOURCE_ACTION, Some(SpendingScope::Board));
        assert_eq!(use_gold.is_some(), can_spend_gold);
        if let Some(use_gold) = use_gold {
            let PrioritySubmission::LegendResource(credit) =
                duel.submit_spell_resources(a, use_gold).unwrap()
            else {
                panic!("spending Gold leaves another legal Gear target");
            };
            assert_eq!(credit.source, gold);
            assert!(duel.world().resolve_entity(gold).is_none());
            assert_eq!(duel.resources.amount(a, wild), Some(5));
            assert!(duel.submit_spell_resources(a, use_gold).is_err());
            let legend = choose(&duel, LEGEND_RESOURCE_ACTION, Some(SpendingScope::Spell)).unwrap();
            let PrioritySubmission::LegendResource(credit) =
                duel.submit_spell_resources(a, legend).unwrap()
            else {
                panic!("Daughter may activate before a required Gear target is declared");
            };
            assert_eq!(duel.resources.amount(a, credit.resource), Some(1));
        } else {
            assert_eq!(duel.resources.amount(a, wild), Some(4));
            assert_eq!(
                duel.world().resolve_entity(gold).unwrap().orientation,
                READY
            );
        }
        let continue_payment = choose(&duel, CONTINUE_SPELL_PAYMENT, None).unwrap();
        let PrioritySubmission::SpellTarget(request) =
            duel.submit_spell_resources(a, continue_payment).unwrap()
        else {
            panic!("a valid payment leaves a target declaration");
        };
        let view = duel.observe(a).unwrap();
        let [candidate] = view.candidates().unwrap() else {
            panic!("exactly one Gear remains in play");
        };
        assert_eq!(
            view.observer
                .resolve_handle(view.world, candidate.subject.unwrap()),
            Some(gear)
        );
        duel.submit_spell_target(
            a,
            SpellTargetResponse {
                request,
                options: &[0],
            },
        )
        .unwrap();
    }
}

fn choose_visible_spell(
    duel: &mut Duel<'_, Xoshiro256PlusPlus>,
    seat: SeatId,
    source: EntityRef,
) -> PrioritySubmission {
    let route = |_: &WorldState, _: MoveRoute| RouteRule::default();
    let PriorityPrompt::Choice { request, actor } = duel.open_priority(route, &[]).unwrap() else {
        panic!("expected a priority ballot");
    };
    assert_eq!(actor, seat);
    let view = duel.observe(seat).unwrap();
    let option = view
        .candidates()
        .unwrap()
        .iter()
        .position(|action| {
            let cache = &duel.entry.observers[usize::from(seat.index())];
            action.kind == PriorityActionKind::PlaySpell as u16
                && action
                    .subject
                    .and_then(|handle| cache.resolve_handle(duel.world(), handle))
                    == Some(source)
        })
        .unwrap();
    duel.submit_priority(
        seat,
        PriorityResponse {
            request,
            option: u16::try_from(option).unwrap(),
        },
        route,
    )
    .unwrap()
}

#[test]
#[ignore = "requires a signed V136 540+ candidate at TCG_RIFTBOUND_V136_PACK"]
fn v136_one_two_punch_keeps_each_remaining_role_after_a_real_retreat() {
    use crate::{resources::RuneDomain, spells::OrderedStrikeResponse};

    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_V136_PACK").unwrap()).unwrap();
    let pack = read_pack(&bytes).unwrap();
    let a = SeatId::new(0).unwrap();
    let b = SeatId::new(1).unwrap();
    let buff = pack_symbol(pack.body, "counter", "buff").unwrap();
    for departing in [None, Some(a), Some(b)] {
        let mut duel = setup_duel(
            &pack,
            include_str!(
                "../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-ornn.json"
            ),
        );
        let zones = duel.zones();
        let base = zones.owned(a, SeatZone::Base).unwrap();
        let hand = zones.owned(a, SeatZone::Hand).unwrap();
        let spell = place(&mut duel, "riftbound:one-two-punch", a, hand);
        let ally = place(&mut duel, "riftbound:watchful-sentry", a, base);
        let enemy = place(&mut duel, "riftbound:navori-scout", b, zones.fields[0]);
        duel.fields[0].controller = Some(b);
        duel.sync_site_controllers();
        let energy = duel.rules.runes.energy();
        let body = duel.rules.runes.power(RuneDomain::Body);
        duel.resources.set(a, energy, 3).unwrap();
        duel.resources.set(a, body, 1).unwrap();
        let PrioritySubmission::OrderedStrike(first) = choose_visible_spell(&mut duel, a, spell)
        else {
            panic!("the signed ordered pair begins with its friendly role");
        };
        let view = duel.observe(a).unwrap();
        let (_, role, options) = view.ordered_strike().unwrap();
        assert_eq!((role, options.len(), options[0].deflect), ("first", 1, 0));
        let PrioritySubmission::OrderedStrike(second) = duel
            .submit_ordered_strike(
                a,
                OrderedStrikeResponse {
                    request: first,
                    option: 0,
                },
            )
            .unwrap()
        else {
            panic!("the enemy role uses its own ballot");
        };
        assert_ne!(first, second);
        let view = duel.observe(a).unwrap();
        let (_, role, options) = view.ordered_strike().unwrap();
        assert_eq!((role, options.len(), options[0].deflect), ("second", 1, 1));
        assert!(duel.observe(b).unwrap().ordered_strike().is_none());
        let PrioritySubmission::Spell(lower) = duel
            .submit_ordered_strike(
                a,
                OrderedStrikeResponse {
                    request: second,
                    option: 0,
                },
            )
            .unwrap()
        else {
            panic!("both directions finalize as one item");
        };
        assert_eq!(duel.resources.amount(a, energy), Some(0));
        assert_eq!(duel.resources.amount(a, body), Some(0));
        assert_eq!(duel.turn.priority().chain().len(), 1);
        if let Some(actor) = departing {
            if actor == b {
                assert_eq!(submit_pass(&mut duel, a), Window::SpellPriority(b));
            }
            let retreat = place(
                &mut duel,
                "riftbound:retreat",
                actor,
                zones.owned(actor, SeatZone::Hand).unwrap(),
            );
            let target = if actor == a { ally } else { enemy };
            duel.resources.set(actor, energy, 3).unwrap();
            let id = duel
                .cast(SpellChoice {
                    actor,
                    source: retreat,
                    targets: &[vec![target]],
                    chain_target: None,
                })
                .unwrap();
            submit_pass(&mut duel, actor);
            assert_eq!(
                submit_pass(&mut duel, SeatId::new(actor.index() ^ 1).unwrap()),
                Window::ReadyToResolve(id)
            );
            duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
                .unwrap();
            assert_eq!(
                duel.advance_effect(32).unwrap(),
                ChainProgress::CleaningUp { id, entered: None }
            );
            assert_eq!(
                duel.finish_chain_cleanup(id).unwrap(),
                Window::SpellPriority(a)
            );
            assert!(duel.world().resolve_entity(target).is_none());
        }
        submit_pass(&mut duel, a);
        assert_eq!(submit_pass(&mut duel, b), Window::ReadyToResolve(lower));
        duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
            .unwrap();
        assert_eq!(
            duel.advance_effect(32).unwrap(),
            ChainProgress::CleaningUp {
                id: lower,
                entered: None
            }
        );
        assert_eq!(duel.finish_chain_cleanup(lower).unwrap(), Window::Main(a));
        if departing == Some(a) {
            let returned = duel.world().bind_entity(ally.entity).unwrap();
            assert_eq!(duel.counter(returned, buff), Some(0));
        } else {
            assert_eq!(duel.counter(ally, buff), Some(1));
        }
        assert_eq!(
            duel.can_assign_combat_damage(enemy),
            if departing == Some(b) {
                None
            } else {
                Some(false)
            }
        );
    }
}

#[test]
#[ignore = "requires a signed V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn v136_peak_guardian_buffs_live_incarnations_and_uses_its_resolution_site() {
    use crate::resources::RuneDomain;

    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_V136_PACK").unwrap()).unwrap();
    let pack = read_pack(&bytes).unwrap();
    let a = SeatId::new(0).unwrap();
    let b = SeatId::new(1).unwrap();
    let counter = pack_symbol(pack.body, "counter", "buff").unwrap();
    let might = pack_symbol(pack.body, "stat", "might").unwrap();
    for relocated in [false, true] {
        let mut duel = setup_duel(
            &pack,
            include_str!(
                "../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-ornn.json"
            ),
        );
        let zones = duel.zones();
        let site = zones.fields[0];
        let base = zones.owned(a, SeatZone::Base).unwrap();
        let hand = zones.owned(a, SeatZone::Hand).unwrap();
        let guardian = place(&mut duel, "riftbound:peak-guardian", a, hand);
        let ally = place(&mut duel, "riftbound:watchful-sentry", a, site);
        let offsite = place(&mut duel, "riftbound:laurent-bladekeeper", a, base);
        let hand_unit = place(&mut duel, "riftbound:veteran-poro", a, hand);
        duel.fields[0].controller = Some(a);
        duel.sync_site_controllers();
        let power = duel.rules.runes.power(RuneDomain::Order);
        duel.resources
            .set(a, duel.rules.runes.energy(), 16)
            .unwrap();
        duel.resources.set(a, power, 3).unwrap();
        let id = duel
            .deploy(DeploymentChoice {
                actor: a,
                source: guardian,
                destination: site,
                accelerate: false,
            })
            .unwrap();
        let ChainProgress::CleaningUp {
            entered: Some(entered),
            ..
        } = duel
            .begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
            .unwrap()
        else {
            panic!("the Guardian enters as a Unit");
        };
        let guardian = entered.object;
        assert_eq!(duel.derived_stat(guardian, might), Some(5));
        let ally_might = duel.derived_stat(ally, might).unwrap();
        duel.begin_trigger_placement().unwrap();
        let trigger = duel
            .place_trigger(
                a,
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
            Window::SpellPriority(a)
        );
        if relocated {
            let flash = place(&mut duel, "riftbound:flash", a, hand);
            let upper = duel
                .cast(SpellChoice {
                    actor: a,
                    source: flash,
                    targets: &[vec![guardian]],
                    chain_target: None,
                })
                .unwrap();
            submit_pass(&mut duel, a);
            assert_eq!(submit_pass(&mut duel, b), Window::ReadyToResolve(upper));
            duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
                .unwrap();
            assert_eq!(
                duel.advance_effect(32).unwrap(),
                ChainProgress::CleaningUp {
                    id: upper,
                    entered: None
                }
            );
            assert_eq!(
                duel.finish_chain_cleanup(upper).unwrap(),
                Window::SpellPriority(a)
            );
            assert_eq!(duel.world().locate(guardian.entity).unwrap().zone, base);
        }
        assert!(
            duel.turn
                .priority()
                .chain()
                .iter()
                .all(|item| item.id != id)
        );
        submit_pass(&mut duel, a);
        assert_eq!(submit_pass(&mut duel, b), Window::ReadyToResolve(trigger));
        duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
            .unwrap();
        assert_eq!(
            duel.advance_effect(32).unwrap(),
            ChainProgress::CleaningUp {
                id: trigger,
                entered: None
            }
        );
        assert_eq!(duel.finish_chain_cleanup(trigger).unwrap(), Window::Main(a));
        assert_eq!(duel.counter(guardian, counter), Some(1));
        assert_eq!(duel.counter(ally, counter), Some(i32::from(!relocated)));
        assert_eq!(duel.counter(offsite, counter), Some(0));
        assert_eq!(duel.counter(hand_unit, counter), Some(0));
        assert_eq!(duel.derived_stat(guardian, might), Some(6));
        assert_eq!(
            duel.derived_stat(ally, might),
            Some(ally_might + i32::from(!relocated))
        );
        assert_eq!(
            duel.add_counters(
                Origin {
                    source: guardian,
                    actor: a,
                    chain_item: None
                },
                &[guardian, guardian, hand_unit],
                counter,
                1,
            )
            .unwrap()
            .actual_count,
            0
        );
        let retreat = place(&mut duel, "riftbound:retreat", a, hand);
        let upper = duel
            .cast(SpellChoice {
                actor: a,
                source: retreat,
                targets: &[vec![guardian]],
                chain_target: None,
            })
            .unwrap();
        submit_pass(&mut duel, a);
        assert_eq!(submit_pass(&mut duel, b), Window::ReadyToResolve(upper));
        duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
            .unwrap();
        assert_eq!(
            duel.advance_effect(32).unwrap(),
            ChainProgress::CleaningUp {
                id: upper,
                entered: None
            }
        );
        assert_eq!(duel.finish_chain_cleanup(upper).unwrap(), Window::Main(a));
        assert!(duel.world().resolve_entity(guardian).is_none());
        let returned = duel.world().bind_entity(guardian.entity).unwrap();
        assert_eq!(duel.world().locate(returned.entity).unwrap().zone, hand);
        assert_eq!(duel.counter(returned, counter), Some(0));
        assert_eq!(duel.derived_stat(returned, might), Some(5));
    }
}

#[test]
#[ignore = "requires the signed V136 535+ candidate at TCG_RIFTBOUND_V136_PACK"]
fn v136_life_from_stone_exhausts_the_chosen_unit_before_resuming_the_lower_spell() {
    use crate::{
        resources::{PowerRequirement, printed_box},
        spells::{SPELL_OBJECT_COST_ACTION, SpellObjectResponse},
    };

    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_V136_PACK").unwrap()).unwrap();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel(
        &pack,
        include_str!(
            "../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-04.json"
        ),
    );
    let a = SeatId::new(0).unwrap();
    let b = SeatId::new(1).unwrap();
    let zones = duel.zones();
    let b_hand = zones.owned(b, SeatZone::Hand).unwrap();
    let b_base = zones.owned(b, SeatZone::Base).unwrap();
    let b_deck = zones.owned(b, SeatZone::Deck).unwrap();
    let b_runes = zones.owned(b, SeatZone::Runes).unwrap();
    let b_rune_deck = zones.owned(b, SeatZone::RuneDeck).unwrap();
    let life = place(&mut duel, "riftbound:life-from-stone", b, b_hand);
    let chosen = place(&mut duel, "riftbound:watchful-sentry", b, b_base);
    let tired = place(&mut duel, "riftbound:laurent-bladekeeper", b, b_base);
    duel.entry
        .world
        .set_orientation(tired.entity, crate::turn::EXHAUSTED)
        .unwrap();
    place(
        &mut duel,
        "riftbound:veteran-poro",
        a,
        zones.owned(a, SeatZone::Base).unwrap(),
    );
    let premonition = place(
        &mut duel,
        "riftbound:premonition",
        a,
        zones.owned(a, SeatZone::Hand).unwrap(),
    );
    let energy = duel.rules.runes.energy();
    let printed = printed_box(
        pack.body,
        duel.world().resolve_entity(premonition).unwrap().definition,
    )
    .unwrap();
    duel.resources.set(a, energy, printed.energy).unwrap();
    if let PowerRequirement::OneOf { amount, domains } = printed.power {
        duel.resources
            .set(a, duel.rules.runes.power(domains[0]), amount)
            .unwrap();
    }
    duel.resources.set(b, energy, 1).unwrap();
    let draw = duel.world().members(b_deck).unwrap()[0];
    let rune = duel.world().members(b_rune_deck).unwrap()[0];
    let lower = duel
        .cast(SpellChoice {
            actor: a,
            source: premonition,
            targets: &[],
            chain_target: None,
        })
        .unwrap();
    assert_eq!(submit_pass(&mut duel, a), Window::SpellPriority(b));
    let PrioritySubmission::SpellObject(request) = choose_visible_spell(&mut duel, b, life) else {
        panic!("the spell has a mandatory object cost");
    };
    let view = duel.observe(b).unwrap();
    assert_eq!(view.spell_object_request(), Some(request));
    assert_eq!(view.choice_schema(), Some(ChoiceSchema::Option));
    let [option] = view.candidates().unwrap() else {
        panic!("only the ready friendly unit qualifies");
    };
    assert_eq!(option.kind, SPELL_OBJECT_COST_ACTION);
    assert_eq!(
        duel.entry.observers[1].resolve_handle(duel.world(), option.subject.unwrap()),
        Some(chosen)
    );
    assert!(duel.observe(a).unwrap().candidates().is_none());
    let routes = |_: &WorldState, _: MoveRoute| RouteRule::default();
    assert_eq!(
        duel.open_priority(routes, &[]).unwrap(),
        PriorityPrompt::SpellObject { request, actor: b }
    );
    assert!(
        duel.submit_spell_object(a, SpellObjectResponse { request, option: 0 })
            .is_err()
    );
    assert_eq!(duel.resources.amount(b, energy), Some(1));
    let PrioritySubmission::Spell(upper) = duel
        .submit_spell_object(b, SpellObjectResponse { request, option: 0 })
        .unwrap()
    else {
        panic!("exhaust pays the cost and finalizes the spell");
    };
    assert!(
        duel.submit_spell_object(b, SpellObjectResponse { request, option: 0 })
            .is_err()
    );
    assert_eq!(
        duel.world().resolve_entity(chosen).unwrap().orientation,
        crate::turn::EXHAUSTED
    );
    assert_eq!(duel.resources.amount(b, energy), Some(0));
    assert_eq!(duel.world().locate(rune).unwrap().zone, b_rune_deck);
    assert_eq!(duel.world().locate(draw).unwrap().zone, b_deck);
    submit_pass(&mut duel, b);
    assert_eq!(submit_pass(&mut duel, a), Window::ReadyToResolve(upper));
    duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
        .unwrap();
    assert_eq!(
        duel.advance_effect(32).unwrap(),
        ChainProgress::CleaningUp {
            id: upper,
            entered: None
        }
    );
    assert_eq!(
        duel.finish_chain_cleanup(upper).unwrap(),
        Window::SpellPriority(a)
    );
    assert_eq!(duel.turn.priority().chain()[0].id, lower);
    assert_eq!(duel.world().locate(rune).unwrap().zone, b_runes);
    assert_eq!(
        duel.world().entity(rune).unwrap().orientation,
        crate::turn::EXHAUSTED
    );
    assert_eq!(duel.world().locate(draw).unwrap().zone, b_hand);
}

#[test]
#[ignore = "requires the signed V136 535+ candidate at TCG_RIFTBOUND_V136_PACK"]
fn v136_sacrifice_finishes_the_death_cost_before_the_spell_and_apnap_triggers() {
    use crate::{
        resources::{PowerRequirement, printed_box},
        spells::SpellObjectResponse,
    };

    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_V136_PACK").unwrap()).unwrap();
    let pack = read_pack(&bytes).unwrap();
    let a = SeatId::new(0).unwrap();
    let b = SeatId::new(1).unwrap();
    let routes = |_: &WorldState, _: MoveRoute| RouteRule::default();
    for protected in [false, true] {
        let mut duel = setup_duel(
            &pack,
            include_str!(
                "../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-04.json"
            ),
        );
        let zones = duel.zones();
        let hand = zones.owned(a, SeatZone::Hand).unwrap();
        let base = zones.owned(a, SeatZone::Base).unwrap();
        let trash = zones.owned(a, SeatZone::Trash).unwrap();
        let chain = zones.owned(a, SeatZone::Chain).unwrap();
        let card = place(&mut duel, "riftbound:sacrifice", a, hand);
        let victim = place(
            &mut duel,
            "riftbound:ferrous-forerunner",
            a,
            zones.fields[0],
        );
        let pyke = place(&mut duel, "riftbound:pyke-returned", b, zones.fields[1]);
        place(&mut duel, "riftbound:watchful-sentry", a, base);
        duel.fields[0].controller = Some(a);
        duel.fields[1].controller = Some(b);
        duel.sync_site_controllers();
        let energy = duel.rules.runes.energy();
        let gear = protected.then(|| {
            [0, 1].map(|_| {
                let source = place(&mut duel, "riftbound:zhonya-s-hourglass", a, hand);
                let card = duel.world().resolve_entity(source).unwrap().definition;
                let cost = printed_box(pack.body, card).unwrap();
                duel.resources.set(a, energy, cost.energy).unwrap();
                if let PowerRequirement::OneOf { amount, domains } = cost.power {
                    duel.resources
                        .set(a, duel.rules.runes.power(domains[0]), amount)
                        .unwrap();
                }
                let id = duel
                    .deploy(DeploymentChoice {
                        actor: a,
                        source,
                        destination: base,
                        accelerate: false,
                    })
                    .unwrap();
                let ChainProgress::CleaningUp {
                    entered: Some(entered),
                    ..
                } = duel
                    .begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
                    .unwrap()
                else {
                    panic!("the Hourglass enters immediately");
                };
                assert_eq!(duel.finish_chain_cleanup(id).unwrap(), Window::Main(a));
                entered.object
            })
        });
        duel.resources.set(a, energy, 1).unwrap();
        let PrioritySubmission::SpellObject(request) = choose_visible_spell(&mut duel, a, card)
        else {
            panic!("Sacrifice has a quoted mandatory kill");
        };
        assert_eq!(duel.observe(a).unwrap().candidates().unwrap().len(), 1);
        let mut submission = duel
            .submit_spell_object(a, SpellObjectResponse { request, option: 0 })
            .unwrap();
        assert_eq!(duel.resources.amount(a, energy), Some(0));
        if let Some(gear) = gear {
            let PrioritySubmission::SpellCostReplacement(request) = submission else {
                panic!("two replacements need a decision before the spell is announced");
            };
            assert_eq!(
                duel.open_priority(routes, &[]).unwrap(),
                PriorityPrompt::SpellCostReplacement { request, actor: a }
            );
            assert!(duel.observe(b).unwrap().death_replacement().is_none());
            assert!(duel.turn.priority().chain().is_empty());
            assert!(duel.pending_triggers().is_empty());
            assert_eq!(duel.world().locate(card.entity).unwrap().zone, hand);
            assert_eq!(
                duel.world().locate(victim.entity).unwrap().zone,
                zones.fields[0]
            );
            assert!(duel.begin_ending(a).is_err());
            let (_, choices) = duel.observe(a).unwrap().death_replacement().unwrap();
            let which = choices
                .iter()
                .position(|choice| choice.source == gear[1])
                .unwrap();
            let response = PriorityResponse {
                request,
                option: u16::try_from(which).unwrap(),
            };
            assert!(duel.submit_spell_cost_replacement(b, response).is_err());
            assert!(duel.submit_death_replacement(a, response).is_err());
            submission = duel.submit_spell_cost_replacement(a, response).unwrap();
            assert!(duel.submit_spell_cost_replacement(a, response).is_err());
            assert!(duel.pending_triggers().is_empty());
            assert_eq!(duel.world().locate(victim.entity).unwrap().zone, base);
            assert_eq!(duel.world().locate(gear[0].entity).unwrap().zone, base);
            assert_eq!(duel.world().locate(gear[1].entity).unwrap().zone, trash);
        } else {
            assert_eq!(duel.world().locate(victim.entity).unwrap().zone, trash);
        }
        let PrioritySubmission::Spell(id) = submission else {
            panic!("one paid spell is announced");
        };
        assert_eq!(duel.world().members(chain).unwrap(), &[card.entity]);
        assert_eq!(duel.turn.priority().chain()[0].id, id);
        assert_eq!(duel.resources.amount(a, energy), Some(0));
        if protected {
            submit_pass(&mut duel, a);
            assert_eq!(submit_pass(&mut duel, b), Window::ReadyToResolve(id));
            let deck = zones.owned(a, SeatZone::Deck).unwrap();
            let hand_before = duel.world().members(hand).unwrap().len();
            let before = duel.world().members(deck).unwrap().len();
            duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
                .unwrap();
            assert_eq!(
                duel.advance_effect(32).unwrap(),
                ChainProgress::CleaningUp { id, entered: None }
            );
            assert_eq!(duel.finish_chain_cleanup(id).unwrap(), Window::Main(a));
            assert_eq!(duel.world().members(deck).unwrap().len(), before - 2);
            assert_eq!(duel.world().members(hand).unwrap().len(), hand_before + 2);
            continue;
        }
        assert_eq!(duel.pending_triggers().len(), 2);
        duel.begin_trigger_placement().unwrap();
        let mut expected_chain = vec![id];
        for (actor, donor) in [(a, victim), (b, pyke)] {
            let [index] = duel.trigger_placement_options().collect::<Vec<_>>()[..] else {
                panic!("APNAP exposes one capture from the current seat");
            };
            assert_eq!(duel.pending_triggers()[index].donor, donor);
            expected_chain.push(
                duel.place_trigger(
                    actor,
                    index,
                    Announcement {
                        accepted: true,
                        targets: TargetBindings::new(),
                        payment: None,
                    },
                )
                .unwrap()
                .unwrap(),
            );
        }
        assert_eq!(
            duel.finish_trigger_placement().unwrap(),
            Window::SpellPriority(b)
        );
        assert_eq!(
            duel.turn
                .priority()
                .chain()
                .iter()
                .map(|item| item.id)
                .collect::<Vec<_>>(),
            expected_chain
        );
    }
}

#[test]
#[ignore = "requires the signed V136 535+ candidate at TCG_RIFTBOUND_V136_PACK"]
fn v136_cruel_patron_locks_its_battlefield_then_enters_before_paid_death_triggers() {
    use crate::{
        battlefield_effects::ReplacementKind,
        deployment::{DEPLOYMENT_OBJECT_COST_ACTION, DeploymentObjectResponse},
        resources::RuneDomain,
    };

    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_V136_PACK").unwrap()).unwrap();
    let pack = read_pack(&bytes).unwrap();
    let a = SeatId::new(0).unwrap();
    let b = SeatId::new(1).unwrap();
    let routes = |_: &WorldState, _: MoveRoute| RouteRule::default();
    for replacement in [
        None,
        Some(ReplacementKind::Hourglass),
        Some(ReplacementKind::Banish),
    ] {
        let mut duel = setup_duel(
            &pack,
            include_str!(
                "../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-ornn.json"
            ),
        );
        let zones = duel.zones();
        let site = zones.fields[0];
        let base = zones.owned(a, SeatZone::Base).unwrap();
        let hand = zones.owned(a, SeatZone::Hand).unwrap();
        let trash = zones.owned(a, SeatZone::Trash).unwrap();
        let patron = place(&mut duel, "riftbound:cruel-patron", a, hand);
        let victim = place(&mut duel, "riftbound:ferrous-forerunner", a, site);
        let pyke = place(&mut duel, "riftbound:pyke-returned", b, zones.fields[1]);
        duel.fields[0].controller = Some(a);
        duel.fields[1].controller = Some(b);
        duel.sync_site_controllers();
        let energy = duel.rules.runes.energy();
        let hourglass = replacement.map(|_| {
            let gear = place(&mut duel, "riftbound:zhonya-s-hourglass", a, base);
            let smite = place(&mut duel, "riftbound:smite", a, hand);
            duel.resources.set(a, energy, 12).unwrap();
            for domain in RuneDomain::ALL {
                duel.resources
                    .set(a, duel.rules.runes.power(domain), 2)
                    .unwrap();
            }
            let id = duel
                .cast(SpellChoice {
                    actor: a,
                    source: smite,
                    targets: &[vec![victim]],
                    chain_target: None,
                })
                .unwrap();
            submit_pass(&mut duel, a);
            assert_eq!(submit_pass(&mut duel, b), Window::ReadyToResolve(id));
            duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
                .unwrap();
            assert_eq!(
                duel.advance_effect(32).unwrap(),
                ChainProgress::CleaningUp { id, entered: None }
            );
            assert_eq!(duel.finish_chain_cleanup(id).unwrap(), Window::Main(a));
            gear
        });
        duel.resources.set(a, energy, 4).unwrap();
        let PriorityPrompt::Choice { request, actor } = duel.open_priority(routes, &[]).unwrap()
        else {
            panic!("Main must quote the Unit at its controlled location");
        };
        assert_eq!(actor, a);
        let view = duel.observe(a).unwrap();
        let (index, option) = view
            .candidates()
            .unwrap()
            .iter()
            .enumerate()
            .find(|(_, option)| {
                option.kind == PriorityActionKind::PlayUnit as u16
                    && option.aux == u16::from(site.0)
                    && option.subject.and_then(|handle| {
                        duel.entry.observers[0].resolve_handle(duel.world(), handle)
                    }) == Some(patron)
            })
            .unwrap();
        let cost = view.priority_cost(option.cost_ref).unwrap();
        assert_eq!((cost.energy, cost.power), (4, 0));
        let response = PriorityResponse {
            request,
            option: u16::try_from(index).unwrap(),
        };
        let PrioritySubmission::DeploymentObject(request) =
            duel.submit_priority(a, response, routes).unwrap()
        else {
            panic!("committing the site opens the mandatory cost selection");
        };
        assert_eq!(
            duel.open_priority(routes, &[]).unwrap(),
            PriorityPrompt::DeploymentObject { request, actor: a }
        );
        let view = duel.observe(a).unwrap();
        assert_eq!(view.deployment_object_request(), Some(request));
        let [candidate] = view.candidates().unwrap() else {
            panic!("only the one friendly Unit is available");
        };
        assert_eq!(candidate.kind, DEPLOYMENT_OBJECT_COST_ACTION);
        assert_eq!(
            duel.entry.observers[0].resolve_handle(duel.world(), candidate.subject.unwrap()),
            Some(victim)
        );
        assert!(duel.observe(b).unwrap().candidates().is_none());
        assert!(
            duel.submit_deployment_object(b, DeploymentObjectResponse { request, option: 0 })
                .is_err()
        );
        assert_eq!(duel.resources.amount(a, energy), Some(4));
        let mut submission = duel
            .submit_deployment_object(a, DeploymentObjectResponse { request, option: 0 })
            .unwrap();
        assert_eq!(duel.resources.amount(a, energy), Some(0));
        let destination = if let Some(replacement) = replacement {
            let PrioritySubmission::DeploymentCostReplacement(request) = submission else {
                panic!("choose the actual replacement before the deployment");
            };
            assert_eq!(
                duel.open_priority(routes, &[]).unwrap(),
                PriorityPrompt::DeploymentCostReplacement { request, actor: a }
            );
            assert!(duel.turn.priority().chain().is_empty());
            assert_eq!(duel.world().locate(patron.entity).unwrap().zone, hand);
            let (_, choices) = duel.observe(a).unwrap().death_replacement().unwrap();
            let option = choices
                .iter()
                .position(|choice| choice.kind == replacement)
                .unwrap();
            let answer = PriorityResponse {
                request,
                option: u16::try_from(option).unwrap(),
            };
            assert!(duel.submit_deployment_cost_replacement(b, answer).is_err());
            assert!(duel.submit_spell_cost_replacement(a, answer).is_err());
            submission = duel.submit_deployment_cost_replacement(a, answer).unwrap();
            assert!(duel.submit_deployment_cost_replacement(a, answer).is_err());
            let hourglass_zone = if replacement == ReplacementKind::Hourglass {
                trash
            } else {
                base
            };
            assert_eq!(
                duel.world().locate(hourglass.unwrap().entity).unwrap().zone,
                hourglass_zone
            );
            match replacement {
                ReplacementKind::Hourglass | ReplacementKind::AttachedRecall => base,
                ReplacementKind::Banish => zones.owned(a, SeatZone::Banish).unwrap(),
                _ => panic!("fixture only provides Hourglass, Guardian Angel, or Banish"),
            }
        } else {
            trash
        };
        let PrioritySubmission::Deployment(id) = submission else {
            panic!("one paid placement");
        };
        assert_eq!(
            duel.world().locate(victim.entity).unwrap().zone,
            destination
        );
        assert_eq!(duel.turn.priority().window(), Window::ReadyToResolve(id));
        assert!(duel.world().members(site).unwrap().is_empty());
        assert_eq!(duel.fields[0].controller, Some(a));
        if replacement.is_none() {
            assert_eq!(duel.pending_triggers().len(), 2);
            assert!(duel.begin_trigger_placement().is_err());
        }
        let ChainProgress::CleaningUp {
            entered: Some(entered),
            ..
        } = duel
            .begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
            .unwrap()
        else {
            panic!("the Unit enters before the cost-trigger placement");
        };
        assert_eq!(entered.object.entity, patron.entity);
        assert_eq!(entered.destination, site);
        assert_eq!(duel.fields[0].controller, Some(a));
        assert_eq!(duel.world().members(site).unwrap(), &[patron.entity]);
        assert_eq!(duel.resources.amount(a, energy), Some(0));
        if replacement.is_some() {
            assert_eq!(duel.finish_chain_cleanup(id).unwrap(), Window::Main(a));
            continue;
        }
        duel.begin_trigger_placement().unwrap();
        let mut expected = Vec::new();
        for (chooser, donor) in [(a, victim), (b, pyke)] {
            let [index] = duel.trigger_placement_options().collect::<Vec<_>>()[..] else {
                panic!("APNAP exposes one trigger at a time");
            };
            assert_eq!(duel.pending_triggers()[index].donor, donor);
            expected.push(
                duel.place_trigger(
                    chooser,
                    index,
                    Announcement {
                        accepted: true,
                        targets: TargetBindings::new(),
                        payment: None,
                    },
                )
                .unwrap()
                .unwrap(),
            );
        }
        assert_eq!(
            duel.finish_trigger_placement().unwrap(),
            Window::SpellPriority(b)
        );
        assert_eq!(
            duel.turn
                .priority()
                .chain()
                .iter()
                .map(|item| item.id)
                .collect::<Vec<_>>(),
            expected
        );
    }
}

#[test]
#[ignore = "requires the signed V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn v136_emperors_divide_binds_optional_group_to_one_battlefield() {
    use crate::spells::SpellTargetResponse;

    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_V136_PACK").unwrap()).unwrap();
    let pack = read_pack(&bytes).unwrap();
    let a = SeatId::new(0).unwrap();
    let b = SeatId::new(1).unwrap();
    for selecting in [false, true] {
        let mut duel = setup_duel_without_abandoned_hall(
            &pack,
            include_str!(
                "../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-ornn.json"
            ),
        );
        let zones = duel.zones();
        let base = zones.owned(a, SeatZone::Base).unwrap();
        let spell = place(
            &mut duel,
            "riftbound:emperor-s-divide",
            a,
            zones.owned(a, SeatZone::Hand).unwrap(),
        );
        let local = [
            "watchful-sentry",
            "laurent-bladekeeper",
            "navori-scout",
            "veteran-poro",
        ]
        .map(|slug| place(&mut duel, &format!("riftbound:{slug}"), a, zones.fields[0]));
        let away = place(&mut duel, "riftbound:veteran-poro", a, zones.fields[1]);
        duel.entry
            .world
            .set_orientation(local[1].entity, crate::turn::EXHAUSTED)
            .unwrap();
        let orientation = local.map(|unit| duel.world().resolve_entity(unit).unwrap().orientation);
        for field in &mut duel.fields {
            field.controller = Some(a);
        }
        duel.sync_site_controllers();
        let energy = duel.rules.runes.energy();
        duel.resources.set(a, energy, 2).unwrap();
        let PrioritySubmission::SpellTarget(request) = choose_visible_spell(&mut duel, a, spell)
        else {
            panic!("the face-up Divide declares its group");
        };
        let view = duel.observe(a).unwrap();
        assert_eq!(
            view.choice_schema(),
            Some(ChoiceSchema::Set { min: 0, max: 5 })
        );
        let candidates: Vec<_> = view
            .candidates()
            .unwrap()
            .iter()
            .map(|candidate| {
                duel.entry.observers[0]
                    .resolve_handle(duel.world(), candidate.subject.unwrap())
                    .unwrap()
            })
            .collect();
        assert_eq!(candidates, [local[0], local[1], local[2], local[3], away]);
        assert!(duel.observe(b).unwrap().candidates().is_none());
        assert!(
            duel.submit_spell_target(
                b,
                SpellTargetResponse {
                    request,
                    options: &[0]
                }
            )
            .is_err()
        );
        assert!(
            duel.submit_spell_target(
                a,
                SpellTargetResponse {
                    request,
                    options: &[0, 4]
                }
            )
            .is_err()
        );
        assert_eq!(duel.resources.amount(a, energy), Some(2));
        assert!(duel.turn.priority().chain().is_empty());
        let id = duel
            .submit_spell_target(
                a,
                SpellTargetResponse {
                    request,
                    options: if selecting { &[0, 1, 2, 3] } else { &[] },
                },
            )
            .unwrap();
        assert_eq!(duel.resources.amount(a, energy), Some(0));
        submit_pass(&mut duel, a);
        assert_eq!(submit_pass(&mut duel, b), Window::ReadyToResolve(id));
        duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
            .unwrap();
        assert_eq!(
            duel.advance_effect(32).unwrap(),
            ChainProgress::CleaningUp { id, entered: None }
        );
        assert_eq!(duel.finish_chain_cleanup(id).unwrap(), Window::Main(a));
        for (unit, original) in local.into_iter().zip(orientation) {
            assert_eq!(
                duel.world().locate(unit.entity).unwrap().zone,
                if selecting { base } else { zones.fields[0] }
            );
            assert_eq!(
                duel.world().resolve_entity(unit).unwrap().orientation,
                original
            );
        }
        assert_eq!(
            duel.world().locate(away.entity).unwrap().zone,
            zones.fields[1]
        );
    }
}

#[test]
#[ignore = "requires the signed V136 522+ candidate at TCG_RIFTBOUND_V136_PACK"]
fn v136_duel_flow_lightning_rush_goes_to_banish_on_resolution_or_counter() {
    use crate::{ballots::SPELL_FLOW, resources::RuneDomain};

    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_V136_PACK").unwrap()).unwrap();
    let pack = read_pack(&bytes).unwrap();
    let a = SeatId::new(0).unwrap();
    let b = SeatId::new(1).unwrap();
    for countered in [false, true] {
        let mut duel = setup_duel(
            &pack,
            include_str!(
                "../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-04.json"
            ),
        );
        let zones = duel.zones();
        let a_trash = zones.owned(a, SeatZone::Trash).unwrap();
        let a_banish = zones.owned(a, SeatZone::Banish).unwrap();
        let a_chain = zones.owned(a, SeatZone::Chain).unwrap();
        let a_deck = zones.owned(a, SeatZone::Deck).unwrap();
        let source = place(&mut duel, "riftbound:lightning-rush", a, a_trash);
        let defy = place(
            &mut duel,
            "riftbound:defy",
            b,
            zones.owned(b, SeatZone::Hand).unwrap(),
        );
        let original_deck = duel.world().members(a_deck).unwrap().to_vec();
        let energy = duel.rules.runes.energy();
        let body = duel.rules.runes.power(RuneDomain::Body);
        duel.resources.set(a, energy, 2).unwrap();
        duel.resources.set(a, body, 1).unwrap();
        duel.resources.set(b, energy, 4).unwrap();
        duel.resources
            .set(b, duel.rules.runes.power(RuneDomain::Calm), 4)
            .unwrap();

        let routes = |_: &WorldState, _: MoveRoute| RouteRule::default();
        let PriorityPrompt::Choice { request, actor } = duel.open_priority(routes, &[]).unwrap()
        else {
            panic!("expected an affordable Flow ballot");
        };
        assert_eq!(actor, a);
        assert!(duel.observe(b).unwrap().candidates().is_none());
        let view = duel.observe(a).unwrap();
        let (index, option) = view
            .candidates()
            .unwrap()
            .iter()
            .enumerate()
            .find(|(_, action)| {
                action.kind == PriorityActionKind::PlaySpell as u16
                    && action.subject.and_then(|handle| {
                        duel.entry.observers[0].resolve_handle(duel.world(), handle)
                    }) == Some(source)
            })
            .unwrap();
        assert_eq!(option.flags, SPELL_FLOW);
        let cost = view.priority_cost(option.cost_ref).unwrap();
        assert_eq!((cost.energy, cost.power), (2, 1));
        let choice = PriorityResponse {
            request,
            option: u16::try_from(index).unwrap(),
        };
        assert!(duel.submit_priority(b, choice, routes).is_err());
        let PrioritySubmission::Spell(lower) = duel.submit_priority(a, choice, routes).unwrap()
        else {
            panic!("Lightning Rush is finalized without a target");
        };
        assert_eq!(duel.resources.amount(a, energy), Some(0));
        assert_eq!(duel.resources.amount(a, body), Some(0));
        assert_eq!(duel.world().members(a_chain).unwrap(), &[source.entity]);
        assert_eq!(submit_pass(&mut duel, a), Window::SpellPriority(b));

        let resolved = if countered {
            let upper = duel
                .cast(SpellChoice {
                    actor: b,
                    source: defy,
                    targets: &[],
                    chain_target: Some(lower),
                })
                .unwrap();
            submit_pass(&mut duel, b);
            assert_eq!(submit_pass(&mut duel, a), Window::ReadyToResolve(upper));
            upper
        } else {
            assert_eq!(submit_pass(&mut duel, b), Window::ReadyToResolve(lower));
            lower
        };
        duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
            .unwrap();
        if !countered {
            assert!(matches!(
                duel.advance_effect(32).unwrap(),
                ChainProgress::Effect(Progress::NeedChoice(_))
            ));
            let request = duel.observe(a).unwrap().deck_inspection_request().unwrap();
            duel.submit_deck_inspection(
                a,
                DeckInspectionResponse {
                    request,
                    options: &[],
                },
            )
            .unwrap();
        }
        assert_eq!(
            duel.advance_effect(32).unwrap(),
            ChainProgress::CleaningUp {
                id: resolved,
                entered: None
            }
        );
        assert_eq!(
            duel.finish_chain_cleanup(resolved).unwrap(),
            Window::Main(a)
        );
        assert_eq!(duel.world().members(a_banish).unwrap(), &[source.entity]);
        assert!(duel.world().members(a_chain).unwrap().is_empty());
        assert!(duel.turn.priority().chain().is_empty());
        assert!(duel.observe(a).unwrap().deck_inspection_request().is_none());
        let (trash, deck) = if countered {
            (&[][..], &original_deck[..])
        } else {
            original_deck.split_at(3)
        };
        assert_eq!(duel.world().members(a_trash).unwrap(), trash);
        assert_eq!(duel.world().members(a_deck).unwrap(), deck);
    }
}

#[test]
#[ignore = "requires the real V136 Constructed candidate at TCG_RIFTBOUND_V136_PACK"]
fn v136_flash_moves_two_units_before_void_seeker_revalidates() {
    use crate::{resources::RuneDomain, spells::SpellTargetResponse};

    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_V136_PACK").unwrap()).unwrap();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel(
        &pack,
        include_str!(
            "../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-ornn.json"
        ),
    );
    let a = SeatId::new(0).unwrap();
    let b = SeatId::new(1).unwrap();
    let zones = duel.zones();
    let hand = zones.owned(a, SeatZone::Hand).unwrap();
    let deck = zones.owned(a, SeatZone::Deck).unwrap();
    let base = zones.owned(b, SeatZone::Base).unwrap();
    let void_seeker = place(&mut duel, "riftbound:void-seeker", a, hand);
    let flash = place(
        &mut duel,
        "riftbound:flash",
        b,
        zones.owned(b, SeatZone::Hand).unwrap(),
    );
    let defender = place(&mut duel, "riftbound:watchful-sentry", b, zones.fields[0]);
    let reserve = place(
        &mut duel,
        "riftbound:laurent-bladekeeper",
        b,
        zones.fields[1],
    );
    duel.entry
        .world
        .set_orientation(defender.entity, crate::turn::EXHAUSTED)
        .unwrap();
    let defender_pose = duel.world().resolve_entity(defender).unwrap().orientation;
    let reserve_pose = duel.world().resolve_entity(reserve).unwrap().orientation;
    for field in &mut duel.fields[..zones.fields.len()] {
        field.controller = Some(b);
    }
    duel.sync_site_controllers();
    let expected_draw = duel.world().members(deck).unwrap()[0];
    let energy = duel.rules.runes.energy();
    duel.resources.set(a, energy, 3).unwrap();
    duel.resources
        .set(a, duel.rules.runes.power(RuneDomain::Fury), 1)
        .unwrap();
    duel.resources.set(b, energy, 2).unwrap();
    let lower = duel
        .cast(SpellChoice {
            actor: a,
            source: void_seeker,
            targets: &[vec![defender]],
            chain_target: None,
        })
        .unwrap();
    assert_eq!(submit_pass(&mut duel, a), Window::SpellPriority(b));
    let PrioritySubmission::SpellTarget(request) = choose_visible_spell(&mut duel, b, flash) else {
        panic!("Flash declares a set of up to two objects");
    };
    let view = duel.observe(b).unwrap();
    assert_eq!(
        view.choice_schema(),
        Some(ChoiceSchema::Set { min: 0, max: 2 })
    );
    assert!(duel.observe(a).unwrap().candidates().is_none());
    let targets: Vec<_> = view
        .candidates()
        .unwrap()
        .iter()
        .map(|candidate| {
            duel.entry.observers[1]
                .resolve_handle(duel.world(), candidate.subject.unwrap())
                .unwrap()
        })
        .collect();
    assert_eq!(targets, [defender, reserve]);

    let upper = duel
        .submit_spell_target(
            b,
            SpellTargetResponse {
                request,
                options: &[0, 1],
            },
        )
        .unwrap();
    assert_eq!(submit_pass(&mut duel, b), Window::SpellPriority(a));
    assert_eq!(submit_pass(&mut duel, a), Window::ReadyToResolve(upper));
    duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
        .unwrap();
    assert_eq!(
        duel.advance_effect(128).unwrap(),
        ChainProgress::CleaningUp {
            id: upper,
            entered: None
        }
    );
    assert_eq!(
        duel.world().members(base).unwrap(),
        &[defender.entity, reserve.entity]
    );
    assert_eq!(
        duel.world().resolve_entity(defender).unwrap().orientation,
        defender_pose
    );
    assert_eq!(
        duel.world().resolve_entity(reserve).unwrap().orientation,
        reserve_pose
    );
    assert_eq!(
        duel.finish_chain_cleanup(upper).unwrap(),
        Window::SpellPriority(a)
    );
    assert!(
        duel.battlefield_control()
            .iter()
            .all(|field| field.controller == Some(b))
    );

    submit_pass(&mut duel, a);
    assert_eq!(submit_pass(&mut duel, b), Window::ReadyToResolve(lower));
    duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
        .unwrap();
    assert_eq!(
        duel.advance_effect(128).unwrap(),
        ChainProgress::CleaningUp {
            id: lower,
            entered: None
        }
    );
    assert_eq!(duel.finish_chain_cleanup(lower).unwrap(), Window::Main(a));
    assert!(
        duel.battlefield_control()
            .iter()
            .all(|field| field.controller.is_none())
    );
    assert_eq!(
        duel.world().members(hand).unwrap().last(),
        Some(&expected_draw)
    );
    let damage = pack_symbol(pack.body, "counter", "damage").unwrap();
    assert_eq!(duel.counter(defender, damage), Some(0));
}

#[test]
#[ignore = "requires the actual V136 502+ candidate at TCG_RIFTBOUND_V136_PACK"]
fn v136_falling_star_projects_two_roles_and_one_paid_chain_item() {
    use crate::spells::OrderedStrikeResponse;

    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_V136_PACK").unwrap()).unwrap();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel(
        &pack,
        include_str!(
            "../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-04.json"
        ),
    );
    let a = SeatId::new(0).unwrap();
    let b = SeatId::new(1).unwrap();
    let zones = duel.zones();
    let runes = zones.owned(a, SeatZone::Runes).unwrap();
    let spell = place(
        &mut duel,
        "riftbound:falling-star",
        a,
        zones.owned(a, SeatZone::Hand).unwrap(),
    );
    let enemy = place(&mut duel, "riftbound:navori-scout", b, zones.fields[0]);
    for rune in ["riftbound:fury-rune", "riftbound:mind-rune"] {
        for _ in 0..2 {
            place(&mut duel, rune, a, runes);
        }
    }
    let PrioritySubmission::OrderedStrike(first) = choose_visible_spell(&mut duel, a, spell) else {
        panic!("Falling Star begins with the first strike role");
    };
    let view = duel.observe(a).unwrap();
    assert_eq!(view.choice_schema(), Some(ChoiceSchema::Option));
    let (request, role, options) = view.ordered_strike().unwrap();
    assert_eq!(
        (request, role, options.len(), options[0].deflect),
        (first, "strike_1", 1, 1)
    );
    assert!(duel.observe(b).unwrap().ordered_strike().is_none());
    let first_choice = OrderedStrikeResponse {
        request: first,
        option: 0,
    };
    assert!(duel.submit_ordered_strike(b, first_choice).is_err());
    let PrioritySubmission::OrderedStrike(second) =
        duel.submit_ordered_strike(a, first_choice).unwrap()
    else {
        panic!("the second hit needs its own choice");
    };
    let view = duel.observe(a).unwrap();
    let (request, role, options) = view.ordered_strike().unwrap();
    assert_eq!(
        (request, role, options.len(), options[0].deflect),
        (second, "strike_2", 1, 1)
    );
    assert!(duel.turn.priority().chain().is_empty());
    assert!(
        duel.submit_ordered_strike(
            a,
            OrderedStrikeResponse {
                request: first,
                option: 0
            }
        )
        .is_err()
    );
    let PrioritySubmission::Spell(id) = duel
        .submit_ordered_strike(
            a,
            OrderedStrikeResponse {
                request: second,
                option: 0,
            },
        )
        .unwrap()
    else {
        panic!("both strikes are one announcement");
    };
    assert_eq!(duel.turn.priority().chain().len(), 1);
    submit_pass(&mut duel, a);
    assert_eq!(submit_pass(&mut duel, b), Window::ReadyToResolve(id));
    duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
        .unwrap();
    assert_eq!(
        duel.advance_effect(128).unwrap(),
        ChainProgress::CleaningUp { id, entered: None }
    );
    let damage = pack_symbol(pack.body, "counter", "damage").unwrap();
    assert_eq!(duel.counter(enemy, damage), Some(6));
    assert!(duel.is_live(enemy));
    assert_eq!(duel.finish_chain_cleanup(id).unwrap(), Window::Main(a));
    assert_eq!(
        duel.world().locate(enemy.entity).unwrap().zone,
        zones.owned(b, SeatZone::Trash).unwrap()
    );
}

#[test]
#[ignore = "requires the signed V136 522+ candidate at TCG_RIFTBOUND_V136_PACK"]
fn v136_lightning_rush_keeps_the_inspected_prefix_private_and_trashes_the_remainder() {
    use crate::main_deck::VisibleDeckEvent;

    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_V136_PACK").unwrap()).unwrap();
    let pack = read_pack(&bytes).unwrap();
    let a = SeatId::new(0).unwrap();
    let b = SeatId::new(1).unwrap();
    for choose in [false, true] {
        let mut duel = setup_duel(
            &pack,
            include_str!(
                "../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-04.json"
            ),
        );
        let zones = duel.zones();
        let deck = zones.owned(a, SeatZone::Deck).unwrap();
        let hand = zones.owned(a, SeatZone::Hand).unwrap();
        let trash = zones.owned(a, SeatZone::Trash).unwrap();
        let source = place(&mut duel, "riftbound:lightning-rush", a, hand);
        let top = place(&mut duel, "riftbound:watchful-sentry", a, deck);
        let middle = place(&mut duel, "riftbound:frozen-fortress", a, deck);
        let third = place(&mut duel, "riftbound:long-sword", a, deck);
        for card in [third, middle, top] {
            duel.entry
                .world
                .move_entity(
                    card.entity,
                    Location {
                        zone: deck,
                        slot: 0,
                    },
                    IncarnationChange::Preserve,
                )
                .unwrap();
        }
        let remaining = duel.world().members(deck).unwrap()[3..].to_vec();
        duel.resources.set(a, duel.rules.runes.energy(), 8).unwrap();
        let PrioritySubmission::Spell(id) = choose_visible_spell(&mut duel, a, source) else {
            panic!("the printed hand route has no targets");
        };
        submit_pass(&mut duel, a);
        assert_eq!(submit_pass(&mut duel, b), Window::ReadyToResolve(id));
        duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
            .unwrap();
        assert!(matches!(
            duel.advance_effect(32).unwrap(),
            ChainProgress::Effect(Progress::NeedChoice(_))
        ));
        let actor = duel.observe(a).unwrap();
        let enemy = duel.observe(b).unwrap();
        let request = actor.deck_inspection_request().unwrap();
        assert_eq!(
            actor.choice_schema(),
            Some(ChoiceSchema::Set { min: 0, max: 1 })
        );
        assert_eq!(actor.cards_in(deck).unwrap().len(), 3);
        assert_eq!(actor.candidates().unwrap().len(), 2);
        assert!(enemy.deck_inspection_request().is_none());
        assert!(enemy.candidates().is_none());
        assert!(enemy.cards_in(deck).unwrap().is_empty());
        assert!(
            duel.submit_deck_inspection(
                b,
                DeckInspectionResponse {
                    request,
                    options: &[1]
                }
            )
            .is_err()
        );
        assert!(
            duel.submit_deck_inspection(
                a,
                DeckInspectionResponse {
                    request,
                    options: &[0, 1]
                }
            )
            .is_err()
        );
        assert_eq!(
            &duel.world().members(deck).unwrap()[..3],
            &[top.entity, middle.entity, third.entity]
        );
        duel.submit_deck_inspection(
            a,
            DeckInspectionResponse {
                request,
                options: if choose { &[1] } else { &[] },
            },
        )
        .unwrap();
        assert_eq!(duel.world().members(deck).unwrap(), remaining);
        let expected_trash = if choose {
            vec![top.entity, middle.entity]
        } else {
            vec![top.entity, middle.entity, third.entity]
        };
        assert_eq!(duel.world().members(trash).unwrap(), expected_trash);
        assert_eq!(
            duel.world().locate(third.entity).unwrap().zone,
            if choose { hand } else { trash }
        );
        let events: Vec<_> = duel.deck_actions.last().unwrap().visible_to(b).collect();
        let trashed_defs: Vec<_> = expected_trash
            .iter()
            .map(|&card| duel.world().entity(card).unwrap().definition)
            .collect();
        let trash_event = VisibleDeckEvent::Trashed(trashed_defs);
        if choose {
            assert_eq!(
                events,
                [
                    VisibleDeckEvent::Taken {
                        action: DeckAction::Draw,
                        count: 1,
                        cards: vec![]
                    },
                    trash_event
                ]
            );
        } else {
            assert_eq!(events, [trash_event]);
        }
        assert!(duel.observe(a).unwrap().deck_inspection_request().is_none());
        assert!(duel.observe(b).unwrap().cards_in(hand).unwrap().is_empty());
        assert_eq!(
            duel.advance_effect(32).unwrap(),
            ChainProgress::CleaningUp { id, entered: None }
        );
        assert_eq!(duel.finish_chain_cleanup(id).unwrap(), Window::Main(a));
    }
}

#[test]
#[ignore = "requires the signed V136 522+ candidate at TCG_RIFTBOUND_V136_PACK"]
fn v136_sprite_fountain_resolves_its_queued_token_without_priority() {
    use crate::resources::{PowerRequirement, printed_box};

    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_V136_PACK").unwrap()).unwrap();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel(
        &pack,
        include_str!(
            "../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-04.json"
        ),
    );
    let a = SeatId::new(0).unwrap();
    let b = SeatId::new(1).unwrap();
    let zones = duel.zones();
    let chain = zones.owned(a, SeatZone::Chain).unwrap();
    let base = zones.owned(a, SeatZone::Base).unwrap();
    let fountain = place(
        &mut duel,
        "riftbound:sprite-fountain",
        a,
        zones.owned(a, SeatZone::Hand).unwrap(),
    );
    let printed = printed_box(
        pack.body,
        duel.world().resolve_entity(fountain).unwrap().definition,
    )
    .unwrap();
    duel.resources
        .set(a, duel.rules.runes.energy(), printed.energy)
        .unwrap();
    if let PowerRequirement::OneOf { amount, domains } = printed.power {
        duel.resources
            .set(a, duel.rules.runes.power(domains[0]), amount)
            .unwrap();
    }
    let deployment = duel
        .deploy(DeploymentChoice {
            actor: a,
            source: fountain,
            destination: base,
            accelerate: false,
        })
        .unwrap();
    assert_eq!(
        duel.turn.priority().window(),
        Window::ReadyToResolve(deployment)
    );
    assert!(
        matches!(duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects).unwrap(), ChainProgress::CleaningUp { id, entered: Some(_) } if id == deployment)
    );
    assert_eq!(duel.pending_triggers().len(), 1);
    duel.begin_trigger_placement().unwrap();
    let producer = duel
        .place_trigger(
            a,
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
        Window::SpellPriority(a)
    );
    submit_pass(&mut duel, a);
    assert_eq!(submit_pass(&mut duel, b), Window::ReadyToResolve(producer));
    duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
        .unwrap();
    assert_eq!(
        duel.advance_effect(32).unwrap(),
        ChainProgress::CleaningUp {
            id: producer,
            entered: None
        }
    );
    let [sprite] = duel.world().members(chain).unwrap() else {
        panic!("the Sprite waits in Chain for its producer");
    };
    let sprite = *sprite;
    assert_eq!(
        duel.world().entity(sprite).unwrap().orientation,
        crate::turn::EXHAUSTED
    );
    let Window::ReadyToResolve(child) = duel.finish_chain_cleanup(producer).unwrap() else {
        panic!("the queued token opens no response window");
    };
    assert!(duel.pass(b).is_err());
    let ChainProgress::CleaningUp {
        id,
        entered: Some(entered),
    } = duel
        .begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
        .unwrap()
    else {
        panic!("the original token now enters");
    };
    assert_eq!(id, child);
    assert_eq!(entered.object.entity, sprite);
    assert_eq!(entered.orientation, READY);
    assert_eq!(duel.world().locate(sprite).unwrap().zone, base);
    let might = pack_symbol(pack.body, "stat", "might").unwrap();
    assert_eq!(duel.derived_stat(entered.object, might), Some(3));
    assert_eq!(duel.completed_ordinals[0], 1);
    assert_eq!(duel.finish_chain_cleanup(child).unwrap(), Window::Main(a));
}

#[test]
#[ignore = "requires a signed V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn v136_hide_placement_preserves_own_identity_and_only_projects_an_opponents_back() {
    use crate::{hidden::HiddenBackHandle, resources::RuneDomain};

    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_V136_PACK").unwrap()).unwrap();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel(
        &pack,
        include_str!(
            "../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-04.json"
        ),
    );
    let a = SeatId::new(0).unwrap();
    let b = SeatId::new(1).unwrap();
    let zones = duel.zones();
    let hand = zones.owned(a, SeatZone::Hand).unwrap();
    let hidden_zone = zones.concealed[0];
    let pakaa = place(&mut duel, "riftbound:pakaa-cub", a, hand);
    duel.fields[0].controller = Some(a);
    duel.sync_site_controllers();
    let power = duel.rules.runes.power(RuneDomain::Mind);
    duel.resources.set(a, power, 1).unwrap();
    let route = |_: &WorldState, _: MoveRoute| RouteRule::default();
    let PriorityPrompt::Choice { request, actor } = duel.open_priority(route, &[]).unwrap() else {
        panic!("expected Main");
    };
    assert_eq!(actor, a);
    assert!(duel.observe(b).unwrap().candidates().is_none());
    let view = duel.observe(a).unwrap();
    let options = view.candidates().unwrap();
    let (index, hide) = options
        .iter()
        .enumerate()
        .find(|(_, action)| {
            action.kind == PriorityActionKind::Hide as u16
                && action
                    .subject
                    .and_then(|handle| duel.entry.observers[0].resolve_handle(duel.world(), handle))
                    == Some(pakaa)
        })
        .unwrap();
    assert_eq!(hide.aux, u16::from(zones.fields[0].0));
    let old_handle = hide.subject.unwrap();
    let answer = PriorityResponse {
        request,
        option: u16::try_from(index).unwrap(),
    };
    assert!(duel.submit_priority(b, answer, route).is_err());
    assert_eq!(duel.resources.amount(a, power), Some(1));
    let PrioritySubmission::Hide(placed) = duel.submit_priority(a, answer, route).unwrap() else {
        panic!("expected a placed back");
    };
    assert_eq!(placed.record.source, pakaa);
    assert_eq!(placed.record.placement.locked_zone, zones.fields[0]);
    assert_eq!(duel.resources.amount(a, power), Some(0));
    assert_eq!(duel.turn.priority().window(), Window::Main(a));
    assert!(duel.turn.priority().chain().is_empty());
    assert!(duel.submit_priority(a, answer, route).is_err());
    let own = duel.observe(a).unwrap();
    assert_eq!(own.cards_in(hidden_zone).unwrap()[0].handle, old_handle);
    let enemy = duel.observe(b).unwrap();
    assert!(enemy.cards_in(hidden_zone).unwrap().is_empty());
    let backs = enemy.hidden_backs().collect::<Vec<_>>();
    assert_eq!(backs.len(), 1);
    assert_eq!(backs[0].site, zones.fields[0]);
    assert!(matches!(backs[0].handle, HiddenBackHandle::Placed(_)));
}

#[test]
#[ignore = "requires a signed V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn v136_reveal_unit_spends_no_resources_and_preserves_the_pending_lower_spell() {
    use crate::{
        ballots::REVEALED_UNIT,
        resources::{PowerRequirement, RuneDomain, printed_box},
    };

    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_V136_PACK").unwrap()).unwrap();
    let pack = read_pack(&bytes).unwrap();
    let a = SeatId::new(0).unwrap();
    let b = SeatId::new(1).unwrap();
    let routes = |_: &WorldState, _: MoveRoute| RouteRule::default();
    for with_lower in [false, true] {
        let mut duel = setup_duel(
            &pack,
            include_str!(
                "../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-04.json"
            ),
        );
        let zones = duel.zones();
        let hidden = zones.concealed[0];
        let site = zones.fields[0];
        let chain = zones.owned(a, SeatZone::Chain).unwrap();
        let hand = zones.owned(a, SeatZone::Hand).unwrap();
        place(&mut duel, "riftbound:watchful-sentry", a, site);
        duel.fields[0].controller = Some(a);
        duel.sync_site_controllers();
        let pakaa = place(&mut duel, "riftbound:pakaa-cub", a, hand);
        duel.resources
            .set(a, duel.rules.runes.power(RuneDomain::Mind), 1)
            .unwrap();
        duel.hide(crate::hidden::HideChoice {
            actor: a,
            source: pakaa,
            site,
        })
        .unwrap();
        assert!(duel.discover_revealed_units(a).is_empty());
        let back = duel
            .observe(b)
            .unwrap()
            .hidden_backs()
            .next()
            .unwrap()
            .handle;
        let hidden_handle = duel.observe(a).unwrap().cards_in(hidden).unwrap()[0].handle;

        for ending in [a, b].into_iter().take(if with_lower { 1 } else { 2 }) {
            duel.begin_ending(ending).unwrap();
            duel.finish_ending().unwrap();
            duel.awaken(false).unwrap();
            duel.finish_beginning().unwrap();
            duel.channel(duel.turn.base_channel_limit(), 0).unwrap();
            duel.draw_for_turn().unwrap();
            duel.finish_draw().unwrap();
        }
        let lower = if with_lower {
            let premonition = place(
                &mut duel,
                "riftbound:premonition",
                b,
                zones.owned(b, SeatZone::Hand).unwrap(),
            );
            let def = duel.world().resolve_entity(premonition).unwrap().definition;
            let cost = printed_box(pack.body, def).unwrap();
            duel.resources
                .set(b, duel.rules.runes.energy(), cost.energy)
                .unwrap();
            if let PowerRequirement::OneOf { amount, domains } = cost.power {
                duel.resources
                    .set(b, duel.rules.runes.power(domains[0]), amount)
                    .unwrap();
            }
            let id = duel
                .cast(SpellChoice {
                    actor: b,
                    source: premonition,
                    targets: &[],
                    chain_target: None,
                })
                .unwrap();
            assert_eq!(submit_pass(&mut duel, b), Window::SpellPriority(a));
            Some(id)
        } else {
            assert_eq!(duel.turn.priority().window(), Window::Main(a));
            None
        };
        let energy = duel.rules.runes.energy();
        let body = duel.rules.runes.power(RuneDomain::Body);
        duel.resources.set(a, energy, 3).unwrap();
        duel.resources.set(a, body, 2).unwrap();
        let PriorityPrompt::Choice { request, actor } = duel.open_priority(routes, &[]).unwrap()
        else {
            panic!("the reveal has its owner's priority");
        };
        assert_eq!(actor, a);
        let view = duel.observe(a).unwrap();
        let (index, reveal) = view
            .candidates()
            .unwrap()
            .iter()
            .enumerate()
            .find(|(_, action)| {
                action.kind == PriorityActionKind::PlayUnit as u16 && action.flags == REVEALED_UNIT
            })
            .unwrap();
        assert_eq!(reveal.subject, Some(hidden_handle));
        assert_eq!(reveal.aux, u16::from(site.0));
        let cost = view.priority_cost(reveal.cost_ref).unwrap();
        assert_eq!((cost.energy, cost.power), (0, 0));
        assert!(duel.observe(b).unwrap().candidates().is_none());
        assert!(
            duel.observe(b)
                .unwrap()
                .cards_in(hidden)
                .unwrap()
                .is_empty()
        );
        let response = PriorityResponse {
            request,
            option: u16::try_from(index).unwrap(),
        };
        assert!(duel.submit_priority(b, response, routes).is_err());
        let PrioritySubmission::RevealUnit(revealed) =
            duel.submit_priority(a, response, routes).unwrap()
        else {
            panic!("expected the exposed unit to be queued");
        };
        assert!(duel.submit_priority(a, response, routes).is_err());
        assert_eq!(revealed.opponent_back, back);
        assert_eq!(revealed.record.source, pakaa);
        assert_eq!(revealed.source.entity, pakaa.entity);
        assert!(!duel.is_live(pakaa));
        assert!(duel.observe(b).unwrap().hidden_backs().next().is_none());
        assert_eq!(duel.observe(b).unwrap().cards_in(chain).unwrap().len(), 1);
        assert_eq!(duel.resources.amount(a, energy), Some(3));
        assert_eq!(duel.resources.amount(a, body), Some(2));
        let id = revealed.chain;
        assert_eq!(duel.turn.priority().window(), Window::ReadyToResolve(id));
        let ChainProgress::CleaningUp {
            id: entered_id,
            entered: Some(entered),
        } = duel
            .begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
            .unwrap()
        else {
            panic!("the paid face-up unit must enter immediately");
        };
        assert_eq!(entered_id, id);
        assert_eq!(entered.object.entity, pakaa.entity);
        assert_eq!(entered.destination, site);
        assert_eq!(entered.orientation, crate::turn::EXHAUSTED);
        assert_eq!(duel.ordinals[0], 1);
        assert_eq!(duel.completed_ordinals[0], 1);
        let resume = if lower.is_some() {
            Window::SpellPriority(b)
        } else {
            Window::Main(a)
        };
        assert_eq!(duel.finish_chain_cleanup(id).unwrap(), resume);
        assert_eq!(
            duel.turn.priority().chain().last().map(|item| item.id),
            lower
        );
    }
}

#[test]
#[ignore = "requires signed V136 Tideturner at TCG_RIFTBOUND_V136_PACK"]
fn v136_tideturner_moves_only_the_legal_routes_frozen_before_consequences() {
    use crate::resources::RuneDomain;

    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_V136_PACK").unwrap()).unwrap();
    let pack = read_pack(&bytes).unwrap();
    let a = SeatId::new(0).unwrap();
    let b = SeatId::new(1).unwrap();
    for blocked in [false, true] {
        let mut duel = setup_duel_without_abandoned_hall(
            &pack,
            include_str!(
                "../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-04.json"
            ),
        );
        let zones = duel.zones();
        let hand = zones.owned(a, SeatZone::Hand).unwrap();
        let base = zones.owned(a, SeatZone::Base).unwrap();
        let site = zones.fields[0];
        let turner = place(&mut duel, "riftbound:tideturner", a, hand);
        let ally = place(&mut duel, "riftbound:veteran-poro", a, base);
        let hunker = blocked.then(|| place(&mut duel, "riftbound:hunker-down", a, hand));
        duel.fields[0].controller = Some(a);
        duel.sync_site_controllers();
        duel.resources.set(a, duel.rules.runes.energy(), 8).unwrap();
        for domain in RuneDomain::ALL {
            duel.resources
                .set(a, duel.rules.runes.power(domain), 2)
                .unwrap();
        }
        let id = duel
            .deploy(DeploymentChoice {
                actor: a,
                source: turner,
                destination: site,
                accelerate: false,
            })
            .unwrap();
        let ChainProgress::CleaningUp {
            id: deployed,
            entered: Some(entry),
        } = duel
            .begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
            .unwrap()
        else {
            panic!("Tideturner enters the occupied friendly site");
        };
        assert_eq!(deployed, id);
        let [capture] = duel.pending_triggers() else {
            panic!("one actual entry effect");
        };
        let offers = duel
            .rules
            .triggers
            .target_offers(capture, &duel.view(), &TargetBindings::new())
            .unwrap();
        assert_eq!(offers[0].candidates, [ally]);
        let mut targets = TargetBindings::new();
        targets.insert(offers[0].bind, vec![ally]);
        duel.begin_trigger_placement().unwrap();
        let effect = duel
            .place_trigger(
                a,
                0,
                Announcement {
                    accepted: true,
                    targets,
                    payment: None,
                },
            )
            .unwrap()
            .unwrap();
        decline_optional_fixture_trigger(&mut duel, "riftbound:blade-dancer");
        assert_eq!(
            duel.finish_trigger_placement().unwrap(),
            Window::SpellPriority(a)
        );
        if let Some(hunker) = hunker {
            let reaction = duel
                .cast(SpellChoice {
                    actor: a,
                    source: hunker,
                    targets: &[vec![ally]],
                    chain_target: None,
                })
                .unwrap();
            decline_optional_fixture_trigger(&mut duel, "riftbound:blade-dancer");
            submit_pass(&mut duel, a);
            assert_eq!(submit_pass(&mut duel, b), Window::ReadyToResolve(reaction));
            duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
                .unwrap();
            assert_eq!(
                duel.advance_effect(128).unwrap(),
                ChainProgress::CleaningUp {
                    id: reaction,
                    entered: None
                }
            );
            assert_eq!(
                duel.finish_chain_cleanup(reaction).unwrap(),
                Window::SpellPriority(a)
            );
            assert_ne!(
                duel.view().effective(ally).unwrap().restrictions & duel.rules.move_restriction,
                0
            );
        }
        submit_pass(&mut duel, a);
        assert_eq!(submit_pass(&mut duel, b), Window::ReadyToResolve(effect));
        duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
            .unwrap();
        assert_eq!(
            duel.advance_effect(128).unwrap(),
            ChainProgress::CleaningUp {
                id: effect,
                entered: None
            }
        );
        assert!(duel.world().resolve_entity(entry.object).is_some());
        assert_eq!(duel.world().locate(turner.entity).unwrap().zone, base);
        assert_eq!(
            duel.world().locate(ally.entity).unwrap().zone,
            if blocked { base } else { site }
        );
        assert_eq!(duel.fields[0].controller, Some(a));
        assert_eq!(duel.finish_chain_cleanup(effect).unwrap(), Window::Main(a));
        assert_eq!(duel.fields[0].controller, (!blocked).then_some(a));
    }
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_V136_PACK"]
fn actual_v136_pitiless_combat_contribution_expires_at_end_of_turn() {
    use tcg_ir::activation_spec::read_activation_spec;
    use tcg_pack::game_pack::PackBytes;

    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_V136_PACK").unwrap()).unwrap();
    let mut aligned = PackBytes::with_capacity(bytes.len());
    aligned.extend_from_slice(&bytes);
    let pack = read_pack(&aligned).unwrap();
    let mut duel = setup_duel(
        &pack,
        include_str!(
            "../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-ornn.json"
        ),
    );
    let a = SeatId::new(0).unwrap();
    let b = SeatId::new(1).unwrap();
    let zones = duel.zones();
    let site = zones.fields[0];
    let base = zones.owned(a, SeatZone::Base).unwrap();
    let stalker = place(&mut duel, "riftbound:pitiless-stalker", a, base);
    let attacker = place(&mut duel, "riftbound:veteran-poro", a, base);
    let defender = place(&mut duel, "riftbound:arena-kingpin", b, site);
    duel.fields[0].controller = Some(b);

    let definition = duel.world().resolve_entity(stalker).unwrap().definition;
    let slots = &pack.body.cards[definition.0 as usize].slots;
    let activation = (slots.start.to_native()..slots.start.to_native() + slots.len.to_native())
        .find_map(|slot| read_activation_spec(pack.body, definition, slot).unwrap())
        .unwrap();
    assert_eq!(activation.id.value, "rules-stun");
    assert_eq!(activation.targets.len(), 1);
    let mut effect = Vm::new(
        pack.body,
        definition,
        activation.slot_index,
        Origin {
            actor: a,
            source: stalker,
            chain_item: Some(1),
        },
        [(activation.targets[0].bind.index, vec![defender])].into(),
        vec![],
    )
    .unwrap();
    assert_eq!(
        effect.advance(&mut duel, 20).unwrap(),
        Progress::Complete(None)
    );
    assert_eq!(duel.can_assign_combat_damage(attacker), Some(true));
    assert_eq!(duel.can_assign_combat_damage(defender), Some(false));

    let catalog = CombatCatalog::from_archive(pack.body).unwrap();
    for stunned in [true, false] {
        let routes = |_: &WorldState, _: MoveRoute| RouteRule::default();
        let mut movement = duel
            .prepare_move(
                MoveCommand {
                    actor: a,
                    destination: site,
                },
                routes,
            )
            .unwrap();
        let candidate = movement
            .candidates()
            .iter()
            .position(|candidate| candidate.unit == attacker)
            .unwrap();
        let MoveCommit::Applied(moved) = duel
            .commit_move(&mut movement, &[candidate as u16], routes)
            .unwrap()
        else {
            panic!("combat attacker must move to the occupied site");
        };
        duel.capture_moved(moved).unwrap();
        assert!(duel.open_move_showdown(moved, false).unwrap());
        assert_eq!(duel.pass(a).unwrap(), Window::ShowdownFocus(b));
        assert_eq!(duel.pass(b).unwrap(), Window::FinishShowdown);

        let unrestricted = [(defender, b), (attacker, a)].map(|(unit, controller)| {
            let definition = duel.world().resolve_entity(unit).unwrap().definition;
            catalog
                .read(definition)
                .unwrap()
                .unit(unit, controller, a, 0)
                .unwrap()
        });
        assert!(unrestricted[0].might > unrestricted[1].might);
        let roster = unrestricted.map(|mut unit| {
            unit.contributes = duel.can_assign_combat_damage(unit.unit).unwrap();
            unit
        });
        assert_eq!(roster[0].contributes, !stunned);
        let rules = AssignmentRules::default();
        let showdown = ShowdownStart {
            battlefield: site,
            attacker: a,
            previous_controller: Some(b),
            combat: true,
        };
        let mut combat = Combat::new(a, Some(b), true, roster, rules).unwrap();
        let CombatProgress::Resolved(outcome) = combat.advance().unwrap() else {
            panic!("a unit on each side gives one assignment per side");
        };
        assert_eq!(
            outcome
                .damage
                .iter()
                .filter(|hit| hit.target == attacker)
                .count(),
            usize::from(!stunned)
        );
        if stunned {
            let mut invalid_combat = Combat::new(a, Some(b), true, unrestricted, rules).unwrap();
            let CombatProgress::Resolved(invalid) = invalid_combat.advance().unwrap() else {
                unreachable!()
            };
            assert!(
                duel.apply_combat(
                    CombatInput {
                        showdown,
                        roster: &unrestricted,
                        outcome: invalid,
                        rules
                    },
                    &OrdinaryCombat,
                )
                .is_err()
            );
            assert!(
                duel.apply_combat(
                    CombatInput {
                        showdown,
                        roster: &roster,
                        outcome: invalid,
                        rules
                    },
                    &OrdinaryCombat,
                )
                .is_err()
            );
        }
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
        if !stunned {
            assert_eq!(receipt.deaths.len(), 1);
            assert_eq!(receipt.deaths[0].before.lki.entity, attacker);
            break;
        }
        assert!(receipt.deaths.is_empty());
        assert_eq!(duel.world().locate(attacker.entity).unwrap().zone, base);
        assert_eq!(duel.can_assign_combat_damage(defender), Some(false));
        duel.update_showdown_control().unwrap();
        duel.finish_showdown().unwrap();
        for actor in [a, b] {
            duel.begin_ending(actor).unwrap();
            duel.finish_ending().unwrap();
            assert_eq!(duel.can_assign_combat_damage(defender), Some(true));
            duel.awaken(false).unwrap();
            duel.finish_beginning().unwrap();
            duel.channel(2, 0).unwrap();
            duel.draw_for_turn().unwrap();
            duel.finish_draw().unwrap();
        }
    }
}
