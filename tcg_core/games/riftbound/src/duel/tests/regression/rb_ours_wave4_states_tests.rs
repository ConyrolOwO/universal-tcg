//! CR 468，条目 42036。只给战斗胜者的传奇派发一次事件，征服稍后处理。
use super::batch4_burrow::A;
use super::batch5b_ezreal::put;
use super::batch6_units::B;
use super::*;

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn rb_ours_wave4_combat_win_for_each_winning_legend_once_before_conquest() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let deck = include_str!(
        "../../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-ornn.json"
    );
    for (legend, winner) in [
        ("voidreaver", Some(A)),
        ("glorious-executioner", Some(B)),
        ("voidreaver", None),
    ] {
        let mut game = setup_duel_without_abandoned_hall(&pack, deck);
        let site = game.zones().fields[0];
        game.fields[0].controller = Some(B);
        game.sync_site_controllers();
        let sources = [
            put(&mut game, legend, A, SeatZone::Legend),
            put(&mut game, legend, B, SeatZone::Legend),
        ];
        for seat in [A, B] {
            let unit = if Some(seat) == winner {
                "riftbound:elder-dragon"
            } else {
                "riftbound:veteran-poro"
            };
            place(&mut game, unit, seat, site);
        }
        let showdown = ShowdownStart {
            battlefield: site,
            attacker: A,
            previous_controller: Some(B),
            combat: true,
        };
        game.open_showdown_members(showdown, false).unwrap();
        game.capture_showdown_role_gains().unwrap();
        assert_eq!(submit_pass(&mut game, A), Window::ShowdownFocus(B));
        assert_eq!(submit_pass(&mut game, B), Window::FinishShowdown);
        let roster = game.combat_roster().unwrap();
        let rules = AssignmentRules::default();
        let mut combat = game.prepare_combat_assignment(rules).unwrap();
        let CombatProgress::Resolved(outcome) = combat.advance().unwrap() else {
            panic!("one unit per side")
        };
        let receipt = game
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
        game.capture_combat_deaths(&receipt).unwrap();
        assert!(game.pending_triggers().is_empty());
        assert_eq!(
            game.combat_victory(&receipt).unwrap().unwrap().winner,
            winner
        );
        let Some(actor) = winner else {
            assert!(game.pending_triggers().is_empty());
            continue;
        };
        let [trigger] = game.pending_triggers() else {
            panic!("one combat_win trigger for {legend}")
        };
        assert_eq!(trigger.origin.source, sources[usize::from(actor.index())]);
        assert_eq!(trigger.origin.actor, actor);
        assert_eq!(Some(trigger.event), game.event_kind("combat_win"));
        assert!(game.update_showdown_control().is_err());
        let xp = tcg_core::play::ResourceId(
            pack_symbol(game.pack, "resource", "experience").unwrap() as u8,
        );
        let hand = game.zones().owned(actor, SeatZone::Hand).unwrap();
        let measure = |game: &Duel<'_, Xoshiro256PlusPlus>| {
            if legend == "voidreaver" {
                game.resources.amount(actor, xp).unwrap() as usize
            } else {
                game.world().members(hand).unwrap().len()
            }
        };
        let before = measure(&game);
        game.begin_trigger_placement().unwrap();
        let id = game
            .place_trigger(
                actor,
                0,
                Announcement {
                    accepted: true,
                    targets: TargetBindings::new(),
                    payment: None,
                },
            )
            .unwrap()
            .unwrap();
        game.finish_trigger_placement().unwrap();
        while let Window::SpellPriority(seat) = game.turn.priority().window() {
            submit_pass(&mut game, seat);
        }
        game.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
            .unwrap();
        assert_eq!(
            game.advance_effect(64).unwrap(),
            ChainProgress::CleaningUp { id, entered: None }
        );
        game.finish_chain_cleanup(id).unwrap();
        assert_eq!(measure(&game), before + 1);
        game.combat_victory(&receipt).unwrap();
        assert!(game.pending_triggers().is_empty());
        assert_eq!(
            game.update_showdown_control().unwrap().conquer.is_some(),
            actor == A
        );
    }
}
