use tcg_pack::game_pack::PackBytes;

use crate::triggers::target_ballot::TriggerTargetResponse;

use super::*;

fn move_into_showdown(
    duel: &mut Duel<'_, Xoshiro256PlusPlus>,
    attacker: SeatId,
    destination: ZoneId,
    unit: EntityRef,
) {
    let routes = |_: &WorldState, _: MoveRoute| RouteRule::default();
    let mut choice = duel
        .prepare_move(
            MoveCommand {
                actor: attacker,
                destination,
            },
            routes,
        )
        .unwrap();
    let index = choice
        .candidates()
        .iter()
        .position(|route| route.unit == unit)
        .unwrap();
    let MoveCommit::Applied(receipt) = duel
        .commit_move(&mut choice, &[index.try_into().unwrap()], routes)
        .unwrap()
    else {
        panic!("the first physical move must commit");
    };
    duel.capture_moved(receipt).unwrap();
    assert!(duel.open_move_showdown(receipt, false).unwrap());
}

fn resolve_trigger(
    duel: &mut Duel<'_, Xoshiro256PlusPlus>,
    controller: SeatId,
    opposing: SeatId,
    id: ChainId,
    focus: SeatId,
) {
    assert_eq!(
        submit_pass(duel, controller),
        Window::SpellPriority(opposing)
    );
    assert_eq!(submit_pass(duel, opposing), Window::ReadyToResolve(id));
    assert_eq!(
        duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
            .unwrap(),
        ChainProgress::Effect(Progress::Running)
    );
    assert_eq!(
        duel.advance_effect(64).unwrap(),
        ChainProgress::CleaningUp { id, entered: None }
    );
    assert_eq!(
        duel.finish_chain_cleanup(id).unwrap(),
        Window::ShowdownFocus(focus)
    );
    assert!(duel.pending_triggers().is_empty());
}

#[test]
#[ignore = "requires the real V136 card archive at TCG_RIFTBOUND_V136_PACK"]
fn v136_role_receipts_use_only_real_combat_and_each_unit_designation_once() {
    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_V136_PACK").unwrap()).unwrap();
    let mut aligned = PackBytes::with_capacity(bytes.len());
    aligned.extend_from_slice(&bytes);
    let pack = read_pack(&aligned).unwrap();
    let a = SeatId::new(0).unwrap();
    let b = SeatId::new(1).unwrap();
    let might = pack_symbol(pack.body, "stat", "might").unwrap();
    let fixture = include_str!(
        "../../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-ornn.json"
    );

    for (enemy_present, ready) in [(true, true), (true, false), (false, false)] {
        let mut duel = setup_duel(&pack, fixture);
        let zones = duel.zones();
        let site = zones.fields[0];
        let source = place(
            &mut duel,
            "riftbound:dune-drake",
            a,
            zones.owned(a, SeatZone::Base).unwrap(),
        );
        if enemy_present {
            let enemy = place(&mut duel, "riftbound:veteran-poro", b, site);
            duel.fields[0].controller = Some(b);
            if !ready {
                duel.entry
                    .world
                    .set_orientation(enemy.entity, crate::turn::EXHAUSTED)
                    .unwrap();
            }
        }
        let printed = duel.derived_stat(source, might).unwrap();
        move_into_showdown(&mut duel, a, site, source);
        if enemy_present {
            let [capture] = duel.pending_triggers() else {
                panic!("one real attack must capture the Dune Drake ability");
            };
            assert_eq!(capture.event, duel.event_kind("attack").unwrap());
            assert_eq!(capture.origin.source, source);
            duel.begin_trigger_placement().unwrap();
            let id = duel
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
            resolve_trigger(&mut duel, a, b, id, a);
        } else {
            assert!(duel.pending_triggers().is_empty());
        }
        assert_eq!(
            duel.derived_stat(source, might),
            Some(printed + 2 * i32::from(ready))
        );
        assert!(!duel.capture_showdown_role_gains().unwrap());
    }

    let mut duel = setup_duel(&pack, fixture);
    let zones = duel.zones();
    let site = zones.fields[0];
    let attacker = place(
        &mut duel,
        "riftbound:stalwart-poro",
        a,
        zones.owned(a, SeatZone::Base).unwrap(),
    );
    let defender = place(&mut duel, "riftbound:ahri-inquisitive", b, site);
    duel.fields[0].controller = Some(b);
    let printed = duel.derived_stat(attacker, might).unwrap();
    move_into_showdown(&mut duel, a, site, attacker);
    let [capture] = duel.pending_triggers() else {
        panic!("the actual opposing defender must gain exactly one role");
    };
    assert_eq!(capture.event, duel.event_kind("defend").unwrap());
    assert_eq!(capture.origin.source, defender);
    assert_eq!(capture.origin.actor, b);
    duel.begin_trigger_placement().unwrap();
    let Some(PriorityPrompt::TriggerTarget(prompt)) = duel.open_trigger_targets(b, 0).unwrap()
    else {
        panic!("the defense trigger must offer a privately authenticated target");
    };
    assert_eq!(duel.observe(b).unwrap().candidates().unwrap().len(), 1);
    let TriggerTargetSubmission::Finished {
        chain: Some(id),
        window: Window::SpellPriority(seat),
    } = duel
        .submit_trigger_target(
            b,
            TriggerTargetResponse {
                request: prompt.request,
                option: 0,
            },
        )
        .unwrap()
    else {
        panic!("selecting the only opponent at the contested site must announce Ahri");
    };
    assert_eq!(seat, b);
    resolve_trigger(&mut duel, b, a, id, a);
    assert_eq!(
        duel.derived_stat(attacker, might),
        Some((printed - 2).max(1))
    );
    assert!(!duel.capture_showdown_role_gains().unwrap());
}
