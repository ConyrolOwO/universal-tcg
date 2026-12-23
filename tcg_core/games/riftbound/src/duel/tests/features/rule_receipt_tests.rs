use tcg_core::play::ResourceId;

use crate::{
    resources::RuneDomain,
    triggers::target_ballot::{TriggerTargetResponse, TriggerTargetStage},
};

use super::*;

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();

fn corpus() -> Vec<u8> {
    fs::read(std::env::var_os("TCG_RIFTBOUND_GEAR_RECEIPT_PACK").expect("set the 548+ pack"))
        .unwrap()
}

fn fixture<'p>(pack: &PackView<'p>) -> Duel<'p, Xoshiro256PlusPlus> {
    setup_duel_without_abandoned_hall(
        pack,
        include_str!(
            "../../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-04.json"
        ),
    )
}

fn fund(duel: &mut Duel<'_, Xoshiro256PlusPlus>, player: SeatId) {
    let energy = duel.rules.runes.energy();
    duel.resources.set(player, energy, 20).unwrap();
    for domain in [
        RuneDomain::Body,
        RuneDomain::Calm,
        RuneDomain::Chaos,
        RuneDomain::Fury,
        RuneDomain::Mind,
        RuneDomain::Order,
    ] {
        let power: ResourceId = duel.rules.runes.power(domain);
        duel.resources.set(player, power, 5).unwrap();
    }
}

fn enter_gear(duel: &mut Duel<'_, Xoshiro256PlusPlus>, key: &str) -> EntityRef {
    let zones = duel.zones();
    let card = place(duel, key, A, zones.owned(A, SeatZone::Hand).unwrap());
    fund(duel, A);
    let played = duel
        .deploy(DeploymentChoice {
            actor: A,
            source: card,
            destination: zones.owned(A, SeatZone::Base).unwrap(),
            accelerate: false,
        })
        .unwrap();
    let ChainProgress::CleaningUp {
        id,
        entered: Some(entered),
    } = duel
        .begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
        .unwrap()
    else {
        panic!("the Gear enters with no response window");
    };
    assert_eq!(id, played);
    assert_eq!(duel.finish_chain_cleanup(id).unwrap(), Window::Main(A));
    entered.object
}

fn begin_effect(duel: &mut Duel<'_, Xoshiro256PlusPlus>, actor: SeatId, id: ChainId) {
    let opponent = SeatId::new(actor.index() ^ 1).unwrap();
    assert_eq!(submit_pass(duel, actor), Window::SpellPriority(opponent));
    assert_eq!(submit_pass(duel, opponent), Window::ReadyToResolve(id));
    assert_eq!(
        duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
            .unwrap(),
        ChainProgress::Effect(Progress::Running)
    );
}

fn complete_effect(duel: &mut Duel<'_, Xoshiro256PlusPlus>, id: ChainId) -> Window {
    advance_to_cleanup(duel, id);
    duel.finish_chain_cleanup(id).unwrap()
}

fn advance_to_cleanup(duel: &mut Duel<'_, Xoshiro256PlusPlus>, id: ChainId) {
    assert_eq!(
        duel.advance_effect(96).unwrap(),
        ChainProgress::CleaningUp { id, entered: None }
    );
}

fn finish_captured(duel: &mut Duel<'_, Xoshiro256PlusPlus>, actor: SeatId) -> Window {
    duel.begin_trigger_placement().unwrap();
    let id = duel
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
    assert_eq!(
        duel.finish_trigger_placement().unwrap(),
        Window::SpellPriority(actor)
    );
    begin_effect(duel, actor, id);
    complete_effect(duel, id)
}

#[test]
#[ignore = "requires the signed 548+ V136 pack at TCG_RIFTBOUND_GEAR_RECEIPT_PACK"]
fn v136_frigid_jewel_observes_turn_draw_and_one_later_physical_draw() {
    let bytes = corpus();
    let pack = read_pack(&bytes).unwrap();
    let might = pack_symbol(pack.body, "stat", "might").unwrap();
    for mode in ["batch", "selected", "declined"] {
        let mut duel = setup_duel_without_abandoned_hall(
            &pack,
            include_str!(
                "../../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-ornn.json"
            ),
        );
        let zones = duel.zones();
        let home = zones.owned(A, SeatZone::Base).unwrap();
        let hand = zones.owned(A, SeatZone::Hand).unwrap();
        let deck = zones.owned(A, SeatZone::Deck).unwrap();
        let unit = place(&mut duel, "riftbound:watchful-sentry", A, home);
        let enemy = place(
            &mut duel,
            "riftbound:watchful-sentry",
            B,
            zones.owned(B, SeatZone::Base).unwrap(),
        );
        let printed = duel.derived_stat(unit, might).unwrap();
        let gear = enter_gear(&mut duel, "riftbound:frigid-jewel");
        assert!(duel.pending_triggers().is_empty());
        let key = if mode == "batch" {
            "riftbound:premonition"
        } else {
            "riftbound:lightning-rush"
        };
        let source = place(&mut duel, key, A, hand);
        let deck_unit = place(&mut duel, "riftbound:watchful-sentry", A, deck);
        duel.entry
            .world
            .move_entity(
                deck_unit.entity,
                Location {
                    zone: deck,
                    slot: 0,
                },
                IncarnationChange::Preserve,
            )
            .unwrap();
        let PrioritySubmission::Spell(id) = choose_visible_spell(&mut duel, A, source) else {
            panic!("the real spell is untargeted");
        };
        begin_effect(&mut duel, A, id);
        if mode != "batch" {
            assert!(matches!(
                duel.advance_effect(96).unwrap(),
                ChainProgress::Effect(Progress::NeedChoice(_))
            ));
            let request = duel.observe(A).unwrap().deck_inspection_request().unwrap();
            assert!(duel.observe(B).unwrap().deck_inspection_request().is_none());
            duel.submit_deck_inspection(
                A,
                DeckInspectionResponse {
                    request,
                    options: if mode == "selected" { &[0] } else { &[] },
                },
            )
            .unwrap();
        }
        advance_to_cleanup(&mut duel, id);
        assert_eq!(
            duel.deck_actions().last().unwrap().count,
            match mode {
                "batch" => 3,
                "selected" => 1,
                _ => 0,
            }
        );
        if mode == "declined" {
            assert_eq!(duel.finish_chain_cleanup(id).unwrap(), Window::Main(A));
            assert!(duel.pending_triggers().is_empty());
            assert_eq!(duel.derived_stat(unit, might), Some(printed));
            continue;
        }
        let [capture] = duel.pending_triggers() else {
            panic!("only the second actual draw can capture Jewel");
        };
        assert_eq!(capture.donor, gear);
        assert_eq!(capture.chooser, A);
        duel.begin_trigger_placement().unwrap();
        let routes = |_: &WorldState, _: MoveRoute| RouteRule::default();
        let PriorityPrompt::TriggerTarget(TriggerTargetPrompt {
            request,
            actor: A,
            stage: TriggerTargetStage::Target,
        }) = duel.open_priority(routes, &[]).unwrap()
        else {
            panic!("Jewel's mandatory friendly target should have an authenticated prompt");
        };
        let [option] = duel.observe(A).unwrap().candidates().unwrap() else {
            panic!("only the friendly Board Unit qualifies");
        };
        assert_eq!(
            duel.entry.observers[0].resolve_handle(&duel.entry.world, option.subject.unwrap()),
            Some(unit)
        );
        assert!(duel.observe(B).unwrap().candidates().is_none());
        assert_ne!(unit, enemy);
        let TriggerTargetSubmission::Finished {
            chain: Some(jewel), ..
        } = duel
            .submit_trigger_target(A, TriggerTargetResponse { request, option: 0 })
            .unwrap()
        else {
            panic!("authorized target creates one chain entry");
        };
        begin_effect(&mut duel, A, jewel);
        assert_eq!(complete_effect(&mut duel, jewel), Window::Main(A));
        assert_eq!(duel.derived_stat(unit, might), Some(printed + 2));

        fund(&mut duel, A);
        let later = place(&mut duel, "riftbound:premonition", A, hand);
        let PrioritySubmission::Spell(later) = choose_visible_spell(&mut duel, A, later) else {
            panic!("a third or later draw can still resolve");
        };
        begin_effect(&mut duel, A, later);
        assert_eq!(complete_effect(&mut duel, later), Window::Main(A));
        assert!(duel.pending_triggers().is_empty());
        duel.begin_ending(A).unwrap();
        duel.finish_ending().unwrap();
        assert_eq!(duel.derived_stat(unit, might), Some(printed));
    }
}

#[test]
#[ignore = "requires the signed 548+ V136 pack at TCG_RIFTBOUND_GEAR_RECEIPT_PACK"]
fn v136_sumpworks_map_captures_once_per_legitimate_opposing_hold() {
    let bytes = corpus();
    let pack = read_pack(&bytes).unwrap();
    let policy = ScorePolicy {
        threshold: NonZeroU32::new(8).unwrap(),
        battlefield_prevented: false,
        point_gain_prevented: false,
        replace_point_with_draw: None,
    };
    for converted in [false, true] {
        let mut duel = fixture(&pack);
        let zones = duel.zones();
        let site = zones.fields[0];
        let map = enter_gear(&mut duel, "riftbound:sumpworks-map");
        place(&mut duel, "riftbound:watchful-sentry", B, site);
        duel.fields[0].controller = Some(B);
        duel.sync_site_controllers();
        duel.begin_ending(A).unwrap();
        duel.finish_ending().unwrap();
        duel.awaken(false).unwrap();
        duel.capture_beginning().unwrap();
        assert!(duel.pending_triggers().is_empty());
        let score = BattlefieldScore {
            actor: B,
            site,
            kind: UnitScoringKind::Hold,
        };
        let policy = ScorePolicy {
            replace_point_with_draw: converted.then_some(duel.entry.battlefields[0].card),
            ..policy
        };
        assert!(matches!(
            duel.score(score, policy).unwrap(),
            BattlefieldOutcome::Scored { .. }
        ));
        assert_eq!(
            duel.score(score, policy).unwrap(),
            BattlefieldOutcome::AlreadyScored
        );
        let [capture] = duel.pending_triggers() else {
            panic!("one opponent event per scored site irrespective of the final award");
        };
        assert_eq!(capture.donor, map);
        assert_eq!(capture.chooser, A);
        let hand = zones.owned(A, SeatZone::Hand).unwrap();
        let before = duel.world().members(hand).unwrap().len();
        if converted {
            assert_eq!(duel.deck_actions().last().unwrap().player, B);
            assert_eq!(duel.deck_actions().last().unwrap().count, 1);
        } else {
            assert!(duel.deck_actions().is_empty());
        }
        finish_captured(&mut duel, A);
        assert_eq!(duel.world().members(hand).unwrap().len(), before + 1);
        assert!(duel.pending_triggers().is_empty());
    }
}

#[test]
#[ignore = "requires the signed V136 Hunt unit at TCG_RIFTBOUND_GEAR_RECEIPT_PACK"]
fn v136_hunt_gains_captured_experience_after_priority() {
    let bytes = corpus();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = fixture(&pack);
    let site = duel.zones().fields[0];
    let home = duel.zones().owned(B, SeatZone::Base).unwrap();
    let hunter = place(&mut duel, "riftbound:master-yi-tempered", B, site);
    duel.fields[0].controller = Some(B);
    duel.sync_site_controllers();
    duel.begin_ending(A).unwrap();
    duel.finish_ending().unwrap();
    duel.awaken(false).unwrap();
    duel.capture_beginning().unwrap();
    let score = BattlefieldScore {
        actor: B,
        site,
        kind: UnitScoringKind::Hold,
    };
    let policy = session::score_policy(&duel);
    duel.score(score, policy).unwrap();

    let [capture] = duel.pending_triggers() else {
        panic!("one Hunt for the scoring unit");
    };
    assert_eq!(capture.donor, hunter);
    assert_eq!(capture.hunt().unwrap().quantity, 2);
    let resource = ResourceId(
        pack_symbol(pack.body, "resource", "experience")
            .unwrap()
            .try_into()
            .unwrap(),
    );
    assert_eq!(duel.resources.amount(B, resource), Some(0));
    duel.begin_trigger_placement().unwrap();
    let id = duel
        .place_trigger(
            B,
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
        Window::SpellPriority(B)
    );

    crate::combat_apply::move_to(
        &mut duel.entry.world,
        hunter,
        home,
        IncarnationChange::Advance,
    )
    .unwrap();
    assert_eq!(duel.pass(B).unwrap(), Window::SpellPriority(A));
    assert_eq!(duel.pass(A).unwrap(), Window::ReadyToResolve(id));
    assert_eq!(duel.resources.amount(B, resource), Some(0));
    assert_eq!(
        duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
            .unwrap(),
        ChainProgress::CleaningUp { id, entered: None }
    );
    assert_eq!(duel.resources.amount(B, resource), Some(2));
    assert_eq!(duel.finish_chain_cleanup(id).unwrap(), Window::BetweenTurns);
}

#[test]
#[ignore = "requires the signed 548+ V136 pack at TCG_RIFTBOUND_GEAR_RECEIPT_PACK"]
fn v136_treasure_trove_exit_keeps_the_original_controller_receipt() {
    let bytes = corpus();
    let pack = read_pack(&bytes).unwrap();
    for returned in [false, true] {
        let mut duel = fixture(&pack);
        let zones = duel.zones();
        let home = zones.owned(A, SeatZone::Base).unwrap();
        let hand = zones.owned(A, SeatZone::Hand).unwrap();
        let runes = zones.owned(A, SeatZone::Runes).unwrap();
        let gear = if returned {
            let gear = place(&mut duel, "riftbound:treasure-trove", B, home);
            duel.entry.world.set_controller(gear.entity, A).unwrap();
            gear
        } else {
            enter_gear(&mut duel, "riftbound:treasure-trove")
        };
        fund(&mut duel, A);
        let key = if returned {
            "riftbound:factory-recall"
        } else {
            "riftbound:detonate"
        };
        let spell = place(&mut duel, key, A, hand);
        let id = duel
            .cast(SpellChoice {
                actor: A,
                source: spell,
                targets: &[vec![gear]],
                chain_target: None,
            })
            .unwrap();
        begin_effect(&mut duel, A, id);
        advance_to_cleanup(&mut duel, id);
        let [capture] = duel.pending_triggers() else {
            panic!("return or destroy captures one departure trigger");
        };
        assert_eq!(capture.donor, gear);
        assert_eq!(capture.chooser, A);
        assert_eq!(capture.origin.actor, A);
        assert!(duel.world().resolve_entity(gear).is_none());
        let destination = if returned {
            zones.owned(B, SeatZone::Hand).unwrap()
        } else {
            zones.owned(A, SeatZone::Trash).unwrap()
        };
        assert_eq!(duel.world().locate(gear.entity).unwrap().zone, destination);
        let hand_before = duel.world().members(hand).unwrap().len();
        let runes_before = duel.world().members(runes).unwrap().len();
        finish_captured(&mut duel, A);
        assert_eq!(duel.world().members(hand).unwrap().len(), hand_before + 1);
        let row = duel.world().members(runes).unwrap();
        assert_eq!(row.len(), runes_before + 1);
        assert_eq!(
            duel.world().entity(row[runes_before]).unwrap().orientation,
            crate::turn::EXHAUSTED
        );
        assert!(duel.pending_triggers().is_empty());
    }
}
