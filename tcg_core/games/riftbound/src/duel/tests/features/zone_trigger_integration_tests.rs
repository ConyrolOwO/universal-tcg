use crate::{
    resources::RuneDomain,
    triggers::{
        target_ballot::TriggerTargetResponse,
        zone_ballot::{CHOOSE_LOCAL_TARGET, CHOOSE_ZONE, deflect::TARGET_TAX_PAYABLE},
    },
};

use super::*;

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const CARD: &str = "riftbound:bedeviling-stranger";

fn priority_routes(_: &WorldState, _: MoveRoute) -> RouteRule {
    RouteRule::default()
}

fn ask(duel: &mut Duel<'_, Xoshiro256PlusPlus>, step: ZoneTriggerStep) -> ZoneTriggerPrompt {
    let PriorityPrompt::TriggerZone(prompt) = duel.open_priority(priority_routes, &[]).unwrap()
    else {
        panic!("the ordinary Duel dispatcher should expose {step:?}");
    };
    assert_eq!((prompt.actor, prompt.step), (A, step));
    assert_eq!(duel.observe(A).unwrap().zone_trigger(), Some(prompt));
    assert!(duel.observe(B).unwrap().zone_trigger().is_none());
    assert!(duel.observe(B).unwrap().candidates().is_none());
    prompt
}

fn response(prompt: ZoneTriggerPrompt, option: u16) -> TriggerTargetResponse {
    TriggerTargetResponse {
        request: prompt.request,
        option,
    }
}

#[test]
#[ignore = "requires signed V136 Bedeviling Stranger at TCG_RIFTBOUND_ZONE_TRIGGER_PACK"]
fn v136_duel_bedeviling_declares_then_pays_then_resolves() {
    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_ZONE_TRIGGER_PACK").unwrap()).unwrap();
    let pack = read_pack(&bytes).unwrap();
    for (afford, pays, crowd, return_unit) in [
        (true, true, true, true),
        (true, true, true, false),
        (true, false, true, false),
        (false, false, true, false),
        (true, true, false, false),
    ] {
        let mut duel = setup_duel(
            &pack,
            include_str!(
                "../../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-04.json"
            ),
        );
        let zones = duel.zones();
        let [site, other] = zones.fields;
        let hand = zones.owned(A, SeatZone::Hand).unwrap();
        let a_base = zones.owned(A, SeatZone::Base).unwrap();
        let b_hand = zones.owned(B, SeatZone::Hand).unwrap();
        let a_runes = zones.owned(A, SeatZone::Runes).unwrap();
        let a_rune_deck = zones.owned(A, SeatZone::RuneDeck).unwrap();
        let source = place(&mut duel, CARD, A, hand);
        let taxed = place(&mut duel, "riftbound:navori-scout", B, site);
        for _ in 0..if crowd { 3 } else { 1 } {
            place(&mut duel, "riftbound:watchful-sentry", A, site);
        }
        place(&mut duel, "riftbound:watchful-sentry", B, other);
        let energy = duel.rules.runes.energy();
        let chaos = duel.rules.runes.power(RuneDomain::Chaos);
        let calm = duel.rules.runes.power(RuneDomain::Calm);
        duel.resources.set(A, energy, 12).unwrap();
        duel.resources.set(A, chaos, 5).unwrap();
        let deployed = duel
            .deploy(DeploymentChoice {
                actor: A,
                source,
                destination: a_base,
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
            panic!("the ordinary Unit must enter before declaring its effect");
        };
        assert_eq!(id, deployed);
        assert_eq!(entered.destination, a_base);
        assert_eq!(duel.pending_triggers().len(), 1);
        let first_slot = duel.world().members(a_rune_deck).unwrap().len() as u16;
        for (shelf, rune) in (first_slot..).zip(duel.world().members(a_runes).unwrap().to_vec()) {
            duel.entry
                .world
                .move_entity(
                    rune,
                    Location {
                        zone: a_rune_deck,
                        slot: shelf,
                    },
                    IncarnationChange::Advance,
                )
                .unwrap();
        }
        duel.resources.set(A, chaos, 0).unwrap();
        duel.resources.set(A, calm, u32::from(afford)).unwrap();
        duel.begin_trigger_placement().unwrap();

        let field = ask(&mut duel, ZoneTriggerStep::Field);
        let view = duel.observe(A).unwrap();
        let options = view.candidates().unwrap();
        assert_eq!(
            options
                .iter()
                .map(|choice| (choice.kind, choice.aux))
                .collect::<Vec<_>>(),
            [
                (CHOOSE_ZONE, u16::from(site.0)),
                (CHOOSE_ZONE, u16::from(other.0))
            ]
        );
        assert!(
            duel.observe(B)
                .unwrap()
                .declared_chain_fields()
                .next()
                .is_none()
        );
        assert!(duel.submit_zone_trigger(B, response(field, 0)).is_err());
        assert!(duel.submit_zone_trigger(A, response(field, 2)).is_err());
        let TriggerTargetSubmission::Choice(PriorityPrompt::TriggerZone(unit)) =
            duel.submit_zone_trigger(A, response(field, 0)).unwrap()
        else {
            panic!("a selected field must produce a fresh Unit ballot");
        };
        assert_eq!(unit, ask(&mut duel, ZoneTriggerStep::Unit));
        assert!(unit.request > field.request);
        assert!(duel.submit_zone_trigger(A, response(field, 0)).is_err());
        let current = duel.observe(A).unwrap();
        let [target] = current.candidates().unwrap() else {
            panic!("only the Navori Scout is eligible");
        };
        assert_eq!(
            (target.kind, target.aux, target.cost_ref, target.flags),
            (
                CHOOSE_LOCAL_TARGET,
                u16::from(site.0),
                1,
                if afford { TARGET_TAX_PAYABLE } else { 0 }
            )
        );
        assert_eq!(
            duel.entry.observers[0].resolve_handle(duel.world(), target.subject.unwrap()),
            Some(taxed)
        );
        let decision = duel.submit_zone_trigger(A, response(unit, 0)).unwrap();
        let declaration = if afford {
            let TriggerTargetSubmission::Choice(PriorityPrompt::TriggerZone(fee)) = decision else {
                panic!("affordable tax must ask before publishing targets");
            };
            assert_eq!(fee, ask(&mut duel, ZoneTriggerStep::Deflect));
            assert!(
                duel.observe(B)
                    .unwrap()
                    .declared_chain_fields()
                    .next()
                    .is_none()
            );
            assert_eq!(duel.resources.amount(A, calm), Some(1));
            assert!(duel.submit_zone_trigger(B, response(fee, 0)).is_err());
            duel.submit_zone_trigger(A, response(fee, u16::from(!pays)))
                .unwrap()
        } else {
            decision
        };
        if !pays {
            assert_eq!(
                declaration,
                TriggerTargetSubmission::Finished {
                    chain: None,
                    window: Window::Main(A)
                }
            );
            assert_eq!(duel.resources.amount(A, calm), Some(u32::from(afford)));
            assert!(
                duel.observe(B)
                    .unwrap()
                    .declared_chain_fields()
                    .next()
                    .is_none()
            );
            continue;
        }
        let TriggerTargetSubmission::Finished {
            chain: Some(item),
            window: Window::SpellPriority(A),
        } = declaration
        else {
            panic!("the paid declaration publishes exactly one item");
        };
        assert_eq!(duel.resources.amount(A, calm), Some(0));
        duel.rebuild_observers(None).unwrap();
        for seat in [A, B] {
            let chain = duel.observe(seat).unwrap().public_chain_items();
            let projected = chain.last().unwrap();
            assert_eq!(projected.chain_id, item);
            assert_eq!(projected.target_zone, Some(site));
            assert_eq!(
                projected.target_handles,
                [super::public_projection_tests::handle(&duel, seat, taxed)]
            );
            assert_eq!(
                duel.observe(seat)
                    .unwrap()
                    .declared_chain_fields()
                    .collect::<Vec<_>>(),
                [(item, site)]
            );
        }
        let view = duel.turn.priority().chain().last().unwrap();
        assert_eq!(
            view.payload.finalized(item, A).unwrap().declared_objects,
            [taxed]
        );
        submit_pass(&mut duel, A);
        assert_eq!(submit_pass(&mut duel, B), Window::ReadyToResolve(item));
        duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
            .unwrap();
        let progress = duel.advance_effect(96).unwrap();
        if crowd {
            assert!(matches!(
                progress,
                ChainProgress::Effect(Progress::NeedChoice(_))
            ));
            let followup = ask(&mut duel, ZoneTriggerStep::Return);
            assert!(duel.submit_zone_return(B, response(followup, 0)).is_err());
            assert!(duel.submit_zone_return(A, response(unit, 0)).is_err());
            duel.submit_zone_return(A, response(followup, u16::from(!return_unit)))
                .unwrap();
            assert!(duel.submit_zone_return(A, response(followup, 0)).is_err());
            assert_eq!(
                duel.advance_effect(96).unwrap(),
                ChainProgress::CleaningUp {
                    id: item,
                    entered: None
                }
            );
        } else {
            assert_eq!(
                progress,
                ChainProgress::CleaningUp {
                    id: item,
                    entered: None
                }
            );
            assert!(duel.observe(A).unwrap().zone_trigger().is_none());
        }
        assert_eq!(duel.finish_chain_cleanup(item).unwrap(), Window::Main(A));
        assert_eq!(
            duel.world().locate(taxed.entity).unwrap().zone,
            if return_unit { b_hand } else { site }
        );
    }
}

#[test]
#[ignore = "requires signed V136 Bedeviling Stranger at TCG_RIFTBOUND_ZONE_TRIGGER_PACK"]
fn v136_duel_bedeviling_reveal_locks_its_site_and_invalidates_a_departed_source() {
    use crate::ballots::REVEALED_UNIT;

    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_ZONE_TRIGGER_PACK").unwrap()).unwrap();
    let pack = read_pack(&bytes).unwrap();
    for withdrawn in [false, true] {
        let mut duel = setup_duel_without_abandoned_hall(
            &pack,
            include_str!(
                "../../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-ornn.json"
            ),
        );
        let zones = duel.zones();
        let [site, other] = zones.fields;
        let hand = zones.owned(A, SeatZone::Hand).unwrap();
        let b_hand = zones.owned(B, SeatZone::Hand).unwrap();
        for _ in 0..3 {
            place(&mut duel, "riftbound:watchful-sentry", A, site);
        }
        let enemy = place(&mut duel, "riftbound:watchful-sentry", B, site);
        place(&mut duel, "riftbound:watchful-sentry", B, other);
        duel.fields[0].controller = Some(A);
        duel.fields[1].controller = Some(B);
        duel.sync_site_controllers();
        let stranger = place(&mut duel, CARD, A, hand);
        duel.resources
            .set(A, duel.rules.runes.power(RuneDomain::Chaos), 1)
            .unwrap();
        duel.hide(crate::hidden::HideChoice {
            actor: A,
            source: stranger,
            site,
        })
        .unwrap();
        assert!(duel.discover_revealed_units(A).is_empty());
        for ending in [A, B] {
            duel.begin_ending(ending).unwrap();
            duel.finish_ending().unwrap();
            duel.awaken(false).unwrap();
            duel.finish_beginning().unwrap();
            duel.channel(duel.turn.base_channel_limit(), 0).unwrap();
            duel.draw_for_turn().unwrap();
            duel.finish_draw().unwrap();
        }
        let PriorityPrompt::Choice { request, actor: A } =
            duel.open_priority(priority_routes, &[]).unwrap()
        else {
            panic!("a new global turn permits the hidden card");
        };
        let choice = duel
            .observe(A)
            .unwrap()
            .candidates()
            .unwrap()
            .iter()
            .position(|choice| {
                choice.kind == PriorityActionKind::PlayUnit as u16 && choice.flags == REVEALED_UNIT
            })
            .unwrap();
        let result = duel
            .submit_priority(
                A,
                PriorityResponse {
                    request,
                    option: choice as u16,
                },
                priority_routes,
            )
            .unwrap();
        let PrioritySubmission::RevealUnit(revealed) = result else {
            panic!("expected a Reveal");
        };
        assert_eq!(revealed.source.entity, stranger.entity);
        let ChainProgress::CleaningUp {
            entered: Some(entry),
            ..
        } = duel
            .begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
            .unwrap()
        else {
            panic!("the unit enters before its queued trigger");
        };
        assert_eq!(entry.destination, site);
        let physical_source = entry.object;
        duel.begin_trigger_placement().unwrap();
        let field = ask(&mut duel, ZoneTriggerStep::Field);
        let view = duel.observe(A).unwrap();
        let [bound] = view.candidates().unwrap() else {
            panic!("Hidden offers an explicit singleton");
        };
        assert_eq!(bound.aux, u16::from(site.0));
        assert!(duel.submit_zone_trigger(A, response(field, 1)).is_err());
        let TriggerTargetSubmission::Choice(PriorityPrompt::TriggerZone(unit)) =
            duel.submit_zone_trigger(A, response(field, 0)).unwrap()
        else {
            panic!("the bound site yields a unit");
        };
        let TriggerTargetSubmission::Finished {
            chain: Some(trigger),
            window: Window::SpellPriority(A),
        } = duel.submit_zone_trigger(A, response(unit, 0)).unwrap()
        else {
            panic!("the archived ordinary target has no tax");
        };

        if withdrawn {
            let retreat = place(&mut duel, "riftbound:retreat", A, hand);
            duel.resources.set(A, duel.rules.runes.energy(), 3).unwrap();
            let upper = duel
                .cast(SpellChoice {
                    actor: A,
                    source: retreat,
                    targets: &[vec![physical_source]],
                    chain_target: None,
                })
                .unwrap();
            submit_pass(&mut duel, A);
            assert_eq!(submit_pass(&mut duel, B), Window::ReadyToResolve(upper));
            duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
                .unwrap();
            assert_eq!(
                duel.advance_effect(96).unwrap(),
                ChainProgress::CleaningUp {
                    id: upper,
                    entered: None
                }
            );
            assert_eq!(
                duel.finish_chain_cleanup(upper).unwrap(),
                Window::SpellPriority(A)
            );
            assert!(!duel.is_live(physical_source));
            assert_eq!(duel.world().members(site).unwrap().len(), 4);
        }
        submit_pass(&mut duel, A);
        assert_eq!(submit_pass(&mut duel, B), Window::ReadyToResolve(trigger));
        let started = duel
            .begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
            .unwrap();
        let progress = match started {
            ChainProgress::Effect(Progress::Running) => duel.advance_effect(96).unwrap(),
            progress => progress,
        };
        if withdrawn {
            assert_eq!(
                progress,
                ChainProgress::CleaningUp {
                    id: trigger,
                    entered: None
                }
            );
            assert!(duel.observe(A).unwrap().zone_trigger().is_none());
        } else {
            assert!(matches!(
                progress,
                ChainProgress::Effect(Progress::NeedChoice(_))
            ));
            let pending = ask(&mut duel, ZoneTriggerStep::Return);
            let progress = duel.submit_zone_return(A, response(pending, 0)).unwrap();
            if matches!(progress, ChainProgress::Effect(Progress::Running)) {
                assert_eq!(
                    duel.advance_effect(96).unwrap(),
                    ChainProgress::CleaningUp {
                        id: trigger,
                        entered: None
                    }
                );
            } else {
                assert_eq!(
                    progress,
                    ChainProgress::CleaningUp {
                        id: trigger,
                        entered: None
                    }
                );
            }
        }
        assert_eq!(duel.finish_chain_cleanup(trigger).unwrap(), Window::Main(A));
        assert_eq!(
            duel.world().locate(enemy.entity).unwrap().zone,
            if withdrawn { site } else { b_hand }
        );
    }
}
