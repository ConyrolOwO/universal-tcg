use crate::{
    combat::CombatCatalog,
    duel::trigger_actions::{TriggerTargetPrompt, TriggerTargetSubmission},
    triggers::target_ballot::{TriggerTargetResponse, TriggerTargetStage},
};

use super::*;

fn ambush_archive() -> PackBytes {
    let path = std::env::var_os("TCG_RIFTBOUND_AMBUSH_PACK").unwrap();
    let file = fs::read(path).unwrap();
    let mut bytes = PackBytes::with_capacity(file.len());
    bytes.extend_from_slice(&file);
    bytes
}

fn opponent_options(
    duel: &mut Duel<'_, Xoshiro256PlusPlus>,
    source: EntityRef,
) -> (NonZeroU32, Vec<(u16, ZoneId)>) {
    duel.invalidate_priority_ballot();
    duel.open_priority(normal_route, &[]).unwrap();
    let observer = &duel.entry.observers[1];
    let choices = observer
        .observe_view()
        .candidates
        .unwrap()
        .iter()
        .enumerate()
        .filter_map(|(index, candidate)| {
            let subject = candidate
                .subject
                .and_then(|handle| observer.resolve_handle(duel.world(), handle));
            (candidate.kind == PriorityActionKind::PlayUnit as u16 && subject == Some(source))
                .then_some((index as u16, ZoneId(candidate.aux as u8)))
        })
        .collect();
    assert!(duel.observe(A).unwrap().candidates().is_none());
    (duel.priority_ballot().unwrap().request(), choices)
}

fn open_combat(
    duel: &mut Duel<'_, Xoshiro256PlusPlus>,
    field: ZoneId,
    attack_priority: bool,
) -> EntityRef {
    duel.fields[0].controller = Some(B);
    place(duel, "harnessed-dragon", A, field);
    let defender = place(duel, "veteran-poro", B, field);
    let start = duel
        .rules
        .movement
        .showdown_at(duel.world(), &duel.fields, A, field)
        .unwrap();
    assert!(start.combat);
    duel.open_showdown_members(start, attack_priority).unwrap();
    defender
}

fn ambush(
    duel: &mut Duel<'_, Xoshiro256PlusPlus>,
    source: EntityRef,
    destination: ZoneId,
) -> (ChainId, EntityRef) {
    let (request, choices) = opponent_options(duel, source);
    let option = choices
        .into_iter()
        .find(|&(_, zone)| zone == destination)
        .unwrap()
        .0;
    let response = PriorityResponse { request, option };
    assert!(duel.submit_priority(A, response, normal_route).is_err());
    let PrioritySubmission::Deployment(chain) =
        duel.submit_priority(B, response, normal_route).unwrap()
    else {
        panic!("the signed Ambush must enter immediately")
    };
    assert_eq!(duel.turn.priority().window(), Window::ReadyToResolve(chain));
    let ChainProgress::CleaningUp {
        id,
        entered: Some(entered),
    } = duel.begin_chain_resolution(POLICY).unwrap()
    else {
        panic!("Ambush must complete the live Unit play")
    };
    assert_eq!(
        (
            id,
            entered.object.entity,
            entered.destination,
            entered.orientation
        ),
        (chain, source.entity, destination, EXHAUSTED)
    );
    assert!(
        duel.showdown_ledger
            .as_ref()
            .unwrap()
            .participants()
            .contains(&entered.object)
    );
    (chain, entered.object)
}

#[test]
#[ignore = "requires the signed Ambush cards at TCG_RIFTBOUND_AMBUSH_PACK"]
fn v136_ambush_main_and_off_turn_check_presence_not_field_control() {
    let raw = ambush_archive();
    let pack = read_pack(&raw).unwrap();
    let mut duel = make_duel(&pack);
    let [own, other] = duel.zones().fields;
    duel.fields[0].controller = Some(A);
    duel.fields[1].controller = Some(B);
    place(&mut duel, "veteran-poro", A, other);
    let hand = duel.zones().owned(A, SeatZone::Hand).unwrap();
    let base = duel.zones().owned(A, SeatZone::Base).unwrap();
    let inferna = place(&mut duel, "inferna", A, hand);
    fund(&mut duel, RuneDomain::Fury);
    assert_eq!(destinations(&mut duel, inferna), [base, own, other]);

    for slug in ["inferna", "soulspinner"] {
        let mut duel = make_duel(&pack);
        let [field, other] = duel.zones().fields;
        duel.fields[1].controller = Some(A);
        place(&mut duel, "veteran-poro", A, other);
        let far_friend = place(&mut duel, "veteran-poro", B, other);
        open_combat(&mut duel, field, false);
        let zone = duel.zones().owned(B, SeatZone::Hand).unwrap();
        let unit = place(&mut duel, slug, B, zone);
        duel.resources.set(B, duel.rules.runes.energy(), 5).unwrap();
        let hand_a = duel.zones().owned(A, SeatZone::Hand).unwrap();
        let grand = place(&mut duel, "grand-strategem", A, hand_a);
        fund(&mut duel, RuneDomain::Order);
        let lower = duel
            .cast(SpellChoice {
                actor: A,
                source: grand,
                targets: &[],
                chain_target: None,
            })
            .unwrap();
        assert_eq!(duel.pass(A).unwrap(), Window::SpellPriority(B));
        assert_eq!(
            opponent_options(&mut duel, unit)
                .1
                .iter()
                .map(|&(_, site)| site)
                .collect::<Vec<_>>(),
            [field, other]
        );
        assert_eq!(duel.battlefield_control()[1].controller, Some(A));
        assert!(duel.world().resolve_entity(far_friend).is_some());
        let (chain, entered) = ambush(&mut duel, unit, field);
        assert_eq!(
            duel.finish_chain_cleanup(chain).unwrap(),
            Window::SpellPriority(A)
        );
        assert_eq!(duel.turn.priority().consecutive_passes(), 0);
        assert_eq!(
            duel.turn
                .priority()
                .chain()
                .iter()
                .map(|entry| entry.id)
                .collect::<Vec<_>>(),
            [lower]
        );
        assert_eq!(duel.turn.priority().showdown().unwrap().focus, Some(A));

        let combat = CombatCatalog::from_archive(duel.pack)
            .unwrap()
            .read(duel.world().resolve_entity(entered).unwrap().definition)
            .unwrap();
        if slug == "inferna" {
            assert_eq!(combat.unit(entered, B, B, 0).unwrap().might, 3);
            assert_eq!(combat.unit(entered, B, A, 0).unwrap().might, 1);
        } else {
            assert_eq!(combat.assault, 0);
        }
        duel.pass(A).unwrap();
        assert_eq!(duel.pass(B).unwrap(), Window::ReadyToResolve(lower));
        duel.begin_chain_resolution(POLICY).unwrap();
        assert_eq!(
            duel.advance_effect(32).unwrap(),
            ChainProgress::CleaningUp {
                id: lower,
                entered: None
            }
        );
        assert_eq!(
            duel.finish_chain_cleanup(lower).unwrap(),
            Window::ShowdownFocus(B)
        );
    }
}

#[test]
#[ignore = "requires signed Soulspinner at TCG_RIFTBOUND_AMBUSH_PACK"]
fn v136_ambush_restores_focus_and_attack_priority_after_its_immediate_chain() {
    let raw = ambush_archive();
    let pack = read_pack(&raw).unwrap();
    for attack_priority in [false, true] {
        let mut duel = make_duel(&pack);
        let [field, other] = duel.zones().fields;
        open_combat(&mut duel, field, attack_priority);
        duel.fields[1].controller = Some(B);
        place(&mut duel, "blossoming-dreamroot", B, other);
        let hand = duel.zones().owned(B, SeatZone::Hand).unwrap();
        let source = place(&mut duel, "soulspinner", B, hand);
        duel.resources.set(B, duel.rules.runes.energy(), 3).unwrap();
        let window = |seat| {
            if attack_priority {
                Window::ShowdownPriority(seat)
            } else {
                Window::ShowdownFocus(seat)
            }
        };
        assert_eq!(duel.pass(A).unwrap(), window(B));
        assert_eq!(
            opponent_options(&mut duel, source)
                .1
                .iter()
                .map(|&(_, zone)| zone)
                .collect::<Vec<_>>(),
            [field]
        );
        let (chain, _) = ambush(&mut duel, source, field);
        assert_eq!(duel.finish_chain_cleanup(chain).unwrap(), window(A));
        assert!(duel.turn.priority().chain().is_empty());
        assert_eq!(duel.turn.priority().consecutive_passes(), 0);
    }
}

#[test]
#[ignore = "requires signed Grim Apothecary at TCG_RIFTBOUND_AMBUSH_PACK"]
fn v136_ambush_grim_apothecary_can_choose_itself_or_decline_before_focus_returns() {
    let raw = ambush_archive();
    let pack = read_pack(&raw).unwrap();
    for accept in [true, false] {
        let mut duel = make_duel(&pack);
        let field = duel.zones().fields[0];
        let defender = open_combat(&mut duel, field, false);
        let hand = duel.zones().owned(B, SeatZone::Hand).unwrap();
        let grim = place(&mut duel, "grim-apothecary", B, hand);
        duel.resources.set(B, duel.rules.runes.energy(), 3).unwrap();
        duel.pass(A).unwrap();
        let (_, entered) = ambush(&mut duel, grim, field);
        assert_eq!(duel.pending_triggers()[0].origin.source, entered);
        duel.begin_trigger_placement().unwrap();
        let PriorityPrompt::TriggerTarget(TriggerTargetPrompt {
            request,
            actor: B,
            stage: TriggerTargetStage::Optional,
        }) = duel.open_priority(normal_route, &[]).unwrap()
        else {
            panic!("the Grim return must be optional")
        };
        let chosen = duel
            .submit_trigger_target(
                B,
                TriggerTargetResponse {
                    request,
                    option: u16::from(!accept),
                },
            )
            .unwrap();
        if accept {
            let TriggerTargetSubmission::Choice(PriorityPrompt::TriggerTarget(
                TriggerTargetPrompt {
                    request,
                    actor: B,
                    stage: TriggerTargetStage::Target,
                },
            )) = chosen
            else {
                panic!("accepted ability must request a friendly field Unit")
            };
            let observer = &duel.entry.observers[1];
            let targets = observer
                .observe_view()
                .candidates
                .unwrap()
                .iter()
                .map(|choice| {
                    observer
                        .resolve_handle(duel.world(), choice.subject.unwrap())
                        .unwrap()
                })
                .collect::<Vec<_>>();
            assert_eq!(targets, [defender, entered]);
            let TriggerTargetSubmission::Finished {
                chain: Some(chain),
                window: Window::SpellPriority(B),
            } = duel
                .submit_trigger_target(B, TriggerTargetResponse { request, option: 1 })
                .unwrap()
            else {
                panic!("the paid and announced target should be on the Chain")
            };
            duel.pass(B).unwrap();
            duel.pass(A).unwrap();
            duel.begin_chain_resolution(POLICY).unwrap();
            assert_eq!(
                duel.advance_effect(32).unwrap(),
                ChainProgress::CleaningUp {
                    id: chain,
                    entered: None
                }
            );
            assert_eq!(
                duel.finish_chain_cleanup(chain).unwrap(),
                Window::ShowdownFocus(A)
            );
            assert_eq!(duel.world().locate(entered.entity).unwrap().zone, hand);
        } else {
            assert!(matches!(
                chosen,
                TriggerTargetSubmission::Finished {
                    chain: None,
                    window: Window::ShowdownFocus(A)
                }
            ));
            assert_eq!(duel.world().locate(entered.entity).unwrap().zone, field);
        }
        assert_eq!(duel.world().locate(defender.entity).unwrap().zone, field);
    }
}
