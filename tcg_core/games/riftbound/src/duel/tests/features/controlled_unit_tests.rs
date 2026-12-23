use crate::{duel::controlled_unit_choice::SELECT_CONTROLLED_UNIT, resources::RuneDomain};

use super::*;

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();

fn routes(_: &WorldState, _: MoveRoute) -> RouteRule {
    RouteRule::default()
}

fn checked_choice(
    duel: &mut Duel<'_, Xoshiro256PlusPlus>,
    seat: SeatId,
    entity: EntityRef,
    expected: usize,
) -> PriorityResponse {
    let PriorityPrompt::ControlledUnit { request, actor } =
        duel.open_priority(routes, &[]).unwrap()
    else {
        panic!("the resolving spell presents one controller's authorized choice");
    };
    assert_eq!(actor, seat);
    assert_eq!(
        duel.observe(seat).unwrap().controlled_unit_request(),
        Some(request)
    );
    let rival = SeatId::new(seat.index() ^ 1).unwrap();
    assert!(
        duel.observe(rival)
            .unwrap()
            .controlled_unit_request()
            .is_none()
    );
    assert!(duel.observe(rival).unwrap().candidates().is_none());
    let view = duel.observe(seat).unwrap();
    let options = view.candidates().unwrap();
    assert_eq!(options.len(), expected);
    assert!(
        options
            .iter()
            .all(|option| option.kind == SELECT_CONTROLLED_UNIT && option.cost_ref == 0)
    );
    let cache = &duel.entry.observers[usize::from(seat.index())];
    let option = options
        .iter()
        .position(|option| {
            cache.resolve_handle(duel.world(), option.subject.unwrap()) == Some(entity)
        })
        .unwrap();
    PriorityResponse {
        request,
        option: u16::try_from(option).unwrap(),
    }
}

#[test]
#[ignore = "requires the signed V136 Cull the Weak slot at TCG_RIFTBOUND_CULL_PACK"]
fn v136_cull_resolves_each_controllers_real_untargeted_kill_in_turn_order() {
    let path = std::env::var_os("TCG_RIFTBOUND_CULL_PACK").unwrap();
    let bytes = fs::read(path).unwrap();
    let pack = read_pack(&bytes).unwrap();
    for branch in ["ordinary", "no-first-unit", "replacement"] {
        let mut duel = setup_duel(
            &pack,
            include_str!(
                "../../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-04.json"
            ),
        );
        let zones = duel.zones();
        let hand = zones.owned(A, SeatZone::Hand).unwrap();
        let base = zones.owned(A, SeatZone::Base).unwrap();
        let a_trash = zones.owned(A, SeatZone::Trash).unwrap();
        let b_base = zones.owned(B, SeatZone::Base).unwrap();
        let b_trash = zones.owned(B, SeatZone::Trash).unwrap();
        let own = (branch != "no-first-unit")
            .then(|| place(&mut duel, "riftbound:veteran-poro", A, base));
        let enemy = place(&mut duel, "riftbound:navori-scout", B, zones.fields[0]);
        let scout = place(&mut duel, "riftbound:soaring-scout", B, b_base);
        let spell = place(&mut duel, "riftbound:cull-the-weak", A, hand);
        duel.resources
            .set(A, duel.rules.runes.energy(), 13)
            .unwrap();
        duel.resources
            .set(A, duel.rules.runes.power(RuneDomain::Order), 2)
            .unwrap();
        let protector = if branch == "replacement" {
            let gear = place(&mut duel, "riftbound:zhonya-s-hourglass", A, hand);
            duel.resources
                .set(A, duel.rules.runes.power(RuneDomain::Calm), 4)
                .unwrap();
            let announced = duel
                .deploy(DeploymentChoice {
                    actor: A,
                    source: gear,
                    destination: base,
                    accelerate: false,
                })
                .unwrap();
            let ChainProgress::CleaningUp {
                id,
                entered: Some(entry),
            } = duel
                .begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
                .unwrap()
            else {
                panic!("protective Gear enters before the spell");
            };
            assert_eq!(id, announced);
            assert_eq!(duel.finish_chain_cleanup(id).unwrap(), Window::Main(A));
            Some(entry.object)
        } else {
            None
        };
        let PrioritySubmission::Spell(id) = choose_visible_spell(&mut duel, A, spell) else {
            panic!("the spell has no announcement targets");
        };
        assert!(
            duel.turn
                .priority()
                .chain()
                .last()
                .unwrap()
                .payload
                .finalized(id, A)
                .unwrap()
                .declared_objects
                .is_empty()
        );
        submit_pass(&mut duel, A);
        assert_eq!(submit_pass(&mut duel, B), Window::ReadyToResolve(id));
        duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
            .unwrap();
        let ChainProgress::Effect(Progress::NeedChoice(vm)) = duel.advance_effect(96).unwrap()
        else {
            panic!("at least one player can choose a Unit");
        };
        if let Some(own) = own {
            let first = checked_choice(&mut duel, A, own, 1);
            assert!(duel.submit_controlled_unit(B, first).is_err());
            assert!(
                duel.resume_effect(vm.ticket, A, &ChoiceAnswer::Entities(vec![own]))
                    .is_err()
            );
            duel.submit_controlled_unit(A, first).unwrap();
            assert!(duel.submit_controlled_unit(A, first).is_err());
            let ChainProgress::Effect(Progress::NeedChoice(_)) = duel.advance_effect(96).unwrap()
            else {
                panic!("the first real death precedes the opponent's choice");
            };
            if let Some(gear) = protector {
                assert_eq!(duel.world().locate(own.entity).unwrap().zone, base);
                assert_eq!(
                    duel.world().resolve_entity(own).unwrap().orientation,
                    crate::turn::EXHAUSTED
                );
                assert_eq!(duel.world().locate(gear.entity).unwrap().zone, a_trash);
            } else {
                assert_eq!(duel.world().locate(own.entity).unwrap().zone, a_trash);
            }
        } else {
            assert_eq!(vm.request.player, B);
        }
        let victim = if branch == "ordinary" { enemy } else { scout };
        let spared = if victim == enemy { scout } else { enemy };
        let response = checked_choice(&mut duel, B, victim, 2);
        assert!(
            duel.submit_controlled_unit(
                B,
                PriorityResponse {
                    option: 2,
                    ..response
                }
            )
            .is_err()
        );
        let pools = duel.resources.clone();
        duel.submit_controlled_unit(B, response).unwrap();
        assert_eq!(
            duel.advance_effect(96).unwrap(),
            ChainProgress::CleaningUp { id, entered: None }
        );
        assert!(duel.observe(B).unwrap().controlled_unit_request().is_none());
        assert_eq!(duel.world().locate(victim.entity).unwrap().zone, b_trash);
        assert!(duel.is_live(spared));
        assert_eq!(duel.resources, pools);
        if victim == enemy {
            assert_eq!(duel.finish_chain_cleanup(id).unwrap(), Window::Main(A));
        } else {
            // Abandoned Hall can observe the completed spell, but the caster
            // has no legal unit there. Cleanup must keep the Scout's Deathknell.
            let blocked = duel.finish_chain_cleanup(id).unwrap_err();
            assert!(matches!(
                blocked.downcast_ref::<MatchError>(),
                Some(MatchError::PendingTriggers)
            ));
            let [death] = duel.pending_triggers() else {
                panic!("only Soaring Scout's Deathknell may proceed after cleanup");
            };
            assert_eq!((death.donor, death.chooser), (scout, B));
            let runes = zones.owned(B, SeatZone::Runes).unwrap();
            let before = duel.world().members(runes).unwrap().len();
            duel.begin_trigger_placement().unwrap();
            let child = duel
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
            submit_pass(&mut duel, B);
            assert_eq!(submit_pass(&mut duel, A), Window::ReadyToResolve(child));
            duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
                .unwrap();
            assert_eq!(
                duel.advance_effect(96).unwrap(),
                ChainProgress::CleaningUp {
                    id: child,
                    entered: None
                }
            );
            assert_eq!(duel.finish_chain_cleanup(child).unwrap(), Window::Main(A));
            assert_eq!(duel.world().members(runes).unwrap().len(), before + 1);
        }
    }
}
