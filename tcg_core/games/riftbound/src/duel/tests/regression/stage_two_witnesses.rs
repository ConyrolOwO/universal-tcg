use tcg_pack::game_pack::PackBytes;

use super::*;
use crate::{main_deck::VisibleDeckEvent, resources::RuneDomain, spells::SpellTargetResponse};

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const DECK: &str = include_str!(
    "../../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-ornn.json"
);

#[test]
#[ignore = "requires the real signed V136 Atakhan at TCG_RIFTBOUND_V136_PACK"]
fn v136_atakhan_chooses_an_affordable_printed_price_before_deployment() {
    use crate::deployment::{DEPLOYMENT_OBJECT_COST_ACTION, DeploymentObjectResponse};

    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let routes = |_: &WorldState, _: MoveRoute| RouteRule::default();
    for pay in [false, true] {
        let mut duel = setup_duel(&pack, DECK);
        let zones = duel.zones();
        let base = zones.owned(A, SeatZone::Base).unwrap();
        let hand = zones.owned(A, SeatZone::Hand).unwrap();
        let trash = zones.owned(A, SeatZone::Trash).unwrap();
        let atakhan = place(&mut duel, "riftbound:atakhan", A, hand);
        let donor = place(&mut duel, "riftbound:harnessed-dragon", A, base);
        let poro = place(&mut duel, "riftbound:veteran-poro", A, base);
        let energy = duel.rules.runes.energy();
        let power = duel.rules.runes.power(RuneDomain::Order);
        duel.resources
            .set(A, energy, if pay { 2 } else { 10 })
            .unwrap();
        duel.resources
            .set(A, power, if pay { 1 } else { 3 })
            .unwrap();
        let PriorityPrompt::Choice { request, actor: A } = duel.open_priority(routes, &[]).unwrap()
        else {
            panic!("Atakhan enters through the ordinary main ballot");
        };
        let cache = &duel.entry.observers[0];
        let option = duel
            .observe(A)
            .unwrap()
            .candidates()
            .unwrap()
            .iter()
            .position(|action| {
                action.kind == PriorityActionKind::PlayUnit as u16
                    && action
                        .subject
                        .and_then(|handle| cache.resolve_handle(duel.world(), handle))
                        == Some(atakhan)
            })
            .unwrap();
        let PrioritySubmission::DeploymentObject(request) = duel
            .submit_priority(
                A,
                PriorityResponse {
                    request,
                    option: option.try_into().unwrap(),
                },
                routes,
            )
            .unwrap()
        else {
            panic!("Atakhan must show the alternate prices after destination selection");
        };
        let cache = &duel.entry.observers[0];
        let own = duel.observe(A).unwrap();
        let actions = own.candidates().unwrap();
        let prices = actions
            .iter()
            .map(|action| {
                assert_eq!(action.kind, DEPLOYMENT_OBJECT_COST_ACTION);
                (
                    action
                        .subject
                        .and_then(|handle| cache.resolve_handle(duel.world(), handle)),
                    action.flags,
                    action.cost_ref,
                )
            })
            .collect::<Vec<_>>();
        assert_eq!(duel.observe(B).unwrap().candidates(), None);
        if pay {
            assert_eq!(prices, [(Some(donor), 2, 1)]);
        } else {
            assert_eq!(prices[0], (None, 10, 3));
            assert!(prices.contains(&(Some(poro), 8, 3)));
            assert!(prices.contains(&(Some(donor), 2, 1)));
        }
        let selected = DeploymentObjectResponse { request, option: 0 };
        assert!(duel.submit_deployment_object(B, selected).is_err());
        let PrioritySubmission::Deployment(id) =
            duel.submit_deployment_object(A, selected).unwrap()
        else {
            panic!("skip and pay both use the normal deployment continuation");
        };
        assert_eq!(
            duel.world().locate(donor.entity).unwrap().zone,
            if pay { trash } else { base }
        );
        let ChainProgress::CleaningUp {
            id: resolved,
            entered: Some(entry),
        } = duel
            .begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
            .unwrap()
        else {
            panic!("paid and skipped deployments both enter");
        };
        assert_eq!(resolved, id);
        assert_eq!(duel.world().locate(entry.object.entity).unwrap().zone, base);
        assert_eq!(duel.finish_chain_cleanup(id).unwrap(), Window::Main(A));
    }
}

#[test]
#[ignore = "requires the real signed V136 Atakhan at TCG_RIFTBOUND_V136_PACK"]
fn v136_atakhan_defender_selects_after_response_and_can_lose_no_unit() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let routes = |_: &WorldState, _: MoveRoute| RouteRule::default();
    for retreat in [false, true] {
        let mut duel = setup_duel(&pack, DECK);
        let zones = duel.zones();
        let site = zones.fields[0];
        let base = zones.owned(A, SeatZone::Base).unwrap();
        let b_trash = zones.owned(B, SeatZone::Trash).unwrap();
        let atakhan = place(&mut duel, "riftbound:atakhan", A, base);
        let defender = place(&mut duel, "riftbound:navori-scout", B, site);
        duel.fields[0].controller = Some(B);
        let mut movement = duel
            .prepare_move(
                MoveCommand {
                    actor: A,
                    destination: site,
                },
                routes,
            )
            .unwrap();
        let index = movement
            .candidates()
            .iter()
            .position(|route| route.unit == atakhan)
            .unwrap();
        let MoveCommit::Applied(receipt) = duel
            .commit_move(&mut movement, &[index.try_into().unwrap()], routes)
            .unwrap()
        else {
            panic!("Atakhan is a legal attacker");
        };
        duel.capture_moved(receipt).unwrap();
        assert!(duel.open_move_showdown(receipt, false).unwrap());
        let [trigger] = duel.pending_triggers() else {
            panic!("the physical attack produces Atakhan's mandatory trigger");
        };
        assert_eq!(trigger.event, duel.event_kind("attack").unwrap());
        assert_eq!(trigger.origin.source, atakhan);
        duel.begin_trigger_placement().unwrap();
        let id = duel
            .place_trigger(
                A,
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
            Window::SpellPriority(A)
        );
        if retreat {
            let hand = zones.owned(A, SeatZone::Hand).unwrap();
            let response = place(&mut duel, "riftbound:retreat", A, hand);
            duel.resources.set(A, duel.rules.runes.energy(), 5).unwrap();
            let spell = quote_target(&mut duel, response, atakhan);
            resolve(&mut duel, spell);
            assert_eq!(
                duel.finish_chain_cleanup(spell).unwrap(),
                Window::SpellPriority(A)
            );
            assert_eq!(duel.world().locate(atakhan.entity).unwrap().zone, hand);
        }
        assert_eq!(submit_pass(&mut duel, A), Window::SpellPriority(B));
        assert_eq!(submit_pass(&mut duel, B), Window::ReadyToResolve(id));
        duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
            .unwrap();
        let progress = duel.advance_effect(64).unwrap();
        if retreat {
            assert_eq!(progress, ChainProgress::CleaningUp { id, entered: None });
            assert_eq!(duel.world().locate(defender.entity).unwrap().zone, site);
        } else {
            assert!(matches!(
                progress,
                ChainProgress::Effect(Progress::NeedChoice(_))
            ));
            let PriorityPrompt::ControlledUnit { request, actor: B } =
                duel.open_priority(routes, &[]).unwrap()
            else {
                panic!("the defending seat chooses its own victim without declaring a target");
            };
            assert!(duel.observe(A).unwrap().candidates().is_none());
            let view = duel.observe(B).unwrap();
            let [action] = view.candidates().unwrap() else {
                panic!("one local defending unit");
            };
            assert_eq!(action.cost_ref, 0);
            assert_eq!(
                duel.entry.observers[1].resolve_handle(duel.world(), action.subject.unwrap()),
                Some(defender)
            );
            let mut fork = duel.clone();
            let response = PriorityResponse { request, option: 0 };
            assert!(duel.submit_controlled_unit(A, response).is_err());
            for branch in [&mut duel, &mut fork] {
                branch.submit_controlled_unit(B, response).unwrap();
                assert_eq!(
                    branch.advance_effect(64).unwrap(),
                    ChainProgress::CleaningUp { id, entered: None }
                );
                assert_eq!(
                    branch.world().locate(defender.entity).unwrap().zone,
                    b_trash
                );
            }
        }
    }
}

fn archive() -> PackBytes {
    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_V136_PACK").unwrap()).unwrap();
    let mut aligned = PackBytes::with_capacity(bytes.len());
    aligned.extend_from_slice(&bytes);
    aligned
}

fn resolve(duel: &mut Duel<'_, Xoshiro256PlusPlus>, id: ChainId) {
    assert_eq!(submit_pass(duel, A), Window::SpellPriority(B));
    assert_eq!(submit_pass(duel, B), Window::ReadyToResolve(id));
    assert_eq!(
        duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
            .unwrap(),
        ChainProgress::Effect(Progress::Running)
    );
    assert_eq!(
        duel.advance_effect(32).unwrap(),
        ChainProgress::CleaningUp { id, entered: None }
    );
}

fn quote_target(
    duel: &mut Duel<'_, Xoshiro256PlusPlus>,
    source: EntityRef,
    target: EntityRef,
) -> ChainId {
    let PrioritySubmission::SpellTarget(request) = choose_visible_spell(duel, A, source) else {
        panic!("the spell must first declare one public target");
    };
    let own = duel.observe(A).unwrap();
    let [candidate] = own.candidates().unwrap() else {
        panic!("only the one legal target should be offered");
    };
    assert_eq!(
        duel.entry.observers[0].resolve_handle(duel.world(), candidate.subject.unwrap()),
        Some(target)
    );
    assert!(duel.observe(B).unwrap().candidates().is_none());
    let answer = || SpellTargetResponse {
        request,
        options: &[0],
    };
    assert!(duel.submit_spell_target(B, answer()).is_err());
    duel.submit_spell_target(A, answer()).unwrap()
}

#[test]
#[ignore = "requires the real signed V136 Progress Day at TCG_RIFTBOUND_V136_PACK"]
fn v136_progress_day_draws_exactly_the_top_four_for_its_caster_in_duel() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel(&pack, DECK);
    let hand = duel.zones().owned(A, SeatZone::Hand).unwrap();
    let deck = duel.zones().owned(A, SeatZone::Deck).unwrap();
    let runes = duel.zones().owned(A, SeatZone::Runes).unwrap();
    let trash = duel.zones().owned(A, SeatZone::Trash).unwrap();
    let spell = place(&mut duel, "riftbound:progress-day", A, hand);
    for _ in 0..7 {
        place(&mut duel, "riftbound:mind-rune", A, runes);
    }
    let original_deck = duel.world().members(deck).unwrap().to_vec();
    let original_hand = duel.world().members(hand).unwrap().to_vec();
    let PrioritySubmission::Spell(id) = choose_visible_spell(&mut duel, A, spell) else {
        panic!("Progress Day must be playable without targeting");
    };
    let Item::Spell(cast) = &duel.turn.priority().chain()[0].payload else {
        unreachable!();
    };
    let receipt = &cast.paid.receipt;
    assert_eq!(receipt.spent_amount(A, duel.rules.runes.energy()), 6);
    assert_eq!(
        receipt.spent_amount(A, duel.rules.runes.power(RuneDomain::Mind)),
        1
    );
    assert_eq!(duel.world().members(deck).unwrap(), original_deck);
    let draws = duel.deck_actions().len();
    resolve(&mut duel, id);
    assert_eq!(duel.finish_chain_cleanup(id).unwrap(), Window::Main(A));
    assert_eq!(duel.world().members(trash).unwrap(), &[spell.entity]);
    assert_eq!(duel.world().members(deck).unwrap(), &original_deck[4..]);
    let hand_cards = duel.world().members(hand).unwrap();
    assert_eq!(
        &hand_cards[..original_hand.len() - 1],
        &original_hand[..original_hand.len() - 1]
    );
    assert_eq!(&hand_cards[original_hand.len() - 1..], &original_deck[..4]);
    let [outcome] = &duel.deck_actions()[draws..] else {
        panic!("Progress Day produces exactly one draw event");
    };
    assert_eq!(
        (outcome.player, outcome.count, outcome.winner),
        (A, 4, None)
    );
    let visible_own = outcome.visible_to(A).collect::<Vec<_>>();
    let [
        VisibleDeckEvent::Taken {
            cards: own,
            count: 4,
            ..
        },
    ] = visible_own.as_slice()
    else {
        panic!("the caster sees all four identities")
    };
    assert_eq!(own.len(), 4);
    let visible_other = outcome.visible_to(B).collect::<Vec<_>>();
    let [
        VisibleDeckEvent::Taken {
            cards: other,
            count: 4,
            ..
        },
    ] = visible_other.as_slice()
    else {
        panic!("the other seat sees only four")
    };
    assert!(other.is_empty());
}

#[test]
#[ignore = "requires the real signed V136 Brittle Steel at TCG_RIFTBOUND_V136_PACK"]
fn v136_brittle_steel_pays_the_hand_or_flow_fee_and_destroys_borrowed_gear() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    for (flow, energy) in [(false, 2), (true, 4)] {
        let mut duel = setup_duel(&pack, DECK);
        let zones = duel.zones();
        let trash = zones.owned(A, SeatZone::Trash).unwrap();
        let banish = zones.owned(A, SeatZone::Banish).unwrap();
        let b_base = zones.owned(B, SeatZone::Base).unwrap();
        let origin = if flow {
            trash
        } else {
            zones.owned(A, SeatZone::Hand).unwrap()
        };
        let spell = place(&mut duel, "riftbound:brittle-steel", A, origin);
        let gear = place(&mut duel, "riftbound:cloth-armor", A, b_base);
        duel.entry.world.set_controller(gear.entity, B).unwrap();
        let other = place(&mut duel, "riftbound:veteran-poro", B, b_base);
        duel.resources
            .set(A, duel.rules.runes.energy(), energy)
            .unwrap();
        duel.resources
            .set(A, duel.rules.runes.power(RuneDomain::Fury), 1)
            .unwrap();
        let id = quote_target(&mut duel, spell, gear);
        let Item::Spell(cast) = &duel.turn.priority().chain()[0].payload else {
            unreachable!();
        };
        assert_eq!(
            cast.paid.receipt.spent_amount(A, duel.rules.runes.energy()),
            energy
        );
        assert_eq!(
            cast.paid
                .receipt
                .spent_amount(A, duel.rules.runes.power(RuneDomain::Fury)),
            1
        );
        resolve(&mut duel, id);
        assert_eq!(duel.finish_chain_cleanup(id).unwrap(), Window::Main(A));
        assert_eq!(
            duel.world().locate(spell.entity).unwrap().zone,
            if flow { banish } else { trash }
        );
        assert_eq!(duel.world().locate(gear.entity).unwrap().zone, trash);
        assert!(duel.world().resolve_entity(gear).is_none());
        assert_eq!(duel.world().locate(other.entity).unwrap().zone, b_base);
    }
}
