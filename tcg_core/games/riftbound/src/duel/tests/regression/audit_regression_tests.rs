use tcg_ir::schedule::ReadyTrigger;
use tcg_pack::{ArchivedSlotKind, game_pack::PackBytes};

use super::*;
use crate::{
    deployment::DeploymentAcceleration,
    resources::{RuneDomain, printed_box},
    spells::SpellTargetResponse,
    triggers::target_ballot::TriggerTargetResponse,
};

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const DECK: &str = include_str!(
    "../../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-ornn.json"
);

fn archive() -> PackBytes {
    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_V136_PACK").unwrap()).unwrap();
    let mut aligned = PackBytes::with_capacity(bytes.len());
    aligned.extend_from_slice(&bytes);
    aligned
}

fn pay_printed(duel: &mut Duel<'_, Xoshiro256PlusPlus>, source: EntityRef) -> RuneDomain {
    let price = printed_box(
        duel.pack(),
        duel.world().resolve_entity(source).unwrap().definition,
    )
    .unwrap();
    let zones = duel.zones();
    let runes = zones.owned(A, SeatZone::Runes).unwrap();
    let rune_deck = zones.owned(A, SeatZone::RuneDeck).unwrap();
    let world = &mut duel.entry.world;
    for rune in world.members(runes).unwrap().to_vec() {
        let slot = u16::try_from(world.members(rune_deck).unwrap().len()).unwrap();
        world
            .move_entity(
                rune,
                Location {
                    zone: rune_deck,
                    slot,
                },
                IncarnationChange::Advance,
            )
            .unwrap();
    }
    let (amount, domains) = price.power.printed();
    let domain = domains.first().copied().unwrap_or(RuneDomain::Order);
    duel.resources
        .set(A, duel.rules.runes.energy(), price.energy)
        .unwrap();
    duel.resources
        .set(A, duel.rules.runes.power(domain), amount)
        .unwrap();
    domain
}

#[test]
#[ignore = "requires the signed V136 archive at TCG_RIFTBOUND_V136_PACK"]
fn grim_resolve_matches_only_its_captured_combat_winner_until_expiry() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel_without_abandoned_hall(&pack, DECK);
    let hand = duel.zones().owned(A, SeatZone::Hand).unwrap();
    let field = duel.zones().fields[0];
    let spell = place(&mut duel, "riftbound:grim-resolve", A, hand);
    let watched = place(&mut duel, "riftbound:veteran-poro", A, field);
    let other = place(&mut duel, "riftbound:veteran-poro", A, field);
    pay_printed(&mut duel, spell);
    let item = duel
        .cast(SpellChoice {
            actor: A,
            source: spell,
            targets: &[vec![watched]],
            chain_target: None,
        })
        .unwrap();
    assert_eq!(submit_pass(&mut duel, A), Window::SpellPriority(B));
    assert_eq!(submit_pass(&mut duel, B), Window::ReadyToResolve(item));
    duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
        .unwrap();
    assert_eq!(
        duel.advance_effect(96).unwrap(),
        ChainProgress::CleaningUp {
            id: item,
            entered: None
        }
    );
    duel.finish_chain_cleanup(item).unwrap();

    let win = duel.event_kind("combat_member_win").unwrap();
    assert_eq!(
        duel.capture_delayed_event(&board_event(win, A, Some(other)))
            .unwrap(),
        0
    );
    assert_eq!(
        duel.capture_delayed_event(&board_event(win, A, Some(watched)))
            .unwrap(),
        1
    );
    let end = duel.event_kind("turn_ended").unwrap();
    assert_eq!(
        duel.capture_delayed_event(&board_event(end, A, None))
            .unwrap(),
        0
    );
    assert_eq!(
        duel.capture_delayed_event(&board_event(win, A, Some(watched)))
            .unwrap(),
        0
    );
}

#[test]
#[ignore = "requires the signed V136 archive at TCG_RIFTBOUND_V136_PACK"]
fn published_accelerate_with_energy_rebate_accepts_the_discounted_price() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    for (card, domain) in [
        ("riftbound:reckless-innovator", RuneDomain::Chaos),
        ("riftbound:k-sante-courageous", RuneDomain::Body),
    ] {
        let mut duel = setup_duel_without_abandoned_hall(&pack, DECK);
        let base = duel.zones().owned(A, SeatZone::Base).unwrap();
        let hand = duel.zones().owned(A, SeatZone::Hand).unwrap();
        let unit = place(&mut duel, card, A, hand);
        place(&mut duel, "riftbound:ezreal-prodigy", A, base);
        pay_printed(&mut duel, unit);
        let power = duel.rules.runes.power(domain);
        let available = duel.resources.amount(A, power).unwrap_or(0);
        duel.resources.set(A, power, available + 1).unwrap();
        let routes = |_: &WorldState, _: MoveRoute| RouteRule::default();
        let PriorityPrompt::Choice { request, actor: A } = duel.open_priority(routes, &[]).unwrap()
        else {
            panic!("the main ballot offers deployment");
        };
        let option = duel
            .observe(A)
            .unwrap()
            .candidates()
            .unwrap()
            .iter()
            .position(|action| {
                action.kind == PriorityActionKind::PlayUnit as u16
                    && action.flags == DeploymentAcceleration::RebateEnergy as u16
                    && action.subject.and_then(|handle| {
                        duel.entry.observers[0].resolve_handle(duel.world(), handle)
                    }) == Some(unit)
            })
            .expect("discount makes Accelerate affordable");
        assert!(matches!(
            duel.submit_priority(
                A,
                PriorityResponse {
                    request,
                    option: u16::try_from(option).unwrap(),
                },
                routes
            )
            .unwrap(),
            PrioritySubmission::Deployment(_)
        ));
        assert_eq!(duel.resources.amount(A, duel.rules.runes.energy()), Some(0));
    }
}

#[test]
#[ignore = "requires the signed V136 archive at TCG_RIFTBOUND_V136_PACK"]
fn session_places_either_alpha_strike_reflexive_capture_first() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel_without_abandoned_hall(&pack, DECK);
    let trash = duel.zones().owned(A, SeatZone::Trash).unwrap();
    let source = place(&mut duel, "riftbound:alpha-strike", A, trash);
    let definition = duel.world().resolve_entity(source).unwrap().definition;
    let span = &pack.body.cards[definition.0 as usize].slots;
    let body_slot = (span.start.to_native()..span.start.to_native() + span.len.to_native())
        .find(|&slot| {
            matches!(
                pack.body.bytecode.slots[slot as usize].kind,
                ArchivedSlotKind::Subroutine
            )
        })
        .unwrap();
    for _ in 0..2 {
        duel.pending_triggers.push(CapturedTrigger::from_reflexive(
            source,
            definition,
            ReadyTrigger {
                origin: Origin {
                    actor: A,
                    source,
                    chain_item: None,
                },
                body_slot,
                captures: Vec::new(),
                optional: false,
                optional_fee: None,
            },
        ));
    }
    duel.begin_trigger_placement().unwrap();
    for option in [0, 1] {
        let mut session = RiftboundSession::new(duel.clone());
        let SessionProgress::Choice(request) = session.advance().unwrap() else {
            panic!("two reflexives require trigger ordering");
        };
        assert_eq!(request.phase, SessionPhase::TriggerOrder);
        session
            .submit(A, request.request, &SessionInput::Option(option))
            .unwrap();
        let SessionProgress::Choice(next) = session.advance().unwrap() else {
            panic!("placed triggers proceed to response priority");
        };
        assert!(matches!(next.phase, SessionPhase::Priority(_)));
        assert!(session.duel().pending_triggers().is_empty());
        assert_eq!(session.duel().turn.priority().chain().len(), 2);
    }
}

#[test]
#[ignore = "requires the signed V136 archive at TCG_RIFTBOUND_V136_PACK"]
fn quick_draw_fizzles_when_its_declared_host_leaves_before_resolution() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel_without_abandoned_hall(&pack, DECK);
    let base = duel.zones().owned(A, SeatZone::Base).unwrap();
    let hand = duel.zones().owned(A, SeatZone::Hand).unwrap();
    let trash = duel.zones().owned(A, SeatZone::Trash).unwrap();
    let sword = place(&mut duel, "riftbound:long-sword", A, hand);
    let host = place(&mut duel, "riftbound:veteran-poro", A, base);
    pay_printed(&mut duel, sword);
    let deployment = duel
        .deploy(DeploymentChoice {
            actor: A,
            source: sword,
            destination: base,
            accelerate: false,
        })
        .unwrap();
    duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
        .unwrap();
    assert!(duel.finish_chain_cleanup(deployment).is_err());
    duel.begin_trigger_placement().unwrap();
    let Some(PriorityPrompt::TriggerTarget(request)) = duel.open_trigger_targets(A, 0).unwrap()
    else {
        panic!("Quick Draw presents its host");
    };
    let TriggerTargetSubmission::Finished {
        chain: Some(item), ..
    } = duel
        .submit_trigger_target(
            A,
            TriggerTargetResponse {
                request: request.request,
                option: 0,
            },
        )
        .unwrap()
    else {
        panic!("the declared host yields an attachment trigger");
    };
    let slot = u16::try_from(duel.world().members(trash).unwrap().len()).unwrap();
    duel.entry
        .world
        .move_entity(
            host.entity,
            Location { zone: trash, slot },
            IncarnationChange::Advance,
        )
        .unwrap();
    assert_eq!(submit_pass(&mut duel, A), Window::SpellPriority(B));
    assert_eq!(submit_pass(&mut duel, B), Window::ReadyToResolve(item));
    assert_eq!(
        duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
            .unwrap(),
        ChainProgress::CleaningUp {
            id: item,
            entered: None
        }
    );
    duel.finish_chain_cleanup(item).unwrap();
}

#[test]
#[ignore = "requires the signed V136 archive at TCG_RIFTBOUND_V136_PACK"]
fn switcheroo_publishes_only_jointly_payable_pairs() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel_without_abandoned_hall(&pack, DECK);
    let hand = duel.zones().owned(A, SeatZone::Hand).unwrap();
    let field = duel.zones().fields[0];
    let spell = place(&mut duel, "riftbound:switcheroo", A, hand);
    for unit in [
        "riftbound:pouty-poro",
        "riftbound:pouty-poro",
        "riftbound:veteran-poro",
    ] {
        place(&mut duel, unit, B, field);
    }
    let other_field = duel.zones().fields[1];
    for _ in 0..2 {
        place(&mut duel, "riftbound:veteran-poro", B, other_field);
    }
    let domain = pay_printed(&mut duel, spell);
    let power = duel.rules.runes.power(domain);
    let printed = duel.resources.amount(A, power).unwrap_or(0);
    duel.resources.set(A, power, printed + 1).unwrap();
    let PrioritySubmission::SpellTarget(request) = choose_visible_spell(&mut duel, A, spell) else {
        panic!("Switcheroo can pay for one Deflect");
    };
    assert_eq!(
        duel.spell_target().unwrap().payable_pairs(),
        Some([[0, 2], [1, 2], [3, 4]].as_slice())
    );
    let mut session = RiftboundSession::new(duel.clone());
    let SessionProgress::Choice(choice) = session.advance().unwrap() else {
        panic!("Switcheroo must publish its target selection to the session");
    };
    assert_eq!(
        session.set_prefix_legality(choice, &[], 5),
        (vec![true, true, false, true, false], false)
    );
    assert_eq!(
        session.set_prefix_legality(choice, &[0], 5),
        (vec![false, false, true, false, false], false)
    );
    assert_eq!(
        session.set_prefix_legality(choice, &[0, 3], 5),
        (vec![false; 5], false)
    );
    assert_eq!(
        session.set_prefix_legality(choice, &[3, 4], 5),
        (vec![false; 5], true)
    );
    let order = [4, 3, 2, 1, 0];
    assert_eq!(
        session.ranked_prefix_legality(choice, &[], &order),
        (vec![true, false, true, false, false], false)
    );
    assert_eq!(
        session.ranked_prefix_legality(choice, &[0], &order),
        (vec![false, true, false, false, false], false)
    );
    assert_eq!(
        session.ranked_prefix_legality(choice, &[0, 1], &order),
        (vec![false; 5], true)
    );
    session
        .submit(choice.actor, choice.request, &SessionInput::Set(vec![4, 3]))
        .unwrap();
    assert!(
        duel.submit_spell_target(
            A,
            SpellTargetResponse {
                request,
                options: &[0, 1]
            }
        )
        .is_err()
    );
    assert_eq!(duel.resources.amount(A, power), Some(printed + 1));
    duel.submit_spell_target(
        A,
        SpellTargetResponse {
            request,
            options: &[2, 0],
        },
    )
    .unwrap();
    assert_eq!(duel.resources.amount(A, power), Some(0));
}
