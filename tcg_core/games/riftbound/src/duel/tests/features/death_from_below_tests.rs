use tcg_core::play::PaymentFact;
use tcg_ir::vm::{Duration, VmModifier};
use tcg_pack::game_pack::PackBytes;

use super::*;
use crate::{
    resources::RuneDomain,
    spells::{ORDERED_DEFLECT_COMPONENT, SpellTargetResponse},
    triggers::target_ballot::{TriggerActionKind, TriggerTargetResponse},
};

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const BELOW: &str = "riftbound:death-from-below";
const DECK: &str = include_str!(
    "../../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-ornn.json"
);

fn archive() -> PackBytes {
    let path = std::env::var_os("TCG_RIFTBOUND_V136_PACK").unwrap();
    let bytes = fs::read(path).unwrap();
    let mut aligned = PackBytes::with_capacity(bytes.len());
    aligned.extend_from_slice(&bytes);
    aligned
}

fn fund_initial(duel: &mut Duel<'_, Xoshiro256PlusPlus>, flexible: u32) {
    let runes = duel.zones().owned(A, SeatZone::Runes).unwrap();
    let rune_deck = duel.zones().owned(A, SeatZone::RuneDeck).unwrap();
    for rune in duel.world().members(runes).unwrap().to_vec() {
        let slot = duel.world().members(rune_deck).unwrap().len() as u16;
        duel.entry
            .world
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
    for (resource, amount) in [
        (duel.rules.runes.energy(), 4),
        (duel.rules.runes.power(RuneDomain::Fury), 1),
        (duel.rules.runes.power(RuneDomain::Mind), flexible),
    ] {
        duel.resources.set(A, resource, amount).unwrap();
    }
}

fn first_cast(
    duel: &mut Duel<'_, Xoshiro256PlusPlus>,
    source: EntityRef,
    target: EntityRef,
) -> ChainId {
    let PrioritySubmission::SpellTarget(request) = choose_visible_spell(duel, A, source) else {
        panic!("normal cast should open a target request")
    };
    let option = target_option(duel, target, 0);
    duel.submit_spell_target(
        A,
        SpellTargetResponse {
            request,
            options: &[option],
        },
    )
    .unwrap()
}

fn target_option(duel: &Duel<'_, Xoshiro256PlusPlus>, target: EntityRef, tax: u16) -> u16 {
    let view = duel.observe(A).unwrap();
    let idx = view
        .candidates()
        .unwrap()
        .iter()
        .position(|option| {
            option
                .subject
                .and_then(|handle| duel.entry.observers[0].resolve_handle(duel.world(), handle))
                == Some(target)
        })
        .unwrap();
    assert_eq!(view.candidates().unwrap()[idx].cost_ref, tax);
    idx as u16
}

fn start_resolution(duel: &mut Duel<'_, Xoshiro256PlusPlus>, item: ChainId) {
    assert_eq!(submit_pass(duel, A), Window::SpellPriority(B));
    assert_eq!(submit_pass(duel, B), Window::ReadyToResolve(item));
    assert_eq!(
        duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
            .unwrap(),
        ChainProgress::Effect(Progress::Running)
    );
}

fn resolve(duel: &mut Duel<'_, Xoshiro256PlusPlus>, item: ChainId) {
    start_resolution(duel, item);
    assert_eq!(
        duel.advance_effect(100).unwrap(),
        ChainProgress::CleaningUp {
            id: item,
            entered: None
        }
    );
}

fn decide_reflexive(duel: &mut Duel<'_, Xoshiro256PlusPlus>, accept: bool) -> Option<ChainId> {
    assert_eq!(duel.pending_triggers().len(), 1);
    assert!(duel.pending_triggers()[0].is_reflexive());
    assert!(duel.pending_triggers()[0].optional);
    duel.begin_trigger_placement().unwrap();
    let routes = |_: &WorldState, _: MoveRoute| RouteRule::default();
    let PriorityPrompt::TriggerTarget(prompt) = duel.open_priority(routes, &[]).unwrap() else {
        panic!("optional reflexive placement ballot")
    };
    assert_eq!(prompt.actor, A);
    assert_eq!(prompt.stage, TriggerTargetStage::Optional);
    assert!(duel.observe(B).unwrap().candidates().is_none());
    let kind = if accept {
        TriggerActionKind::Accept
    } else {
        TriggerActionKind::Decline
    };
    let option = duel
        .observe(A)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .position(|action| action.kind == kind as u16)
        .unwrap() as u16;
    let response = TriggerTargetResponse {
        request: prompt.request,
        option,
    };
    assert!(duel.submit_trigger_target(B, response).is_err());
    let TriggerTargetSubmission::Finished { chain, window } =
        duel.submit_trigger_target(A, response).unwrap()
    else {
        panic!("targetless announcement is complete")
    };
    assert_eq!(
        window,
        if accept {
            Window::SpellPriority(A)
        } else {
            Window::Main(A)
        }
    );
    chain
}

fn reenter(
    duel: &mut Duel<'_, Xoshiro256PlusPlus>,
    parent: ChainId,
    target: EntityRef,
    tax: u16,
    source: EntityRef,
) -> ChainId {
    let chain = duel.zones().owned(A, SeatZone::Chain).unwrap();
    assert_eq!(duel.world().locate(source.entity).unwrap().zone, chain);
    let mind = duel.rules.runes.power(RuneDomain::Mind);
    let unspent = duel.resources.amount(A, mind).unwrap();
    assert_eq!(
        duel.finish_chain_cleanup(parent).unwrap(),
        Window::CleaningUp(parent)
    );
    let routes = |_: &WorldState, _: MoveRoute| RouteRule::default();
    let PriorityPrompt::InstructedSpellTarget { request, actor: A } =
        duel.open_priority(routes, &[]).unwrap()
    else {
        panic!("instructed spell target after parent cleanup")
    };
    assert_eq!(
        duel.observe(A).unwrap().instructed_spell_request(),
        Some(request)
    );
    assert_eq!(duel.observe(B).unwrap().instructed_spell_request(), None);
    assert!(duel.observe(B).unwrap().candidates().is_none());
    let choice = PriorityResponse {
        request,
        option: target_option(duel, target, tax),
    };
    assert!(duel.submit_instructed_spell_target(B, choice).is_err());
    assert_eq!(duel.resources.amount(A, mind), Some(unspent));
    let item = duel.submit_instructed_spell_target(A, choice).unwrap();
    assert!(duel.submit_instructed_spell_target(A, choice).is_err());
    assert_eq!(
        duel.resources.amount(A, mind),
        Some(unspent - 1 - u32::from(tax))
    );
    assert_eq!(duel.turn.priority().window(), Window::SpellPriority(A));
    let Item::Spell(spell) = &duel.turn.priority().chain().last().unwrap().payload else {
        panic!("paid reentry is a real spell")
    };
    assert_eq!(spell.paid.source.entity, source.entity);
    assert_eq!(
        spell.paid.receipt.paid_component(ORDERED_DEFLECT_COMPONENT),
        tax > 0
    );
    assert!(!spell.paid.receipt.stages.iter().flatten().any(|fact| matches!(fact, PaymentFact::Spent {resource, ..} if *resource == duel.rules.runes.energy())));
    item
}

#[test]
#[ignore = "requires the signed V136 Death from Below card at TCG_RIFTBOUND_V136_PACK"]
fn v136_death_from_below_accepts_without_replaying_when_impossible() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    for (alternate_exit, funds, remaining_target) in
        [(true, 1, true), (false, 0, true), (false, 1, false)]
    {
        let mut duel = setup_duel(&pack, DECK);
        let zones = duel.zones();
        let field = zones.fields[0];
        let hand = zones.owned(A, SeatZone::Hand).unwrap();
        let trash = zones.owned(A, SeatZone::Trash).unwrap();
        let banish = zones.owned(A, SeatZone::Banish).unwrap();
        let source = place(&mut duel, BELOW, A, hand);
        let victim = place(&mut duel, "riftbound:veteran-poro", B, field);
        if remaining_target {
            place(&mut duel, "riftbound:veteran-poro", B, field);
        }
        fund_initial(&mut duel, funds);
        let original = first_cast(&mut duel, source, victim);
        start_resolution(&mut duel, original);
        if alternate_exit {
            // Simulate a different effect moving the tracked source off the Chain.
            let slot = duel.world().members(banish).unwrap().len() as u16;
            duel.entry
                .world
                .move_entity(
                    source.entity,
                    Location { zone: banish, slot },
                    IncarnationChange::Advance,
                )
                .unwrap();
        }
        assert_eq!(
            duel.advance_effect(100).unwrap(),
            ChainProgress::CleaningUp {
                id: original,
                entered: None
            }
        );
        let ability = decide_reflexive(&mut duel, true).unwrap();
        resolve(&mut duel, ability);
        assert_eq!(duel.finish_chain_cleanup(ability).unwrap(), Window::Main(A));
        assert!(duel.turn.priority().chain().is_empty());
        assert!(
            duel.observe(A)
                .unwrap()
                .instructed_spell_request()
                .is_none()
        );
        assert_eq!(
            duel.world().locate(source.entity).unwrap().zone,
            if alternate_exit { banish } else { trash }
        );
        assert_eq!(
            duel.resources
                .amount(A, duel.rules.runes.power(RuneDomain::Mind)),
            Some(funds)
        );
    }
}

#[test]
#[ignore = "requires the signed V136 Death from Below and Hourglass at TCG_RIFTBOUND_V136_PACK"]
fn v136_death_from_below_uses_might_before_an_hourglass_replacement() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel(&pack, DECK);
    let zones = duel.zones();
    let field = zones.fields[0];
    let hand = zones.owned(A, SeatZone::Hand).unwrap();
    let base = zones.owned(B, SeatZone::Base).unwrap();
    let trash = zones.owned(B, SeatZone::Trash).unwrap();
    let source = place(&mut duel, BELOW, A, hand);
    let victim = place(&mut duel, "riftbound:veteran-poro", B, field);
    let gear = place(&mut duel, "riftbound:zhonya-s-hourglass", B, base);
    fund_initial(&mut duel, 1);
    let original = first_cast(&mut duel, source, victim);
    resolve(&mut duel, original);
    assert_eq!(duel.world().locate(victim.entity).unwrap().zone, base);
    assert!(duel.world().resolve_entity(victim).is_some());
    assert_eq!(duel.world().locate(gear.entity).unwrap().zone, trash);
    assert!(decide_reflexive(&mut duel, false).is_none());
}

#[test]
#[ignore = "requires the signed V136 Death from Below card at TCG_RIFTBOUND_V136_PACK"]
fn v136_death_from_below_uses_original_source_and_fresh_reaction_windows() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel(&pack, DECK);
    let zones = duel.zones();
    let field = zones.fields[0];
    let hand = zones.owned(A, SeatZone::Hand).unwrap();
    let trash = zones.owned(A, SeatZone::Trash).unwrap();
    let enemy_trash = zones.owned(B, SeatZone::Trash).unwrap();
    let source = place(&mut duel, BELOW, A, hand);
    let first = place(&mut duel, "riftbound:veteran-poro", B, field);
    let second = place(&mut duel, "riftbound:pouty-poro", B, field);
    let last = place(&mut duel, "riftbound:veteran-poro", B, field);
    let might = pack_symbol(duel.pack, "stat", "might").unwrap();
    let layer = pack_symbol(duel.pack, "layer", "add_might").unwrap();
    duel.add_board_modifiers(
        &[last],
        layer,
        VmModifier::AddStat {
            stat: might,
            amount: 10,
        },
        Duration::Static,
    )
    .unwrap();
    fund_initial(&mut duel, 3);
    let original = first_cast(&mut duel, source, first);
    resolve(&mut duel, original);
    assert_eq!(duel.world().locate(first.entity).unwrap().zone, enemy_trash);
    assert_eq!(duel.world().locate(source.entity).unwrap().zone, trash);
    let bound = duel.pending_triggers()[0].origin.source;
    assert_ne!(bound, source);
    assert_eq!(bound, duel.world().bind_entity(source.entity).unwrap());

    let mut declined = duel.clone();
    assert!(decide_reflexive(&mut declined, false).is_none());
    assert_eq!(declined.world().locate(source.entity).unwrap().zone, trash);
    let mut stale = duel.clone();
    let stale_ability = decide_reflexive(&mut stale, true).unwrap();
    for zone in [hand, trash] {
        let amount = stale.world().members(zone).unwrap().len();
        stale
            .entry
            .world
            .move_entity(
                source.entity,
                Location {
                    zone,
                    slot: amount as u16,
                },
                IncarnationChange::Advance,
            )
            .unwrap();
    }
    resolve(&mut stale, stale_ability);
    assert_eq!(
        stale.finish_chain_cleanup(stale_ability).unwrap(),
        Window::Main(A)
    );
    assert_eq!(stale.world().locate(source.entity).unwrap().zone, trash);

    let ability = decide_reflexive(&mut duel, true).unwrap();
    resolve(&mut duel, ability);
    let second_item = reenter(&mut duel, ability, second, 1, source);
    assert_ne!(second_item, original);
    resolve(&mut duel, second_item);
    assert_eq!(
        duel.world().locate(second.entity).unwrap().zone,
        enemy_trash
    );
    let ability = decide_reflexive(&mut duel, true).unwrap();
    resolve(&mut duel, ability);
    let last_item = reenter(&mut duel, ability, last, 0, source);
    assert_ne!(last_item, second_item);
    resolve(&mut duel, last_item);
    assert!(duel.pending_triggers().is_empty());
    assert_eq!(
        duel.finish_chain_cleanup(last_item).unwrap(),
        Window::Main(A)
    );
    assert_eq!(duel.world().locate(last.entity).unwrap().zone, enemy_trash);
    assert_eq!(duel.world().locate(source.entity).unwrap().zone, trash);
    for resource in [
        duel.rules.runes.energy(),
        duel.rules.runes.power(RuneDomain::Fury),
        duel.rules.runes.power(RuneDomain::Mind),
    ] {
        assert_eq!(duel.resources.amount(A, resource), Some(0));
    }
}
