use tcg_pack::game_pack::PackBytes;

use super::*;
use crate::{resources::RuneDomain, spells::SpellTargetResponse};

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();

fn archive() -> PackBytes {
    let bytes =
        fs::read(std::env::var_os("TCG_RIFTBOUND_TEMPORARY_CONTROL_PACK").unwrap()).unwrap();
    let mut aligned = PackBytes::with_capacity(bytes.len());
    aligned.extend_from_slice(&bytes);
    aligned
}

fn begin_borrow<'p>(
    pack: &PackView<'p>,
    contested: bool,
) -> (Duel<'p, Xoshiro256PlusPlus>, EntityRef, ChainId) {
    let mut duel = setup_duel(
        pack,
        include_str!(
            "../../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-ornn.json"
        ),
    );
    let zones = duel.zones();
    let field = zones.fields[0];
    let spell = place(
        &mut duel,
        "riftbound:hostile-takeover",
        A,
        zones.owned(A, SeatZone::Hand).unwrap(),
    );
    let target = place(&mut duel, "riftbound:veteran-poro", A, field);
    duel.entry.world.set_controller(target.entity, B).unwrap();
    duel.entry
        .world
        .set_orientation(target.entity, crate::turn::EXHAUSTED)
        .unwrap();
    if contested {
        place(&mut duel, "riftbound:harnessed-dragon", B, field);
    }
    duel.fields[0].controller = Some(B);
    duel.sync_site_controllers();
    duel.resources.set(A, duel.rules.runes.energy(), 5).unwrap();
    duel.resources
        .set(A, duel.rules.runes.power(RuneDomain::Mind), 2)
        .unwrap();
    let PrioritySubmission::SpellTarget(request) = choose_visible_spell(&mut duel, A, spell) else {
        panic!("the paid Hand route must offer the current enemy");
    };
    let view = duel.observe(A).unwrap();
    let choice = view
        .candidates()
        .unwrap()
        .iter()
        .position(|choice| {
            duel.entry.observers[0].resolve_handle(duel.world(), choice.subject.unwrap())
                == Some(target)
        })
        .unwrap() as u16;
    assert!(duel.observe(B).unwrap().candidates().is_none());
    let id = duel
        .submit_spell_target(
            A,
            SpellTargetResponse {
                request,
                options: &[choice],
            },
        )
        .unwrap();
    assert_eq!(duel.world().resolve_entity(target).unwrap().controller, B);
    (duel, target, id)
}

fn resolve_borrow(duel: &mut Duel<'_, Xoshiro256PlusPlus>, id: ChainId) -> Window {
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
    duel.finish_chain_cleanup(id).unwrap()
}

#[test]
#[ignore = "requires authored Hostile Takeover candidate at TCG_RIFTBOUND_TEMPORARY_CONTROL_PACK"]
fn v136_temporary_control_readies_the_original_unit_then_recalls_to_its_previous_controller() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let (mut duel, target, id) = begin_borrow(&pack, false);
    let field = duel.zones().fields[0];
    let base = duel.zones().owned(B, SeatZone::Base).unwrap();
    assert_eq!(resolve_borrow(&mut duel, id), Window::ShowdownFocus(A));
    assert_eq!(duel.world().resolve_entity(target).unwrap().owner, A);
    assert_eq!(duel.world().resolve_entity(target).unwrap().controller, A);
    assert_eq!(
        duel.world().resolve_entity(target).unwrap().orientation,
        READY
    );
    assert_eq!(duel.world().locate(target.entity).unwrap().zone, field);
    assert_eq!(duel.battlefield_control()[0].controller, None);
    assert_eq!(submit_pass(&mut duel, A), Window::ShowdownFocus(B));
    assert_eq!(submit_pass(&mut duel, B), Window::FinishShowdown);
    let result = duel.update_showdown_control().unwrap();
    assert_eq!(result.previous.controller, None);
    assert_eq!(result.next.controller, Some(A));
    assert!(result.conquer.is_some());
    duel.finish_showdown().unwrap();
    let mut branch = duel.clone();
    for duel in [&mut duel, &mut branch] {
        duel.begin_ending(A).unwrap();
        let returned = duel
            .world()
            .resolve_entity(target)
            .expect("recall keeps the board incarnation");
        assert_eq!(
            (returned.owner, returned.controller, returned.orientation),
            (A, B, READY)
        );
        assert_eq!(duel.world().locate(target.entity).unwrap().zone, base);
        assert_eq!(duel.battlefield_control()[0].controller, None);
        assert_eq!(duel.finish_ending().unwrap(), B);
    }
}

#[test]
#[ignore = "requires authored Hostile Takeover candidate at TCG_RIFTBOUND_TEMPORARY_CONTROL_PACK"]
fn v136_temporary_control_opens_a_real_combat_when_an_enemy_remains() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let (mut duel, target, id) = begin_borrow(&pack, true);
    assert_eq!(resolve_borrow(&mut duel, id), Window::ShowdownFocus(A));
    let ledger = duel.showdown_ledger.as_ref().unwrap();
    assert!(
        ledger.has_role_designations(),
        "the switch creates actual opposing rosters"
    );
    assert_eq!(duel.world().resolve_entity(target).unwrap().controller, A);
    assert_eq!(duel.battlefield_control()[0].controller, Some(B));
}

#[test]
#[ignore = "requires authored Hostile Takeover candidate at TCG_RIFTBOUND_TEMPORARY_CONTROL_PACK"]
fn v136_temporary_control_leaves_a_withdrawn_physical_unit_untouched() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let (mut duel, target, lower) = begin_borrow(&pack, false);
    let zones = duel.zones();
    let hand = zones.owned(B, SeatZone::Hand).unwrap();
    let owner_hand = zones.owned(A, SeatZone::Hand).unwrap();
    let gust = place(&mut duel, "riftbound:gust", B, hand);
    duel.resources.set(B, duel.rules.runes.energy(), 1).unwrap();
    assert_eq!(submit_pass(&mut duel, A), Window::SpellPriority(B));
    let PrioritySubmission::SpellTarget(request) = choose_visible_spell(&mut duel, B, gust) else {
        panic!("Gust can answer by removing the original target");
    };
    let upper = duel
        .submit_spell_target(
            B,
            SpellTargetResponse {
                request,
                options: &[0],
            },
        )
        .unwrap();
    assert_eq!(submit_pass(&mut duel, B), Window::SpellPriority(A));
    assert_eq!(submit_pass(&mut duel, A), Window::ReadyToResolve(upper));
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
        Window::SpellPriority(A)
    );
    assert!(duel.world().resolve_entity(target).is_none());
    assert_eq!(duel.world().locate(target.entity).unwrap().zone, owner_hand);
    assert_eq!(submit_pass(&mut duel, A), Window::SpellPriority(B));
    assert_eq!(submit_pass(&mut duel, B), Window::ReadyToResolve(lower));
    let progress = duel
        .begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
        .unwrap();
    if progress == ChainProgress::Effect(Progress::Running) {
        assert_eq!(
            duel.advance_effect(32).unwrap(),
            ChainProgress::CleaningUp {
                id: lower,
                entered: None
            }
        );
    } else {
        assert_eq!(
            progress,
            ChainProgress::CleaningUp {
                id: lower,
                entered: None
            }
        );
    }
    assert_eq!(duel.finish_chain_cleanup(lower).unwrap(), Window::Main(A));
    duel.begin_ending(A).unwrap();
    assert_eq!(duel.world().locate(target.entity).unwrap().zone, owner_hand);
}

#[test]
#[ignore = "requires authored Hostile Takeover candidate at TCG_RIFTBOUND_TEMPORARY_CONTROL_PACK"]
fn v136_temporary_control_reveals_at_its_locked_site_and_pays_only_deflect() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel(
        &pack,
        include_str!(
            "../../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-ornn.json"
        ),
    );
    let zones = duel.zones();
    let site = zones.fields[0];
    let a_hand = zones.owned(A, SeatZone::Hand).unwrap();
    let runes = zones.owned(A, SeatZone::Runes).unwrap();
    let rune_deck = zones.owned(A, SeatZone::RuneDeck).unwrap();
    place(&mut duel, "riftbound:watchful-sentry", A, site);
    duel.fields[0].controller = Some(A);
    duel.sync_site_controllers();
    let source = place(&mut duel, "riftbound:hostile-takeover", A, a_hand);
    let mind = duel.rules.runes.power(RuneDomain::Mind);
    duel.resources.set(A, mind, 1).unwrap();
    let hidden = duel
        .hide(crate::hidden::HideChoice {
            actor: A,
            source,
            site,
        })
        .unwrap();
    for ending in [A, B] {
        duel.begin_ending(ending).unwrap();
        duel.finish_ending().unwrap();
        duel.awaken(false).unwrap();
        duel.finish_beginning().unwrap();
        duel.channel(duel.turn.base_channel_limit(), 0).unwrap();
        duel.draw_for_turn().unwrap();
        duel.finish_draw().unwrap();
    }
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
    duel.resources.set(A, mind, 1).unwrap();
    let target = place(&mut duel, "riftbound:pouty-poro", B, site);
    place(&mut duel, "riftbound:veteran-poro", B, zones.fields[1]);

    let routes = |_: &WorldState, _: MoveRoute| RouteRule::default();
    let PriorityPrompt::Choice { request, actor: A } = duel.open_priority(routes, &[]).unwrap()
    else {
        panic!("the controller can reveal the physical spell after the covering turn");
    };
    let view = duel.observe(A).unwrap();
    let (option, action) = view
        .candidates()
        .unwrap()
        .iter()
        .enumerate()
        .find(|(_, choice)| {
            choice.kind == PriorityActionKind::PlaySpell as u16
                && choice.flags & crate::ballots::SPELL_CONCEALED != 0
        })
        .unwrap();
    let price = view.priority_cost(action.cost_ref).unwrap();
    assert_eq!(
        (price.energy, price.power, action.aux),
        (0, 0, u16::from(site.0))
    );
    let PrioritySubmission::SpellTarget(request) = duel
        .submit_priority(
            A,
            PriorityResponse {
                request,
                option: option as u16,
            },
            routes,
        )
        .unwrap()
    else {
        panic!("the signed reveal still needs a locked battlefield target");
    };
    let own = duel.observe(A).unwrap();
    let [action] = own.candidates().unwrap() else {
        panic!("only the enemy at the locked site is a candidate");
    };
    assert_eq!(
        duel.entry.observers[0].resolve_handle(duel.world(), action.subject.unwrap()),
        Some(target)
    );
    assert_eq!(action.cost_ref, 1);
    assert!(duel.observe(B).unwrap().candidates().is_none());
    assert_eq!(duel.resources.amount(A, mind), Some(1));
    let id = duel
        .submit_spell_target(
            A,
            SpellTargetResponse {
                request,
                options: &[0],
            },
        )
        .unwrap();
    let Item::Spell(announced) = &duel.turn.priority().chain()[0].payload else {
        panic!("the concealed route must open normal response priority");
    };
    assert_eq!(announced.paid.source.entity, hidden.record.source.entity);
    assert_eq!(
        announced
            .paid
            .receipt
            .spent_amount(A, duel.rules.runes.energy()),
        0
    );
    assert_eq!(announced.paid.receipt.spent_amount(A, mind), 1);
    assert!(
        announced
            .paid
            .receipt
            .paid_component(crate::spells::ORDERED_DEFLECT_COMPONENT)
    );
    assert_eq!(resolve_borrow(&mut duel, id), Window::Main(A));
    assert_eq!(duel.world().resolve_entity(target).unwrap().controller, A);
    duel.begin_ending(A).unwrap();
    assert_eq!(duel.world().resolve_entity(target).unwrap().controller, B);
    assert_eq!(
        duel.world().locate(target.entity).unwrap().zone,
        zones.owned(B, SeatZone::Base).unwrap()
    );
}
