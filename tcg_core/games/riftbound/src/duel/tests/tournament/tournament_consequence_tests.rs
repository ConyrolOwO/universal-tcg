use super::*;
use crate::ballots::PriorityActionKind;
use tcg_ir::vm::{Duration, VmModifier};

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const DECK: &str = include_str!(
    "../../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-ornn.json"
);

fn archive() -> Vec<u8> {
    fs::read(std::env::var_os("TCG_RIFTBOUND_V136_PACK").unwrap()).unwrap()
}

fn setup<'p>(pack: &PackView<'p>) -> Duel<'p, Xoshiro256PlusPlus> {
    let mut game = setup_duel_without_abandoned_hall(
        pack,
        &DECK.replace("riftbound:veiled-temple", "riftbound:kinkou-temple"),
    );
    for actor in [A, B] {
        game.resources
            .set(actor, game.rules.runes.energy(), 20)
            .unwrap();
        for domain in crate::resources::RuneDomain::ALL {
            game.resources
                .set(actor, game.rules.runes.power(domain), 10)
                .unwrap();
        }
    }
    game
}

fn hand(game: &mut Duel<'_, Xoshiro256PlusPlus>, card: &str, actor: SeatId) -> EntityRef {
    let zone = game.zones().owned(actor, SeatZone::Hand).unwrap();
    place(game, card, actor, zone)
}

fn resolve(game: &mut Duel<'_, Xoshiro256PlusPlus>, id: ChainId) {
    let Window::SpellPriority(actor) = game.turn.priority().window() else {
        panic!("spell priority")
    };
    let other = game.opponent(actor).unwrap();
    assert_eq!(submit_pass(game, actor), Window::SpellPriority(other));
    assert_eq!(submit_pass(game, other), Window::ReadyToResolve(id));
    let progress = game
        .begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
        .unwrap();
    let completed = if progress == ChainProgress::Effect(Progress::Running) {
        game.advance_effect(96).unwrap()
    } else {
        progress
    };
    assert_eq!(completed, ChainProgress::CleaningUp { id, entered: None });
    game.finish_chain_cleanup(id).unwrap();
}

fn combat(game: &mut Duel<'_, Xoshiro256PlusPlus>, battlefield: ZoneId) {
    game.open_showdown_members(
        ShowdownStart {
            battlefield,
            attacker: A,
            previous_controller: Some(B),
            combat: true,
        },
        false,
    )
    .unwrap();
}

fn activate_trigger(game: &mut Duel<'_, Xoshiro256PlusPlus>, actor: SeatId) -> ChainId {
    assert_eq!(game.pending_triggers().len(), 1);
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
    id
}

fn boost(game: &mut Duel<'_, Xoshiro256PlusPlus>, target: EntityRef, amount: i32) {
    let layer = pack_symbol(game.pack, "layer", "add_might").unwrap();
    let might = pack_symbol(game.pack, "stat", "might").unwrap();
    game.add_board_modifiers(
        &[target],
        layer,
        VmModifier::AddStat {
            stat: might,
            amount,
        },
        Duration::UntilEndOfTurn,
    )
    .unwrap();
}

#[test]
#[ignore = "requires all signed V136 tournament sideboard effects"]
fn v136_fiora_peerless_doubles_live_might_only_for_one_on_one_combat() {
    let raw = archive();
    let pack = read_pack(&raw).unwrap();
    for (actor, ally, extra_enemy) in [
        (A, false, false),
        (B, false, false),
        (A, true, false),
        (A, false, true),
    ] {
        let mut game = setup(&pack);
        let site = game.zones().fields[0];
        let opposing = game.opponent(actor).unwrap();
        let fiora = place(&mut game, "riftbound:fiora-peerless", actor, site);
        place(&mut game, "riftbound:veteran-poro", opposing, site);
        for (present, player) in [(ally, actor), (extra_enemy, opposing)] {
            if present {
                place(&mut game, "riftbound:veteran-poro", player, site);
            }
        }
        combat(&mut game, site);
        if ally || extra_enemy {
            assert!(game.pending_triggers().is_empty());
            continue;
        }
        assert_eq!(game.pending_triggers()[0].donor, fiora);
        let id = activate_trigger(&mut game, actor);
        boost(&mut game, fiora, 2);
        resolve(&mut game, id);
        let might = pack_symbol(game.pack, "stat", "might").unwrap();
        assert_eq!(game.view().derived_stat(fiora, might), Some(10));
        boost(&mut game, fiora, 1);
        assert_eq!(game.view().derived_stat(fiora, might), Some(11));
        assert_eq!(submit_pass(&mut game, A), Window::ShowdownFocus(B));
        assert_eq!(submit_pass(&mut game, B), Window::FinishShowdown);
        game.finish_showdown().unwrap();
        assert_eq!(game.view().derived_stat(fiora, might), Some(6));
    }
}

#[test]
#[ignore = "requires all signed V136 tournament sideboard effects"]
fn v136_graves_deals_current_might_to_local_enemies_and_never_assigns() {
    let raw = archive();
    let pack = read_pack(&raw).unwrap();
    for actor in [A, B] {
        let mut game = setup(&pack);
        let [site, away] = game.zones().fields;
        let enemy = game.opponent(actor).unwrap();
        let graves = place(&mut game, "riftbound:graves-blasting-through", actor, site);
        let ally = place(&mut game, "riftbound:veteran-poro", actor, site);
        let first = place(&mut game, "riftbound:veteran-poro", enemy, site);
        let second = place(&mut game, "riftbound:veteran-poro", enemy, site);
        let distant = place(&mut game, "riftbound:veteran-poro", enemy, away);
        for target in [first, second, distant] {
            boost(&mut game, target, 8);
        }
        combat(&mut game, site);
        assert!(!game.can_assign_combat_damage(graves).unwrap());
        assert!(game.can_assign_combat_damage(ally).unwrap());
        assert_eq!(game.pending_triggers()[0].donor, graves);
        let id = activate_trigger(&mut game, actor);
        boost(&mut game, graves, 2);
        resolve(&mut game, id);
        let damage = game.rules.combat.damage_counter();
        for (unit, placed) in [(first, 6), (second, 6), (distant, 0), (ally, 0)] {
            assert_eq!(game.view().counter(unit, damage), Some(placed));
        }
    }
}

fn cast(
    game: &mut Duel<'_, Xoshiro256PlusPlus>,
    actor: SeatId,
    spell: EntityRef,
    target: EntityRef,
) -> Result<ChainId> {
    game.cast(SpellChoice {
        actor,
        source: spell,
        targets: &[vec![target]],
        chain_target: None,
    })
}

fn chain_counter(
    game: &mut Duel<'_, Xoshiro256PlusPlus>,
    actor: SeatId,
    counter: EntityRef,
    target: EntityRef,
    preceding: Option<EntityRef>,
) -> ChainId {
    let routes = |_: &WorldState, _: MoveRoute| RouteRule::default();
    let PriorityPrompt::Choice {
        request,
        actor: observed,
    } = game.open_priority(routes, &[]).unwrap()
    else {
        panic!("counter main choice");
    };
    assert_eq!(actor, observed);
    let choose = |game: &Duel<'_, Xoshiro256PlusPlus>, subject: EntityRef, kind: u16| {
        let observer = &game.entry.observers[usize::from(actor.index())];
        observer
            .observe_view()
            .candidates
            .unwrap()
            .iter()
            .position(|action| {
                action.kind == kind
                    && action
                        .subject
                        .and_then(|handle| observer.resolve_handle(game.world(), handle))
                        == Some(subject)
            })
            .unwrap()
            .try_into()
            .unwrap()
    };
    let option = choose(game, counter, PriorityActionKind::PlaySpell as u16);
    let PrioritySubmission::ChainSpell(request) = game
        .submit_priority(actor, PriorityResponse { request, option }, routes)
        .unwrap()
    else {
        panic!("counter the paid Chain spell");
    };
    let request = if let Some(unit) = preceding {
        assert_eq!(
            game.observe(actor).unwrap().chain_spell_request(),
            Some((request, crate::spells::ChainSpellStage::PrecedingTarget))
        );
        let option = choose(game, unit, crate::spells::SPELL_TARGET_ACTION);
        let PrioritySubmission::ChainSpell(next) = game
            .submit_chain_spell(actor, PriorityResponse { request, option })
            .unwrap()
        else {
            panic!("the protected unit must precede the chosen Chain item");
        };
        next
    } else {
        request
    };
    let target_on_chain = game.world().bind_entity(target.entity).unwrap();
    let option = choose(game, target_on_chain, crate::spells::SELECT_CHAIN_SPELL);
    let PrioritySubmission::Spell(id) = game
        .submit_chain_spell(actor, PriorityResponse { request, option })
        .unwrap()
    else {
        panic!("paid counter");
    };
    id
}

#[test]
#[ignore = "requires the signed V136 Riposte in TCG_RIFTBOUND_V136_PACK"]
fn v136_riposte_declares_a_unit_then_counters_the_selected_spell() {
    let raw = archive();
    let pack = read_pack(&raw).unwrap();
    let mut game = setup(&pack);
    let site = game.zones().fields[0];
    let ally = place(&mut game, "riftbound:navori-scout", B, site);
    let threat = hand(&mut game, "riftbound:incinerate", A);
    let riposte = hand(&mut game, "riftbound:riposte", B);
    let might = pack_symbol(game.pack, "stat", "might").unwrap();
    let before = game.view().derived_stat(ally, might).unwrap();
    let printed = crate::resources::printed_box(game.pack, game.card_definition(threat).unwrap())
        .unwrap()
        .energy;
    let older = cast(&mut game, A, threat, ally).unwrap();
    assert_eq!(submit_pass(&mut game, A), Window::SpellPriority(B));
    let counter = chain_counter(&mut game, B, riposte, threat, Some(ally));
    game.rebuild_observers(None).unwrap();
    let projection = game.observe(A).unwrap().public_chain_items();
    assert_eq!(projection[0].chain_id, older);
    assert_eq!(projection[1].chain_id, counter);
    assert_eq!(projection[1].target_chain_ids, [older]);
    assert_eq!(
        projection[1].target_handles,
        [super::public_projection_tests::handle(&game, A, ally)]
    );
    resolve(&mut game, counter);

    assert!(
        !game
            .turn
            .priority()
            .chain()
            .iter()
            .any(|entry| entry.id == older)
    );
    assert_eq!(
        game.view().derived_stat(ally, might),
        Some(before + i32::try_from(printed).unwrap())
    );
}

#[test]
#[ignore = "requires all signed V136 tournament sideboard effects"]
fn v136_lilting_lullaby_locks_spells_until_turn_end_even_when_counter_is_prevented() {
    let raw = archive();
    let pack = read_pack(&raw).unwrap();
    for (card, survives) in [
        ("riftbound:incinerate", false),
        ("riftbound:decree-of-rage", true),
    ] {
        let mut game = setup(&pack);
        let site = game.zones().fields[0];
        let calm = place(&mut game, "riftbound:navori-scout", B, site);
        let target = hand(&mut game, card, A);
        let lullaby = hand(&mut game, "riftbound:lilting-lullaby", B);
        let later = hand(&mut game, "riftbound:incinerate", A);
        let id = cast(&mut game, A, target, calm).unwrap();
        assert_eq!(submit_pass(&mut game, A), Window::SpellPriority(B));
        let counter = chain_counter(&mut game, B, lullaby, target, None);
        resolve(&mut game, counter);
        assert_eq!(game.facts.spell_locks, [true, false]);
        assert_eq!(
            game.turn
                .priority()
                .chain()
                .iter()
                .any(|entry| entry.id == id),
            survives
        );
        if survives {
            resolve(&mut game, id);
        }
        assert!(
            game.discover_spells(A)
                .unwrap()
                .options
                .iter()
                .all(|choice| choice.source != later)
        );
        assert!(cast(&mut game, A, later, calm).is_err());
        game.begin_ending(A).unwrap();
        game.finish_ending().unwrap();
        assert_eq!(game.facts.spell_locks, [false, false]);
    }
}

#[test]
#[ignore = "requires all signed V136 tournament sideboard effects"]
fn v136_decree_of_focus_rechecks_fury_spell_and_combat_threats() {
    let raw = archive();
    let pack = read_pack(&raw).unwrap();
    for counter_threat in [false, true] {
        let mut game = setup(&pack);
        let site = game.zones().fields[0];
        let target = place(&mut game, "riftbound:veteran-poro", B, site);
        let peer = place(&mut game, "riftbound:veteran-poro", B, site);
        let incinerate = hand(&mut game, "riftbound:incinerate", A);
        let focus = hand(&mut game, "riftbound:decree-of-focus", B);
        let defy = hand(&mut game, "riftbound:defy", B);
        let might = pack_symbol(game.pack, "stat", "might").unwrap();
        let threat = cast(&mut game, A, incinerate, target).unwrap();
        assert_eq!(submit_pass(&mut game, A), Window::SpellPriority(B));
        assert!(cast(&mut game, B, focus, peer).is_err());
        let id = cast(&mut game, B, focus, target).unwrap();
        if counter_threat {
            let counter = chain_counter(&mut game, B, defy, incinerate, None);
            resolve(&mut game, counter);
        }
        resolve(&mut game, id);
        assert_eq!(
            game.view().derived_stat(target, might),
            Some(if counter_threat { 2 } else { 6 })
        );
        if !counter_threat {
            resolve(&mut game, threat);
        }
    }
    let mut game = setup(&pack);
    let [site, away] = game.zones().fields;
    let threatened = place(&mut game, "riftbound:veteran-poro", A, site);
    let distant = place(&mut game, "riftbound:veteran-poro", A, away);
    let fury = place(&mut game, "riftbound:battering-ram", B, site);
    assert!(game.view().printed_domains(fury).unwrap().contains(&"fury"));
    let focus = hand(&mut game, "riftbound:decree-of-focus", A);
    combat(&mut game, site);
    assert!(cast(&mut game, A, focus, distant).is_err());
    let id = cast(&mut game, A, focus, threatened).unwrap();
    resolve(&mut game, id);
    let might = pack_symbol(game.pack, "stat", "might").unwrap();
    assert_eq!(game.view().derived_stat(threatened, might), Some(6));
}
