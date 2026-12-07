use tcg_pack::game_pack::PackBytes;

use super::*;
use crate::{resources::RuneDomain, spells::SpellTargetResponse};

#[test]
#[ignore = "requires real V136 Guardian Angel and Hourglass"]
fn v136_guardian_angel_follows_its_host_and_resumes_combat_replacement() {
    use crate::{
        battlefield_effects::ReplacementKind,
        combat::{AssignmentRules, CombatProgress},
        combat_apply::OrdinaryCombat,
    };

    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel(&pack, DECK);
    let zones = duel.zones();
    let hand = zones.owned(A, SeatZone::Hand).unwrap();
    let base = zones.owned(A, SeatZone::Base).unwrap();
    let trash = zones.owned(A, SeatZone::Trash).unwrap();
    let site = zones.fields[0];
    let host = place(&mut duel, "riftbound:veteran-poro", A, base);
    let defender = place(&mut duel, "riftbound:tryndamere-barbarian", B, site);
    duel.fields[0].controller = Some(B);
    duel.sync_site_controllers();
    fund(&mut duel, A);
    let mut objects = Vec::new();
    for card in ["riftbound:guardian-angel", "riftbound:zhonya-s-hourglass"] {
        let source = place(&mut duel, card, A, hand);
        let id = duel
            .deploy(DeploymentChoice {
                actor: A,
                source,
                destination: base,
                accelerate: false,
            })
            .unwrap();
        let ChainProgress::CleaningUp {
            entered: Some(entry),
            ..
        } = duel
            .begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
            .unwrap()
        else {
            panic!("play protective Gear");
        };
        objects.push(entry.object);
        duel.finish_chain_cleanup(id).unwrap();
    }
    let [angel, hourglass]: [EntityRef; 2] = objects.try_into().unwrap();
    let equip = duel
        .discover_gear_activations(A)
        .unwrap()
        .into_iter()
        .find(|choice| choice.source == angel)
        .unwrap();
    let PrioritySubmission::EquipmentHost(request) = duel.select_gear_activation(equip).unwrap()
    else {
        panic!("Equip selects a host");
    };
    let option = choose(&duel, host);
    let id = duel
        .submit_equipment_host(A, PriorityResponse { request, option })
        .unwrap();
    pass_to_resolution(&mut duel, A, id);
    assert_eq!(
        duel.advance_effect(64).unwrap(),
        ChainProgress::CleaningUp { id, entered: None }
    );
    duel.finish_chain_cleanup(id).unwrap();

    let routes = |_: &WorldState, _: MoveRoute| RouteRule::default();
    let mut movement = duel
        .prepare_move(
            MoveCommand {
                actor: A,
                destination: site,
            },
            routes,
        )
        .unwrap();
    let MoveCommit::Applied(moved) = duel.commit_move(&mut movement, &[0], routes).unwrap() else {
        panic!("ordinary combat movement");
    };
    duel.capture_moved(moved).unwrap();
    assert_eq!(duel.entity_zone(angel), Some(site));
    assert!(duel.open_move_showdown(moved, false).unwrap());
    assert_eq!(submit_pass(&mut duel, A), Window::ShowdownFocus(B));
    assert_eq!(submit_pass(&mut duel, B), Window::FinishShowdown);
    let rules = AssignmentRules::default();
    let roster = duel.combat_roster().unwrap();
    let mut combat = duel.prepare_combat_assignment(rules).unwrap();
    let CombatProgress::Resolved(outcome) = combat.advance().unwrap() else {
        panic!("single defenders have forced assignment");
    };
    let input = CombatInput {
        showdown: ShowdownStart {
            battlefield: site,
            attacker: A,
            previous_controller: Some(B),
            combat: true,
        },
        roster: &roster,
        outcome,
        rules,
    };
    assert!(duel.apply_combat(input, &OrdinaryCombat).is_err());
    assert_eq!(duel.entity_zone(host), Some(site));
    assert_eq!(
        duel.counter(host, duel.rules.combat.damage_counter()),
        Some(0)
    );
    let PriorityPrompt::CombatDeathReplacement { request, actor: A } =
        duel.open_priority(routes, &[]).unwrap()
    else {
        panic!("controller orders the combat replacements");
    };
    assert!(duel.observe(B).unwrap().death_replacement().is_none());
    let view = duel.observe(A).unwrap();
    let (_, options) = view.death_replacement().unwrap();
    assert_eq!(options.len(), 2);
    let option = options
        .iter()
        .position(|candidate| {
            candidate.kind == ReplacementKind::AttachedRecall && candidate.target == host
        })
        .unwrap()
        .try_into()
        .unwrap();
    let response = PriorityResponse { request, option };
    assert!(duel.submit_combat_death_replacement(B, response).is_err());
    let mut branch = duel.clone();
    for game in [&mut duel, &mut branch] {
        game.submit_combat_death_replacement(A, response).unwrap();
        let receipt = game.apply_combat(input, &OrdinaryCombat).unwrap();
        assert!(receipt.deaths.is_empty());
        assert_eq!(
            receipt.death_replacements.applied[0].choice.kind,
            ReplacementKind::AttachedRecall
        );
        game.capture_combat_deaths(&receipt).unwrap();
        assert_eq!(game.entity_zone(host), Some(base));
        assert_eq!(game.entity_zone(defender), Some(site));
        assert_eq!(game.world().locate(angel.entity).unwrap().zone, trash);
        assert_eq!(game.entity_zone(hourglass), Some(base));
        assert_eq!(
            game.combat_victory(&receipt).unwrap().unwrap().winner,
            Some(B)
        );
        assert!(game.update_showdown_control().unwrap().conquer.is_none());
        game.finish_showdown().unwrap();
    }
}

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const DECK: &str = include_str!("../../../../decks/reference/tournament/budapest-ornn.json");

fn archive() -> PackBytes {
    let bytes =
        fs::read(std::env::var_os("TCG_RIFTBOUND_TOURNAMENT_DEATH_COST_PACK").unwrap()).unwrap();
    let mut aligned = PackBytes::with_capacity(bytes.len());
    aligned.extend_from_slice(&bytes);
    aligned
}

fn fund(duel: &mut Duel<'_, Xoshiro256PlusPlus>, seat: SeatId) {
    duel.resources
        .set(seat, duel.rules.runes.energy(), 20)
        .unwrap();
    for domain in RuneDomain::ALL {
        duel.resources
            .set(seat, duel.rules.runes.power(domain), 4)
            .unwrap();
    }
}

fn pass_to_resolution(duel: &mut Duel<'_, Xoshiro256PlusPlus>, actor: SeatId, id: ChainId) {
    let opponent = SeatId::new(actor.index() ^ 1).unwrap();
    assert_eq!(submit_pass(duel, actor), Window::SpellPriority(opponent));
    assert_eq!(submit_pass(duel, opponent), Window::ReadyToResolve(id));
    duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
        .unwrap();
}

fn choose(duel: &Duel<'_, Xoshiro256PlusPlus>, card: EntityRef) -> u16 {
    let observation = duel.observe(A).unwrap();
    observation
        .candidates()
        .unwrap()
        .iter()
        .position(|candidate| {
            candidate
                .subject
                .and_then(|handle| observation.observer.resolve_handle(duel.world(), handle))
                == Some(card)
        })
        .unwrap()
        .try_into()
        .unwrap()
}

#[test]
#[ignore = "requires real V136 Get Excited"]
fn v136_get_excited_discards_privately_and_uses_printed_energy() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    for target_returns in [false, true] {
        let mut duel = setup_duel(&pack, DECK);
        let zones = duel.zones();
        let hand = zones.owned(A, SeatZone::Hand).unwrap();
        let trash = zones.owned(A, SeatZone::Trash).unwrap();
        let source = place(&mut duel, "riftbound:get-excited", A, hand);
        let donor = place(&mut duel, "riftbound:vengeance", A, hand);
        let victim = place(
            &mut duel,
            "riftbound:tryndamere-barbarian",
            B,
            zones.fields[0],
        );
        fund(&mut duel, A);
        fund(&mut duel, B);
        let id = duel
            .cast(SpellChoice {
                actor: A,
                source,
                targets: &[vec![victim]],
                chain_target: None,
            })
            .unwrap();
        if target_returns {
            assert_eq!(submit_pass(&mut duel, A), Window::SpellPriority(B));
            let retreat = place(
                &mut duel,
                "riftbound:retreat",
                B,
                zones.owned(B, SeatZone::Hand).unwrap(),
            );
            duel.rebuild_observers(None).unwrap();
            let reaction = duel
                .cast(SpellChoice {
                    actor: B,
                    source: retreat,
                    targets: &[vec![victim]],
                    chain_target: None,
                })
                .unwrap();
            pass_to_resolution(&mut duel, B, reaction);
            assert_eq!(
                duel.advance_effect(64).unwrap(),
                ChainProgress::CleaningUp {
                    id: reaction,
                    entered: None
                }
            );
            assert_eq!(
                duel.finish_chain_cleanup(reaction).unwrap(),
                Window::SpellPriority(A)
            );
        }
        pass_to_resolution(&mut duel, A, id);
        assert!(matches!(
            duel.advance_effect(64).unwrap(),
            ChainProgress::Effect(Progress::NeedChoice(_))
        ));
        let view = duel.observe(A).unwrap();
        let request = view.hand_selection_request().unwrap();
        assert_eq!(
            view.choice_schema(),
            Some(ChoiceSchema::Set { min: 1, max: 1 })
        );
        assert!(duel.observe(B).unwrap().hand_selection_request().is_none());
        let options = [choose(&duel, donor)];
        assert!(
            duel.submit_hand_selection(
                B,
                SpellTargetResponse {
                    request,
                    options: &options
                }
            )
            .is_err()
        );
        duel.submit_hand_selection(
            A,
            SpellTargetResponse {
                request,
                options: &options,
            },
        )
        .unwrap();
        assert_eq!(
            duel.advance_effect(64).unwrap(),
            ChainProgress::CleaningUp { id, entered: None }
        );
        duel.finish_chain_cleanup(id).unwrap();
        assert_eq!(duel.world().locate(donor.entity).unwrap().zone, trash);
        assert_eq!(
            duel.counter(victim, duel.rules.combat.damage_counter()),
            (!target_returns).then_some(4)
        );
    }
}

#[test]
#[ignore = "requires real V136 Guardian Angel"]
fn v136_guardian_angel_equips_and_recalls_only_its_attached_host() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel(&pack, DECK);
    let zones = duel.zones();
    let hand = zones.owned(A, SeatZone::Hand).unwrap();
    let base = zones.owned(A, SeatZone::Base).unwrap();
    let trash = zones.owned(A, SeatZone::Trash).unwrap();
    let field = zones.fields[0];
    let angel = place(&mut duel, "riftbound:guardian-angel", A, hand);
    let host = place(&mut duel, "riftbound:veteran-poro", A, field);
    let other = place(&mut duel, "riftbound:veteran-poro", A, base);
    fund(&mut duel, A);
    let id = duel
        .deploy(DeploymentChoice {
            actor: A,
            source: angel,
            destination: base,
            accelerate: false,
        })
        .unwrap();
    let ChainProgress::CleaningUp {
        entered: Some(entry),
        ..
    } = duel
        .begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
        .unwrap()
    else {
        panic!("Guardian Angel enters through the usual Gear play");
    };
    let angel = entry.object;
    duel.finish_chain_cleanup(id).unwrap();
    let routes = |_: &WorldState, _: MoveRoute| RouteRule::default();
    let PriorityPrompt::Choice { request, actor: A } = duel.open_priority(routes, &[]).unwrap()
    else {
        panic!("Equip is available at main priority");
    };
    let view = duel.observe(A).unwrap();
    let option = view
        .candidates()
        .unwrap()
        .iter()
        .position(|candidate| {
            candidate.kind == PriorityActionKind::ActivateGear as u16
                && candidate
                    .subject
                    .and_then(|handle| view.observer.resolve_handle(duel.world(), handle))
                    == Some(angel)
        })
        .unwrap()
        .try_into()
        .unwrap();
    let PrioritySubmission::EquipmentHost(request) = duel
        .submit_priority(A, PriorityResponse { request, option }, routes)
        .unwrap()
    else {
        panic!("Equip declares a separate friendly Unit target");
    };
    let option = choose(&duel, host);
    let id = duel
        .submit_equipment_host(A, PriorityResponse { request, option })
        .unwrap();
    pass_to_resolution(&mut duel, A, id);
    assert_eq!(
        duel.advance_effect(64).unwrap(),
        ChainProgress::CleaningUp { id, entered: None }
    );
    duel.finish_chain_cleanup(id).unwrap();
    let might = pack_symbol(pack.body, "stat", "might").unwrap();
    assert_eq!(duel.derived_stat(host, might), Some(3));
    assert_eq!(duel.derived_stat(other, might), Some(2));

    let vengeance = place(&mut duel, "riftbound:vengeance", A, hand);
    let id = duel
        .cast(SpellChoice {
            actor: A,
            source: vengeance,
            targets: &[vec![host]],
            chain_target: None,
        })
        .unwrap();
    pass_to_resolution(&mut duel, A, id);
    assert_eq!(
        duel.advance_effect(64).unwrap(),
        ChainProgress::CleaningUp { id, entered: None }
    );
    duel.finish_chain_cleanup(id).unwrap();
    assert_eq!(duel.entity_zone(host), Some(base));
    assert_eq!(
        duel.world().resolve_entity(host).unwrap().orientation,
        crate::turn::EXHAUSTED
    );
    assert_eq!(duel.derived_stat(host, might), Some(2));
    assert_eq!(duel.world().locate(angel.entity).unwrap().zone, trash);
}

#[test]
#[ignore = "requires real V136 Rampage, Ezreal Prodigy, and Sandswept Tomb"]
fn v136_rampage_elects_its_optional_cost_once_and_uses_updated_might() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let tomb_deck = DECK.replace("riftbound:veiled-temple", "riftbound:sandswept-tomb");
    for (pay, power, legend_rebate, site_rebate, expected_damage) in [
        (false, 1, false, false, 2),
        (true, 1, false, false, 4),
        (false, 0, false, false, 2),
        (true, 0, true, false, 4),
        (true, 0, false, true, 4),
    ] {
        let mut duel = setup_duel(&pack, if site_rebate { &tomb_deck } else { DECK });
        let zones = duel.zones();
        let hand = zones.owned(A, SeatZone::Hand).unwrap();
        let base = zones.owned(A, SeatZone::Base).unwrap();
        let source = place(&mut duel, "riftbound:rampage", A, hand);
        let friendly = place(
            &mut duel,
            "riftbound:veteran-poro",
            A,
            if site_rebate { zones.fields[0] } else { base },
        );
        let victim = place(
            &mut duel,
            "riftbound:tryndamere-barbarian",
            B,
            zones.fields[0],
        );
        if legend_rebate {
            place(&mut duel, "riftbound:ezreal-prodigy", A, base);
        }
        fund(&mut duel, A);
        duel.resources
            .set(A, duel.rules.runes.power(RuneDomain::Body), power)
            .unwrap();
        let routes = |_: &WorldState, _: MoveRoute| RouteRule::default();
        let PriorityPrompt::Choice { request, actor: A } = duel.open_priority(routes, &[]).unwrap()
        else {
            panic!("the signed spell is available at main priority");
        };
        let option = choose(&duel, source);
        let PrioritySubmission::OptionalSpellCost(request) = duel
            .submit_priority(A, PriorityResponse { request, option }, routes)
            .unwrap()
        else {
            panic!("the optional component is elected before the pair");
        };
        let options = duel.observe(A).unwrap().candidates().unwrap();
        assert_eq!(
            options
                .iter()
                .any(|option| option.kind == PAY_OPTIONAL_SPELL_COST),
            legend_rebate || site_rebate || power != 0
        );
        let option = options
            .iter()
            .position(|option| {
                option.kind
                    == if pay {
                        PAY_OPTIONAL_SPELL_COST
                    } else {
                        SKIP_OPTIONAL_SPELL_COST
                    }
            })
            .unwrap()
            .try_into()
            .unwrap();
        let PrioritySubmission::OrderedStrike(request) = duel
            .submit_optional_spell_cost(A, PriorityResponse { request, option })
            .unwrap()
        else {
            panic!("first target");
        };
        let option = choose(&duel, friendly);
        let PrioritySubmission::OrderedStrike(request) = duel
            .submit_ordered_strike(A, crate::spells::OrderedStrikeResponse { request, option })
            .unwrap()
        else {
            panic!("second target");
        };
        let option = choose(&duel, victim);
        let PrioritySubmission::Spell(id) = duel
            .submit_ordered_strike(A, crate::spells::OrderedStrikeResponse { request, option })
            .unwrap()
        else {
            panic!("announce");
        };
        let Item::Spell(spell) = &duel.turn.priority().chain().last().unwrap().payload else {
            panic!("expected spell");
        };
        assert_eq!(spell.execution_count(), 1);
        pass_to_resolution(&mut duel, A, id);
        assert_eq!(
            duel.advance_effect(128).unwrap(),
            ChainProgress::CleaningUp { id, entered: None }
        );
        assert_eq!(
            duel.counter(victim, duel.rules.combat.damage_counter()),
            Some(expected_damage)
        );
        assert_eq!(
            duel.resources
                .amount(A, duel.rules.runes.power(RuneDomain::Body)),
            Some(power - u32::from(pay && !legend_rebate && !site_rebate))
        );
        duel.finish_chain_cleanup(id).unwrap();
    }
}

#[test]
#[ignore = "requires the real V136 Rampage, Gold, and Navori Scout"]
fn v136_rampage_elects_its_fee_before_spending_gold_on_deflect() {
    use crate::spells::{OrderedStrikeResponse, SpellResourceResponse};

    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel(&pack, DECK);
    let zones = duel.zones();
    let base = zones.owned(A, SeatZone::Base).unwrap();
    let spell = place(
        &mut duel,
        "riftbound:rampage",
        A,
        zones.owned(A, SeatZone::Hand).unwrap(),
    );
    let ally = place(&mut duel, "riftbound:veteran-poro", A, base);
    let enemy = place(&mut duel, "riftbound:navori-scout", B, zones.fields[0]);
    let gold = place(&mut duel, "riftbound:gold", A, base);
    let runes = zones.owned(A, SeatZone::Runes).unwrap();
    let rune_deck = zones.owned(A, SeatZone::RuneDeck).unwrap();
    while let Some(&rune) = duel.world().members(runes).unwrap().first() {
        let slot = duel.world().members(rune_deck).unwrap().len() as u16;
        duel.entry
            .world
            .move_entity(
                rune,
                Location {
                    zone: rune_deck,
                    slot,
                },
                tcg_core::IncarnationChange::Preserve,
            )
            .unwrap();
    }
    let energy = duel.rules.runes.energy();
    duel.resources.set(A, energy, 3).unwrap();

    let PrioritySubmission::OptionalSpellCost(request) = choose_visible_spell(&mut duel, A, spell)
    else {
        panic!("the spell can pay Deflect with Gold after electing the optional fee");
    };
    let view = duel.observe(A).unwrap();
    let [skip] = view.candidates().unwrap() else {
        panic!("one Power cannot fund two fees");
    };
    assert_eq!(skip.kind, SKIP_OPTIONAL_SPELL_COST);
    let PrioritySubmission::SpellResources(request) = duel
        .submit_optional_spell_cost(A, PriorityResponse { request, option: 0 })
        .unwrap()
    else {
        panic!("declining the bonus still requires the Deflect payment");
    };
    let option = choose(&duel, gold);
    assert_eq!(duel.observe(A).unwrap().candidates().unwrap().len(), 1);
    let PrioritySubmission::LegendResource(credit) = duel
        .submit_spell_resources(A, SpellResourceResponse { request, option })
        .unwrap()
    else {
        panic!("pay with Gold");
    };
    assert_eq!(credit.source, gold);
    let request = duel.observe(A).unwrap().spell_resources_request().unwrap();
    let PrioritySubmission::OrderedStrike(request) = duel
        .submit_spell_resources(A, SpellResourceResponse { request, option: 0 })
        .unwrap()
    else {
        panic!("select the friendly unit");
    };
    let option = choose(&duel, ally);
    let PrioritySubmission::OrderedStrike(request) = duel
        .submit_ordered_strike(A, OrderedStrikeResponse { request, option })
        .unwrap()
    else {
        panic!("select the enemy with Deflect");
    };
    let option = choose(&duel, enemy);
    assert!(matches!(
        duel.submit_ordered_strike(A, OrderedStrikeResponse { request, option })
            .unwrap(),
        PrioritySubmission::Spell(_)
    ));
    assert_eq!(duel.resources.amount(A, credit.resource), Some(0));
}

#[test]
#[ignore = "requires real V136 Akali Deadly Weapon and Risen Altar"]
fn v136_altar_quotes_empower_and_akali_keeps_both_captured_sites() {
    use crate::triggers::target_ballot::{TriggerActionKind, TriggerTargetResponse};

    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let deck = DECK.replace("riftbound:veiled-temple", "riftbound:risen-altar");
    for (quote, leaves, decline) in [(0, false, false), (1, true, false), (0, false, true)] {
        let mut duel = setup_duel(&pack, &deck);
        let zones = duel.zones();
        let [origin, destination] = zones.fields;
        let altar = duel.entry.battlefields[0].definition;
        assert_eq!(
            pack.body.strings[pack.body.cards[altar.0 as usize].card_id.to_native() as usize]
                .as_str(),
            "riftbound:risen-altar"
        );
        let akali = place(&mut duel, "riftbound:akali-deadly-weapon", A, origin);
        let inlet = place(&mut duel, "riftbound:tryndamere-barbarian", A, origin);
        let outlet = place(&mut duel, "riftbound:tryndamere-barbarian", A, destination);
        let outside = place(
            &mut duel,
            "riftbound:veteran-poro",
            A,
            zones.owned(A, SeatZone::Base).unwrap(),
        );
        let retreat = leaves.then(|| {
            place(
                &mut duel,
                "riftbound:retreat",
                A,
                zones.owned(A, SeatZone::Hand).unwrap(),
            )
        });
        duel.fields[0].controller = Some(A);
        duel.fields[1].controller = Some(A);
        duel.sync_site_controllers();
        fund(&mut duel, A);
        let routes = |_: &WorldState, _: MoveRoute| RouteRule {
            allow_between_fields: true,
            ..RouteRule::default()
        };
        let PriorityPrompt::Choice { request, actor: A } = duel.open_priority(routes, &[]).unwrap()
        else {
            panic!("ordinary main priority");
        };
        let view = duel.observe(A).unwrap();
        let option = view
            .candidates()
            .unwrap()
            .iter()
            .position(|candidate| {
                candidate.kind == PriorityActionKind::ActivateGear as u16
                    && candidate
                        .subject
                        .and_then(|handle| view.observer.resolve_handle(duel.world(), handle))
                        == Some(akali)
            })
            .unwrap()
            .try_into()
            .unwrap();
        let PrioritySubmission::EmpowerCost(request) = duel
            .submit_priority(A, PriorityResponse { request, option }, routes)
            .unwrap()
        else {
            panic!("Risen Altar offers both local Empower discounts");
        };
        assert!(duel.observe(B).unwrap().empower_cost_request().is_none());
        assert_eq!(
            duel.observe(A)
                .unwrap()
                .candidates()
                .unwrap()
                .iter()
                .map(|option| (option.aux, option.cost_ref))
                .collect::<Vec<_>>(),
            [(1, 1), (2, 0)]
        );
        let might = pack_symbol(pack.body, "stat", "might").unwrap();
        let before = duel.derived_stat(akali, might).unwrap();
        let id = duel
            .submit_empower_cost(
                A,
                PriorityResponse {
                    request,
                    option: quote,
                },
            )
            .unwrap();
        pass_to_resolution(&mut duel, A, id);
        assert_eq!(
            duel.advance_effect(64).unwrap(),
            ChainProgress::CleaningUp { id, entered: None }
        );
        duel.finish_chain_cleanup(id).unwrap();
        assert_eq!(duel.derived_stat(akali, might), Some(before + 1));

        let mut movement = duel
            .prepare_move(
                MoveCommand {
                    actor: A,
                    destination,
                },
                routes,
            )
            .unwrap();
        let index = movement
            .candidates()
            .iter()
            .position(|option| option.unit == akali)
            .unwrap()
            .try_into()
            .unwrap();
        let MoveCommit::Applied(receipt) =
            duel.commit_move(&mut movement, &[index], routes).unwrap()
        else {
            panic!("committed move");
        };
        duel.capture_moved(receipt).unwrap();
        let [capture] = duel.pending_triggers() else {
            panic!("one captured route");
        };
        let offers = duel
            .rules
            .triggers
            .target_offers(capture, &duel.view(), &TargetBindings::new())
            .unwrap();
        assert!(offers[0].candidates.contains(&inlet));
        assert!(offers[0].candidates.contains(&outlet));
        assert!(!offers[0].candidates.contains(&outside));
        duel.begin_trigger_placement().unwrap();
        let Some(PriorityPrompt::TriggerTarget(TriggerTargetPrompt {
            request,
            actor: A,
            stage: TriggerTargetStage::Target,
        })) = duel.open_trigger_targets(A, 0).unwrap()
        else {
            panic!("one ballot presents targets and decline");
        };
        assert!(duel.observe(B).unwrap().candidates().is_none());
        let option = duel
            .observe(A)
            .unwrap()
            .candidates()
            .unwrap()
            .iter()
            .position(|action| {
                if decline {
                    action.kind == TriggerActionKind::Decline as u16 && action.subject.is_none()
                } else {
                    action.kind == TriggerActionKind::Target as u16
                        && action
                            .subject
                            .and_then(|handle| duel.visible_choice_entity(A, handle))
                            == Some(inlet)
                }
            })
            .unwrap();
        let TriggerTargetSubmission::Finished { chain, .. } = duel
            .submit_trigger_target(
                A,
                TriggerTargetResponse {
                    request,
                    option: option.try_into().unwrap(),
                },
            )
            .unwrap()
        else {
            panic!("the movement declaration has no additional cost");
        };
        if decline {
            assert!(chain.is_none());
            assert!(duel.pending_triggers().is_empty());
            assert_eq!(
                duel.counter(inlet, duel.rules.combat.damage_counter()),
                Some(0)
            );
            continue;
        }
        let id = chain.unwrap();
        if let Some(retreat) = retreat {
            let id = duel
                .cast(SpellChoice {
                    actor: A,
                    source: retreat,
                    targets: &[vec![akali]],
                    chain_target: None,
                })
                .unwrap();
            pass_to_resolution(&mut duel, A, id);
            assert_eq!(
                duel.advance_effect(64).unwrap(),
                ChainProgress::CleaningUp { id, entered: None }
            );
            duel.finish_chain_cleanup(id).unwrap();
        }
        pass_to_resolution(&mut duel, A, id);
        assert_eq!(
            duel.advance_effect(128).unwrap(),
            ChainProgress::CleaningUp { id, entered: None }
        );
        duel.finish_chain_cleanup(id).unwrap();
        assert_eq!(
            duel.counter(inlet, duel.rules.combat.damage_counter()),
            Some(if leaves { 1 } else { 2 })
        );
    }
}
