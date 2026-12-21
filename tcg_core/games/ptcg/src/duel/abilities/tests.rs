use super::*;
use crate::{
    SetupProgress,
    combat::{SLEEP, Technique},
    setup::tests::{ReplayRng, archived, drive_seed_2402_opening},
};

#[test]
fn unknown_ability_parameters_fail_closed() {
    assert_eq!(Ability::parse("festival", 0, 0), Some(Ability::Festival));
    assert_eq!(
        Ability::parse("search", 3, 15),
        Some(Ability::Search(3, 15))
    );
    assert_eq!(Ability::parse("search", 4, 15), None);
    assert_eq!(Ability::parse("draw", 1, 1), Some(Ability::Draw(1, 1)));
    assert_eq!(Ability::parse("draw", 1, 2), None);
    assert_eq!(Ability::parse("draw", 30, 0), None);
    assert_eq!(Ability::parse("unknown", 0, 0), None);
    assert_eq!(
        Ability::parse("attach_hand", 5, 2),
        Some(Ability::AttachHand(5, 2))
    );
}

type Fixture = Duel<'static, ReplayRng>;

#[test]
#[ignore = "requires the SHA-pinned Expanded candidate at TCG_PTCG_SETUP_PACK"]
fn pumpkin_reaction_offers_only_opaque_hand_positions() {
    let mut game = fixture();
    let target = game.active(B).unwrap();
    let source = game.active(A).unwrap();
    let before = game.members(A, ZoneKind::Hand).to_vec();
    set_ability(&mut game, target, Ability::AfterDamage(6));
    game.damage[entity_index(target)] = game.max_hp(target).unwrap();
    game.combat.by_damage[entity_index(target)] = true;
    game.transact(|duel| {
        duel.on_damaged(A, source, target)?;
        duel.knockouts(false)
    })
    .unwrap();
    let choice = game.observe(B).unwrap().choice.unwrap();
    assert_eq!(choice.options.len(), before.len());
    assert!(
        choice
            .options
            .iter()
            .all(|option| option.subject.is_none() && option.target.is_none())
    );
    game.submit(B, choice.id, DuelAnswer::Set(vec![0, 1]))
        .unwrap();
    assert_eq!(game.members(A, ZoneKind::Hand), &before[2..]);
    assert!(matches!(game.turn.phase, Phase::Prizes(A, _)));
}

#[test]
#[ignore = "requires the SHA-pinned Expanded candidate at TCG_PTCG_SETUP_PACK"]
fn healing_chooses_exactly_one_condition_and_retains_the_other() {
    let mut game = fixture();
    let source = game.active(A).unwrap();
    set_ability(&mut game, source, Ability::Arrival(28));
    game.damage[entity_index(source)] = 40;
    game.inflict_status(source, BURN | POISON).unwrap();
    game.arrival_ability(A, source, false).unwrap();
    game.advance().unwrap();
    let id = game.observe(A).unwrap().choice.unwrap().id;
    game.submit(A, id, DuelAnswer::Set(vec![0])).unwrap();
    let choice = game.observe(A).unwrap().choice.unwrap();
    assert_eq!(choice.options.len(), 2);
    game.submit(A, choice.id, DuelAnswer::Set(vec![0])).unwrap();
    assert_eq!(game.combat.conditions[entity_index(source)].flags, BURN);
    assert_eq!(game.damage[entity_index(source)], 10);
}

#[test]
#[ignore = "requires the SHA-pinned Expanded candidate at TCG_PTCG_SETUP_PACK"]
fn an_active_only_suppressor_releases_the_target_after_switch() {
    let mut game = fixture();
    let target = game.active(A).unwrap();
    let source = game.active(B).unwrap();
    let replacement = game.members(B, ZoneKind::Bench)[0];
    set_ability(&mut game, target, Ability::Draw(1, 0));
    set_ability(&mut game, source, Ability::Suppress(1));
    let mut disabled = game.pokemon_raw(target).unwrap().clone();
    disabled.ability = Ability::None;
    game.without_abilities
        .insert(game.definition(target).unwrap(), disabled);
    assert_eq!(game.pokemon(target).unwrap().ability, Ability::None);
    assert_eq!(
        game.pokemon_raw(target).unwrap().ability,
        Ability::Draw(1, 0)
    );
    game.ability_switch(B, replacement).unwrap();
    assert_eq!(game.pokemon(target).unwrap().ability, Ability::Draw(1, 0));
}

#[test]
#[ignore = "requires the SHA-pinned Expanded candidate at TCG_PTCG_SETUP_PACK"]
fn stargazing_keeps_the_selected_opposing_card_on_top() {
    let mut game = fixture();
    let source = game.active(A).unwrap();
    set_ability(&mut game, source, Ability::Search(1, 38));
    let deck = game.members(B, ZoneKind::Deck).to_vec();
    game.transact(|d| d.activate_ability(A, source, source))
        .unwrap();
    let choice = game.observe(A).unwrap().choice.unwrap();
    assert_eq!(choice.options.len(), 2);
    assert!(game.observe(B).unwrap().choice.is_none());
    game.submit(A, choice.id, DuelAnswer::Set(vec![1])).unwrap();
    assert_eq!(game.members(B, ZoneKind::Deck).first(), Some(&deck[1]));
    assert_eq!(game.members(B, ZoneKind::Deck).last(), Some(&deck[0]));
}

#[test]
#[ignore = "requires the SHA-pinned Expanded candidate at TCG_PTCG_SETUP_PACK"]
fn memory_attack_keeps_the_donors_identity_separate_from_the_attacker() {
    let mut game = fixture();
    let source = game.active(B).unwrap();
    let donor = game.members(B, ZoneKind::Bench)[0];
    set_ability(&mut game, source, Ability::SharedAttack(1));
    game.turn.number = 4;
    game.turn.actor = B;
    let mut options = vec![];
    game.shared_attacks(B, source, &[Element::Wild; 8], &mut options)
        .unwrap();
    assert!(
        options
            .iter()
            .any(|d| matches!(d,Decision::Attack{source:s,index:0}if *s==donor))
    );
    let code = Fixture::attack_code(source, donor, 0);
    assert_ne!(code, 0);
    assert_eq!(
        game.read_attack(source, code).unwrap(),
        game.pokemon(donor).unwrap().attacks[0]
    );
}

#[test]
#[ignore = "requires the SHA-pinned Expanded candidate at TCG_PTCG_SETUP_PACK"]
fn shared_moves_pay_with_active_energy_and_resolve_with_the_correct_attacker() {
    for mode in [1, 2] {
        let mut game = fixture();
        game.turn.number = 4;
        game.turn.actor = B;
        let original = game.active(B).unwrap();
        let bench = game.members(B, ZoneKind::Bench)[0];
        let (attacker, donor) = if mode == 1 {
            set_ability(&mut game, original, Ability::SharedAttack(1));
            (original, bench)
        } else {
            set_ability(&mut game, bench, Ability::SharedAttack(2));
            let new = game.members(B, ZoneKind::Hand)[0];
            let evolution = game.definition(original).unwrap();
            game.world.set_definition(new, evolution).unwrap();
            game.place_evolution(B, ZoneKind::Hand, new, original)
                .unwrap();
            (new, original)
        };
        let key = game.pool.definition("ptcg:sv1-196").unwrap();
        let mut printed = game.pokemon(donor).unwrap().clone();
        printed.attacks[0] = Attack {
            name: "共享的招式",
            damage: 10,
            total: 1,
            cost: [0; 8],
            technique: Technique::Hit,
        };
        game.rules.insert(key, CardRules::Pokemon(printed));
        game.world.set_definition(donor, key).unwrap();
        let mut options = vec![];
        game.shared_attacks(B, attacker, &[], &mut options).unwrap();
        assert!(
            !options
                .iter()
                .any(|d| matches!(d,Decision::Attack{source,index:0}if *source==donor))
        );
        let energy = game.members(B, ZoneKind::Hand)[0];
        let card = game.pool.definition("ptcg:sve-4").unwrap();
        game.rules
            .insert(card, CardRules::Energy(Element::Lightning));
        game.world.set_definition(energy, card).unwrap();
        game.attach_energy(B, ZoneKind::Hand, energy, attacker)
            .unwrap();
        game.advance().unwrap();
        let choice = game.observe(B).unwrap().choice.unwrap();
        let pos = game
            .pending
            .as_ref()
            .unwrap()
            .decisions
            .iter()
            .position(|d| matches!(d,Decision::Attack{source,index:0} if *source==donor))
            .unwrap();
        game.submit(B, choice.id, DuelAnswer::Option(pos as u16))
            .unwrap();
        assert!(game.events.iter().any(|notice|matches!(notice.event,DuelEvent::AttackDeclared{seat:B,card,attack:"共享的招式"} if card==game.definition(attacker).unwrap())));
        assert_eq!(game.active(B).unwrap(), attacker);
        assert!(game.damage[entity_index(game.active(A).unwrap())] > 0);
        assert_eq!(game.combat.history.donor, None);
    }
}

#[test]
#[ignore = "requires the SHA-pinned Expanded candidate at TCG_PTCG_SETUP_PACK"]
fn damp_removes_the_ability_and_does_not_affect_a_suppressed_holder() {
    let mut game = fixture();
    let target = game.active(A).unwrap();
    let holder = game.active(B).unwrap();
    set_ability(&mut game, target, Ability::SelfBomb(50));
    set_ability(&mut game, holder, Ability::Damp);
    let mut copy = game.pokemon_raw(target).unwrap().clone();
    copy.ability = Ability::None;
    game.without_abilities
        .insert(game.definition(target).unwrap(), copy);
    assert_eq!(game.pokemon(target).unwrap().ability, Ability::None);
    assert!(game.activate_ability(A, target, holder).is_err());
    set_ability(&mut game, holder, Ability::None);
    assert_eq!(game.pokemon(target).unwrap().ability, Ability::SelfBomb(50));
}

#[test]
#[ignore = "requires the SHA-pinned Expanded candidate at TCG_PTCG_SETUP_PACK"]
fn hydreigon_distributes_two_chosen_cards_then_discards_only_the_remainder() {
    let mut game = fixture();
    game.turn.actor = B;
    let source = game.active(B).unwrap();
    let bench = game.members(B, ZoneKind::Bench)[0];
    set_ability(&mut game, source, Ability::Search(3, 26));
    let deck = game.members(B, ZoneKind::Deck).to_vec();
    let key = game.pool.definition("ptcg:sv1-196").unwrap();
    game.rules.insert(key, CardRules::Energy(Element::Grass));
    for &id in &deck[..3] {
        game.world.set_definition(id, key).unwrap();
    }
    game.transact(|duel| duel.activate_ability(B, source, source))
        .unwrap();
    assert!(game.observe(A).unwrap().choice.is_none());
    for answer in [vec![0, 2], vec![0], vec![1]] {
        let id = game.observe(B).unwrap().choice.unwrap().id;
        game.submit(B, id, DuelAnswer::Set(answer)).unwrap();
    }
    assert_eq!(game.members(B, ZoneKind::Deck), &deck[3..]);
    assert!(game.members(B, ZoneKind::Discard).contains(&deck[1]));
    assert!(game.attached(B, source).contains(&deck[0]));
    assert!(game.attached(B, bench).contains(&deck[2]));
}

#[test]
#[ignore = "requires the SHA-pinned Expanded candidate at TCG_PTCG_SETUP_PACK"]
fn counter_reaction_belongs_to_defender_and_precedes_prizes() {
    let mut game = fixture();
    let target = game.active(B).unwrap();
    let source = game.active(A).unwrap();
    set_ability(&mut game, target, Ability::AfterDamage(2));
    let key = game.pool.definition("ptcg:sv1-196").unwrap();
    let energy = game.members(A, ZoneKind::Hand)[0];
    game.rules.insert(key, CardRules::Energy(Element::Grass));
    game.world.set_definition(energy, key).unwrap();
    game.attach_basic(A, ZoneKind::Hand, energy, source)
        .unwrap();
    game.damage[entity_index(target)] = game.max_hp(target).unwrap();
    game.combat.by_damage[entity_index(target)] = true;
    game.transact(|duel| {
        duel.on_damaged(A, source, target)?;
        duel.knockouts(false)
    })
    .unwrap();
    assert!(game.observe(A).unwrap().choice.is_none());
    let id = game.observe(B).unwrap().choice.unwrap().id;
    game.submit(B, id, DuelAnswer::Set(vec![0])).unwrap();
    assert!(game.members(A, ZoneKind::Discard).contains(&energy));
    assert!(game.members(B, ZoneKind::Discard).contains(&target));
    assert!(matches!(game.turn.phase, Phase::Prizes(A, _)));
}

#[test]
#[ignore = "requires the SHA-pinned Expanded candidate at TCG_PTCG_SETUP_PACK"]
fn festival_strikes_again_only_after_prizes_and_promotion() {
    let mut game = fixture();
    let attacker = game.active(A).unwrap();
    let target = game.active(B).unwrap();
    game.turn.number = 3;
    set_ability(&mut game, attacker, Ability::Festival);
    let key = game.definition(attacker).unwrap();
    let Some(CardRules::Pokemon(p)) = game.rules.get_mut(&key) else {
        unreachable!()
    };
    p.attacks[0].cost = [0; 8];
    p.attacks[0].total = 0;
    p.attacks[0].damage = 10;
    p.attacks[0].technique = Technique::Hit;
    let stadium_card = game.members(A, ZoneKind::Hand)[0];
    let unique = game
        .pool
        .definition("ptcg:me2pt5-2")
        .unwrap_or_else(|| game.definition(stadium_card).unwrap());
    game.world.set_definition(stadium_card, unique).unwrap();
    game.rules
        .insert(unique, CardRules::Stadium(stadium::Stadium::Festival));
    game.move_cards(A, ZoneKind::Hand, ZoneKind::Stadium, &[stadium_card])
        .unwrap();
    game.damage[entity_index(target)] = game.max_hp(target).unwrap() - 10;
    game.accept(
        A,
        &[Decision::Attack {
            source: attacker,
            index: 0,
        }],
    )
    .unwrap();
    assert!(matches!(game.turn.phase, Phase::Prizes(A, _)));
    let prize = game.members(A, ZoneKind::Prize)[0];
    game.accept(
        A,
        &[Decision::Prize {
            card: prize,
            position: 0,
        }],
    )
    .unwrap();
    assert!(matches!(game.turn.phase, Phase::Promote(B)));
    let next = game.members(B, ZoneKind::Bench)[0];
    game.accept(B, &[Decision::Promote(next)]).unwrap();
    game.advance().unwrap();
    let choice = game.observe(A).unwrap().choice.unwrap();
    assert!(
        choice
            .options
            .iter()
            .all(|o| o.kind == DuelAction::Attack as u16 || o.kind == DuelAction::EndTurn as u16)
    );
    let index = choice
        .options
        .iter()
        .position(|o| o.kind == DuelAction::Attack as u16)
        .unwrap();
    game.submit(A, choice.id, DuelAnswer::Option(index as u16))
        .unwrap();
    assert_eq!(game.damage[entity_index(next)], 10);
    assert!(!game.combat.conditions[entity_index(attacker)].festival_pending);
}

#[test]
#[ignore = "requires the SHA-pinned Expanded candidate at TCG_PTCG_SETUP_PACK"]
fn drum_search_requires_a_festival_lead_not_a_stadium_and_keeps_card_private() {
    let mut game = fixture();
    game.turn.actor = B;
    let active = game.active(B).unwrap();
    let source = game.members(B, ZoneKind::Bench)[0];
    set_ability(&mut game, source, Ability::Search(1, 10));
    assert!(game.activate_ability(B, source, source).is_err());
    let mut p = game.pokemon(active).unwrap().clone();
    p.ability = Ability::Festival;
    let key = game.pool.definition("ptcg:sv1-196").unwrap();
    game.rules.insert(key, CardRules::Pokemon(p));
    game.world.set_definition(active, key).unwrap();
    game.transact(|d| d.activate_ability(B, source, source))
        .unwrap();
    assert!(game.observe(A).unwrap().choice.is_none());
    let choice = game.observe(B).unwrap().choice.unwrap();
    assert_eq!(choice.schema, ChoiceSchema::Set { min: 1, max: 1 });
    assert_eq!(choice.options.len(), game.members(B, ZoneKind::Deck).len());
    assert!(
        game.observe(A)
            .unwrap()
            .board
            .cards_in(game.zones.get(B, ZoneKind::Deck).unwrap())
            .unwrap()
            .is_empty()
    );
}

#[test]
#[ignore = "requires the SHA-pinned Expanded candidate at TCG_PTCG_SETUP_PACK"]
fn optional_evolution_trigger_can_be_skipped_or_resolved_once() {
    for accept in [true, false] {
        let mut game = fixture();
        let source = game.active(A).unwrap();
        set_ability(&mut game, source, Ability::Arrival(9));
        let before = game.members(A, ZoneKind::Hand).len();
        game.arrival_ability(A, source, true).unwrap();
        game.advance().unwrap();
        let id = game.observe(A).unwrap().choice.unwrap().id;
        game.submit(
            A,
            id,
            DuelAnswer::Set(if accept { vec![0] } else { vec![] }),
        )
        .unwrap();
        assert_eq!(
            game.members(A, ZoneKind::Hand).len(),
            before + if accept { 3 } else { 0 }
        );
        assert!(!game.offer_arrival(A).unwrap());
    }
}
fn fixture() -> Fixture {
    let mut setup = drive_seed_2402_opening();
    assert_eq!(
        setup.advance().unwrap(),
        SetupProgress::FirstMain { seat: A }
    );
    Duel::from_first_main(setup.into_first_main().unwrap(), &archived()).unwrap()
}

// Give the target its own in-memory printing, leaving other copies unchanged.
fn set_ability(game: &mut Fixture, id: EntityId, ability: Ability) {
    let mut p = game.pokemon(id).unwrap().clone();
    p.ability = ability;
    p.ability_name = Some("急步");
    p.element = Element::Colorless;
    let unique = if id == game.active(A).unwrap() {
        game.pool.definition("ptcg:sv1-196").unwrap()
    } else {
        game.pool.definition("ptcg:sve-6").unwrap()
    };
    game.rules.insert(unique, CardRules::Pokemon(p));
    game.world.set_definition(id, unique).unwrap();
}

#[test]
#[ignore = "requires the SHA-pinned Expanded candidate at TCG_PTCG_SETUP_PACK"]
fn action_uses_public_menu_hides_draw_and_rolls_back_usage() {
    let mut game = fixture();
    let source = game.active(A).unwrap();
    let key = game.definition(source).unwrap();
    let Some(CardRules::Pokemon(p)) = game.rules.get_mut(&key) else {
        unreachable!()
    };
    p.ability = Ability::Draw(1, 0);
    p.ability_name = Some("急步");
    let deck = game.members(A, ZoneKind::Deck).to_vec();
    let events = game.events.len();
    let rolled_back = game.transact(|duel| {
        duel.activate_ability(A, source, source)?;
        Err::<(), _>(DuelError::InvalidWorld)
    });
    assert!(rolled_back.is_err());
    assert_eq!(game.events.len(), events);
    assert_eq!(game.members(A, ZoneKind::Deck), deck);
    assert_eq!(game.ability_turn[entity_index(source)], 0);
    game.advance().unwrap();
    let choice = game.observe(A).unwrap().choice.unwrap();
    let index = choice
        .options
        .iter()
        .position(|option| option.kind == DuelAction::Ability as u16)
        .unwrap();
    game.submit(A, choice.id, DuelAnswer::Option(index as u16))
        .unwrap();
    assert_eq!(game.members(A, ZoneKind::Deck), &deck[1..]);
    assert_eq!(game.members(A, ZoneKind::Hand).last(), Some(&deck[0]));
    assert!(game.activate_ability(A, source, source).is_err());
    assert!(game.observe(B).unwrap().events.iter().any(|event| matches!(
        event,
        DuelEvent::AbilityUsed {
            seat: A,
            ability: "急步",
            ..
        }
    )));
    assert!(!game.observe(B).unwrap().events.iter().any(|event|matches!(event,DuelEvent::ZoneMoved{seat:A,from:ZoneKind::Deck,to:ZoneKind::Hand,cards,..} if !cards.is_empty())));
}

#[test]
#[ignore = "requires the SHA-pinned Expanded candidate at TCG_PTCG_SETUP_PACK"]
fn targeted_healing_checks_owner_and_damage() {
    let mut game = fixture();
    let source = game.active(B).unwrap();
    let foe = game.active(A).unwrap();
    let target = game.members(B, ZoneKind::Bench)[0];
    set_ability(&mut game, source, Ability::Heal(30, 0));
    game.damage[entity_index(foe)] = 40;
    game.damage[entity_index(target)] = 20;
    assert!(game.activate_ability(B, source, foe).is_err());
    assert!(game.activate_ability(B, source, source).is_err());
    game.activate_ability(B, source, target).unwrap();
    assert_eq!(game.damage[entity_index(foe)], 40);
    assert_eq!(game.damage[entity_index(target)], 0);
}

#[test]
#[ignore = "requires the SHA-pinned Expanded candidate at TCG_PTCG_SETUP_PACK"]
fn shared_strike_orders_boost_protection_pierce_and_counterattack() {
    let mut game = fixture();
    let source = game.active(A).unwrap();
    let target = game.active(B).unwrap();
    let bench = game.members(B, ZoneKind::Bench)[0];
    let mut attack = game.pokemon(source).unwrap().attacks[0];
    attack.damage = 30;
    attack.technique = Technique::Hit;
    set_ability(&mut game, source, Ability::Boost(20, 0));
    set_ability(&mut game, target, Ability::Reduce(20));
    assert_eq!(game.active_strike(A, source, target, attack).unwrap(), 30);
    set_ability(&mut game, target, Ability::GuardSkilled);
    assert_eq!(game.active_strike(A, source, target, attack).unwrap(), 0);
    attack.technique = Technique::Pierce;
    assert_eq!(game.active_strike(A, source, target, attack).unwrap(), 50);
    set_ability(&mut game, target, Ability::Retaliate(30, 0));
    game.active_strike(A, source, target, attack).unwrap();
    assert_eq!(game.damage[entity_index(source)], 30);
    set_ability(&mut game, target, Ability::BenchAura(1));
    game.bench_strike(A, bench, 40).unwrap();
    assert_eq!(game.damage[entity_index(bench)], 0);
}

#[test]
#[ignore = "requires the SHA-pinned Expanded candidate at TCG_PTCG_SETUP_PACK"]
fn status_immunity_checkup_and_early_evolution_react_to_the_board() {
    let mut game = fixture();
    let source = game.active(A).unwrap();
    let target = game.active(B).unwrap();
    set_ability(&mut game, source, Ability::PoisonBonus(50));
    set_ability(&mut game, target, Ability::StatusGuard(SLEEP));
    game.inflict_status(target, SLEEP | POISON).unwrap();
    assert_eq!(game.combat.conditions[entity_index(target)].flags, POISON);
    assert_eq!(game.checkup_counters(B, POISON).unwrap(), 60);
    assert_eq!(game.checkup_counters(A, POISON).unwrap(), 10);
    set_ability(&mut game, source, Ability::Evolve(2));
    assert!(!game.early_evolution(source).unwrap());
    game.turn.number = 2;
    assert!(game.early_evolution(source).unwrap());
}

#[test]
#[ignore = "requires the SHA-pinned Expanded candidate at TCG_PTCG_SETUP_PACK"]
fn private_top_two_choice_leaves_the_other_card_at_the_bottom() {
    let mut game = fixture();
    let source = game.active(A).unwrap();
    set_ability(&mut game, source, Ability::Search(1, 9));
    let zone = game.zones.get(A, ZoneKind::Deck).unwrap();
    let before = game.members(A, ZoneKind::Deck).to_vec();
    game.transact(|g| g.activate_ability(A, source, source))
        .unwrap();
    let view = game.observe(A).unwrap();
    let choice = view.choice.unwrap();
    assert_eq!(choice.options.len(), 2);
    assert_eq!(view.board.cards_in(zone).unwrap().len(), 2);
    let foe = game.observe(B).unwrap();
    assert!(foe.choice.is_none());
    assert!(foe.board.cards_in(zone).unwrap().is_empty());
    game.submit(A, choice.id, DuelAnswer::Set(vec![1])).unwrap();
    let deck = game.members(A, ZoneKind::Deck);
    assert_eq!(deck.last(), Some(&before[0]));
    assert_eq!(deck.first(), Some(&before[2]));
    assert_eq!(game.members(A, ZoneKind::Hand).last(), Some(&before[1]));
    assert!(
        game.observe(A)
            .unwrap()
            .board
            .cards_in(zone)
            .unwrap()
            .is_empty()
    );
    assert!(matches!(game.turn.phase, Phase::Main));
}

#[test]
#[ignore = "requires the SHA-pinned Expanded candidate at TCG_PTCG_SETUP_PACK"]
fn opponent_makes_forced_switch_then_actor_resumes() {
    let mut game = fixture();
    let source = game.active(A).unwrap();
    let replacement = game.members(B, ZoneKind::Bench)[0];
    set_ability(&mut game, source, Ability::Force(0));
    game.transact(|g| g.activate_ability(A, source, source))
        .unwrap();
    assert!(game.observe(A).unwrap().choice.is_none());
    let id = game.observe(B).unwrap().choice.unwrap().id;
    game.submit(B, id, DuelAnswer::Set(vec![0])).unwrap();
    assert_eq!(game.active(B).unwrap(), replacement);
    assert_eq!(game.turn.actor, A);
    assert!(matches!(game.turn.phase, Phase::Main));
}

#[test]
#[ignore = "requires the SHA-pinned Expanded candidate at TCG_PTCG_SETUP_PACK"]
fn max_hp_and_healing_use_current_aura() {
    let mut game = fixture();
    let source = game.active(A).unwrap();
    let foe = game.active(B).unwrap();
    let base = game.pokemon(source).unwrap().hp;
    set_ability(&mut game, source, Ability::HpAura(40));
    assert_eq!(game.max_hp(source).unwrap(), base + 40);
    set_ability(&mut game, foe, Ability::HealBlock(1));
    game.damage[entity_index(source)] = 20;
    game.restore_hp(source, 20).unwrap();
    assert_eq!(game.damage[entity_index(source)], 20);
    set_ability(&mut game, foe, Ability::None);
    game.restore_hp(source, 20).unwrap();
    assert_eq!(game.damage[entity_index(source)], 0);
}
