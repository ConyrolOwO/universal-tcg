use super::*;

#[test]
#[ignore = "requires the Simplified Chinese Standard archive at TCG_PTCG_STANDARD_PACK"]
fn protective_abilities_filter_only_matching_trainer_targets() {
    use abilities::Ability::{
        BlockRecovery, BlockRecycle, BlockReturn, SupporterGuard, TrainerGuard,
    };
    for (name, ability, discarded) in [
        ("老大的指令", SupporterGuard, None),
        ("危险光线", TrainerGuard, None),
        ("牡丹", BlockReturn, None),
        ("朋友手册", BlockRecycle, Some(EntityId(3))),
        ("能量回收", BlockRecovery, Some(EntityId(4))),
    ] {
        let mut duel = fixture(name);
        duel.turn.number = 3;
        if let Some(card) = discarded {
            duel.move_cards(A, ZoneKind::Hand, ZoneKind::Discard, &[card])
                .unwrap();
        }
        let trainer = EntityId(2);
        assert!(duel.legal_item(A, trainer), "{name} should be usable");
        let defender = duel.definition(duel.active(B).unwrap()).unwrap();
        let Some(CardRules::Pokemon(rule)) = duel.rules.get_mut(&defender) else {
            panic!()
        };
        rule.ability = ability;
        assert!(
            !duel.legal_item(A, trainer),
            "{name} should have no valid target"
        );
        if discarded != Some(EntityId(3)) {
            assert!(
                duel.legal_item(A, EntityId(3)),
                "unrelated draw must stay playable"
            );
        }
    }
}

#[test]
#[ignore = "requires the Simplified Chinese Standard archive at TCG_PTCG_STANDARD_PACK"]
fn shaken_discards_before_costs_and_does_not_spend_the_supporter_or_stadium() {
    for name in ["妮莫", "高级球", "气球", "公民馆"] {
        let mut duel = fixture(name);
        duel.turn.number = 3;
        duel.combat.history.shaken = 3;
        duel.random.heads = false;
        duel.advance().unwrap();
        let menu = duel.pending.as_ref().unwrap();
        let index = menu
            .decisions
            .iter()
            .position(|d| {
                matches!(
                    d,
                    Decision::PlayItem(EntityId(2))
                        | Decision::PlayStadium(EntityId(2))
                        | Decision::Equip {
                            card: EntityId(2),
                            ..
                        }
                )
            })
            .unwrap();
        duel.submit(A, menu.id, DuelAnswer::Option(index as u16))
            .unwrap();
        assert_eq!(duel.members(A, ZoneKind::Discard), [EntityId(2)]);
        assert_eq!(duel.members(A, ZoneKind::Hand).len(), 5);
        assert!(!duel.turn.supported && !duel.turn.stadium_played);
        assert!(duel.combat.history.supporter.is_none());
        assert!(matches!(duel.turn.phase, Phase::Main));
        duel.combat.history.no_support = 3;
        assert!(!duel.legal_item(A, EntityId(3)));
        duel.combat.history.no_support = 0;
        duel.random.heads = true;
        duel.advance().unwrap();
        let menu = duel.pending.as_ref().unwrap();
        let index = menu
            .decisions
            .iter()
            .position(|d| matches!(d, Decision::PlayItem(EntityId(3))))
            .unwrap();
        duel.submit(A, menu.id, DuelAnswer::Option(index as u16))
            .unwrap();
        assert_eq!(
            duel.combat.history.supporter,
            Some((3, duel.definition(EntityId(3)).unwrap()))
        );
    }
}

#[test]
#[ignore = "requires the Simplified Chinese Standard archive at TCG_PTCG_STANDARD_PACK"]
fn opening_item_is_optional_and_yields_no_prizes() {
    let pool = ReproductionPool::standard(&standard()).unwrap();
    let doll = by_name(&pool, "卡比兽娃娃");
    assert!(!pool.is_basic_pokemon(doll));
    let mut deck = [by_name(&pool, "基本超能量"); 60];
    deck[0] = doll;
    assert!(pool.validate_deck(&deck).is_err());
    deck[13] = by_name(&pool, "迷你龙");
    let mut setup = Setup::new(pool, [&deck, &deck], Some(A), Identity { heads: true }).unwrap();
    while let SetupProgress::AwaitingChoice { seat, id, kind } = setup.advance().unwrap() {
        let choice = setup.observe(seat).unwrap().choice.unwrap();
        let answer = match kind {
            SetupChoiceKind::KeepOpeningItem => SetupAnswer::KeepOpeningItem(true),
            SetupChoiceKind::Active => SetupAnswer::Active(choice.options[0].subject.unwrap()),
            _ => panic!("unexpected choice {kind:?}"),
        };
        setup.submit(seat, id, answer).unwrap();
    }
    let mut duel = Duel::from_first_main(setup.into_first_main().unwrap(), &standard()).unwrap();
    let doll = duel.active(A).unwrap();
    assert_eq!(duel.pokemon(doll).unwrap().hp, 120);
    duel.inflict_status(doll, 31).unwrap();
    assert_eq!(duel.combat.conditions[0].flags, 0);
    duel.move_cards(A, ZoneKind::Hand, ZoneKind::Bench, &[EntityId(13)])
        .unwrap();
    duel.damage[0] = 120;
    duel.combat.by_damage[0] = true;
    duel.knockouts(false).unwrap();
    assert_eq!(duel.members(B, ZoneKind::Prize).len(), 6);
    assert!(matches!(duel.turn.phase, Phase::Promote(A)));
}

#[test]
#[ignore = "requires the Simplified Chinese Standard archive at TCG_PTCG_STANDARD_PACK"]
fn a_guess_discloses_the_name_only_then_draws_for_the_correct_seat() {
    let mut duel = fixture("泰姆");
    duel.turn.number = 3;
    play_first_trainer(&mut duel);
    assert_eq!(respond(&mut duel), DuelWindow::ItemSearch);
    let observer = duel.observe(B).unwrap();
    assert!(observer.trainer_labels.iter().all(|s| s.contains("迷你龙")));
    assert!(
        observer
            .choice
            .unwrap()
            .options
            .iter()
            .all(|a| a.subject.is_none() && a.target.is_none())
    );
    assert!(duel.observe(A).unwrap().trainer_labels.is_empty());
    let hp = duel.pokemon_raw(EntityId(4)).unwrap().hp;
    let before = duel.members(B, ZoneKind::Hand).len();
    let ticket = duel.pending.as_ref().unwrap().id;
    duel.submit(B, ticket, DuelAnswer::Option(hp / 10 - 1))
        .unwrap();
    assert_eq!(duel.members(B, ZoneKind::Hand).len(), before + 4);
    assert!(duel.members(A, ZoneKind::Hand).contains(&EntityId(4)));
}

#[test]
#[ignore = "requires the Simplified Chinese Standard archive at TCG_PTCG_STANDARD_PACK"]
fn bot_keeps_blind_cards_private_and_tracks_face_up_prizes() {
    let mut duel = fixture("火箭队的妨碍机器人");
    play_first_trainer(&mut duel);
    let prize = duel.members(B, ZoneKind::Prize)[5];
    for _ in 0..2 {
        assert_eq!(respond(&mut duel), DuelWindow::ItemSearch);
        assert!(duel.observe(B).unwrap().trainer_labels.is_empty());
    }
    let ticket = duel.pending.as_ref().unwrap().id;
    assert!(duel.observe(A).unwrap().trainer_labels[0].contains("基本超能量"));
    duel.submit(A, ticket, DuelAnswer::Option(0)).unwrap();
    for viewer in SEATS {
        let view = duel.observe(viewer).unwrap();
        assert_eq!(view.shown_prizes, [(B, 5, duel.definition(prize).unwrap())]);
        assert_eq!(view.backs.len(), 11);
    }
    duel.move_cards(B, ZoneKind::Prize, ZoneKind::Hand, &[prize])
        .unwrap();
    assert!(duel.shown_prizes().unwrap().is_empty());
}

#[test]
#[ignore = "requires the Simplified Chinese Standard archive at TCG_PTCG_STANDARD_PACK"]
fn borrowed_supporters_do_not_pay_or_remove_the_donor() {
    for name in ["妮莫", "老大的指令", "裁判", "松叶的信心", "艾莉丝的斗志"] {
        let mut duel = fixture(name);
        let before = duel.members(B, ZoneKind::Hand).to_vec();
        let actor_cards = duel.members(A, ZoneKind::Hand).len();
        duel.turn.number = 3;
        duel.copy_supporter(A).unwrap();
        let ticket = duel.pending.as_ref().unwrap().id;
        let labels = duel.observe(A).unwrap().trainer_labels;
        assert!(duel.observe(B).unwrap().trainer_labels.is_empty());
        let choice = labels.iter().position(|s| s.contains(name)).unwrap();
        duel.submit(A, ticket, DuelAnswer::Option(choice as u16))
            .unwrap();
        if name == "老大的指令" {
            assert_eq!(respond(&mut duel), DuelWindow::ItemSearch);
            assert_eq!(duel.active(B).unwrap(), EntityId(61));
        }
        if name == "妮莫" {
            assert_eq!(duel.members(A, ZoneKind::Hand).len(), actor_cards + 3);
        }
        if name == "裁判" {
            assert_eq!(duel.members(B, ZoneKind::Hand).len(), 4);
            assert!(duel.members(B, ZoneKind::Deck).contains(&EntityId(62)));
        } else {
            assert_eq!(duel.members(B, ZoneKind::Hand), before);
        }
        if matches!(name, "松叶的信心" | "艾莉丝的斗志") {
            assert_eq!(respond(&mut duel), DuelWindow::ItemCost);
            assert_eq!(duel.members(A, ZoneKind::Hand).len(), 6);
            assert_eq!(duel.members(A, ZoneKind::Discard).len(), 1);
        } else {
            assert!(duel.members(A, ZoneKind::Discard).is_empty());
        }
        assert!(!duel.turn.supported);
        assert!(matches!(duel.turn.phase, Phase::Checkup));
    }
}
