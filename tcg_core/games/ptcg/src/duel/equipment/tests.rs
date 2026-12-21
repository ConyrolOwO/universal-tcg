use super::*;
use crate::{RandomAction, Setup, SetupAnswer, SetupChoiceKind, SetupProgress};
use std::num::NonZeroU16;
use tcg_pack::read_pack;

#[derive(Clone)]
struct Ordered;

impl SetupRandom for Ordered {
    fn choose(&mut self, _: RandomAction, upper: NonZeroU16) -> Result<u16, RngError> {
        Ok(upper.get() - 1)
    }
}

fn table(test: impl FnOnce(&mut Duel<'_, Ordered>)) {
    custom_table(&[], test)
}
fn custom_table(cards: &[(usize, &str)], test: impl FnOnce(&mut Duel<'_, Ordered>)) {
    let data = std::fs::read(std::env::var_os("TCG_PTCG_STANDARD_PACK").unwrap()).unwrap();
    let view = read_pack(&data).unwrap();
    let pool = ReproductionPool::standard(&view).unwrap();
    let by_name = |name| {
        pool.definitions()
            .find(|&id| pool.name(id) == Some(name))
            .unwrap()
    };
    let mut deck = [by_name("基本草能量"); 60];
    deck[0] = pool.definition("ptcg:cn-151c-001").unwrap();
    deck[1] = pool.definition("ptcg:cn-151c-066").unwrap();
    deck[2] = pool.definition("ptcg:cn-151c-002").unwrap();
    deck[3] = by_name("勇气护符");
    deck[4] = by_name("气球");
    deck[5] = by_name("活力头带");
    deck[6] = by_name("岩石胸甲");
    for &(position, name) in cards {
        deck[position] = if name.starts_with("ptcg:") {
            pool.definition(name).unwrap()
        } else {
            by_name(name)
        };
    }
    let mut setup = Setup::new(pool, [&deck, &deck], Some(A), Ordered).unwrap();
    while let SetupProgress::AwaitingChoice { seat, id, kind } = setup.advance().unwrap() {
        let source = setup.observe(seat).unwrap().choice.unwrap().options[0]
            .subject
            .unwrap();
        let answer = match kind {
            SetupChoiceKind::Active => SetupAnswer::Active(source),
            SetupChoiceKind::Bench => SetupAnswer::Bench(vec![source]),
            _ => unreachable!(),
        };
        setup.submit(seat, id, answer).unwrap();
    }
    let mut duel = Duel::from_first_main(setup.into_first_main().unwrap(), &view).unwrap();
    duel.turn.number = 3;
    test(&mut duel);
}

fn play(duel: &mut Duel<'_, Ordered>, pick: impl Fn(&Decision) -> bool) {
    let DuelProgress::AwaitingChoice { seat, id, .. } = duel.advance().unwrap() else {
        panic!()
    };
    let index = duel
        .pending
        .as_ref()
        .unwrap()
        .decisions
        .iter()
        .position(pick)
        .unwrap();
    duel.submit(seat, id, DuelAnswer::Option(index as u16))
        .unwrap();
}

#[test]
fn reject_unknown_tool() {
    assert_eq!(Tool::parse("unknown"), None);
}

#[test]
#[ignore = "requires TCG_PTCG_STANDARD_PACK"]
fn secondary_fire_triggers_berry_before_survival_and_ignores_nonmatching_berries() {
    custom_table(
        &[
            (0, "热辣娃"),
            (1, "噗隆隆"),
            (3, "幸存锻炼器"),
            (4, "巧可果"),
            (5, "千香果"),
            (20, "ptcg:cn-csv4c-012"),
            (21, "ptcg:cn-csv4c-088"),
        ],
        |game| {
            game.transact(|g| {
                let source = EntityId(20);
                let target = EntityId(81);
                g.place_evolution(A, ZoneKind::Deck, source, g.active(A)?)?;
                g.place_evolution(B, ZoneKind::Deck, target, g.members(B, ZoneKind::Bench)[0])?;
                for id in 63..=65 {
                    g.equip(B, EntityId(id), target)?;
                }
                assert_eq!(g.pokemon(source)?.element, Element::Grass);
                let hp = g.max_hp(target)?;
                assert_eq!(g.consume_defensive_tool(source, target, hp)?, hp - 60);
                assert_eq!(
                    g.equipped(target).collect::<Vec<_>>(),
                    [EntityId(63), EntityId(65)]
                );
                assert!(g.members(B, ZoneKind::Discard).contains(&EntityId(64)));
                assert_eq!(g.consume_defensive_tool(source, target, hp)?, hp - 10);
                assert_eq!(g.equipped(target).collect::<Vec<_>>(), [EntityId(65)]);
                Ok(())
            })
            .unwrap();
        },
    )
}

#[test]
#[ignore = "requires TCG_PTCG_STANDARD_PACK"]
fn each_hourglass_and_fan_on_a_tuned_revavroom_can_trigger() {
    custom_table(
        &[
            (0, "噗隆隆"),
            (3, "力之沙漏"),
            (4, "力之沙漏"),
            (5, "手持循环扇"),
            (6, "手持循环扇"),
            (20, "ptcg:cn-csv4c-088"),
        ],
        |game| {
            let host = EntityId(20);
            game.transact(|g| {
                g.place_evolution(A, ZoneKind::Deck, host, g.active(A)?)?;
                for id in 3..=6 {
                    g.equip(A, EntityId(id), host)?;
                }
                g.move_cards(
                    A,
                    ZoneKind::Deck,
                    ZoneKind::Discard,
                    &[EntityId(21), EntityId(22)],
                )?;
                let b = g.active(B)?;
                for id in 81..=82 {
                    g.attach_energy(B, ZoneKind::Deck, EntityId(id), b)?;
                }
                Ok(())
            })
            .unwrap();
            play(game, |d| matches!(d, Decision::EndTurn));
            choose(game, A, vec![0, 1]);
            game.advance().unwrap();
            assert_eq!(game.energy_total(A, host).unwrap(), 2);
            game.transact(|g| {
                g.pending = None;
                let b = g.active(B)?;
                let mut attack = g.pokemon(b)?.attacks[0];
                attack.damage = 50;
                g.active_strike(B, b, host, attack)?;
                g.knockouts(false)
            })
            .unwrap();
            for _ in 0..4 {
                choose(game, A, vec![0]);
            }
            assert_eq!(game.energy_total(B, game.active(B).unwrap()).unwrap(), 0);
            assert_eq!(
                game.energy_total(B, game.members(B, ZoneKind::Bench)[0])
                    .unwrap(),
                2
            );
        },
    )
}

#[test]
#[ignore = "requires TCG_PTCG_STANDARD_PACK"]
fn electric_charge_respects_independent_grass_and_lightning_limits() {
    custom_table(
        &[
            (0, "ptcg:cn-cbb5c-1501"),
            (20, "基本雷能量"),
            (21, "基本雷能量"),
            (22, "基本雷能量"),
        ],
        |game| {
            let active = game.active(A).unwrap();
            play(
                game,
                |d| matches!(d,Decision::Attach{target,..} if *target==active),
            );
            play(game, |d| matches!(d, Decision::Attack { index: 0, .. }));
            for _ in 0..4 {
                choose(game, A, vec![0]);
                choose(game, A, vec![0]);
            }
            assert_eq!(game.energy_total(A, active).unwrap(), 5);
            let lightning = game
                .attached(A, active)
                .into_iter()
                .filter(|&id| {
                    matches!(
                        game.card_rule(id),
                        Ok(CardRules::Energy(Element::Lightning))
                    )
                })
                .count();
            assert_eq!(lightning, 2);
        },
    );
}

#[test]
#[ignore = "requires TCG_PTCG_STANDARD_PACK"]
fn magnemite_promo_recovers_only_lightning_and_commits_to_one_benched_host() {
    custom_table(
        &[
            (0, "ptcg:cn-svp-102"),
            (20, "基本雷能量"),
            (21, "基本雷能量"),
        ],
        |game| {
            let active = game.active(A).unwrap();
            let target = game.members(A, ZoneKind::Bench)[0];
            game.transact(|g| {
                g.move_cards(
                    A,
                    ZoneKind::Deck,
                    ZoneKind::Discard,
                    &[EntityId(20), EntityId(21), EntityId(22)],
                )
            })
            .unwrap();
            play(
                game,
                |d| matches!(d,Decision::Attach{target,..} if *target==active),
            );
            play(game, |d| matches!(d, Decision::Attack { index: 0, .. }));
            choose(game, A, vec![0]);
            choose(game, A, vec![0]);
            assert_eq!(game.energy_total(A, target).unwrap(), 2);
            assert_eq!(game.members(A, ZoneKind::Discard), &[EntityId(22)]);
        },
    );
}

#[test]
#[ignore = "requires TCG_PTCG_STANDARD_PACK"]
fn electing_rage_counters_deals_doubled_damage() {
    custom_table(
        &[(0, "波荡水"), (3, "基本水能量"), (4, "基本水能量")],
        |game| {
            let host = game.active(A).unwrap();
            let defender = game.active(B).unwrap();
            let i = game
                .pokemon(host)
                .unwrap()
                .attacks
                .iter()
                .position(|a| a.name == "波荡切裂")
                .unwrap() as u16;
            game.transact(|g| g.attack(A, host, i)).unwrap();
            choose(game, A, vec![3]);
            assert_eq!(game.damage[entity_index(host)], 30);
            assert_eq!(game.damage[entity_index(defender)], 60);
        },
    );
}

#[test]
#[ignore = "requires TCG_PTCG_STANDARD_PACK"]
fn gathering_counters_can_stop_after_a_partial_transfer() {
    custom_table(&[(0, "ptcg:cn-csv7c-140")], |game| {
        let host = game.active(A).unwrap();
        let defender = game.active(B).unwrap();
        let bench = game.members(B, ZoneKind::Bench)[0];
        game.transact(|g| {
            g.hit(bench, 40)?;
            g.attack(A, host, 1)
        })
        .unwrap();
        choose(game, A, vec![0]);
        choose(game, A, vec![1]);
        choose(game, A, vec![]);
        assert_eq!(game.damage[entity_index(bench)], 20);
        assert_eq!(game.damage[entity_index(defender)], 20);
    });
}

#[test]
#[ignore = "requires TCG_PTCG_STANDARD_PACK"]
fn tuning_stacks_four_tools_and_removes_excess_on_devolution() {
    custom_table(
        &[
            (3, "活力头带"),
            (4, "活力头带"),
            (6, "活力头带"),
            (20, "ptcg:cn-csv4c-088"),
        ],
        |game| {
            let basic = game.active(A).unwrap();
            let host = EntityId(20);
            game.transact(|g| {
                g.place_evolution(A, ZoneKind::Deck, host, basic)?;
                for i in 3..=6 {
                    g.equip(A, EntityId(i), host)?;
                }
                assert!(!g.has_tool_slot(host));
                assert_eq!(g.tool_bonus(A, host, g.active(B)?)?, 40);
                g.devolve(A, host, ZoneKind::Hand)
            })
            .unwrap();
            choose(game, A, vec![0, 1, 2]);
            assert_eq!(game.equipped(basic).count(), 1);
            assert_eq!(
                game.tool_bonus(A, basic, game.active(B).unwrap()).unwrap(),
                10
            );
        },
    );
}

fn choose(game: &mut Duel<'_, Ordered>, owner: SeatId, indices: Vec<u16>) {
    let DuelProgress::AwaitingChoice {
        seat,
        id,
        window: DuelWindow::AttackChoice,
    } = game.advance().unwrap()
    else {
        panic!()
    };
    assert_eq!(seat, owner);
    game.submit(owner, id, DuelAnswer::Set(indices)).unwrap();
}

#[test]
#[ignore = "requires TCG_PTCG_STANDARD_PACK"]
fn tree_evolves_twice_and_devolution_preserves_energy_and_underlying_stack() {
    custom_table(
        &[(3, "伟大巨树"), (20, "妙蛙草"), (21, "妙蛙花ex")],
        |game| {
            let original = game.active(A).unwrap();
            play(
                game,
                |d| matches!(d,Decision::Attach{target,..} if *target==original),
            );
            play(game, |d| matches!(d, Decision::PlayStadium(_)));
            play(game, |d| matches!(d, Decision::UseStadium(_)));
            for _ in 0..3 {
                choose(game, A, vec![0]);
            }
            assert_eq!(game.active(A).unwrap(), EntityId(21));
            game.transact(|g| {
                g.hit(EntityId(21), 20)?;
                g.devolve(A, EntityId(21), ZoneKind::Hand)?;
                assert_eq!(g.active(A)?, EntityId(20));
                assert_eq!(g.energy_total(A, EntityId(20))?, 1);
                g.devolve(A, EntityId(20), ZoneKind::Hand)?;
                assert_eq!(g.active(A)?, original);
                assert_eq!(g.damage[entity_index(original)], 20);
                Ok(())
            })
            .unwrap();
        },
    )
}

#[test]
#[ignore = "requires TCG_PTCG_STANDARD_PACK"]
fn machine_energy_turbo_distributes_once_per_choice_and_expires() {
    custom_table(&[(3, "招式学习器 能量涡轮")], |game| {
        let host = game.active(A).unwrap();
        let bench = game.members(A, ZoneKind::Bench)[0];
        play(
            game,
            |d| matches!(d,Decision::Attach{target,..} if *target==host),
        );
        play(
            game,
            |d| matches!(d,Decision::Equip{card:EntityId(3),target} if *target==host),
        );
        play(game, |d| {
            matches!(
                d,
                Decision::Attack {
                    index: u16::MAX,
                    ..
                }
            )
        });
        choose(game, A, vec![0]);
        choose(game, A, vec![0]);
        game.advance().unwrap();
        assert_eq!(game.energy_total(A, bench).unwrap(), 2);
        assert!(game.members(A, ZoneKind::Discard).contains(&EntityId(3)));
    })
}

#[test]
#[ignore = "requires TCG_PTCG_STANDARD_PACK"]
fn cavern_excess_bench_discards_stacks_without_prizes() {
    custom_table(
        &[
            (3, "零之大空洞"),
            (20, "太乐巴戈斯ex"),
            (21, "火箭队的喵喵"),
            (22, "火箭队的戴鲁比"),
            (23, "火箭队的超音蝠"),
            (24, "火箭队的幼基拉斯"),
            (25, "火箭队的阿柏蛇"),
        ],
        |game| {
            play(game, |d| matches!(d, Decision::PlayStadium(_)));
            game.transact(|g| {
                for i in 20..=25 {
                    g.move_cards(A, ZoneKind::Deck, ZoneKind::Bench, &[EntityId(i)])?;
                }
                assert_eq!(g.bench_limit(A), 8);
                assert_eq!(g.bench_limit(B), 5);
                g.equip(A, EntityId(4), EntityId(20))?;
                g.discard_stadium()
            })
            .unwrap();
            choose(game, A, vec![0, 1]);
            assert_eq!(game.members(A, ZoneKind::Bench).len(), 5);
            assert!(game.members(A, ZoneKind::Discard).contains(&EntityId(4)));
            assert_eq!(game.members(B, ZoneKind::Prize).len(), 6);
        },
    )
}

#[test]
#[ignore = "requires TCG_PTCG_STANDARD_PACK"]
fn defensive_duster_exposes_positions_but_no_hand_handles() {
    custom_table(&[(3, "咒术掸子")], |game| {
        let hand = game.members(A, ZoneKind::Hand).len();
        game.transact(|g| {
            let b = g.active(B)?;
            g.equip(B, EntityId(63), b)?;
            let a = g.active(A)?;
            let mut attack = g.pokemon(a)?.attacks[0];
            attack.damage = 100;
            g.active_strike(A, a, b, attack)?;
            g.knockouts(false)
        })
        .unwrap();
        let choice = game.observe(B).unwrap().choice.unwrap();
        assert_eq!(choice.options.len(), hand);
        assert!(
            choice
                .options
                .iter()
                .all(|o| o.subject.is_none() && o.target.is_none())
        );
        choose(game, B, vec![0]);
        assert_eq!(game.members(A, ZoneKind::Hand).len(), hand - 1);
        assert!(matches!(game.turn.phase, Phase::Prizes(A, 1)));
    })
}

#[test]
#[ignore = "requires TCG_PTCG_STANDARD_PACK"]
fn rocket_energy_is_two_shared_darkness_and_psychic_units_on_the_correct_host() {
    custom_table(
        &[(1, "火箭队的喵喵"), (3, "火箭队能量")],
        |game| {
            let b = game.members(A, ZoneKind::Bench)[0];
            game.advance().unwrap();
            let options = &game.pending.as_ref().unwrap().decisions;
            assert!(
                !options
                    .iter()
                    .any(|d| matches!(d,Decision::Attach{card:EntityId(3),target} if *target!=b))
            );
            play(
                game,
                |d| matches!(d,Decision::Attach{card:EntityId(3),target} if *target==b),
            );
            assert_eq!(game.energy_total(A, b).unwrap(), 2);
            let e = game.provided_energy(A, b, EntityId(3)).unwrap();
            let mut attack = game.pokemon(b).unwrap().attacks[0];
            attack.total = 2;
            attack.cost = [0, 0, 1, 0, 0, 0, 1, 0];
            assert!(attack.can_pay([e, e].into_iter()));
            attack.cost = [0, 0, 1, 0, 1, 0, 0, 0];
            assert!(!attack.can_pay([e, e].into_iter()));
            attack.total = 3;
            assert!(attack.can_pay([Element::Wild, e, e].into_iter()));
        },
    );
}

#[test]
#[ignore = "requires TCG_PTCG_STANDARD_PACK"]
fn shared_stadium_search_reveals_only_the_chosen_card_and_is_once_each_turn() {
    custom_table(
        &[(3, "城镇百货"), (20, "幸运头盔"), (21, "豪华炸弹")],
        |game| {
            play(game, |d| matches!(d, Decision::PlayStadium(_)));
            play(game, |d| matches!(d, Decision::UseStadium(_)));
            let DuelProgress::AwaitingChoice {
                seat: A,
                id,
                window: DuelWindow::AttackChoice,
            } = game.advance().unwrap()
            else {
                panic!()
            };
            assert_eq!(game.pending.as_ref().unwrap().decisions.len(), 2);
            let mask = |game: &Duel<'_, Ordered>, seat, zone| {
                game.observe(seat)
                    .unwrap()
                    .board
                    .cards
                    .iter()
                    .filter(|card| {
                        game.pool.name(card.definition) == Some("幸运头盔")
                            && card.anchor.zone == game.zones.get(A, zone).unwrap()
                    })
                    .count()
            };
            assert_eq!(mask(game, A, ZoneKind::Deck), 1);
            assert_eq!(mask(game, B, ZoneKind::Deck), 0);
            let i = game
                .pending
                .as_ref()
                .unwrap()
                .decisions
                .iter()
                .position(|d| matches!(d, Decision::AttackChoice(EntityId(20))))
                .unwrap();
            game.submit(A, id, DuelAnswer::Set(vec![i as u16])).unwrap();
            assert_eq!(mask(game, B, ZoneKind::Hand), 1);
            assert_eq!(game.usable_stadium(A).unwrap(), None);
            play(game, |d| matches!(d, Decision::EndTurn));
            play(game, |d| matches!(d, Decision::UseStadium(EntityId(3))));
        },
    );
}

#[test]
#[ignore = "requires TCG_PTCG_STANDARD_PACK"]
fn festival_cures_both_on_arrival_and_when_energy_is_added() {
    custom_table(&[(3, "祭典会场")], |game| {
        let a = game.active(A).unwrap();
        let b = game.active(B).unwrap();
        game.transact(|g| {
            g.inflict_status(a, POISON)?;
            g.inflict_status(b, POISON)?;
            g.attach_energy(B, ZoneKind::Deck, EntityId(80), b)?;
            Ok(())
        })
        .unwrap();
        play(game, |d| matches!(d, Decision::PlayStadium(_)));
        assert_eq!(game.combat.conditions[entity_index(b)].flags, 0);
        assert_eq!(game.combat.conditions[entity_index(a)].flags, POISON);
        play(
            game,
            |d| matches!(d,Decision::Attach{target,..} if *target==a),
        );
        game.inflict_status(a, POISON).unwrap();
        assert_eq!(game.combat.conditions[entity_index(a)].flags, 0);
    });
}

#[test]
#[ignore = "requires TCG_PTCG_STANDARD_PACK"]
fn triple_ignition_pays_retreat_as_one_card() {
    custom_table(&[(3, "点火能量")], |game| {
        let original = game.active(A).unwrap();
        play(
            game,
            |d| matches!(d,Decision::Attach{card:EntityId(3),target} if *target==original),
        );
        assert_eq!(game.energy_total(A, original).unwrap(), 1);
        play(
            game,
            |d| matches!(d,Decision::Evolve{target,..} if *target==original),
        );
        let active = game.active(A).unwrap();
        assert_eq!(game.energy_total(A, active).unwrap(), 3);
        play(game, |d| matches!(d, Decision::Retreat { .. }));
        let DuelProgress::AwaitingChoice {
            seat: A,
            id,
            window: DuelWindow::RetreatCost,
        } = game.advance().unwrap()
        else {
            panic!()
        };
        game.submit(A, id, DuelAnswer::Set(vec![0])).unwrap();
        assert!(game.members(A, ZoneKind::Discard).contains(&EntityId(3)));
        assert!(game.turn.retreated);
    });
}

#[test]
#[ignore = "requires TCG_PTCG_STANDARD_PACK"]
fn survival_brace_is_consumed_and_tower_suspends_modifiers() {
    custom_table(&[(3, "幸存锻炼器"), (4, "阻碍之塔")], |game| {
        let a = game.active(A).unwrap();
        let b = game.active(B).unwrap();
        play(
            game,
            |d| matches!(d,Decision::Equip{card:EntityId(3),target} if *target==a),
        );
        game.transact(|g| {
            let mut attack = g.pokemon(b)?.attacks[0];
            attack.damage = 150;
            assert_eq!(g.active_strike(B, b, a, attack)?, 60);
            assert!(g.members(A, ZoneKind::Discard).contains(&EntityId(3)));
            g.equip(A, EntityId(5), a)?;
            assert_eq!(g.tool_bonus(A, a, b)?, 10);
            g.play_stadium(A, EntityId(4))?;
            assert_eq!(g.tool_bonus(A, a, b)?, 0);
            g.discard_stadium()?;
            assert_eq!(g.tool_bonus(A, a, b)?, 10);
            Ok(())
        })
        .unwrap();
    });
}

#[test]
#[ignore = "requires TCG_PTCG_STANDARD_PACK"]
fn tools_follow_evolution_and_lost_hp_can_knock_out_during_main() {
    table(|game| {
        let host = game.active(A).unwrap();
        play(
            game,
            |d| matches!(d,Decision::Equip{card:EntityId(3),target} if *target==host),
        );
        assert!(!game.turn.attached);
        assert_eq!(game.max_hp(host).unwrap(), 120);
        for viewer in SEATS {
            let view = game.observe(viewer).unwrap();
            let stats = view.field_stats.iter().find(|s| s.tool.is_some()).unwrap();
            assert_eq!(stats.max_hp, 120);
            assert!(
                view.board
                    .cards
                    .iter()
                    .any(|c| Some(c.handle) == stats.tool)
            );
        }
        game.damage[entity_index(host)] = 100;
        game.advance().unwrap();
        assert!(
            !game
                .pending
                .as_ref()
                .unwrap()
                .decisions
                .iter()
                .any(|d| matches!(d,Decision::Equip{target,..} if *target==host))
        );
        play(
            game,
            |d| matches!(d,Decision::Evolve{target,..} if *target==host),
        );
        let evolved = game.active(A).unwrap();
        assert_eq!(game.tools[entity_index(evolved)], Some(EntityId(3)));
        assert_eq!(game.max_hp(evolved).unwrap(), 100);
        let DuelProgress::AwaitingChoice {
            seat: B,
            id,
            window: DuelWindow::Prizes,
        } = game.advance().unwrap()
        else {
            panic!()
        };
        assert!(game.members(A, ZoneKind::Discard).contains(&EntityId(3)));
        assert!(game.tools.iter().all(Option::is_none));
        game.submit(B, id, DuelAnswer::Set(vec![0])).unwrap();
        play(game, |d| matches!(d, Decision::Promote(_)));
        assert!(matches!(
            game.advance().unwrap(),
            DuelProgress::AwaitingChoice {
                seat: A,
                window: DuelWindow::Main,
                ..
            }
        ));
    });
}

#[test]
#[ignore = "requires TCG_PTCG_STANDARD_PACK"]
fn balloon_waives_retreat_and_damage_tools_apply_to_strikes_only() {
    table(|game| {
        let host = game.active(A).unwrap();
        play(
            game,
            |d| matches!(d,Decision::Equip{card:EntityId(4),target} if *target==host),
        );
        assert_eq!(game.retreat_cost(A, host).unwrap(), 0);
        play(game, |d| matches!(d, Decision::Retreat { .. }));
        assert_eq!(game.tools[entity_index(host)], Some(EntityId(4)));
        let attacker = game.active(A).unwrap();
        let defender = game.members(B, ZoneKind::Bench)[0];
        play(
            game,
            |d| matches!(d,Decision::Equip{card:EntityId(5),target} if *target==attacker),
        );
        game.transact(|g| {
            g.equip(B, EntityId(66), defender)?;
            let old = g.active(B)?;
            g.move_cards(B, ZoneKind::Active, ZoneKind::Bench, &[old])?;
            g.move_cards(B, ZoneKind::Bench, ZoneKind::Active, &[defender])?;
            let mut attack = g.pokemon(attacker)?.attacks[0];
            attack.damage = 60;
            assert_eq!(g.active_strike(A, attacker, defender, attack)?, 40);
            g.hit(defender, 10)?;
            assert_eq!(g.damage[entity_index(defender)], 50);
            Ok(())
        })
        .unwrap();
    });
}
