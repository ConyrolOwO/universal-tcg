//! Exercises real Standard scripts through the same opening and choice
//! protocol as a human player. The identity shuffle fixes the starting zones.

use std::sync::OnceLock;

use tcg_pack::game_pack::{PackBytes, read_pack};

use super::*;
mod fossils;
mod questions;
use crate::{Setup, SetupAnswer, SetupChoiceKind, SetupProgress};

#[derive(Clone)]
struct Identity {
    heads: bool,
}

impl SetupRandom for Identity {
    fn choose(&mut self, action: RandomAction, upper: NonZeroU16) -> Result<u16, RngError> {
        Ok(if self.heads && matches!(action, RandomAction::CoinFlip) {
            0
        } else {
            upper.get() - 1
        })
    }
}

type Game = Duel<'static, Identity>;

fn standard() -> PackView<'static> {
    static BYTES: OnceLock<PackBytes> = OnceLock::new();
    read_pack(BYTES.get_or_init(|| {
        let path = std::env::var_os("TCG_PTCG_STANDARD_PACK").unwrap();
        let bytes = std::fs::read(path).unwrap();
        let mut aligned = PackBytes::with_capacity(bytes.len());
        aligned.extend_from_slice(&bytes);
        aligned
    }))
    .unwrap()
}

fn by_name(pool: &ReproductionPool<'_>, name: &str) -> CardDefId {
    pool.definitions()
        .find(|&id| pool.name(id) == Some(name))
        .unwrap_or_else(|| panic!("missing Standard printing for {name}"))
}

fn game(pool: &ReproductionPool<'static>, trainer: CardDefId) -> Game {
    let basic = |name| {
        pool.definitions()
            .find(|&id| pool.is_basic_pokemon(id) && pool.name(id) == Some(name))
            .unwrap()
    };
    let mut deck = [by_name(pool, "基本超能量"); 60];
    deck[0] = basic("迷你龙");
    deck[1] = basic("皮卡丘");
    if matches!(pool.name(trainer), Some("火箭队的坂木" | "火箭队的雅典娜")) {
        deck[0] = basic("火箭队的戴鲁比");
        deck[1] = basic("火箭队的咩利羊");
    }
    deck[16] = by_name(pool, "妮莫");
    match pool.name(trainer) {
        Some("鬼之假面") => {
            deck[0] = basic("厄诡椪 碧草面具ex");
            deck[4] = basic("厄诡椪 火灶面具ex");
        }
        Some("弗图博士的剧本" | "宝可梦旋风回收机") => {
            deck[4] = by_name(pool, "哈克龙");
            deck[5] = by_name(pool, "气球");
        }
        Some("古老的甲壳化石") => deck[4] = by_name(pool, "化石盔"),
        Some("古老的贝壳化石") => {
            deck[4] = by_name(pool, "神奇糖果");
            deck[5] = by_name(pool, "多刺菊石兽");
        }
        Some("赛吉") => deck[18] = by_name(pool, "哈克龙"),
        Some("改造之锤" | "皮拿") => deck[4] = by_name(pool, "夜光能量"),
        Some("道具拆除器" | "百万吨吹风机" | "可怕的哥哥") => {
            deck[4] = by_name(pool, "气球")
        }
        Some("沙俪" | "泰姆") => deck[4] = basic("迷你龙"),
        Some("重启舱") => deck[0] = basic("铁臂膀"),
        Some("阿杏的秘招") => {
            deck[0] = basic("阿柏蛇");
            deck[18] = by_name(pool, "基本恶能量");
        }
        Some("梅洛可") => deck[4] = by_name(pool, "基本火能量"),
        Some("奥琳博士的气魄" | "觉醒战鼓") => deck[0] = basic("雄伟牙"),
        Some("玻璃喇叭") => {
            deck[0] = basic("胡帕ex");
            deck[1] = basic("波波");
        }
        Some("枇琶") => deck[4] = by_name(pool, "伤药"),
        Some("莉佳的邀请" | "强夺机械臂") => deck[4] = basic("迷你龙"),
        Some("神奇糖果") => deck[4] = by_name(pool, "快龙"),
        Some("N的PP提升剂") => deck[1] = basic("N的索罗亚"),
        Some("电气发生器") => {
            deck[16] = by_name(pool, "基本雷能量");
            deck[18] = deck[16];
        }
        _ => {}
    }
    deck[2] = trainer;
    deck[3] = by_name(pool, "妮莫");
    deck[14] = deck[1];
    deck[15] = deck[1];
    deck[17] = by_name(pool, "高级球");
    let mut setup = Setup::new(
        pool.clone(),
        [&deck, &deck],
        Some(A),
        Identity { heads: true },
    )
    .unwrap();
    while let SetupProgress::AwaitingChoice { seat, id, kind } = setup.advance().unwrap() {
        let option = setup.observe(seat).unwrap().choice.unwrap().options[0]
            .subject
            .unwrap();
        let answer = match kind {
            SetupChoiceKind::Active => SetupAnswer::Active(option),
            SetupChoiceKind::Bench => SetupAnswer::Bench(vec![option]),
            _ => panic!("unexpected opening choice"),
        };
        setup.submit(seat, id, answer).unwrap();
    }
    Duel::from_first_main(setup.into_first_main().unwrap(), &standard()).unwrap()
}

fn fixture(name: &str) -> Game {
    let pool = ReproductionPool::standard(&standard()).unwrap();
    game(&pool, by_name(&pool, name))
}

fn play_first_trainer(duel: &mut Game) {
    duel.advance().unwrap();
    let pending = duel.pending.as_ref().unwrap();
    let index = pending
        .decisions
        .iter()
        .position(|d| matches!(d, Decision::PlayItem(EntityId(2))))
        .expect("expected the test printing to be playable");
    duel.submit(A, pending.id, DuelAnswer::Option(index as u16))
        .unwrap();
}

fn respond(duel: &mut Game) -> DuelWindow {
    duel.advance().unwrap();
    let pending = duel.pending.as_ref().unwrap();
    let window = pending.window;
    if !matches!(window, DuelWindow::ItemCost | DuelWindow::ItemSearch) {
        return window;
    }
    if matches!(pending.schema, ChoiceSchema::Option) {
        duel.submit(
            pending.seat,
            pending.id,
            DuelAnswer::Option(pending.decisions.len() as u16 - 1),
        )
        .unwrap();
        return window;
    }
    let ChoiceSchema::Set { max, .. } = pending.schema else {
        panic!("expected set selection")
    };
    let cards = pending
        .decisions
        .iter()
        .enumerate()
        .rev()
        .take(usize::from(max))
        .map(|(i, _)| i as u16)
        .collect();
    duel.submit(pending.seat, pending.id, DuelAnswer::Set(cards))
        .unwrap();
    window
}

#[test]
#[ignore = "requires the Simplified Chinese Standard archive at TCG_PTCG_STANDARD_PACK"]
fn supporter_limit_and_opening_exception_are_enforced_before_payment() {
    let mut duel = fixture("丹瑜");
    assert!(!duel.legal_item(A, EntityId(3)));
    assert!(duel.legal_item(A, EntityId(2)));
    play_first_trainer(&mut duel);
    assert_eq!(respond(&mut duel), DuelWindow::Main);
    assert_eq!(duel.members(A, ZoneKind::Hand).len(), 5);
    assert_eq!(duel.members(A, ZoneKind::Discard).len(), 6);
    assert!(duel.observe(A).unwrap().supported);
    assert!(!duel.legal_item(A, EntityId(16)));
    assert!(duel.legal_item(A, EntityId(17)));
    assert!(
        duel.observe(B)
            .unwrap()
            .board
            .cards_in(duel.zones.get(A, ZoneKind::Hand).unwrap())
            .unwrap()
            .is_empty()
    );
    let mut duel = fixture("妮莫");
    duel.turn.number = 3;
    play_first_trainer(&mut duel);
    assert_eq!(respond(&mut duel), DuelWindow::Main);
    assert_eq!(duel.members(A, ZoneKind::Hand).len(), 8);
    assert!(!duel.legal_item(A, EntityId(3)));
}

#[test]
#[ignore = "requires the Simplified Chinese Standard archive at TCG_PTCG_STANDARD_PACK"]
fn search_reveals_only_the_permitted_prefix_then_clears_knowledge() {
    let mut duel = fixture("超级球");
    play_first_trainer(&mut duel);
    duel.advance().unwrap();
    let deck = duel.zones.get(A, ZoneKind::Deck).unwrap();
    assert_eq!(
        duel.observe(A).unwrap().board.cards_in(deck).unwrap().len(),
        7
    );
    assert!(
        duel.observe(B)
            .unwrap()
            .board
            .cards_in(deck)
            .unwrap()
            .is_empty()
    );
    let pending = duel.pending.as_ref().unwrap();
    assert_eq!(pending.decisions.len(), 2);
    let ticket = pending.id;
    assert!(duel.submit(A, ticket, DuelAnswer::Set(vec![0, 1])).is_err());
    duel.submit(A, ticket, DuelAnswer::Set(vec![0])).unwrap();
    assert!(
        duel.observe(A)
            .unwrap()
            .board
            .cards_in(deck)
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        duel.observe(B)
            .unwrap()
            .board
            .cards_in(duel.zones.get(A, ZoneKind::Hand).unwrap())
            .unwrap()
            .len(),
        1
    );
}

#[test]
#[ignore = "requires the Simplified Chinese Standard archive at TCG_PTCG_STANDARD_PACK"]
fn public_switch_heal_and_discard_recovery_keep_their_own_constraints() {
    let mut duel = fixture("老大的指令");
    duel.turn.number = 3;
    let promoted = duel.members(B, ZoneKind::Bench)[0];
    play_first_trainer(&mut duel);
    assert_eq!(respond(&mut duel), DuelWindow::ItemSearch);
    assert_eq!(duel.active(B).unwrap(), promoted);
    assert!(!duel.turn.retreated);
    let mut duel = fixture("伤药");
    assert!(!duel.legal_item(A, EntityId(2)));
    duel.damage[0] = 20;
    play_first_trainer(&mut duel);
    assert_eq!(respond(&mut duel), DuelWindow::ItemSearch);
    assert_eq!(duel.damage[0], 0);
    let mut duel = fixture("能量回收");
    assert!(!duel.legal_item(A, EntityId(2)));
    duel.move_cards(
        A,
        ZoneKind::Hand,
        ZoneKind::Discard,
        &[EntityId(4), EntityId(5)],
    )
    .unwrap();
    play_first_trainer(&mut duel);
    assert_eq!(respond(&mut duel), DuelWindow::ItemSearch);
    assert_eq!(duel.members(A, ZoneKind::Discard), [EntityId(2)]);
    assert!(duel.members(A, ZoneKind::Hand).contains(&EntityId(4)));
    assert!(duel.members(A, ZoneKind::Hand).contains(&EntityId(5)));
}

#[test]
#[ignore = "requires the Simplified Chinese Standard archive at TCG_PTCG_STANDARD_PACK"]
fn rare_candy_cannot_skip_timing_and_preserves_the_host() {
    let mut duel = fixture("神奇糖果");
    assert!(!duel.legal_item(A, EntityId(2)));
    duel.turn.number = 2;
    assert!(!duel.legal_item(A, EntityId(2)));
    duel.turn.number = 3;
    duel.attach_basic(A, ZoneKind::Hand, EntityId(5), EntityId(0))
        .unwrap();
    duel.damage[0] = 20;
    duel.inflict_status(EntityId(0), crate::combat::BURN)
        .unwrap();
    play_first_trainer(&mut duel);
    assert_eq!(respond(&mut duel), DuelWindow::ItemSearch);
    assert_eq!(respond(&mut duel), DuelWindow::ItemSearch);
    assert_eq!(duel.active(A).unwrap(), EntityId(4));
    assert_eq!(duel.damage[4], 20);
    assert_eq!(duel.attached(A, EntityId(4)), [EntityId(5)]);
    assert_eq!(duel.combat.conditions[0].flags, 0);
    assert_eq!(duel.observe(B).unwrap().evolution_stacks.len(), 1);
}

#[test]
#[ignore = "requires the Simplified Chinese Standard archive at TCG_PTCG_STANDARD_PACK"]
fn status_can_be_cured_without_damage_and_turn_two_draws_eight() {
    let mut duel = fixture("宝可梦中心的姐姐");
    duel.turn.number = 3;
    assert!(!duel.legal_item(A, EntityId(2)));
    duel.inflict_status(EntityId(0), crate::combat::BURN | crate::combat::CONFUSION)
        .unwrap();
    play_first_trainer(&mut duel);
    assert_eq!(respond(&mut duel), DuelWindow::ItemSearch);
    assert_eq!(duel.combat.conditions[0].flags, 0);
    let mut duel = fixture("阳伞姐姐");
    duel.turn.number = 2;
    play_first_trainer(&mut duel);
    assert_eq!(respond(&mut duel), DuelWindow::Main);
    assert_eq!(duel.members(A, ZoneKind::Hand).len(), 8);
}

#[test]
#[ignore = "requires the Simplified Chinese Standard archive at TCG_PTCG_STANDARD_PACK"]
fn coin_effects_stop_on_tails_and_do_not_reflip_after_a_choice() {
    let mut duel = fixture("能量硬币");
    duel.random.heads = false;
    play_first_trainer(&mut duel);
    assert_eq!(respond(&mut duel), DuelWindow::Main);
    assert!(duel.attached(A, EntityId(0)).is_empty());
    let mut duel = fixture("能量硬币");
    play_first_trainer(&mut duel);
    assert_eq!(respond(&mut duel), DuelWindow::ItemSearch);
    assert_eq!(respond(&mut duel), DuelWindow::ItemSearch);
    assert_eq!(
        duel.events
            .iter()
            .filter(|notice| matches!(notice.event, DuelEvent::Flip { .. }))
            .count(),
        2
    );
}

#[test]
#[ignore = "requires the Simplified Chinese Standard archive at TCG_PTCG_STANDARD_PACK"]
fn ace_spec_items_and_energy_share_one_slot() {
    let pool = ReproductionPool::standard(&standard()).unwrap();
    let mut deck = [by_name(&pool, "基本超能量"); 60];
    deck[0] = by_name(&pool, "迷你龙");
    deck[1] = by_name(&pool, "大师球");
    pool.validate_deck(&deck).unwrap();
    for other in ["富裕能量", "顶尖捕捉器", "大师球"] {
        deck[2] = by_name(&pool, other);
        assert!(pool.validate_deck(&deck).is_err());
    }
}

#[test]
#[ignore = "requires the Simplified Chinese Standard archive at TCG_PTCG_STANDARD_PACK"]
fn picking_up_an_evolution_returns_its_layers_and_obeys_the_attachment_rule() {
    for name in ["弗图博士的剧本", "宝可梦旋风回收机"] {
        let mut duel = fixture(name);
        duel.turn.number = 3;
        duel.evolve(A, EntityId(4), EntityId(0)).unwrap();
        duel.attach_basic(A, ZoneKind::Hand, EntityId(6), EntityId(4))
            .unwrap();
        duel.equip(A, EntityId(5), EntityId(4)).unwrap();
        duel.damage[4] = 10;
        play_first_trainer(&mut duel);
        duel.advance().unwrap();
        let menu = duel.pending.as_ref().unwrap();
        let i = menu
            .decisions
            .iter()
            .position(|d| matches!(d,Decision::Search(r) if r.entity==EntityId(4)))
            .unwrap();
        duel.submit(A, menu.id, DuelAnswer::Set(vec![i as u16]))
            .unwrap();
        assert_eq!(respond(&mut duel), DuelWindow::ItemSearch);
        assert_eq!(duel.active(A).unwrap(), EntityId(1));
        for id in [0, 4] {
            assert!(duel.members(A, ZoneKind::Hand).contains(&EntityId(id)));
        }
        let to = if name == "弗图博士的剧本" {
            ZoneKind::Discard
        } else {
            ZoneKind::Hand
        };
        for id in [5, 6] {
            assert!(duel.members(A, to).contains(&EntityId(id)));
        }
        assert!(duel.members(A, ZoneKind::Attached).is_empty());
        assert_eq!(duel.damage[4], 0);
        assert!(duel.observe(B).unwrap().evolution_stacks.is_empty());
    }
}

#[test]
#[ignore = "requires the Simplified Chinese Standard archive at TCG_PTCG_STANDARD_PACK"]
fn all_compiled_trainers_resolve_without_losing_cards_or_leaking_a_deck() {
    let view = standard();
    let pool = ReproductionPool::standard(&view).unwrap();
    let mut exercised = 0;
    for trainer in pool.definitions() {
        let card = &view.body.cards[trainer.0 as usize];
        if card.play_slot.is_none() {
            continue;
        }
        let name = pool.name(trainer).unwrap();
        eprintln!("playing {name} ({})", pool.key(trainer).unwrap());
        let mut duel = game(&pool, trainer);
        if name == "卡比兽娃娃" {
            assert!(!duel.legal_item(A, EntityId(2)));
            exercised += 1;
            continue;
        }
        duel.turn.number = 3;
        duel.damage[0] = duel.pokemon(EntityId(0)).unwrap().hp - 10;
        duel.damage[1] = 10;
        if matches!(
            name,
            "鼓励信" | "梅洛可" | "八朔" | "不公印章" | "火箭队的阿波罗"
        ) {
            assert!(!duel.legal_item(A, EntityId(2)));
            duel.turn.last_knockout[0] = 2;
            duel.turn.last_rocket_knockout[0] = 2;
        }
        match name {
            "鬼之假面" => duel
                .move_cards(A, ZoneKind::Hand, ZoneKind::Discard, &[EntityId(4)])
                .unwrap(),
            "白蕾雅" => {
                let prizes = duel.members(B, ZoneKind::Prize)[..4].to_vec();
                duel.move_cards(B, ZoneKind::Prize, ZoneKind::Hand, &prizes)
                    .unwrap();
            }
            "道具拆除器" | "百万吨吹风机" | "可怕的哥哥" => {
                duel.equip(B, EntityId(64), EntityId(60)).unwrap()
            }
            "重启舱" => duel
                .move_cards(A, ZoneKind::Hand, ZoneKind::Discard, &[EntityId(4)])
                .unwrap(),
            "手持修剪器" => duel.take_top(B, 2, ZoneKind::Hand).unwrap(),
            "紧急切换" => duel
                .attach_basic(A, ZoneKind::Hand, EntityId(4), EntityId(0))
                .unwrap(),
            "改造之锤" | "皮拿" => {
                duel.move_cards(B, ZoneKind::Hand, ZoneKind::Attached, &[EntityId(64)])
                    .unwrap();
                duel.energy[64] = EnergyEdge::new(EntityId(60), 0);
            }
            "坂木的领导力" | "粉碎之锤" | "天星队手下" => duel
                .attach_basic(B, ZoneKind::Hand, EntityId(64), EntityId(60))
                .unwrap(),
            "能量贴纸" | "超级能量回收" | "钓竿MAX" | "奥琳博士的气魄" | "玻璃喇叭" | "梅洛可" => {
                duel.move_cards(A, ZoneKind::Hand, ZoneKind::Discard, &[EntityId(4)])
                    .unwrap()
            }
            "秋明" => duel
                .inflict_status(duel.active(B).unwrap(), crate::combat::POISON)
                .unwrap(),
            "能量转移" | "N的构想" | "波琵" | "好伤药" => {
                for id in [4, 5] {
                    duel.attach_basic(A, ZoneKind::Hand, EntityId(id), EntityId(1))
                        .unwrap();
                }
            }
            "支援按铃" | "悠闲尾草" => {
                duel.attach_basic(B, ZoneKind::Hand, EntityId(64), EntityId(60))
                    .unwrap();
                assert!(!duel.legal_item(A, EntityId(2)));
                duel.turn.number = 2;
            }
            "反击捕捉器" | "加油牛奶" => {
                let card = duel.members(B, ZoneKind::Prize)[0];
                duel.move_cards(B, ZoneKind::Prize, ZoneKind::Hand, &[card])
                    .unwrap();
            }
            "仙后" => {
                let others = duel.members(A, ZoneKind::Hand)[1..].to_vec();
                duel.move_cards(A, ZoneKind::Hand, ZoneKind::Discard, &others)
                    .unwrap();
            }
            "米莫莎" | "圣灰" => duel
                .move_cards(A, ZoneKind::Deck, ZoneKind::Discard, &[EntityId(14)])
                .unwrap(),
            "朋友手册" | "妮莫的背包" | "奇迹耳机" => duel
                .move_cards(A, ZoneKind::Hand, ZoneKind::Discard, &[EntityId(3)])
                .unwrap(),
            "N的PP提升剂" | "能量回收" | "夜间担架" | "能量再利用" | "厉害钓竿" | "莉普"
            | "水莲的照顾" | "瓢太" => duel
                .move_cards(A, ZoneKind::Hand, ZoneKind::Discard, &[EntityId(4)])
                .unwrap(),
            _ => {}
        }
        play_first_trainer(&mut duel);
        for _ in 0..12 {
            if respond(&mut duel) == DuelWindow::Main {
                break;
            }
        }
        assert!(matches!(duel.turn.phase, Phase::Main));
        assert_eq!(
            duel.turn.actor,
            if matches!(name, "订购箱" | "阿枫") {
                B
            } else {
                A
            }
        );
        assert!(duel.members(A, ZoneKind::Resolving).is_empty());
        let destination = if duel.is_fossil(EntityId(2)) {
            ZoneKind::Bench
        } else {
            ZoneKind::Discard
        };
        assert!(duel.members(A, destination).contains(&EntityId(2)));
        assert_eq!(duel.world.entities().count(), CARDS);
        match name {
            "赛吉" => assert_eq!(duel.active(A).unwrap(), EntityId(18)),
            "泰姆" => assert_eq!(duel.members(A, ZoneKind::Hand).len(), 9),
            "火箭队的妨碍机器人" => {
                assert_eq!(duel.members(B, ZoneKind::Prize)[5], EntityId(66));
                assert_eq!(duel.members(B, ZoneKind::Hand).len(), 5);
                for viewer in SEATS {
                    assert_eq!(duel.observe(viewer).unwrap().shown_prizes.len(), 1);
                }
            }
            "鬼之假面" => assert_eq!(duel.active(A).unwrap(), EntityId(4)),
            "也慈" => {
                assert_eq!(duel.attached(A, EntityId(1)).len(), 2);
                assert!(!duel.attack_allowed(A, EntityId(0)).unwrap());
            }
            "白蕾雅" => assert_eq!(duel.turn.trainer.tera_prize, 3),
            "纳莉" => assert_eq!(duel.turn.trainer.discard_end, 3),
            "空手道王的修炼" => assert_eq!(duel.turn.trainer.bonus, Some((3, 40))),
            "阿蜜的目光" => assert_eq!(duel.turn.trainer.guard, 4),
            "朵拉塞娜" => assert_eq!(duel.members(A, ZoneKind::Hand).len(), 8),
            "滑稽演员" => assert_eq!(
                (
                    duel.members(A, ZoneKind::Hand).len(),
                    duel.members(B, ZoneKind::Hand).len()
                ),
                (5, 3)
            ),
            "悟松" => assert_eq!(
                (
                    duel.members(A, ZoneKind::Hand).len(),
                    duel.members(B, ZoneKind::Hand).len()
                ),
                (6, 6)
            ),
            "宝可生机剂A" => assert!(!duel.can_reclaim(EntityId(2))),
            "道具拆除器" | "百万吨吹风机" | "可怕的哥哥" => {
                assert!(duel.members(B, ZoneKind::Discard).contains(&EntityId(64)));
                assert_eq!(duel.tools[60], None);
            }
            "紧急切换" => assert_eq!(duel.attached(A, EntityId(1)), [EntityId(4)]),
            "奥琳博士的气魄" => {
                assert_eq!(duel.attached(A, EntityId(0)), [EntityId(4)])
            }
            "玻璃喇叭" | "梅洛可" => {
                assert_eq!(duel.attached(A, EntityId(1)), [EntityId(4)])
            }
            "危险光线" => assert_eq!(duel.combat.conditions[60].flags, 18),
            "天星队手下" => assert_eq!(duel.members(B, ZoneKind::Deck)[0], EntityId(64)),
            "坂木的领导力" => {
                assert_eq!(duel.attached(A, EntityId(0)).len(), 1);
                assert!(duel.members(B, ZoneKind::Hand).contains(&EntityId(64)));
            }
            "粉碎之锤" | "改造之锤" | "皮拿" => {
                assert!(duel.members(B, ZoneKind::Discard).contains(&EntityId(64)))
            }
            "超级能量回收" => {
                assert!(duel.members(A, ZoneKind::Hand).contains(&EntityId(4)));
                assert_eq!(duel.members(A, ZoneKind::Discard).len(), 3);
            }
            "莉佳的邀请" => assert_eq!(duel.active(B).unwrap(), EntityId(64)),
            "枇琶" => assert!(duel.members(B, ZoneKind::Discard).contains(&EntityId(64))),
            "强夺机械臂" => {
                assert_eq!(duel.members(B, ZoneKind::Deck).last(), Some(&EntityId(64)))
            }
            "能量贴纸" | "能量硬币" => assert_eq!(duel.attached(A, EntityId(1)).len(), 1),
            "琉琪亚的展现" => {
                assert_eq!(duel.combat.conditions[61].flags, crate::combat::CONFUSION)
            }
            "秋明" => assert_eq!(duel.members(A, ZoneKind::Hand).len(), 7),
            "能量转移" => assert_eq!(duel.attached(A, EntityId(0)).len(), 1),
            "好伤药" => assert_eq!(duel.attached(A, EntityId(1)).len(), 1),
            "波琵" | "N的构想" => assert_eq!(duel.attached(A, EntityId(0)).len(), 2),
            "电气发生器" => assert_eq!(duel.attached(A, EntityId(1)).len(), 2),
            "N的PP提升剂" | "女服务生" => {
                assert_eq!(duel.attached(A, EntityId(1)).len(), 1)
            }
            "悠闲尾草" => assert!(duel.members(B, ZoneKind::Hand).contains(&EntityId(64))),
            "阳伞姐姐" => assert_eq!(duel.members(A, ZoneKind::Hand).len(), 4),
            _ => {}
        }
        for viewer in SEATS {
            let visible = duel.observe(viewer).unwrap().board;
            for owner in SEATS {
                assert!(
                    visible
                        .cards_in(duel.zones.get(owner, ZoneKind::Deck).unwrap())
                        .unwrap()
                        .is_empty()
                );
            }
        }
        exercised += 1;
    }
    assert!(exercised > 0);
}
