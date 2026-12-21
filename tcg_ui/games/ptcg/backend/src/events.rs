use tcg_core::{CardDefId, SeatId};
use tcg_ptcg::{DuelEvent, SetupEvent, WinReason, ZoneKind};

use crate::projection::Catalog;

fn player(seat: SeatId) -> &'static str {
    if seat.index() == 0 {
        "玩家 A"
    } else {
        "玩家 B"
    }
}

fn names(catalog: &Catalog, cards: &[CardDefId]) -> String {
    cards
        .iter()
        .map(|&id| catalog.name(id))
        .collect::<Vec<_>>()
        .join("、")
}

pub fn reason(reason: WinReason) -> &'static str {
    match reason {
        WinReason::Prizes => "已拿完全部奖赏卡",
        WinReason::AttackEffect => "招式达成胜利条件",
        WinReason::NoPokemon => "对方场上已无宝可梦",
        WinReason::DeckOut => "对方回合开始时无法抽卡",
    }
}

pub fn opening(catalog: &Catalog, event: &SetupEvent) -> Option<String> {
    use SetupEvent::*;
    Some(match *event {
        CoinFlipWon(seat) => format!("{}掷硬币获胜", player(seat)),
        FirstPlayerChosen(seat) => format!("{}先攻", player(seat)),
        MulliganAnnounced(seat) => format!("{}没有抽到基础宝可梦", player(seat)),
        MulliganTaken(seat) => format!("{}重新抽取手牌", player(seat)),
        SetupPlaced {
            seat, zone, count, ..
        } => format!(
            "{}在{}放置 {count} 张牌",
            player(seat),
            if zone == ZoneKind::Active {
                "战斗场"
            } else {
                "备战区"
            }
        ),
        CardsRevealed { seat, ref cards } | SetupRevealed { seat, ref cards } => {
            format!("{}展示 {}", player(seat), names(catalog, cards))
        }
        TurnStarted { seat, turn } => format!("第 {turn} 回合 · {}", player(seat)),
        DeckOut { winner } => format!("{}获胜", player(winner)),
        ZoneMoved {
            seat,
            from: ZoneKind::Deck,
            to: ZoneKind::Hand,
            count,
            ..
        } => format!("{}抽了 {count} 张卡", player(seat)),
        ZoneMoved { .. } | ZoneShuffled(_) => return None,
    })
}

pub fn playing(catalog: &Catalog, event: &DuelEvent<'_>) -> Option<String> {
    use DuelEvent::*;
    Some(match *event {
        Setup(ref e) => return opening(catalog, e),
        ZoneMoved {
            seat,
            from: ZoneKind::Deck,
            to: ZoneKind::Hand,
            count,
            ..
        } => format!("{}从牌库拿了 {count} 张卡", player(seat)),
        ZoneMoved {
            seat,
            to: ZoneKind::Discard,
            ref cards,
            ..
        } => format!("{}弃掉 {}", player(seat), names(catalog, cards)),
        ZoneMoved {
            seat,
            from: ZoneKind::Hand,
            to: ZoneKind::Bench,
            ref cards,
            ..
        } => format!("{}将 {} 放入备战区", player(seat), names(catalog, cards)),
        ZoneMoved {
            seat,
            to: ZoneKind::Resolving,
            ref cards,
            ..
        } => format!("{}使用 {}", player(seat), names(catalog, cards)),
        ZoneMoved {
            seat,
            to: ZoneKind::Stadium,
            ref cards,
            ..
        } => format!("{}打出竞技场 {}", player(seat), names(catalog, cards)),
        ZoneMoved {
            seat,
            from: ZoneKind::Hand,
            to: ZoneKind::Attached,
            ref cards,
            ..
        } if cards.iter().any(|&id| catalog.is_tool(id)) => {
            format!("{}附上道具 {}", player(seat), names(catalog, cards))
        }
        EnergyAttached {
            seat,
            energy,
            target,
        } => format!(
            "{}给{}附加{}",
            player(seat),
            catalog.name(target),
            catalog.name(energy)
        ),
        PokemonEvolved { from, to, .. } => {
            format!("{}进化为{}", catalog.name(from), catalog.name(to))
        }
        PokemonRetreated { card, .. } => format!("{}撤退", catalog.name(card)),
        AbilityUsed { card, ability, .. } => format!("{}使用特性「{ability}」", catalog.name(card)),
        Flip { seat, heads } => format!(
            "{}掷出{}",
            player(seat),
            if heads { "正面" } else { "反面" }
        ),
        AttackDeclared { card, attack, .. } => format!("{}使用「{attack}」", catalog.name(card)),
        DamageDealt { target, damage } => format!("{}受到 {damage} 点伤害", catalog.name(target)),
        Healed { target, amount } => format!("{}恢复 {amount} 点 HP", catalog.name(target)),
        PokemonKnockedOut { card, .. } => format!("{}气绝", catalog.name(card)),
        PrizesTaken { seat, count, .. } => format!("{}领取 {count} 张奖赏卡", player(seat)),
        PokemonPromoted { card, .. } => format!("{}进入战斗场", catalog.name(card)),
        TurnStarted { seat, turn } => format!("第 {turn} 回合 · {}", player(seat)),
        CardsRevealed { ref cards } => format!("展示 {}", names(catalog, cards)),
        DeckShuffled(seat) => format!("{}洗牌", player(seat)),
        HandShuffled(seat) => format!("{}将手牌洗回牌库", player(seat)),
        Finished(result) => format!("{}获胜 · {}", player(result.winner), reason(result.reason)),
        ZoneMoved { .. } | PokemonCheckup { .. } => return None,
    })
}
