//! 跨模块共享的卡牌与运行时规则包契约。

#![forbid(unsafe_code)]

mod deck;

pub use deck::{DeckEntry, DeckError, DeckMeta, DeckSpec};

/// 指定游戏与规则快照内的卡定义下标。
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
#[repr(transparent)]
pub struct CardDefId(pub u32);
