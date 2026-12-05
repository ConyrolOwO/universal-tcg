//! 权威卡牌目录、规则溯源与编译产物构建。

#![forbid(unsafe_code)]

pub mod catalog;
pub mod embeddings;
mod legacy;
pub mod migration;
mod payload;
pub mod reference_decks;
pub mod rule_blobs;
pub mod snapshots;
