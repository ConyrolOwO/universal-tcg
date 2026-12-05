//! 权威卡牌目录、规则溯源与编译产物构建。

#![forbid(unsafe_code)]

pub mod catalog;
pub mod embeddings;
pub mod ir;
mod legacy;
pub mod migration;
pub mod pack_inputs;
mod payload;
pub mod reference_decks;
pub mod revisions;
pub mod rule_blobs;
pub mod snapshots;
