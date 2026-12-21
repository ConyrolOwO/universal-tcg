//! 权威卡牌目录、规则溯源与编译产物构建。

#![deny(unsafe_code)]

pub mod catalog;
pub mod embeddings;
pub mod ir;
mod legacy;
#[allow(unsafe_code)]
pub mod mapped_pack;
pub mod migration;
pub mod pack_compiler;
pub mod pack_inputs;
mod payload;
pub mod reference_decks;
pub mod releases;
pub mod revisions;
pub mod rule_blobs;
pub mod snapshots;
pub mod synergy;
pub mod v136;
