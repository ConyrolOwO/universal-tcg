//! Zero-copy / `O(1)` binary sidecar loader for V7 16-bit pairwise synergy matrices (`TCGSYN01`).
//!
//! Binds strictly to a frozen `.tcgpak` via raw 32-byte SHA-256 and exact 1:1 `card_ids` alignment.

use std::{collections::BTreeMap, fs, path::Path};

use serde::{Deserialize, Serialize};
use tcg_core::CardDefId;

use crate::riftbound::pack_store::LoadedPack;

pub const SYNERGY_SIDECAR_MAGIC: &[u8; 8] = b"TCGSYN01";
pub const SYNERGY_SIDECAR_VERSION: u32 = 1;

/// 16-bit pairwise synergy bitmask layout (`构筑协同关系图方案.md` §5).
pub mod syn_bits {
    pub const TRIGGERS_FWD: u16 = 1 << 0;
    pub const TRIGGERS_REV: u16 = 1 << 1;
    pub const ENABLES_FWD: u16 = 1 << 2;
    pub const ENABLES_REV: u16 = 1 << 3;
    pub const MODIFIES_FWD: u16 = 1 << 4;
    pub const MODIFIES_REV: u16 = 1 << 5;
    pub const FETCHES_FWD: u16 = 1 << 6;
    pub const FETCHES_REV: u16 = 1 << 7;
    pub const ANSWERS_FWD: u16 = 1 << 8;
    pub const ANSWERS_REV: u16 = 1 << 9;
    pub const NOW: u16 = 1 << 10;
    pub const SPECIFIC: u16 = 1 << 11;
    pub const LOOP: u16 = 1 << 12;
    pub const SUPPRESSES_FWD: u16 = 1 << 13;
    pub const SUPPRESSES_REV: u16 = 1 << 14;
    pub const RESERVED_15: u16 = 1 << 15;

    /// Same-turn continuation edge mask (`T -> C`) consumed by Stage 1A.2 E4 MCTS first-visit protection.
    pub const CONTINUATION_FWD: u16 = TRIGGERS_FWD | ENABLES_FWD | MODIFIES_FWD | FETCHES_FWD;
}

/// JSON metadata header embedded inside a `TCGSYN01` binary sidecar.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct SynergySidecarMeta {
    pub game_id: String,
    pub pack_sha256: String,
    pub card_count: u32,
    pub card_ids: Vec<String>,
    pub suppressed_rules_mask: Vec<u8>,
    pub has_escape_hatch: Vec<bool>,
}

/// Static edge density and specificity metrics computed directly from a `u16` matrix.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize)]
pub struct StaticRelationMetrics {
    pub static_directed_edges: usize,
    pub static_density: f64,
    pub static_specific_edges: usize,
    pub static_specific_ratio: f64,
}

/// Verified in-memory synergy sidecar bound to a [`LoadedPack`].
#[derive(Clone, Debug)]
pub struct LoadedSynergySidecar {
    pub meta: SynergySidecarMeta,
    pub raw_sha256: [u8; 32],
    pub card_count: usize,
    /// Row-major `[card_count * card_count]` `u16` bitmask table (`matrix[a * card_count + b]`).
    pub matrix: Vec<u16>,
}

impl LoadedSynergySidecar {
    /// Decode a `TCGSYN01` sidecar from bytes without checking against a [`LoadedPack`].
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 52 {
            return Err("synergy sidecar file too short (< 52 bytes)".to_owned());
        }
        if &bytes[0..8] != SYNERGY_SIDECAR_MAGIC {
            return Err("invalid synergy sidecar magic (expected TCGSYN01)".to_owned());
        }
        let version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        if version != SYNERGY_SIDECAR_VERSION {
            return Err(format!("unsupported synergy sidecar version {version}"));
        }
        let raw_sha256: [u8; 32] = bytes[12..44].try_into().unwrap();
        let card_count_u32 = u32::from_le_bytes(bytes[44..48].try_into().unwrap());
        let card_count = card_count_u32 as usize;
        let meta_len = u32::from_le_bytes(bytes[48..52].try_into().unwrap()) as usize;
        let matrix_offset = 52usize
            .checked_add(meta_len)
            .ok_or_else(|| "synergy sidecar header length overflow".to_owned())?;
        let expected_matrix_bytes = card_count
            .checked_mul(card_count)
            .and_then(|cells| cells.checked_mul(2))
            .ok_or_else(|| "synergy sidecar matrix size overflow".to_owned())?;
        if bytes.len() != matrix_offset + expected_matrix_bytes {
            return Err(format!(
                "synergy sidecar byte length {} != expected {}",
                bytes.len(),
                matrix_offset + expected_matrix_bytes
            ));
        }
        let meta: SynergySidecarMeta = serde_json::from_slice(&bytes[52..matrix_offset])
            .map_err(|e| format!("invalid synergy sidecar header JSON: {e}"))?;
        if meta.card_count != card_count_u32 || meta.card_ids.len() != card_count {
            return Err("synergy sidecar card_count mismatch in header JSON".to_owned());
        }
        let mut matrix = Vec::with_capacity(card_count * card_count);
        for &chunk in bytes[matrix_offset..].as_chunks::<2>().0 {
            matrix.push(u16::from_le_bytes(chunk));
        }
        Ok(Self {
            meta,
            raw_sha256,
            card_count,
            matrix,
        })
    }

    /// Load a `TCGSYN01` sidecar from disk and strictly verify SHA-256 and 1:1 `card_ids` order against `pack`.
    pub fn load_for_pack(sidecar_path: &Path, pack: &LoadedPack) -> Result<Self, String> {
        let bytes = fs::read(sidecar_path).map_err(|e| {
            format!(
                "failed to read synergy sidecar {}: {e}",
                sidecar_path.display()
            )
        })?;
        let loaded = Self::from_bytes(&bytes)?;
        if loaded.raw_sha256 != pack.sha256 {
            return Err(format!(
                "synergy sidecar pack_sha256 mismatch: sidecar={} vs pack={}",
                hex_lower(&loaded.raw_sha256),
                hex_lower(&pack.sha256)
            ));
        }
        if loaded.card_count != pack.card_ids.len() {
            return Err(format!(
                "synergy sidecar card_count {} != pack card_ids.len() {}",
                loaded.card_count,
                pack.card_ids.len()
            ));
        }
        if loaded.meta.card_ids != pack.card_ids {
            return Err("synergy sidecar card_ids ordering does not match LoadedPack".to_owned());
        }
        Ok(loaded)
    }

    /// Look up the 16-bit pairwise synergy mask for `(a -> b)`.
    #[inline]
    pub fn bits(&self, a: CardDefId, b: CardDefId) -> u16 {
        let ai = a.0 as usize;
        let bi = b.0 as usize;
        if ai < self.card_count && bi < self.card_count {
            self.matrix[ai * self.card_count + bi]
        } else {
            0
        }
    }

    #[inline]
    pub fn triggers(&self, a: CardDefId, b: CardDefId) -> bool {
        self.bits(a, b) & syn_bits::TRIGGERS_FWD != 0
    }

    #[inline]
    pub fn enables(&self, a: CardDefId, b: CardDefId) -> bool {
        self.bits(a, b) & syn_bits::ENABLES_FWD != 0
    }

    #[inline]
    pub fn modifies(&self, a: CardDefId, b: CardDefId) -> bool {
        self.bits(a, b) & syn_bits::MODIFIES_FWD != 0
    }

    #[inline]
    pub fn fetches(&self, a: CardDefId, b: CardDefId) -> bool {
        self.bits(a, b) & syn_bits::FETCHES_FWD != 0
    }

    #[inline]
    pub fn answers(&self, a: CardDefId, b: CardDefId) -> bool {
        self.bits(a, b) & syn_bits::ANSWERS_FWD != 0
    }

    #[inline]
    pub fn suppresses(&self, a: CardDefId, b: CardDefId) -> bool {
        self.bits(a, b) & syn_bits::SUPPRESSES_FWD != 0
    }

    #[inline]
    pub fn is_specific(&self, a: CardDefId, b: CardDefId) -> bool {
        self.bits(a, b) & syn_bits::SPECIFIC != 0
    }

    #[inline]
    pub fn is_on_loop(&self, a: CardDefId, b: CardDefId) -> bool {
        self.bits(a, b) & syn_bits::LOOP != 0
    }

    /// Stage 1A.2 E4 MCTS helper: returns `true` when `prev -> next` carries any constructive
    /// continuation bit (`TRIGGERS | ENABLES | MODIFIES | FETCHES`).
    #[inline]
    pub fn is_continuation_partner(&self, prev: CardDefId, next: CardDefId) -> bool {
        self.bits(prev, next) & syn_bits::CONTINUATION_FWD != 0
    }

    /// Compute static edge counts, densities, `SPECIFIC` shares, and `LOOP` edge count directly from `matrix`.
    pub fn compute_static_summary(
        &self,
    ) -> (BTreeMap<String, StaticRelationMetrics>, usize, usize) {
        let total_pairs = (self.card_count * self.card_count).max(1) as f64;
        let defs = [
            ("TRIGGERS", syn_bits::TRIGGERS_FWD),
            ("ENABLES", syn_bits::ENABLES_FWD),
            ("MODIFIES", syn_bits::MODIFIES_FWD),
            ("FETCHES", syn_bits::FETCHES_FWD),
            ("ANSWERS", syn_bits::ANSWERS_FWD),
            ("SUPPRESSES", syn_bits::SUPPRESSES_FWD),
        ];
        let mut map = BTreeMap::new();
        for (name, fwd_bit) in defs {
            let mut edges = 0usize;
            let mut spec = 0usize;
            for &cell in &self.matrix {
                if cell & fwd_bit != 0 {
                    edges += 1;
                    if cell & syn_bits::SPECIFIC != 0 {
                        spec += 1;
                    }
                }
            }
            map.insert(
                name.to_owned(),
                StaticRelationMetrics {
                    static_directed_edges: edges,
                    static_density: edges as f64 / total_pairs,
                    static_specific_edges: spec,
                    static_specific_ratio: if edges == 0 {
                        0.0
                    } else {
                        spec as f64 / edges as f64
                    },
                },
            );
        }
        let non_zero_cells = self.matrix.iter().filter(|&&c| c != 0).count();
        let loop_edges = self
            .matrix
            .iter()
            .filter(|&&c| {
                (c & syn_bits::LOOP != 0)
                    && (c & (syn_bits::TRIGGERS_FWD | syn_bits::ENABLES_FWD) != 0)
            })
            .count();
        (map, non_zero_cells, loop_edges)
    }
}

pub fn hex_lower(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}
