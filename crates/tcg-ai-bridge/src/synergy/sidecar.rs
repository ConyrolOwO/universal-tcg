//! Zero-copy / `O(1)` binary sidecar loader for V7 16-bit pairwise synergy matrices (`TCGSYN01`).
//!
//! Binds strictly to a frozen `.tcgpak` via raw 32-byte SHA-256 and exact 1:1 `card_ids` alignment.

use std::{
    collections::{BTreeMap, HashMap},
    fs,
    path::{Path, PathBuf},
    sync::{Arc, Mutex, OnceLock},
};

use serde::{Deserialize, Serialize};
use tcg_core::{
    CardDefId,
    random::{Xoshiro256PlusPlus, shuffle},
};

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

    /// Reverse same-turn continuation edge mask (`C -> T`, stored as `*_REV` on `(T, C)`).
    pub const CONTINUATION_REV: u16 = TRIGGERS_REV | ENABLES_REV | MODIFIES_REV | FETCHES_REV;

    /// Bidirectional same-seat constructive synergy mask (`TRIGGERS | ENABLES | MODIFIES | FETCHES`
    /// in either direction), covering both "setup first -> consumer later" and "engine first -> trigger later".
    pub const SAME_SEAT_RELATIONS: u16 = CONTINUATION_FWD | CONTINUATION_REV;

    /// Bidirectional causal/structural continuation mask (`TRIGGERS | ENABLES | FETCHES`), excluding
    /// broad non-specific `MODIFIES` stat-aura edges that otherwise match every unit in hand.
    pub const CAUSAL_SAME_SEAT_RELATIONS: u16 = TRIGGERS_FWD
        | TRIGGERS_REV
        | ENABLES_FWD
        | ENABLES_REV
        | FETCHES_FWD
        | FETCHES_REV;

    /// Union of all static directional relation bits (excluding dynamic `NOW` and flags `SPECIFIC`/`LOOP`).
    pub const ANY_STATIC_RELATION: u16 = TRIGGERS_FWD
        | TRIGGERS_REV
        | ENABLES_FWD
        | ENABLES_REV
        | MODIFIES_FWD
        | MODIFIES_REV
        | FETCHES_FWD
        | FETCHES_REV
        | ANSWERS_FWD
        | ANSWERS_REV
        | SUPPRESSES_FWD
        | SUPPRESSES_REV;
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
#[derive(Clone, Copy, Debug, Default, PartialEq, Deserialize, Serialize)]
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

    /// Zero-allocation bidirectional same-seat constructive synergy check (`SAME_SEAT_RELATIONS`).
    #[inline]
    pub fn is_same_seat_synergy(&self, a: CardDefId, b: CardDefId) -> bool {
        self.bits(a, b) & syn_bits::SAME_SEAT_RELATIONS != 0
    }

    /// Zero-allocation bidirectional causal continuation check (`TRIGGERS | ENABLES | FETCHES`).
    #[inline]
    pub fn is_causal_same_seat_synergy(&self, a: CardDefId, b: CardDefId) -> bool {
        self.bits(a, b) & syn_bits::CAUSAL_SAME_SEAT_RELATIONS != 0
    }

    /// Zero-allocation check for high-specificity (`SPECIFIC`) bidirectional same-seat constructive synergy.
    /// Checks `(a -> b)` and `(b -> a)` forward cells independently so mixed-direction flags never cross-bleed.
    #[inline]
    pub fn is_specific_same_seat_synergy(&self, a: CardDefId, b: CardDefId) -> bool {
        let ab = self.bits(a, b);
        if (ab & syn_bits::CONTINUATION_FWD != 0) && (ab & syn_bits::SPECIFIC != 0) {
            return true;
        }
        let ba = self.bits(b, a);
        (ba & syn_bits::CONTINUATION_FWD != 0) && (ba & syn_bits::SPECIFIC != 0)
    }

    /// Zero-allocation check for whether `(a, b)` participates in a constructive `LOOP` edge in either direction.
    #[inline]
    pub fn is_same_seat_loop(&self, a: CardDefId, b: CardDefId) -> bool {
        let ab = self.bits(a, b);
        if (ab & syn_bits::CONTINUATION_FWD != 0) && (ab & syn_bits::LOOP != 0) {
            return true;
        }
        let ba = self.bits(b, a);
        (ba & syn_bits::CONTINUATION_FWD != 0) && (ba & syn_bits::LOOP != 0)
    }

    /// Zero-allocation check for high-specificity (`ANSWERS_FWD & SPECIFIC`) cross-seat threat answer `(a -> b)`.
    #[inline]
    pub fn is_specific_answer(&self, a: CardDefId, b: CardDefId) -> bool {
        let ab = self.bits(a, b);
        (ab & syn_bits::ANSWERS_FWD != 0) && (ab & syn_bits::SPECIFIC != 0)
    }

    /// Build a deterministic card-slot-permuted copy of this sidecar (`G' = \pi(G)`) for E4-perm ablation.
    ///
    /// Permutes card indices via an isomorphism bijection `perm` seeded by `seed`, preserving exact edge density,
    /// degree distribution, `SPECIFIC` share, `LOOP` components, and `FWD`/`REV` transpose consistency while
    /// scrubbing card-specific semantic alignment.
    pub fn with_permuted_cards(&self, seed: u64) -> Self {
        let n = self.card_count;
        let mut perm: Vec<usize> = (0..n).collect();
        if n >= 2 {
            let mut rng = Xoshiro256PlusPlus::from_seed(seed ^ 0x9E37_79B9_7F4A_7C15);
            shuffle(&mut perm, &mut rng).expect("infallible Xoshiro256PlusPlus shuffle");
            if perm.iter().enumerate().all(|(i, &p)| i == p) {
                perm.swap(0, 1);
            }
        }
        let mut matrix = vec![0u16; n * n];
        for a in 0..n {
            let pa = perm[a] * n;
            let row = a * n;
            for b in 0..n {
                matrix[row + b] = self.matrix[pa + perm[b]];
            }
        }
        let mut meta = self.meta.clone();
        if meta.suppressed_rules_mask.len() == n {
            meta.suppressed_rules_mask = perm
                .iter()
                .map(|&p| self.meta.suppressed_rules_mask[p])
                .collect();
        }
        if meta.has_escape_hatch.len() == n {
            meta.has_escape_hatch = perm
                .iter()
                .map(|&p| self.meta.has_escape_hatch[p])
                .collect();
        }
        Self {
            meta,
            raw_sha256: self.raw_sha256,
            card_count: n,
            matrix,
        }
    }

    /// Process-cached loader that strictly verifies `pack.sha256` and `pack.card_ids` on every call
    /// while avoiding repeated disk reads and repeated matrix permutations across batch MCTS evaluations.
    pub fn load_cached_for_pack(
        sidecar_path: &Path,
        pack: &LoadedPack,
        permute_seed: Option<u64>,
    ) -> Result<Arc<Self>, String> {
        type RawCache = HashMap<PathBuf, Arc<LoadedSynergySidecar>>;
        type PermCache = HashMap<(PathBuf, [u8; 32], u64), Arc<LoadedSynergySidecar>>;
        static RAW_CACHE: OnceLock<Mutex<RawCache>> = OnceLock::new();
        static PERM_CACHE: OnceLock<Mutex<PermCache>> = OnceLock::new();

        let key_path = fs::canonicalize(sidecar_path).unwrap_or_else(|_| sidecar_path.to_path_buf());
        let base = {
            let mut guard = RAW_CACHE
                .get_or_init(|| Mutex::new(HashMap::new()))
                .lock()
                .map_err(|_| "synergy sidecar cache mutex poisoned".to_owned())?;
            if let Some(existing) = guard.get(&key_path) {
                Arc::clone(existing)
            } else {
                let bytes = fs::read(sidecar_path).map_err(|e| {
                    format!(
                        "failed to read synergy sidecar {}: {e}",
                        sidecar_path.display()
                    )
                })?;
                let parsed = Arc::new(Self::from_bytes(&bytes)?);
                guard.insert(key_path.clone(), Arc::clone(&parsed));
                parsed
            }
        };

        if base.raw_sha256 != pack.sha256 {
            return Err(format!(
                "synergy sidecar pack_sha256 mismatch: sidecar={} vs pack={}",
                hex_lower(&base.raw_sha256),
                hex_lower(&pack.sha256)
            ));
        }
        if base.card_count != pack.card_ids.len() {
            return Err(format!(
                "synergy sidecar card_count {} != pack card_ids.len() {}",
                base.card_count,
                pack.card_ids.len()
            ));
        }
        if base.meta.card_ids != pack.card_ids {
            return Err("synergy sidecar card_ids ordering does not match LoadedPack".to_owned());
        }

        let Some(seed) = permute_seed else {
            return Ok(base);
        };
        let mut perm_guard = PERM_CACHE
            .get_or_init(|| Mutex::new(HashMap::new()))
            .lock()
            .map_err(|_| "permuted synergy sidecar cache mutex poisoned".to_owned())?;
        let perm_key = (key_path, pack.sha256, seed);
        if let Some(existing) = perm_guard.get(&perm_key) {
            return Ok(Arc::clone(existing));
        }
        let permuted = Arc::new(base.with_permuted_cards(seed));
        perm_guard.insert(perm_key, Arc::clone(&permuted));
        Ok(permuted)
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
