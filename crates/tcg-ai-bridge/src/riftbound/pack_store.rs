//! SHA-256 deduplicated safe `'static` pack registry and reference deck loader.

use std::{
    collections::{BTreeMap, HashMap},
    fs,
    path::Path,
    sync::{Arc, Mutex, OnceLock},
};

use serde_json::Value;
use sha2::{Digest, Sha256};
use tcg_core::{CardDefId, random::Xoshiro256PlusPlus};
use tcg_pack::{
    ArchivedGamePack, DeckSpec,
    game_pack::{PackBytes, PackView, read_pack},
};
use tcg_riftbound::{duel::DuelRules, setup::PreparedOpening};

/// One loaded tournament or reference deck along with its resolved card multiset.
#[derive(Clone, Debug)]
pub struct LoadedDeck {
    pub deck_id: String,
    pub spec: DeckSpec,
    /// Card counts in active play zones (excluding `sideboard`), keyed by `CardDefId`.
    pub main_counts: BTreeMap<CardDefId, u16>,
}

/// Immutable, process-deduplicated holder for a verified `.tcgpak` archive.
pub struct LoadedPack {
    pub sha256: [u8; 32],
    pub view: PackView<'static>,
    pub card_ids: Vec<String>,
    pub id_to_def: HashMap<String, CardDefId>,
    pub default_rules: Arc<DuelRules<'static>>,
}

// `PackView<'static>` borrows immutable leaked aligned bytes (`ArchivedGamePack`),
// which is safe to share across Rayon threads.
unsafe impl Sync for LoadedPack {}
unsafe impl Send for LoadedPack {}

static PACK_REGISTRY: OnceLock<Mutex<HashMap<[u8; 32], &'static LoadedPack>>> = OnceLock::new();

/// Load a `.tcgpak` plus all JSON reference/tournament decks in `decks_dir`.
pub fn load_pack_and_decks(
    pack_path: &Path,
    decks_dir: &Path,
) -> Result<(&'static LoadedPack, Vec<LoadedDeck>), String> {
    let raw = fs::read(pack_path)
        .map_err(|e| format!("failed to read pack {}: {e}", pack_path.display()))?;
    let digest: [u8; 32] = Sha256::digest(&raw).into();

    let registry = PACK_REGISTRY.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = registry
        .lock()
        .map_err(|_| "pack registry mutex poisoned".to_owned())?;

    if let Some(&existing) = guard.get(&digest) {
        let decks = load_decks_from_dir(decks_dir, &existing.id_to_def)?;
        return Ok((existing, decks));
    }

    let mut aligned = PackBytes::with_capacity(raw.len());
    aligned.extend_from_slice(&raw);
    let leaked_bytes: &'static PackBytes = Box::leak(Box::new(aligned));
    let view = read_pack(leaked_bytes).map_err(|e| format!("invalid .tcgpak archive: {e}"))?;

    let mut card_ids = Vec::with_capacity(view.body.cards.len());
    let mut id_to_def = HashMap::with_capacity(view.body.cards.len());
    for (idx, card) in view.body.cards.iter().enumerate() {
        let str_idx = card.card_id.to_native() as usize;
        let slug = view
            .body
            .strings
            .get(str_idx)
            .map(|s| s.as_str().to_owned())
            .unwrap_or_else(|| format!("unknown:{idx}"));
        let def = CardDefId(u32::try_from(idx).unwrap_or(0));
        id_to_def.insert(slug.clone(), def);
        card_ids.push(slug);
    }

    let decks = load_decks_from_dir(decks_dir, &id_to_def)?;
    if decks.is_empty() {
        return Err(format!(
            "no deck JSON files found in {}",
            decks_dir.display()
        ));
    }
    let first = &decks[0].spec;
    let second = &decks[decks.len().min(2) - 1].spec;
    let prepared = PreparedOpening::new(&view, [first, second])
        .map_err(|e| format!("failed to prepare reference opening: {e}"))?;
    let zones = prepared
        .start(None, Xoshiro256PlusPlus::from_seed(0))
        .map_err(|e| format!("failed to start reference opening: {e}"))?
        .zones();
    let default_rules = DuelRules::prepare(&view, zones)
        .map_err(|e| format!("failed to prepare DuelRules: {e}"))?;

    let holder: &'static LoadedPack = Box::leak(Box::new(LoadedPack {
        sha256: digest,
        view,
        card_ids,
        id_to_def,
        default_rules,
    }));
    guard.insert(digest, holder);
    Ok((holder, decks))
}

fn load_decks_from_dir(
    decks_dir: &Path,
    id_to_def: &HashMap<String, CardDefId>,
) -> Result<Vec<LoadedDeck>, String> {
    let mut paths: Vec<_> = fs::read_dir(decks_dir)
        .map_err(|e| format!("failed to read decks dir {}: {e}", decks_dir.display()))?
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|ext| ext == "json"))
        .collect();
    paths.sort_unstable();

    let mut decks = Vec::with_capacity(paths.len());
    for path in paths {
        let bytes =
            fs::read(&path).map_err(|e| format!("failed to read deck {}: {e}", path.display()))?;
        let fixture: Value = serde_json::from_slice(&bytes)
            .map_err(|e| format!("invalid deck JSON {}: {e}", path.display()))?;
        let deck_id = fixture["deck_id"]
            .as_str()
            .map(str::to_owned)
            .or_else(|| path.file_stem().and_then(|s| s.to_str()).map(str::to_owned))
            .ok_or_else(|| format!("deck missing deck_id: {}", path.display()))?;
        let deck_val = if fixture.get("deck").is_some() {
            fixture["deck"].clone()
        } else {
            fixture
        };
        let spec: DeckSpec = serde_json::from_value(deck_val)
            .map_err(|e| format!("invalid DeckSpec in {}: {e}", path.display()))?;

        let mut main_counts = BTreeMap::new();
        for (section, entries) in &spec.sections {
            if section == "sideboard" {
                continue;
            }
            for entry in entries {
                if let Some(&def) = id_to_def.get(&entry.card_id) {
                    *main_counts.entry(def).or_insert(0) += u16::from(entry.count);
                }
            }
        }
        decks.push(LoadedDeck {
            deck_id,
            spec,
            main_counts,
        });
    }
    Ok(decks)
}

/// Return the canonical string slug for a `CardDefId` in `pack`.
pub fn card_slug(pack: &ArchivedGamePack, def: CardDefId) -> &str {
    pack.cards
        .get(def.0 as usize)
        .and_then(|card| pack.strings.get(card.card_id.to_native() as usize))
        .map(|s| s.as_str())
        .unwrap_or("unknown")
}
