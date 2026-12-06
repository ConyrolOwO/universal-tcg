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
    game_pack::{ArchivedBaseStatValue, ArchivedCardDef, PackBytes, PackView, read_pack},
};
use tcg_riftbound::{duel::DuelRules, setup::PreparedOpening};

/// Compact O(1) read-only card metadata extracted once when a `.tcgpak` is loaded.
#[derive(Clone, Copy, Debug, Default)]
pub struct CardQuickMeta {
    pub energy: u8,
    pub might: u8,
    pub is_unit: bool,
    pub is_spell: bool,
    pub is_gear: bool,
    pub is_reaction: bool,
    pub is_hidden: bool,
}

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
    pub card_meta: Vec<CardQuickMeta>,
    pub id_to_def: HashMap<String, CardDefId>,
    pub default_rules: Arc<DuelRules<'static>>,
}

impl LoadedPack {
    pub fn quick_meta(&self, def: CardDefId) -> CardQuickMeta {
        self.card_meta
            .get(def.0 as usize)
            .copied()
            .unwrap_or_default()
    }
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

    let sym = |ns: &str, name: &str| pack_symbol(view.body, ns, name);
    let stat_energy = sym("stat", "energy");
    let stat_might = sym("stat", "might");
    let type_unit = sym("card_type", "unit");
    let type_spell = sym("card_type", "spell");
    let type_gear = sym("card_type", "gear");
    let kw_reaction = sym("keyword", "Reaction").or_else(|| sym("keyword", "reaction"));
    let kw_hidden = sym("keyword", "Hidden").or_else(|| sym("keyword", "hidden"));

    let mut card_ids = Vec::with_capacity(view.body.cards.len());
    let mut card_meta = Vec::with_capacity(view.body.cards.len());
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
        card_meta.push(CardQuickMeta {
            energy: stat_energy.and_then(|s| read_base_u8(card, s)).unwrap_or(0),
            might: stat_might.and_then(|s| read_base_u8(card, s)).unwrap_or(0),
            is_unit: type_unit.is_some_and(|t| has_card_type(card, t)),
            is_spell: type_spell.is_some_and(|t| has_card_type(card, t)),
            is_gear: type_gear.is_some_and(|t| has_card_type(card, t)),
            is_reaction: kw_reaction.is_some_and(|k| has_card_keyword(card, k)),
            is_hidden: kw_hidden.is_some_and(|k| has_card_keyword(card, k)),
        });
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
        card_meta,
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

fn pack_symbol(pack: &ArchivedGamePack, namespace: &str, name: &str) -> Option<u32> {
    pack.schema.symbols.iter().find_map(|symbol| {
        let kind = pack.strings.get(symbol.kind.to_native() as usize)?;
        let text = pack.strings.get(symbol.name.to_native() as usize)?;
        (kind.as_str() == namespace && text.as_str().eq_ignore_ascii_case(name))
            .then(|| symbol.id.to_native())
    })
}

fn has_card_type(card: &ArchivedCardDef, bit: u32) -> bool {
    card.card_type_mask
        .get((bit / 64) as usize)
        .is_some_and(|w| (w.to_native() & (1_u64 << (bit % 64))) != 0)
}

fn has_card_keyword(card: &ArchivedCardDef, bit: u32) -> bool {
    card.keyword_mask
        .get((bit / 64) as usize)
        .is_some_and(|w| (w.to_native() & (1_u64 << (bit % 64))) != 0)
}

fn read_base_u8(card: &ArchivedCardDef, stat_id: u32) -> Option<u8> {
    card.base_stats
        .iter()
        .find(|s| s.stat_id.to_native() == stat_id)
        .and_then(|s| match &s.value {
            ArchivedBaseStatValue::Unsigned(v) => u8::try_from(v.to_native()).ok(),
            ArchivedBaseStatValue::Int(v) => u8::try_from(v.to_native().max(0)).ok(),
            _ => None,
        })
}
