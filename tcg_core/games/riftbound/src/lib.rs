//! Native rules shared by Riftbound effects read from the frozen pack.

#![forbid(unsafe_code)]

pub mod ballots;
pub mod battlefield_effects;
pub mod board_view;
pub mod combat;
pub mod combat_apply;
pub(crate) mod compat;
pub mod deck;
pub mod deployment;
pub mod duel;
pub mod empower;
pub mod hidden;
pub mod history;
pub mod information;
pub mod legend_resources;
pub mod local_play_costs;
pub mod main_deck;
pub mod movement;
pub mod points;
pub mod predict;
pub mod priority;
pub mod resources;
pub mod scoring;
pub mod setup;
pub mod showdown_members;
pub mod spells;
pub(crate) mod symbols;
pub mod triggers;
pub mod turn;

fn pack_symbol(pack: &tcg_pack::ArchivedGamePack, namespace: &str, name: &str) -> Option<u32> {
    pack.schema.symbols.iter().find_map(|symbol| {
        let kind = pack.strings.get(symbol.kind.to_native() as usize)?;
        let text = pack.strings.get(symbol.name.to_native() as usize)?;
        (kind.as_str() == namespace && text.as_str() == name).then(|| symbol.id.to_native())
    })
}

fn has_type(card: &tcg_pack::game_pack::ArchivedCardDef, card_type: u32) -> bool {
    card.card_type_mask
        .get((card_type / 64) as usize)
        .is_some_and(|word| word.to_native() & (1 << (card_type % 64)) != 0)
}
