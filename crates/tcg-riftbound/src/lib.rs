//! Native rules shared by Riftbound effects read from the frozen pack.

#![forbid(unsafe_code)]

pub mod history;
pub mod scoring;

fn pack_symbol(pack: &tcg_pack::ArchivedGamePack, namespace: &str, name: &str) -> Option<u32> {
    pack.schema.symbols.iter().find_map(|symbol| {
        let kind = pack.strings.get(symbol.kind.to_native() as usize)?;
        let text = pack.strings.get(symbol.name.to_native() as usize)?;
        (kind.as_str() == namespace && text.as_str() == name).then(|| symbol.id.to_native())
    })
}
