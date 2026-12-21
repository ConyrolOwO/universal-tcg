//! 只读解析参考卡组。传入 JSON 文件或目录，向 stdout 写入按路径排序的 JSON 数组。

use std::{
    collections::{BTreeMap, BTreeSet},
    env,
    error::Error,
    fs, io,
    path::{Path, PathBuf},
};

use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tcg_pack::DeckSpec;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ReferenceDeck {
    deck_id: String,
    deck: DeckSpec,
}

fn collect(path: &Path, files: &mut BTreeSet<PathBuf>) -> io::Result<()> {
    let kind = fs::symlink_metadata(path)?.file_type();
    if kind.is_dir() {
        for entry in fs::read_dir(path)? {
            collect(&entry?.path(), files)?;
        }
    } else if !kind.is_file() {
        return Err(io::Error::other(format!(
            "拒绝非普通文件 {}",
            path.display()
        )));
    } else if path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
    {
        files.insert(path.to_path_buf());
    }
    Ok(())
}

fn fingerprint(path: &Path) -> Result<Value, Box<dyn Error>> {
    let bytes = fs::read(path)?;
    let ReferenceDeck { deck_id, deck } = serde_json::from_slice(&bytes)?;
    if deck_id.trim().is_empty()
        || deck.name.trim().is_empty()
        || deck.metadata.origin_kind.trim().is_empty()
    {
        return Err("卡组标识、名称和来源类型不能为空".into());
    }
    let sections: BTreeMap<_, _> = deck
        .sections
        .iter()
        .map(|(name, entries)| {
            (
                name,
                entries
                    .iter()
                    .map(|entry| u64::from(entry.count))
                    .sum::<u64>(),
            )
        })
        .collect();
    Ok(json!({
        "path": path,
        "file_sha256": format!("{:x}", Sha256::digest(&bytes)),
        "bytes": bytes.len(),
        "deck_id": deck_id,
        "deck_sha256": deck.deck_sha256()?,
        "game_id": deck.game_id,
        "name": deck.name,
        "target_format": deck.target_format,
        "origin_kind": deck.metadata.origin_kind,
        "metadata": deck.metadata,
        "sections": sections,
    }))
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut files = BTreeSet::new();
    for path in env::args_os().skip(1) {
        collect(Path::new(&path), &mut files)?;
    }
    if files.is_empty() {
        return Err("请指定包含参考卡组的 JSON 文件或目录".into());
    }
    let mut rows = Vec::with_capacity(files.len());
    for file in files {
        rows.push(fingerprint(&file).map_err(|err| format!("{}: {err}", file.display()))?);
    }
    serde_json::to_writer(io::stdout().lock(), &rows)?;
    Ok(())
}
