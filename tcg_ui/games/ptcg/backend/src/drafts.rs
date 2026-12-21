//! Read-only imports are requested explicitly in the shared deck editor.
use crate::{game::Decks, projection::Catalog};
use std::{fs, path::Path};

fn read(directory: &Path, catalog: &Catalog) -> Result<Vec<Decks>, String> {
    let mut files = fs::read_dir(directory)
        .map_err(|_| "无法读取导入目录")?
        .map(|entry| entry.map(|v| v.path()))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| "无法枚举导入文件")?;
    files.sort();
    let mut drafts = Vec::new();
    for file in files {
        if file.extension().is_none_or(|e| e != "json") {
            continue;
        }
        if !file
            .symlink_metadata()
            .is_ok_and(|m| m.is_file() && m.len() <= 64 * 1024)
            || !file
                .canonicalize()
                .is_ok_and(|p| p.parent() == Some(directory))
        {
            return Err("导入副本超出大小限制或路径无效".into());
        }
        let bytes = fs::read(file).map_err(|_| "无法读取导入副本")?;
        let decks: Decks =
            serde_json::from_slice(&bytes).map_err(|_| "导入副本应为两副草稿的数组")?;
        if !decks.iter().all(|deck| {
            deck.len() <= 60
                && deck
                    .iter()
                    .all(|key| catalog.cards.iter().any(|c| &c.key == key))
        }) {
            return Err("导入副本含有未知卡号或单副超过 60 张".into());
        }
        drafts.push(decks);
    }
    Ok(drafts)
}

pub fn imports(catalog: &Catalog) -> Result<Vec<Decks>, String> {
    let root = crate::assets::data_root()?;
    let directory = root.join("userdata/default/ptcg/drafts");
    if !directory.try_exists().map_err(|_| "无法访问导入副本")? {
        return Ok(Vec::new());
    }
    if directory.canonicalize().ok().as_ref() != Some(&directory) {
        return Err("不能读取链接的导入目录".into());
    }
    read(&directory, catalog)
}

#[cfg(test)]
mod tests {
    #[test]
    #[ignore = "requires TCG_DATA_DIR with a PTCG CN release"]
    fn validates_unfinished_imports_without_writing_them() {
        let assets = crate::assets::Assets::load().unwrap();
        let pack = tcg_pack::read_pack(&assets.pack).unwrap();
        let pool = tcg_ptcg::ReproductionPool::standard(&pack).unwrap();
        let catalog = crate::projection::Catalog::load(&assets.ui, &assets.pack, &pool).unwrap();
        let sandbox = tempfile::tempdir().unwrap();
        let dir = sandbox.path().canonicalize().unwrap();
        let file = dir.join("copy.json");
        let draft = [catalog.decks[0][..5].to_vec(), Vec::new()];
        let bytes = serde_json::to_vec(&draft).unwrap();
        std::fs::write(&file, &bytes).unwrap();
        assert_eq!(super::read(&dir, &catalog).unwrap(), [draft]);
        assert_eq!(std::fs::read(&file).unwrap(), bytes);
        std::fs::write(&file, br#"[["unknown"],[]]"#).unwrap();
        assert!(super::read(&dir, &catalog).is_err());
    }
}
