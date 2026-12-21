//! Resolve exactly one read-only CN release before a session is created.
use std::{
    collections::HashSet,
    env, fs,
    path::{Path, PathBuf},
};

use serde::Deserialize;
use sha2::{Digest, Sha256};
use tcg_pack::read_pack;

#[derive(Deserialize)]
struct Asset {
    path: String,
    bytes: usize,
    sha256: String,
}

#[derive(Deserialize)]
struct Pack {
    #[serde(flatten)]
    asset: Asset,
    pack_format_version: u16,
    ir_abi_version: u16,
    dialect_abi_version: u16,
}

#[derive(Deserialize)]
struct Ui {
    #[serde(flatten)]
    asset: Asset,
    pack_sha256: String,
}

#[derive(Deserialize)]
pub struct Release {
    schema_version: u32,
    path_base: String,
    game_id: String,
    format_id: String,
    region: String,
    snapshot_id: String,
    pub card_ids_sha256: String,
    pub card_count: usize,
    pub print_count: usize,
    pack: Pack,
    ui: Ui,
}

pub struct Assets {
    pub release: Release,
    pub pack: Vec<u8>,
    pub ui: Vec<u8>,
}

pub fn data_root() -> Result<PathBuf, String> {
    env::var_os("TCG_DATA_DIR")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .ok_or_else(|| "请将 TCG_DATA_DIR 设为本机数据根的绝对路径".to_string())?
        .canonicalize()
        .map_err(|err| format!("无法打开 TCG_DATA_DIR：{err}"))
}

impl Asset {
    fn read(&self, root: &Path) -> Result<Vec<u8>, String> {
        let relative = Path::new(&self.path);
        if relative.parent() != Some(Path::new("packs/ptcg")) || relative.file_name().is_none() {
            return Err("资产必须位于 packs/ptcg".into());
        }
        let file = root.join(relative);
        let bytes = file
            .canonicalize()
            .and_then(|path| {
                if !path.starts_with(root.join("packs/ptcg")) {
                    return Err(std::io::Error::other("引用了发行目录外的文件"));
                }
                fs::read(path)
            })
            .map_err(|err| format!("{}，预期 SHA-256 {}：{err}", file.display(), self.sha256))?;
        if bytes.len() != self.bytes || format!("{:x}", Sha256::digest(&bytes)) != self.sha256 {
            return Err(format!(
                "{} 长度或 SHA-256 不符，预期 {}",
                file.display(),
                self.sha256
            ));
        }
        Ok(bytes)
    }
}

impl Assets {
    pub fn load() -> Result<Self, String> {
        let root = data_root()?;
        let path = root.join("manifests/ptcg/current.json");
        let contents = fs::read(&path).map_err(|err| format!("{}：{err}", path.display()))?;
        Self::from_manifest(&root, &contents)
    }

    fn from_manifest(root: &Path, contents: &[u8]) -> Result<Self, String> {
        let release: Release = serde_json::from_slice(contents).map_err(|e| e.to_string())?;
        if release.schema_version != 1
            || release.path_base != "TCG_DATA_DIR"
            || release.game_id != "ptcg"
            || release.format_id != "standard"
            || release.region != "cn"
            || release.ui.pack_sha256 != release.pack.asset.sha256
        {
            return Err("PTCG 简中标准发行身份或配对摘要错误".into());
        }
        let pack = release.pack.asset.read(root)?;
        let ui = release.ui.asset.read(root)?;
        let header = read_pack(&pack).map_err(|e| e.to_string())?.header;
        if header.game_id != release.game_id
            || header.snapshot_id != release.snapshot_id
            || header.format_version != release.pack.pack_format_version
            || header.ir_abi_version != release.pack.ir_abi_version
            || header.dialect_abi_version != release.pack.dialect_abi_version
        {
            return Err("PTCG 规则包的游戏、快照、格式或 ABI 与发行清单不符".into());
        }
        Ok(Self { release, pack, ui })
    }
}

impl Release {
    pub fn verify_cards(&self, catalog: &crate::projection::Catalog) -> Result<(), String> {
        let mut ids = Sha256::new();
        let mut prints = HashSet::new();
        for card in &catalog.cards {
            ids.update(card.key.as_bytes());
            ids.update(b"\n");
            if card.key != card.id || card.prints.iter().any(|id| !prints.insert(id)) {
                return Err("卡牌标识或印次重复".into());
            }
        }
        if self.card_count != catalog.cards.len()
            || self.print_count != prints.len()
            || format!("{:x}", ids.finalize()) != self.card_ids_sha256
        {
            return Err("玩法卡数量、卡序或印次与发行清单不符".into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    #[ignore = "requires TCG_DATA_DIR with the PTCG release"]
    fn refuses_a_mixed_or_unverified_release() {
        let root = data_root().unwrap();
        let bytes = fs::read(root.join("manifests/ptcg/current.json")).unwrap();
        let original: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        for (pointer, value) in [
            ("/game_id", json!("other")),
            ("/format_id", json!("expanded")),
            ("/snapshot_id", json!("other")),
            ("/ui/pack_sha256", json!("0".repeat(64))),
            ("/ui/sha256", json!("0".repeat(64))),
            ("/pack/path", json!("../ptcg-cn.tcgpak")),
            ("/pack/ir_abi_version", json!(0)),
        ] {
            let mut changed = original.clone();
            *changed.pointer_mut(pointer).unwrap() = value;
            assert!(
                Assets::from_manifest(&root, &serde_json::to_vec(&changed).unwrap()).is_err(),
                "{pointer}"
            );
        }
    }
}
