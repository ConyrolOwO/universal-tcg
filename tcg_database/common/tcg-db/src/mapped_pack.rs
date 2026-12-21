//! 映射使用冻结发布流程生成的只读运行包。

use std::{fs::File, io, path::Path};

use memmap2::{Mmap, MmapOptions};
use tcg_pack::game_pack::{PackError, PackHeader, PackView, read_header, read_pack};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum MapError {
    #[error(transparent)]
    Io(#[from] io::Error),
    #[error(transparent)]
    Pack(#[from] PackError),
}

pub struct MappedPack {
    map: Mmap,
    _file: File,
}

impl MappedPack {
    /// Windows 拒绝其他句柄写入或删除映射文件，直至映射释放。
    #[cfg(windows)]
    pub fn open(path: &Path) -> Result<Self, MapError> {
        use std::{fs::OpenOptions, os::windows::fs::OpenOptionsExt};

        const FILE_SHARE_READ: u32 = 1;
        let file = OpenOptions::new()
            .read(true)
            .share_mode(FILE_SHARE_READ)
            .open(path)?;
        // Windows reports a sharing violation if a writer is present or opens
        // the file while this handle lives. Keep the handle alongside the map.
        unsafe { Self::map_file(file) }
    }

    /// 打开受调用方冻结的文件，并校验固定头部。
    ///
    /// # Safety
    /// The mapped file must never be modified or truncated while the mapping
    /// is alive. Callers must enforce this across processes and existing handles.
    pub unsafe fn open_stable(path: &Path) -> Result<Self, MapError> {
        let file = File::open(path)?;
        // The caller guarantees file immutability for the lifetime of the map.
        unsafe { Self::map_file(file) }
    }

    unsafe fn map_file(file: File) -> Result<Self, MapError> {
        if !file.metadata()?.is_file() {
            return Err(
                io::Error::new(io::ErrorKind::InvalidInput, "not a regular pack file").into(),
            );
        }
        // The caller has prevented modifications for the lifetime of this map.
        let map = unsafe { MmapOptions::new().map(&file)? };
        read_header(&map)?;
        Ok(Self { map, _file: file })
    }

    pub fn header(&self) -> Result<PackHeader<'_>, PackError> {
        read_header(&self.map)
    }

    /// 验证内容哈希和归档字节，直接返回借用映射内存的视图。
    pub fn view(&self) -> Result<PackView<'_>, PackError> {
        read_pack(&self.map)
    }
}

#[cfg(test)]
mod tests {
    use tcg_pack::game_pack::{GamePack, PackIdentity, encode_pack};

    use super::*;

    #[test]
    fn returns_a_view_borrowed_from_the_mapping() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("fixture.tcgpak");
        let identity = PackIdentity {
            game_id: "sample".into(),
            snapshot_id: "snapshot".into(),
            ir_abi_version: 1,
            dialect_abi_version: 1,
        };
        let bytes = encode_pack(&identity, &GamePack::default()).unwrap();
        crate::pack_compiler::write_pack(&path, &bytes).unwrap();
        #[cfg(windows)]
        let mapped = MappedPack::open(&path).unwrap();
        #[cfg(not(windows))]
        // This private test artifact is immutable until the map is dropped.
        let mapped = unsafe { MappedPack::open_stable(&path).unwrap() };
        let view = mapped.view().unwrap();
        assert!(
            mapped
                .map
                .as_ptr_range()
                .contains(&std::ptr::from_ref(view.body).cast())
        );
        #[cfg(windows)]
        assert!(std::fs::OpenOptions::new().write(true).open(&path).is_err());
    }
}
