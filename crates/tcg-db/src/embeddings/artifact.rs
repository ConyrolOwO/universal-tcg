use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::Path;

use safetensors::tensor::{Dtype, TensorView, serialize};
use sha2::{Digest, Sha256};
use tempfile::NamedTempFile;

use super::EmbeddingError;

pub(super) fn write_tensors(
    path: &Path,
    dimensions: usize,
    rows: usize,
    matrix: &[u8],
    present: &[u8],
) -> Result<String, EmbeddingError> {
    if dimensions == 0 {
        return Err(EmbeddingError::Invalid("向量维数必须大于零".into()));
    }
    let matrix_bytes = rows
        .checked_mul(dimensions)
        .and_then(|elements| elements.checked_mul(Dtype::F16.bitsize()))
        .map(|bits| bits / 8)
        .ok_or_else(|| EmbeddingError::Invalid("向量矩阵形状超出可表示范围".into()))?;
    if matrix.len() != matrix_bytes {
        return Err(EmbeddingError::Invalid(format!(
            "向量矩阵预期 {matrix_bytes} 字节，收到 {} 字节",
            matrix.len()
        )));
    }
    if rows.checked_mul(Dtype::BOOL.bitsize()).is_none()
        || present.len() != rows
        || present.iter().any(|&byte| byte > 1)
    {
        return Err(EmbeddingError::Invalid(
            "向量存在标记必须为与矩阵行数一致的布尔数组".into(),
        ));
    }

    let tensors = [
        (
            "embeddings",
            TensorView::new(Dtype::F16, vec![rows, dimensions], matrix)?,
        ),
        (
            "present",
            TensorView::new(Dtype::BOOL, vec![rows], present)?,
        ),
    ];
    let bytes = serialize(tensors, None)?;
    publish_bytes(path, &bytes)
}

pub(super) fn publish_bytes(path: &Path, bytes: &[u8]) -> Result<String, EmbeddingError> {
    if path.file_name().is_none() {
        return Err(EmbeddingError::Invalid(format!(
            "向量产物需要文件名：{}",
            path.display()
        )));
    }
    if !verify_existing(path, bytes)? {
        let parent = path
            .parent()
            .filter(|directory| !directory.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        fs::create_dir_all(parent)?;
        let mut staging = NamedTempFile::new_in(parent)?;
        staging.write_all(bytes)?;
        staging.as_file().sync_all()?;
        match staging.persist_noclobber(path) {
            Ok(_) => {}
            Err(error) if error.error.kind() == io::ErrorKind::AlreadyExists => {
                if !verify_existing(path, bytes)? {
                    return Err(error.error.into());
                }
            }
            Err(error) => return Err(error.error.into()),
        }
    }
    Ok(format!("{:x}", Sha256::digest(bytes)))
}

fn verify_existing(path: &Path, expected: &[u8]) -> Result<bool, EmbeddingError> {
    let mut existing = match File::open(path) {
        Ok(file) => file,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(error) => return Err(error.into()),
    };
    if existing.metadata()?.len() != expected.len() as u64 {
        return Err(EmbeddingError::Conflict(path.to_owned()));
    }

    let mut buffer = [0; 64 * 1024];
    for chunk in expected.chunks(buffer.len()) {
        let actual = &mut buffer[..chunk.len()];
        match existing.read_exact(actual) {
            Ok(()) if actual == chunk => {}
            Ok(()) => return Err(EmbeddingError::Conflict(path.to_owned())),
            Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => {
                return Err(EmbeddingError::Conflict(path.to_owned()));
            }
            Err(error) => return Err(error.into()),
        }
    }
    match existing.read_exact(&mut buffer[..1]) {
        Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => Ok(true),
        Err(error) => Err(error.into()),
        Ok(()) => Err(EmbeddingError::Conflict(path.to_owned())),
    }
}

#[cfg(test)]
mod tests {
    use safetensors::SafeTensors;

    use super::*;

    #[test]
    fn roundtrips_matrix_and_presence_with_deterministic_bytes() {
        let root = tempfile::tempdir().unwrap();
        let first_path = root.path().join("first.safetensors");
        let second_path = root.path().join("second.safetensors");
        let matrix = [0, 0x3c, 0, 0x40, 0, 0, 0, 0];
        let present = [1, 0];

        let first_sha = write_tensors(&first_path, 2, 2, &matrix, &present).unwrap();
        let second_sha = write_tensors(&second_path, 2, 2, &matrix, &present).unwrap();
        let first_bytes = fs::read(&first_path).unwrap();
        assert_eq!(first_sha, format!("{:x}", Sha256::digest(&first_bytes)));
        assert_eq!(first_sha, second_sha);
        assert_eq!(first_bytes, fs::read(&second_path).unwrap());

        let tensors = SafeTensors::deserialize(&first_bytes).unwrap();
        let vectors = tensors.tensor("embeddings").unwrap();
        assert_eq!(vectors.dtype(), Dtype::F16);
        assert_eq!(vectors.shape(), &[2, 2]);
        assert_eq!(vectors.data(), matrix);
        let mask = tensors.tensor("present").unwrap();
        assert_eq!(mask.dtype(), Dtype::BOOL);
        assert_eq!(mask.shape(), &[2]);
        assert_eq!(mask.data(), present);
    }

    #[test]
    fn reuses_exact_bytes_and_preserves_conflicting_files() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("index.json");
        let hash = publish_bytes(&path, b"same").unwrap();
        assert_eq!(hash, publish_bytes(&path, b"same").unwrap());
        assert!(matches!(
            publish_bytes(&path, b"diff"),
            Err(EmbeddingError::Conflict(existing)) if existing == path
        ));
        assert_eq!(fs::read(&path).unwrap(), b"same");
    }

    #[test]
    fn rejects_invalid_shapes_and_nonboolean_presence() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("invalid.safetensors");
        for invalid in [
            write_tensors(&path, usize::MAX, 2, &[], &[]),
            write_tensors(&path, 1, 1, &[], &[1]),
            write_tensors(&path, 1, 1, &[0, 0], &[2]),
        ] {
            assert!(matches!(invalid, Err(EmbeddingError::Invalid(_))));
        }
        assert!(!path.exists());
    }
}
