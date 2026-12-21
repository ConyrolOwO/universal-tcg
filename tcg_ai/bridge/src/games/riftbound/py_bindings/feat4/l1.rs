//! Strict per-leaf payloads for a single inference cache. The caller scopes
//! keys to frozen model/assets and precision. Only batch addresses are removed.
//! No approximate hashes or game state identities cross the Python boundary.
use crate::common::features::{FEAT_ABI_VERSION, pack::PackedWorldBatch};
use numpy::{Element, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::{
    exceptions::PyValueError,
    prelude::*,
    types::{PyBytes, PyDict},
};
use std::collections::BTreeMap;

fn bad(message: impl ToString) -> PyErr {
    PyValueError::new_err(message.to_string())
}

fn field<'py>(d: &Bound<'py, PyDict>, name: &str) -> PyResult<Bound<'py, PyAny>> {
    d.get_item(name)?
        .ok_or_else(|| bad(format!("missing {name}")))
}

fn table<'py, T: Element>(
    d: &Bound<'py, PyDict>,
    name: &str,
) -> PyResult<PyReadonlyArray2<'py, T>> {
    let a = field(d, name)?.extract::<PyReadonlyArray2<T>>()?;
    let cols = match name {
        "own_pool" => 3,
        "symbols" => 4,
        _ => PackedWorldBatch::COLUMNS
            .iter()
            .find(|(n, _)| *n == name)
            .ok_or_else(|| bad("unknown feat4 table"))?
            .1
            .len(),
    };
    if a.shape()[1] != cols || !a.is_c_contiguous() {
        return Err(bad(format!("invalid {name} layout")));
    }
    Ok(a)
}

fn boundaries(a: &[u64], n: usize, total: usize) -> PyResult<()> {
    if a.len() != n + 1
        || a.first() != Some(&0)
        || a.last() != Some(&(total as u64))
        || a.windows(2).any(|pair| pair[0] > pair[1])
    {
        return Err(bad("invalid CSR boundaries"));
    }
    Ok(())
}

#[derive(Default)]
struct Key(Vec<u8>);

impl Key {
    fn word(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_ne_bytes());
    }

    // Every variable-length segment has a length prefix. Concrete dtypes
    // and column counts are checked when borrowing the packed Rust tables.
    fn segment<T: Copy>(&mut self, data: &[T], bytes: impl Fn(T) -> [u8; 8]) {
        self.word(data.len() as u64);
        let start = self.0.len();
        self.0.resize(start + data.len() * 8, 0);
        for (src, dst) in data.iter().zip(self.0[start..].as_chunks_mut::<8>().0) {
            *dst = bytes(*src);
        }
    }

    fn csr(&mut self, bounds: &[u64], symbols: &[u64], a: usize, b: usize) -> (usize, usize) {
        let start = bounds[a] as usize;
        let end = bounds[b] as usize;
        self.word((b - a) as u64);
        for pair in bounds[a..=b].windows(2) {
            self.word(pair[1] - pair[0]);
        }
        self.segment(&symbols[4 * start..4 * end], u64::to_ne_bytes);
        (start, end)
    }
}

/// A side table is grouped by frame. Preserve order even for repeated
/// or non-monotone entity addresses inside a single frame.
fn side(
    keys: &mut [Key],
    frames: &[[u64; 10]],
    obs: &Bound<'_, PyDict>,
    name: &str,
    token: bool,
) -> PyResult<()> {
    let t = table::<i64>(obs, name)?;
    let mut remaining = t.as_slice().map_err(bad)?;
    let width = t.shape()[1];
    for (i, (key, f)) in keys.iter_mut().zip(frames).enumerate() {
        let (base, limit) = if token {
            (f[3], f[3] + f[4])
        } else {
            (i as u64, i as u64 + 1)
        };
        let start = key.0.len();
        key.word(0);
        while let Some(&address) = remaining.first() {
            if address < 0 || (address as u64) < base {
                return Err(bad("invalid side-table frame order"));
            }
            if address as u64 >= limit {
                break;
            }
            key.word(address as u64 - base);
            for &v in &remaining[1..width] {
                key.word(v as u64);
            }
            remaining = &remaining[width..];
        }
        let count = ((key.0.len() - start - 8) / 8) as u64;
        key.0[start..start + 8].copy_from_slice(&count.to_ne_bytes());
    }
    if !remaining.is_empty() {
        return Err(bad("side-table address outside frame"));
    }
    Ok(())
}

fn observations(obs: &Bound<'_, PyDict>, keys: &mut [Key]) -> PyResult<()> {
    let own = obs.contains("own_pool")?;
    if field(obs, "abi")?.extract::<String>()? != FEAT_ABI_VERSION
        || obs.len() != PackedWorldBatch::COLUMNS.len() + 1 + usize::from(own)
    {
        return Err(bad("unexpected feat4 observation schema"));
    }
    let frames = table::<u64>(obs, "frames")?;
    let frames = frames.as_slice().map_err(bad)?.as_chunks::<10>().0;
    let buckets = table::<u64>(obs, "bucket_counts")?;
    let globals = table::<i64>(obs, "global")?;
    let players = table::<i64>(obs, "global_player")?;
    let tokens = table::<i64>(obs, "token_header")?;
    let entities = table::<i64>(obs, "entity_dyn")?;
    let rel = field(obs, "rel_bitmask_u16")?.extract::<PyReadonlyArray1<u16>>()?;
    let rel = rel.as_slice().map_err(bad)?;
    let pages = table::<u64>(obs, "pages")?;
    let pages = pages.as_slice().map_err(bad)?.as_chunks::<4>().0;
    let page_keys = table::<u64>(obs, "page_keys")?;
    if frames.len() != keys.len()
        || globals.shape()[0] != keys.len()
        || players.shape()[0] != keys.len() * 2
        || tokens.shape()[0] != entities.shape()[0]
    {
        return Err(bad("inconsistent feat4 row counts"));
    }
    let (mut first, mut relation, mut page, mut pointer) = (0usize, 0usize, 0usize, 0usize);
    let mut histogram = BTreeMap::<u64, u64>::new();
    for (i, (f, key)) in frames.iter().zip(keys.iter_mut()).enumerate() {
        let n = f[4] as usize;
        let num_pages = f[9] as usize;
        if n == 0
            || n > tokens.shape()[0] - first
            || num_pages == 0
            || num_pages > pages.len() - page
            || (f[3], f[7], f[8]) != (first as u64, relation as u64, page as u64)
            || n > (rel.len() - relation) / n
        {
            return Err(bad("invalid feat4 frame span"));
        }
        *histogram.entry(f[6]).or_default() += 1;
        key.0.reserve(4096 + n * 420 + 2 * n * n);
        key.word(own as u64);
        let mut frame = *f;
        frame[3] = 0;
        frame[7] = 0;
        frame[8] = 0;
        key.segment(&frame, u64::to_ne_bytes);
        key.segment(&[f[6], 1], u64::to_ne_bytes);
        for (a, lo, hi) in [
            (&globals, i, i + 1),
            (&players, i * 2, i * 2 + 2),
            (&tokens, first, first + n),
            (&entities, first, first + n),
        ] {
            let width = a.shape()[1];
            key.segment(
                &a.as_slice().map_err(bad)?[lo * width..hi * width],
                i64::to_ne_bytes,
            );
        }
        let pos = key.0.len();
        key.0.resize(pos + 2 * n * n, 0);
        for (src, dst) in rel[relation..relation + n * n]
            .iter()
            .zip(key.0[pos..].as_chunks_mut::<2>().0)
        {
            *dst = src.to_ne_bytes();
        }
        let base = pointer;
        for &[owner, start, len, bucket] in &pages[page..page + num_pages] {
            if owner != i as u64
                || start != pointer as u64
                || len as usize > page_keys.shape()[0] - pointer
            {
                return Err(bad("invalid page boundaries"));
            }
            key.segment(&[0, (pointer - base) as u64, len, bucket], u64::to_ne_bytes);
            pointer += len as usize;
        }
        key.segment(
            &page_keys.as_slice().map_err(bad)?[4 * base..4 * pointer],
            u64::to_ne_bytes,
        );
        page += num_pages;
        first += n;
        relation += n * n;
    }
    if first != tokens.shape()[0]
        || page != pages.len()
        || relation != rel.len()
        || pointer != page_keys.shape()[0]
        || histogram.into_iter().map(|(b, n)| [b, n]).ne(buckets
            .as_slice()
            .map_err(bad)?
            .as_chunks::<2>()
            .0
            .iter()
            .copied())
    {
        return Err(bad("unowned data or invalid bucket_counts"));
    }
    for name in [
        "opp_pool",
        "known_deck_positions",
        "revealed_faces",
        "ordered_targets",
    ] {
        side(keys, frames, obs, name, false)?;
    }
    if own {
        side(keys, frames, obs, "own_pool", false)?;
    }
    for name in [
        "history_event",
        "quotes",
        "activation_quotes",
        "cost_modifiers",
        "already_selected_order",
        "produced_energy",
    ] {
        side(keys, frames, obs, name, true)?;
    }
    Ok(())
}

/// Build exact canonical byte keys for packed, enumerated rows only.
/// Scope the returned bytes to model, assets, precision and layout version.
#[pyfunction]
fn feat4_l1_keys<'py>(
    py: Python<'py>,
    wave: &Bound<'py, PyDict>,
) -> PyResult<Vec<Bound<'py, PyBytes>>> {
    let rows = field(wave, "rows")?;
    let n = rows.len()?;
    let seq = field(wave, "sequences")?.downcast_into::<PyDict>()?;
    let masks = field(wave, "masks")?.downcast_into::<PyDict>()?;
    let a = field(wave, "sequence_offsets")?.extract::<PyReadonlyArray1<u64>>()?;
    let a = a.as_slice().map_err(bad)?;
    let b = field(&seq, "offsets")?.extract::<PyReadonlyArray1<u64>>()?;
    let b = b.as_slice().map_err(bad)?;
    let c = field(&masks, "offsets")?.extract::<PyReadonlyArray1<u64>>()?;
    let c = c.as_slice().map_err(bad)?;
    let paths = table::<u64>(&seq, "symbols")?;
    let paths = paths.as_slice().map_err(bad)?;
    let legal = table::<u64>(&masks, "symbols")?;
    let legal = legal.as_slice().map_err(bad)?;
    let protected = field(wave, "protected_offsets")?.extract::<PyReadonlyArray1<u64>>()?;
    boundaries(protected.as_slice().map_err(bad)?, n, 0)?;
    boundaries(
        a,
        n,
        b.len()
            .checked_sub(1)
            .ok_or_else(|| bad("empty path index"))?,
    )?;
    boundaries(b, b.len() - 1, paths.len() / 4)?;
    boundaries(c, paths.len() / 4, legal.len() / 4)?;
    let mut keys: Vec<_> = (0..n).map(|_| Key::default()).collect();
    let obs = field(wave, "observation")?.downcast_into::<PyDict>()?;
    observations(&obs, &mut keys)?;
    for (i, key) in keys.iter_mut().enumerate() {
        let row = rows.get_item(i)?;
        let width = row.get_item(3)?.extract::<u64>()?;
        if row.get_item(2)?.extract::<String>()? != "enumerate" || a[i + 1] - a[i] != width {
            return Err(bad("expected exhaustive unprotected rows"));
        }
        key.word(width);
        let (lo, hi) = key.csr(b, paths, a[i] as usize, a[i + 1] as usize);
        key.csr(c, legal, lo, hi);
    }
    Ok(keys.into_iter().map(|k| PyBytes::new(py, &k.0)).collect())
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(feat4_l1_keys, m)?)
}
