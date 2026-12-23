//! Reader for the `safetensors` format: 8 bytes (LE u64) with the length of
//! the JSON header, then the header itself (tensor name -> dtype/shape/offset),
//! then the raw data blob. Only reading is needed here (no writing), dtype F32.
//!
//! Loading picks between two backings depending on `ram_budget_bytes` (see
//! `hw.rs`): if the whole file fits the budget it's read eagerly into a
//! `Vec<u8>` (one read syscall, fastest); otherwise it's memory-mapped, so
//! the OS pages the file in on demand instead of reading it whole upfront.
//! Either way, `get_f32_view` hands out a *view* into whichever backing is
//! in use, not a decoded copy (see its doc comment): no tensor is ever
//! permanently materialized as a second, separate `Vec<f32>` alongside the
//! backing's own bytes.

use crate::json::{self, Value};
use memmap2::Mmap;
use std::borrow::Cow;
use std::collections::HashMap;
use std::fs::{self, File};

struct Entry {
    dtype: String,
    offset: (usize, usize),
}

enum Backing {
    Owned(Vec<u8>),
    Mapped(Mmap),
}

impl Backing {
    fn bytes(&self) -> &[u8] {
        match self {
            Backing::Owned(v) => v,
            Backing::Mapped(m) => m,
        }
    }
}

pub struct SafeTensors {
    backing: Backing,
    data_start: usize,
    entries: HashMap<String, Entry>,
}

impl SafeTensors {
    /// Loads a `.safetensors` file: eagerly if it fits in `ram_budget_bytes`,
    /// memory-mapped otherwise (see module docs).
    pub fn load(path: &str, ram_budget_bytes: u64) -> Result<SafeTensors, String> {
        let file = File::open(path).map_err(|e| format!("{path}: {e}"))?;
        let file_len = file.metadata().map_err(|e| format!("{path}: {e}"))?.len();

        let backing = if file_len <= ram_budget_bytes {
            Backing::Owned(fs::read(path).map_err(|e| format!("{path}: {e}"))?)
        } else {
            tracing::info!(
                path,
                file_mb = file_len / 1_000_000,
                budget_mb = ram_budget_bytes / 1_000_000,
                "file is over the RAM budget; memory-mapping it instead of reading it whole"
            );
            // Safety: we assume the file isn't modified while mapped, the
            // same assumption every other mmap-based model loader makes.
            Backing::Mapped(unsafe { Mmap::map(&file) }.map_err(|e| format!("{path}: {e}"))?)
        };
        let bytes = backing.bytes();

        if bytes.len() < 8 {
            return Err(format!("{path}: file troppo corto per un header safetensors"));
        }
        let header_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
        if bytes.len() < 8 + header_len {
            return Err(format!("{path}: header troncato"));
        }
        let header_str = std::str::from_utf8(&bytes[8..8 + header_len])
            .map_err(|e| format!("{path}: header non UTF-8: {e}"))?;
        let header = json::parse(header_str)?;
        let obj = header.as_obj().ok_or_else(|| format!("{path}: header non e' un oggetto JSON"))?;

        let mut entries = HashMap::new();
        for (name, v) in obj {
            if name == "__metadata__" {
                continue;
            }
            let dtype = v
                .get("dtype")
                .and_then(Value::as_str)
                .ok_or_else(|| format!("{path}: tensore '{name}' senza dtype"))?
                .to_string();
            let offs = v
                .get("data_offsets")
                .and_then(Value::as_arr)
                .ok_or_else(|| format!("{path}: tensore '{name}' senza data_offsets"))?;
            if offs.len() != 2 {
                return Err(format!("{path}: tensore '{name}' con data_offsets malformato"));
            }
            let start = offs[0].as_usize().ok_or_else(|| format!("{path}: offset non valido per '{name}'"))?;
            let end = offs[1].as_usize().ok_or_else(|| format!("{path}: offset non valido per '{name}'"))?;
            entries.insert(name.clone(), Entry { dtype, offset: (start, end) });
        }

        Ok(SafeTensors { backing, data_start: 8 + header_len, entries })
    }

    /// Returns the f32 values of tensor `name` (must have dtype F32).
    ///
    /// Zero-copy (`Cow::Borrowed`) whenever the host is little-endian (true
    /// for every target this project runs on: x86_64, aarch64, wasm32) and
    /// the tensor's byte offset is a multiple of 4 -- the common case, since
    /// every tensor in a model is F32 (4-byte elements) and safetensors
    /// writers typically pad the header so the data segment starts aligned.
    /// Decodes into an owned `Vec` only as a fallback for the rare file
    /// where that offset isn't aligned, so correctness never depends on a
    /// particular writer's padding choice.
    ///
    /// This is what makes memory-mapped models usable without holding every
    /// tensor resident as a separate owned copy (see issue #1): the returned
    /// slice, in the common case, is a direct view into the mapped file, so
    /// the only bytes actually paged into RAM are the ones a forward pass
    /// touches, and the OS (not this process) decides when to evict them
    /// under memory pressure.
    pub fn get_f32_view(&self, name: &str) -> Result<Cow<'_, [f32]>, String> {
        let e = self.entries.get(name).ok_or_else(|| format!("tensore mancante: {name}"))?;
        if e.dtype != "F32" {
            return Err(format!("tensore '{name}' ha dtype {}, atteso F32", e.dtype));
        }
        let (start, end) = e.offset;
        let abs_start = self.data_start + start;
        let bytes = self.backing.bytes();
        let slice = bytes.get(abs_start..self.data_start + end).ok_or_else(|| format!("offset fuori range per '{name}'"))?;
        if slice.len() % 4 != 0 {
            return Err(format!("tensore '{name}': lunghezza byte non multipla di 4"));
        }

        // Checking the *runtime pointer's* alignment, not just the
        // file-relative offset: `Mmap` always starts on a page boundary (so
        // 4-aligned), but `Vec<u8>` (the `Owned` backing) is only
        // guaranteed 1-byte alignment by the language, even though common
        // allocators happen to align it more generously -- so the offset
        // being a multiple of 4 isn't by itself enough to prove the actual
        // address is.
        if cfg!(target_endian = "little") && (slice.as_ptr() as usize) % 4 == 0 {
            // Safety: the pointer's alignment was just checked directly, so
            // `slice.as_ptr()` is a validly-aligned `*const f32`.
            // `slice.len()` is a multiple of 4 (just checked), so
            // `slice.len() / 4` f32 values fit exactly within it. The host
            // being little-endian (checked) matches safetensors' fixed
            // little-endian f32 layout, so no byte-swapping is needed.
            let f32s = unsafe { std::slice::from_raw_parts(slice.as_ptr() as *const f32, slice.len() / 4) };
            Ok(Cow::Borrowed(f32s))
        } else {
            Ok(Cow::Owned(slice.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    /// Writes a minimal valid single-tensor safetensors file: one F32
    /// tensor named "w" with values [1.0, 2.0, 3.0, 4.0]. `pad_spaces`
    /// (insignificant JSON whitespace right after the opening brace) lets
    /// tests control the header's exact byte length, and therefore whether
    /// the data segment ends up 4-byte aligned or not.
    fn write_tiny_safetensors(path: &std::path::Path, pad_spaces: usize) {
        let data: [f32; 4] = [1.0, 2.0, 3.0, 4.0];
        let data_bytes: Vec<u8> = data.iter().flat_map(|f| f.to_le_bytes()).collect();
        let pad = " ".repeat(pad_spaces);
        let header = format!(r#"{{{pad}"w":{{"dtype":"F32","shape":[2,2],"data_offsets":[0,{}]}}}}"#, data_bytes.len());
        let header_bytes = header.as_bytes();
        let mut file = fs::File::create(path).unwrap();
        file.write_all(&(header_bytes.len() as u64).to_le_bytes()).unwrap();
        file.write_all(header_bytes).unwrap();
        file.write_all(&data_bytes).unwrap();
    }

    #[test]
    fn reads_tensor_when_read_whole_within_ram_budget() {
        let path = std::env::temp_dir().join("quern_test_owned.safetensors");
        write_tiny_safetensors(&path, 0);
        let st = SafeTensors::load(path.to_str().unwrap(), u64::MAX).unwrap();
        assert_eq!(st.get_f32_view("w").unwrap().into_owned(), vec![1.0, 2.0, 3.0, 4.0]);
        fs::remove_file(&path).ok();
    }

    #[test]
    fn reads_tensor_via_mmap_when_over_ram_budget() {
        let path = std::env::temp_dir().join("quern_test_mmap.safetensors");
        write_tiny_safetensors(&path, 0);
        // Budget of 0 forces the memory-mapped path regardless of file size.
        let st = SafeTensors::load(path.to_str().unwrap(), 0).unwrap();
        assert_eq!(st.get_f32_view("w").unwrap().into_owned(), vec![1.0, 2.0, 3.0, 4.0]);
        fs::remove_file(&path).ok();
    }

    #[test]
    fn rejects_missing_tensor_and_missing_file() {
        let path = std::env::temp_dir().join("quern_test_errors.safetensors");
        write_tiny_safetensors(&path, 0);
        let st = SafeTensors::load(path.to_str().unwrap(), u64::MAX).unwrap();
        assert!(st.get_f32_view("missing").is_err());
        assert!(SafeTensors::load("/no/such/file.safetensors", u64::MAX).is_err());
        fs::remove_file(&path).ok();
    }

    /// `get_f32_view` has two paths: a zero-copy cast when the tensor's
    /// data happens to start at a 4-byte-aligned offset, and a decode-into-
    /// `Vec` fallback otherwise (see its doc comment). Exercises both by
    /// forcing the header to a length that misaligns the data segment, and
    /// checks the decoded values are still correct either way -- this is
    /// what proves correctness doesn't depend on a particular safetensors
    /// writer's padding choice.
    #[test]
    fn decodes_correctly_whether_or_not_the_data_segment_is_aligned() {
        for pad_spaces in 0..4 {
            let path = std::env::temp_dir().join(format!("quern_test_align_{pad_spaces}.safetensors"));
            write_tiny_safetensors(&path, pad_spaces);
            let st = SafeTensors::load(path.to_str().unwrap(), u64::MAX).unwrap();
            assert_eq!(
                st.get_f32_view("w").unwrap().into_owned(),
                vec![1.0, 2.0, 3.0, 4.0],
                "mismatch with pad_spaces={pad_spaces}"
            );
            fs::remove_file(&path).ok();
        }
    }
}
