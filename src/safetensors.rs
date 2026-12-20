//! Reader for the `safetensors` format: 8 bytes (LE u64) with the length of
//! the JSON header, then the header itself (tensor name -> dtype/shape/offset),
//! then the raw data blob. Only reading is needed here (no writing), dtype F32.
//!
//! Loading picks between two backings depending on `ram_budget_bytes` (see
//! `hw.rs`): if the whole file fits the budget it's read eagerly into a
//! `Vec<u8>` (one read syscall, fastest); otherwise it's memory-mapped, so
//! the OS pages the file in on demand instead of us holding two full copies
//! (the raw file bytes and the `Vec<f32>` tensors extracted from them)
//! resident at once while loading.

use crate::json::{self, Value};
use memmap2::Mmap;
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
            eprintln!(
                "[quern: {path} ({:.0} MB) is over the RAM budget ({:.0} MB); memory-mapping it instead of reading it whole]",
                file_len as f64 / 1e6,
                ram_budget_bytes as f64 / 1e6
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
    pub fn get_f32(&self, name: &str) -> Result<Vec<f32>, String> {
        let e = self.entries.get(name).ok_or_else(|| format!("tensore mancante: {name}"))?;
        if e.dtype != "F32" {
            return Err(format!("tensore '{name}' ha dtype {}, atteso F32", e.dtype));
        }
        let (start, end) = e.offset;
        let bytes = self.backing.bytes();
        let slice = bytes
            .get(self.data_start + start..self.data_start + end)
            .ok_or_else(|| format!("offset fuori range per '{name}'"))?;
        if slice.len() % 4 != 0 {
            return Err(format!("tensore '{name}': lunghezza byte non multipla di 4"));
        }
        Ok(slice.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    /// Writes a minimal valid single-tensor safetensors file: one F32
    /// tensor named "w" with values [1.0, 2.0, 3.0, 4.0].
    fn write_tiny_safetensors(path: &std::path::Path) {
        let data: [f32; 4] = [1.0, 2.0, 3.0, 4.0];
        let data_bytes: Vec<u8> = data.iter().flat_map(|f| f.to_le_bytes()).collect();
        let header = format!(r#"{{"w":{{"dtype":"F32","shape":[2,2],"data_offsets":[0,{}]}}}}"#, data_bytes.len());
        let header_bytes = header.as_bytes();
        let mut file = fs::File::create(path).unwrap();
        file.write_all(&(header_bytes.len() as u64).to_le_bytes()).unwrap();
        file.write_all(header_bytes).unwrap();
        file.write_all(&data_bytes).unwrap();
    }

    #[test]
    fn reads_tensor_when_read_whole_within_ram_budget() {
        let path = std::env::temp_dir().join("quern_test_owned.safetensors");
        write_tiny_safetensors(&path);
        let st = SafeTensors::load(path.to_str().unwrap(), u64::MAX).unwrap();
        assert_eq!(st.get_f32("w").unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
        fs::remove_file(&path).ok();
    }

    #[test]
    fn reads_tensor_via_mmap_when_over_ram_budget() {
        let path = std::env::temp_dir().join("quern_test_mmap.safetensors");
        write_tiny_safetensors(&path);
        // Budget of 0 forces the memory-mapped path regardless of file size.
        let st = SafeTensors::load(path.to_str().unwrap(), 0).unwrap();
        assert_eq!(st.get_f32("w").unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
        fs::remove_file(&path).ok();
    }

    #[test]
    fn rejects_missing_tensor_and_missing_file() {
        let path = std::env::temp_dir().join("quern_test_errors.safetensors");
        write_tiny_safetensors(&path);
        let st = SafeTensors::load(path.to_str().unwrap(), u64::MAX).unwrap();
        assert!(st.get_f32("missing").is_err());
        assert!(SafeTensors::load("/no/such/file.safetensors", u64::MAX).is_err());
        fs::remove_file(&path).ok();
    }
}
