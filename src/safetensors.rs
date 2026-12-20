//! Reader for the `safetensors` format: 8 bytes (LE u64) with the length of
//! the JSON header, then the header itself (tensor name -> dtype/shape/offset),
//! then the raw data blob. Only reading is needed here (no writing), dtype F32.

use crate::json::{self, Value};
use std::collections::HashMap;
use std::fs;

struct Entry {
    dtype: String,
    offset: (usize, usize),
}

pub struct SafeTensors {
    data: Vec<u8>,
    entries: HashMap<String, Entry>,
}

impl SafeTensors {
    pub fn load(path: &str) -> Result<SafeTensors, String> {
        let bytes = fs::read(path).map_err(|e| format!("{path}: {e}"))?;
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

        let data_start = 8 + header_len;
        Ok(SafeTensors { data: bytes[data_start..].to_vec(), entries })
    }

    /// Returns the f32 values of tensor `name` (must have dtype F32).
    pub fn get_f32(&self, name: &str) -> Result<Vec<f32>, String> {
        let e = self.entries.get(name).ok_or_else(|| format!("tensore mancante: {name}"))?;
        if e.dtype != "F32" {
            return Err(format!("tensore '{name}' ha dtype {}, atteso F32", e.dtype));
        }
        let (start, end) = e.offset;
        let slice = self.data.get(start..end).ok_or_else(|| format!("offset fuori range per '{name}'"))?;
        if slice.len() % 4 != 0 {
            return Err(format!("tensore '{name}': lunghezza byte non multipla di 4"));
        }
        Ok(slice.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }
}
