//! Reader for the `safetensors` format: 8 bytes (LE u64) with the length of
//! the JSON header, then the header itself (tensor name -> dtype/shape/offset),
//! then the raw data blob. Only reading is needed here (no writing). F32 and
//! BF16 tensors are supported (see `get_f32_view`).
//!
//! Loading picks between two backings depending on `ram_budget_bytes` (see
//! `hw.rs`): if the whole file fits the budget it's read eagerly into a
//! `Vec<u8>` (one read syscall, fastest); otherwise it's memory-mapped, so
//! the OS pages the file in on demand instead of reading it whole upfront.
//! Either way, `get_f32_view` hands out a *view* into whichever backing is
//! in use for F32 tensors, not a decoded copy (see its doc comment): no F32
//! tensor is ever permanently materialized as a second, separate `Vec<f32>`
//! alongside the backing's own bytes. BF16 tensors are always decoded into
//! an owned `Vec` (two-byte elements can't be reinterpreted as four-byte
//! ones), same as the rare F32 misalignment fallback.
//!
//! A model's weights may be split across more than one `.safetensors` file,
//! indexed by a `model.safetensors.index.json` next to them (HF's sharding
//! convention for larger checkpoints, e.g. Gemma) instead of one
//! `model.safetensors`. `ModelWeights::load_dir` hides that from callers:
//! it opens whichever shape the model directory actually has and hands back
//! one `get_f32_view` that looks up the right shard underneath, whichever
//! layout the directory actually has.
//!
//! `load_dir`'s `quantize` flag (see issue #4), when set, converts the
//! loaded weights to int8 right after loading (`ModelWeights::quantize`):
//! an opt-in RAM reduction, not a speed one -- see that function's doc
//! comment for the scheme and its trade-offs.

use crate::weights::cache::BoundedCache;
use crate::json::{self, Value};
use memmap2::Mmap;
use std::borrow::Cow;
use std::collections::HashMap;
use std::fs::{self, File};
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex};

struct Entry {
    dtype: String,
    offset: (usize, usize),
    shape: Vec<usize>,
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

/// Like `std::borrow::Cow<[f32]>` (`Borrowed`/`Owned` mean exactly what
/// they do there), plus a third case `Cow` has no room for: `Shared`, an
/// `Arc`-backed clone out of `ModelWeights::Cached`'s bounded, evicting
/// cache (issue #98). That cache can legally evict an entry out from
/// under a concurrent reader (`quern serve`'s `--max-concurrent`/
/// `--continuous-batching` run multiple request threads against one
/// model, see `server.rs`'s own module doc comment) -- a plain `Cow`
/// pointing straight into the cache's `HashMap` wouldn't survive that;
/// cloning the `Arc` out instead means the underlying `Vec`'s memory
/// stays alive via the refcount for as long as this view is held, even
/// if the cache entry itself is gone by the time it's dropped. `F32`
/// tensors (almost every access -- see `SafeTensors::get_f32_view`'s own
/// doc comment) never need this: they stay zero-copy `Borrowed`, tied to
/// `&self`'s lifetime, which outlives every call using it.
#[derive(Debug)]
pub enum TensorView<'a> {
    Borrowed(&'a [f32]),
    Owned(Vec<f32>),
    Shared(Arc<Vec<f32>>),
}

impl std::ops::Deref for TensorView<'_> {
    type Target = [f32];
    fn deref(&self) -> &[f32] {
        match self {
            TensorView::Borrowed(s) => s,
            TensorView::Owned(v) => v,
            TensorView::Shared(a) => a,
        }
    }
}

impl TensorView<'_> {
    /// Same contract as `Cow::into_owned`: clones only when there isn't
    /// already an owned `Vec` to hand back (`Borrowed`); `Owned` moves
    /// its `Vec` out for free, `Shared` still has to clone (can't move
    /// out of a value other callers of the same cache entry may still
    /// hold a reference to).
    pub fn into_owned(self) -> Vec<f32> {
        match self {
            TensorView::Borrowed(s) => s.to_vec(),
            TensorView::Owned(v) => v,
            TensorView::Shared(a) => a.as_ref().clone(),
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
            let shape = v
                .get("shape")
                .and_then(Value::as_arr)
                .ok_or_else(|| format!("{path}: tensore '{name}' senza shape"))?
                .iter()
                .map(|d| d.as_usize().ok_or_else(|| format!("{path}: dimensione di shape non valida per '{name}'")))
                .collect::<Result<Vec<usize>, String>>()?;
            entries.insert(name.clone(), Entry { dtype, offset: (start, end), shape });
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
    pub fn get_f32_view(&self, name: &str) -> Result<TensorView<'_>, String> {
        let e = self.entries.get(name).ok_or_else(|| format!("tensore mancante: {name}"))?;
        let (start, end) = e.offset;
        let abs_start = self.data_start + start;
        let bytes = self.backing.bytes();
        let slice = bytes.get(abs_start..self.data_start + end).ok_or_else(|| format!("offset fuori range per '{name}'"))?;
        Self::decode_bytes(slice, &e.dtype, name)
    }

    /// Returns `name`'s on-disk dtype string and shape, without
    /// decoding anything -- for a caller that needs to validate a
    /// tensor's metadata before deciding how to interpret its raw
    /// bytes (e.g. `weights::mxfp4`'s packed `U8` `blocks`/`scales`,
    /// a format this reader never decodes itself), which
    /// `get_f32_view`/`get_bf16_bits` don't expose on their own since
    /// they only ever hand back already-decoded `f32`/`u16` values.
    pub fn tensor_info(&self, name: &str) -> Result<(&str, &[usize]), String> {
        let e = self.entries.get(name).ok_or_else(|| format!("tensore mancante: {name}"))?;
        Ok((&e.dtype, &e.shape))
    }

    /// Returns `name`'s raw bytes exactly as stored on disk, whatever
    /// its dtype -- zero-copy, same backing `get_f32_view` reads from.
    /// For a format this reader doesn't decode itself; a caller checks
    /// `tensor_info`'s dtype/shape first (this method doesn't, on its
    /// own, say anything about what the bytes mean).
    pub fn get_raw_bytes(&self, name: &str) -> Result<&[u8], String> {
        let e = self.entries.get(name).ok_or_else(|| format!("tensore mancante: {name}"))?;
        let (start, end) = e.offset;
        let abs_start = self.data_start + start;
        let abs_end = self.data_start + end;
        self.backing.bytes().get(abs_start..abs_end).ok_or_else(|| format!("offset fuori range per '{name}'"))
    }

    /// Returns just one row's own `row_len` f32 values out of tensor
    /// `name` (row `row`, 0-indexed over the tensor's first dimension),
    /// without decoding or caching the rest of the tensor at all (issue
    /// #112) -- a row-sized byte window of the same raw backing
    /// `get_f32_view` reads whole, decoded the same way
    /// (`Self::decode_bytes`). Meant for lookups that only ever need one
    /// row per call (the embedding table), not projections, which need
    /// every row to produce their output.
    pub fn get_f32_row(&self, name: &str, row: usize, row_len: usize) -> Result<TensorView<'_>, String> {
        let e = self.entries.get(name).ok_or_else(|| format!("tensore mancante: {name}"))?;
        let elem_size = match e.dtype.as_str() {
            "F32" => 4,
            "BF16" => 2,
            other => return Err(format!("tensore '{name}' ha dtype {other}, atteso F32 o BF16")),
        };
        let (start, end) = e.offset;
        let row_start = start + row * row_len * elem_size;
        let row_end = row_start + row_len * elem_size;
        if row_end > end {
            return Err(format!("riga {row} fuori range per il tensore '{name}'"));
        }
        let abs_start = self.data_start + row_start;
        let abs_end = self.data_start + row_end;
        let slice = self.backing.bytes().get(abs_start..abs_end).ok_or_else(|| format!("offset fuori range per '{name}'"))?;
        Self::decode_bytes(slice, &e.dtype, name)
    }

    /// Returns tensor `name`'s raw BF16 bit pattern -- one `u16` per
    /// element, no widening to `f32` at all -- or `Ok(None)` if it's F32
    /// on disk to begin with (issue #111): a caller wanting to upload a
    /// weight straight to cuBLAS's native BF16 GEMM support, instead of
    /// paying for a host-side BF16->F32 decode it will never actually
    /// use, falls back to [`SafeTensors::get_f32_view`]'s ordinary path
    /// on `None`, not an error -- there's no BF16 bit pattern to hand
    /// back for a tensor that was never BF16.
    ///
    /// Zero-copy (`Cow::Borrowed`) whenever the host is little-endian and
    /// the tensor's byte offset is 2-aligned -- same reasoning as
    /// `get_f32_view`'s own doc comment, at half the element size.
    /// Decodes into an owned `Vec` only as the rare unaligned fallback.
    pub fn get_bf16_bits(&self, name: &str) -> Result<Option<Cow<'_, [u16]>>, String> {
        let e = self.entries.get(name).ok_or_else(|| format!("tensore mancante: {name}"))?;
        if e.dtype != "BF16" {
            return Ok(None);
        }
        let (start, end) = e.offset;
        let abs_start = self.data_start + start;
        let slice = self.backing.bytes().get(abs_start..self.data_start + end).ok_or_else(|| format!("offset fuori range per '{name}'"))?;
        if !slice.len().is_multiple_of(2) {
            return Err(format!("tensore '{name}': lunghezza byte non multipla di 2"));
        }
        if cfg!(target_endian = "little") && (slice.as_ptr() as usize).is_multiple_of(2) {
            // Safety: alignment and length were just checked, matching
            // `decode_bytes`'s own F32 branch at half the element size;
            // the host being little-endian matches safetensors' fixed
            // little-endian layout, so no byte-swap is needed to view
            // these bytes as `[u16]` in place.
            let bits = unsafe { std::slice::from_raw_parts(slice.as_ptr() as *const u16, slice.len() / 2) };
            Ok(Some(Cow::Borrowed(bits)))
        } else {
            Ok(Some(Cow::Owned(slice.as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c)).collect())))
        }
    }

    /// Row-windowed counterpart to [`SafeTensors::get_bf16_bits`] -- same
    /// "just one row, no whole-tensor materialization" reasoning as
    /// [`SafeTensors::get_f32_row`] (issue #134's gpt-oss fused MoE
    /// tensors are the only caller of either row-windowed method), but
    /// handing back the row's own raw `u16` bits instead of decoding
    /// them to `f32` -- lets a caller upload a selected expert's own
    /// row straight to cuBLAS's native BF16 GEMM support (half the
    /// bytes, half the GPU weight-cache footprint, of the `f32` row
    /// [`SafeTensors::get_f32_row`] would hand back for the same data).
    /// `Ok(None)` if `name` is F32 on disk, same "fall back to the
    /// ordinary F32 path, not an error" contract as `get_bf16_bits`.
    pub fn get_bf16_bits_row(&self, name: &str, row: usize, row_len: usize) -> Result<Option<Cow<'_, [u16]>>, String> {
        let e = self.entries.get(name).ok_or_else(|| format!("tensore mancante: {name}"))?;
        if e.dtype != "BF16" {
            return Ok(None);
        }
        let (start, end) = e.offset;
        let row_start = start + row * row_len * 2;
        let row_end = row_start + row_len * 2;
        if row_end > end {
            return Err(format!("riga {row} fuori range per il tensore '{name}'"));
        }
        let abs_start = self.data_start + row_start;
        let abs_end = self.data_start + row_end;
        let slice = self.backing.bytes().get(abs_start..abs_end).ok_or_else(|| format!("offset fuori range per '{name}'"))?;
        if cfg!(target_endian = "little") && (slice.as_ptr() as usize).is_multiple_of(2) {
            // Safety: same alignment/length/endianness reasoning as
            // `get_bf16_bits`'s own identical branch just above.
            let bits = unsafe { std::slice::from_raw_parts(slice.as_ptr() as *const u16, slice.len() / 2) };
            Ok(Some(Cow::Borrowed(bits)))
        } else {
            Ok(Some(Cow::Owned(slice.as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c)).collect())))
        }
    }

    /// Shared decode logic between [`SafeTensors::get_f32_view`] (the
    /// whole tensor's own byte range) and [`SafeTensors::get_f32_row`]
    /// (one row's own, narrower byte range) -- same F32/BF16 handling
    /// either way, just over a different `slice`.
    fn decode_bytes<'a>(slice: &'a [u8], dtype: &str, name: &str) -> Result<TensorView<'a>, String> {
        match dtype {
            "F32" => {
                if !slice.len().is_multiple_of(4) {
                    return Err(format!("tensore '{name}': lunghezza byte non multipla di 4"));
                }
                // Checking the *runtime pointer's* alignment, not just the
                // file-relative offset: `Mmap` always starts on a page
                // boundary (so 4-aligned), but `Vec<u8>` (the `Owned`
                // backing) is only guaranteed 1-byte alignment by the
                // language, even though common allocators happen to align
                // it more generously -- so the offset being a multiple of 4
                // isn't by itself enough to prove the actual address is.
                if cfg!(target_endian = "little") && (slice.as_ptr() as usize).is_multiple_of(4) {
                    // Safety: the pointer's alignment was just checked
                    // directly, so `slice.as_ptr()` is a validly-aligned
                    // `*const f32`. `slice.len()` is a multiple of 4 (just
                    // checked), so `slice.len() / 4` f32 values fit exactly
                    // within it. The host being little-endian (checked)
                    // matches safetensors' fixed little-endian f32 layout,
                    // so no byte-swapping is needed.
                    let f32s = unsafe { std::slice::from_raw_parts(slice.as_ptr() as *const f32, slice.len() / 4) };
                    Ok(TensorView::Borrowed(f32s))
                } else {
                    Ok(TensorView::Owned(slice.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()))
                }
            }
            "BF16" => {
                if !slice.len().is_multiple_of(2) {
                    return Err(format!("tensore '{name}': lunghezza byte non multipla di 2"));
                }
                // bf16 is f32 truncated to its top 16 bits (same sign/exponent
                // layout, a shorter mantissa): widening it back is a shift
                // into the upper half of a u32, zero-filling the rest, then
                // reinterpreting those bits as f32. Two-byte elements can
                // never be viewed in place as four-byte ones, so this is
                // always a decode into an owned Vec, never zero-copy.
                Ok(TensorView::Owned(
                    slice.as_chunks::<2>().0.iter().map(|c| f32::from_bits((u16::from_le_bytes(*c) as u32) << 16)).collect(),
                ))
            }
            other => Err(format!("tensore '{name}' ha dtype {other}, atteso F32 o BF16")),
        }
    }

    /// Every tensor's name, dtype and shape in this file -- used by
    /// `ModelWeights::quantize` to decide, per tensor, whether it's worth
    /// quantizing at all (see `QuantizedTensor`'s doc comment), and by
    /// `ModelWeights::cache_bf16_lazily` to find which tensors are
    /// worth decoding once upfront (see its own doc comment).
    fn entries(&self) -> impl Iterator<Item = (&str, &str, &[usize])> {
        self.entries.iter().map(|(name, e)| (name.as_str(), e.dtype.as_str(), e.shape.as_slice()))
    }
}

/// Symmetric per-row int8 quantization of one weight matrix: `scale[r] =
/// max(abs(row r)) / 127`, `data[r][c] = round(value[r][c] / scale[r])`.
/// One scale per row (not one for the whole tensor) trades a negligible
/// amount of extra memory (one `f32` per row, vs. one per whole matrix)
/// for meaningfully better accuracy -- different output channels of a
/// weight matrix often have quite different value ranges, and a single
/// tensor-wide scale would waste int8's resolution on whichever channel
/// has the largest magnitude.
pub(crate) struct QuantizedTensor {
    data: Vec<i8>,
    scales: Vec<f32>,
    row_width: usize,
}

/// `out[i] = data[i] as f32 * scale` for one row (`scale` constant across
/// the whole call, same shape as `ops.rs`'s `axpy` taking its own scalar
/// `a`) -- `QuantizedTensor::dequantize`'s innermost loop, pulled out so
/// SIMD and scalar versions can share one call site instead of
/// duplicating the per-row dispatch (issue #121: this loop, unvectorized,
/// measured as the dominant cost of CPU `--quantize`, and -- for
/// `qwen2.rs`/`llama.rs`'s untied-to-the-GPU `lm_head` specifically --
/// of `--gpu --quantize` too, since that call never reaches the GPU at
/// all; see #118's own `gpu-int8-widen-qwen3-diagnostic.md`). Mirrors
/// `axpy`/`dot`'s own dispatch shape exactly (AVX2 -> NEON -> scalar
/// fallback), not a new pattern.
fn dequantize_row(out: &mut [f32], data: &[i8], scale: f32) {
    debug_assert_eq!(out.len(), data.len());
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            // Safety: the feature check just above is exactly what
            // `#[target_feature(enable = ...)]` requires before calling a
            // function built with that instruction set.
            return unsafe { dequantize_row_avx2(out, data, scale) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        // Safety: NEON is part of the aarch64 baseline ISA, always
        // present -- same reasoning as `ops.rs`'s own NEON calls.
        return unsafe { dequantize_row_neon(out, data, scale) };
    }
    #[allow(unreachable_code)]
    dequantize_row_scalar(out, data, scale);
}

fn dequantize_row_scalar(out: &mut [f32], data: &[i8], scale: f32) {
    for (o, &v) in out.iter_mut().zip(data) {
        *o = v as f32 * scale;
    }
}

/// AVX2: widens 8 `i8` lanes to `i32` (`_mm256_cvtepi8_epi32`, sign-
/// extending), converts to `f32`, then multiplies by the row's constant
/// scale -- no FMA needed (a plain multiply, not a multiply-add), unlike
/// `axpy`/`dot`'s own AVX2 paths. Whatever doesn't fill a full 8-lane step
/// falls back to the scalar loop, same tail-handling shape as `ops.rs`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dequantize_row_avx2(out: &mut [f32], data: &[i8], scale: f32) {
    use std::arch::x86_64::*;
    let n = out.len();
    let vscale = _mm256_set1_ps(scale);
    let mut i = 0;
    while i + 8 <= n {
        // Safety: `i + 8 <= n == out.len() == data.len()`, so the 8-byte
        // unaligned read and the 8-`f32` unaligned write starting at `i`
        // both stay in bounds. `_mm_loadl_epi64` reads exactly 8 bytes
        // (the lower 64 bits of the loaded 128-bit value, the rest
        // unused), matching `_mm256_cvtepi8_epi32`'s own input width (it
        // only ever reads the low 8 bytes of its `__m128i` argument).
        unsafe {
            let bytes = _mm_loadl_epi64(data.as_ptr().add(i) as *const __m128i);
            let widened = _mm256_cvtepi8_epi32(bytes);
            let as_f32 = _mm256_cvtepi32_ps(widened);
            let scaled = _mm256_mul_ps(as_f32, vscale);
            _mm256_storeu_ps(out.as_mut_ptr().add(i), scaled);
        }
        i += 8;
    }
    dequantize_row_scalar(&mut out[i..], &data[i..], scale);
}

/// NEON: same 8-lanes-per-iteration shape as the AVX2 path above, but
/// NEON has no single instruction for `i8` -> `i32` widening, so it's two
/// steps (`i8` -> `i16` via `vmovl_s8`, then each half of that -> `i32`
/// via `vmovl_s16`) before the usual convert-to-`f32`-and-multiply.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dequantize_row_neon(out: &mut [f32], data: &[i8], scale: f32) {
    use std::arch::aarch64::*;
    let n = out.len();
    let vscale = vdupq_n_f32(scale);
    let mut i = 0;
    while i + 8 <= n {
        // Safety: same bounds reasoning as `dequantize_row_avx2`'s loop,
        // just a different widening sequence to reach `i32`/`f32`.
        unsafe {
            let bytes = vld1_s8(data.as_ptr().add(i));
            let widened16 = vmovl_s8(bytes);
            let lo32 = vmovl_s16(vget_low_s16(widened16));
            let hi32 = vmovl_s16(vget_high_s16(widened16));
            let lo_f32 = vmulq_f32(vcvtq_f32_s32(lo32), vscale);
            let hi_f32 = vmulq_f32(vcvtq_f32_s32(hi32), vscale);
            vst1q_f32(out.as_mut_ptr().add(i), lo_f32);
            vst1q_f32(out.as_mut_ptr().add(i + 4), hi_f32);
        }
        i += 8;
    }
    dequantize_row_scalar(&mut out[i..], &data[i..], scale);
}

impl QuantizedTensor {
    fn quantize(values: &[f32], rows: usize) -> QuantizedTensor {
        let row_width = values.len() / rows;
        let mut data = vec![0i8; values.len()];
        let mut scales = vec![0f32; rows];
        for r in 0..rows {
            let row = &values[r * row_width..(r + 1) * row_width];
            let max_abs = row.iter().fold(0f32, |m, &v| m.max(v.abs()));
            // A scale of 1.0 for an all-zero row is an arbitrary but safe
            // choice: every value in it quantizes to 0/1.0 = 0 regardless,
            // so dequantizing gives back exactly zero either way; this
            // just avoids a 0/0 division.
            let scale = if max_abs == 0.0 { 1.0 } else { max_abs / 127.0 };
            scales[r] = scale;
            for (i, &v) in row.iter().enumerate() {
                data[r * row_width + i] = (v / scale).round().clamp(-127.0, 127.0) as i8;
            }
        }
        QuantizedTensor { data, scales, row_width }
    }

    fn dequantize(&self) -> Vec<f32> {
        let mut out = vec![0f32; self.data.len()];
        for (r, &scale) in self.scales.iter().enumerate() {
            let base = r * self.row_width;
            dequantize_row(&mut out[base..base + self.row_width], &self.data[base..base + self.row_width], scale);
        }
        out
    }
}

/// A model's weights, hiding whether they live in one `.safetensors` file or
/// are split across several (indexed by `model.safetensors.index.json`, the
/// convention HF uses for larger checkpoints -- see module docs).
pub enum ModelWeights {
    Single(SafeTensors),
    Sharded { shards: Vec<SafeTensors>, tensor_shard: HashMap<String, usize> },
    /// Built by `quantize` from a `Single`/`Sharded` value it consumes:
    /// every rank->=2 tensor (weight matrices -- the big ones) replaced by
    /// its `QuantizedTensor`, every smaller one (biases, LayerNorm/
    /// RMSNorm gains) kept as plain `f32` (see `quantize`'s doc comment
    /// for why). Never itself the result of `load_dir` directly.
    Quantized { quantized: HashMap<String, QuantizedTensor>, passthrough: HashMap<String, Vec<f32>> },
    /// Built by `cache_bf16_lazily` from a `Single`/`Sharded` value it
    /// wraps, whenever it has at least one BF16 tensor: each one is
    /// decoded to `f32` on its first access and kept in `cache` from then
    /// on, instead of being re-decoded on every single `get_f32_view`
    /// call (see that function's doc comment for why that repeated
    /// re-decode is expensive enough to matter). `cache` is bounded by
    /// `ram_budget_bytes` (issue #98, the host-RAM half of #96's shared
    /// `BoundedCache`) rather than requiring the *whole* model's decoded
    /// BF16 weights to fit upfront the way this used to work -- a model
    /// over budget now keeps whatever fits (evicting the least-recently-
    /// used tensor to make room for a new one) instead of caching
    /// nothing at all. F32 tensors stay routed through `inner`,
    /// unchanged (already zero-copy -- see `TensorView`'s doc comment --
    /// nothing to gain by caching those too).
    Cached {
        inner: Box<ModelWeights>,
        cache: Mutex<BoundedCache<String, Arc<Vec<f32>>>>,
        /// Cumulative hit/miss counts and miss bytes (issue #103's own
        /// profiling, same shape as `gpu.rs`'s `GpuMatmul` cache
        /// counters, added alongside them so a host-RAM miss -- a real
        /// BF16->F32 decode of the whole tensor, not just a cheap
        /// `Arc` clone -- can be told apart from a hit without guessing
        /// at it from timing alone). Relaxed: read-mostly diagnostics,
        /// not a synchronization point.
        ram_cache_hits: AtomicU64,
        ram_cache_misses: AtomicU64,
        ram_cache_miss_bytes: AtomicU64,
        /// Cumulative nanoseconds (issue #103, splitting "RAM cache
        /// cost" into its two genuinely different parts instead of
        /// reporting one lump sum): `decode_ns` wraps `inner.get_f32_view`
        /// on a miss -- dominated by the actual BF16->F32 conversion
        /// loop (see `SafeTensors::get_f32_view`'s own "BF16" branch);
        /// `lock_ns` wraps every `Mutex` acquisition on this cache,
        /// including `insert_if_idle`'s own `O(n)` LRU-eviction scan
        /// (`cache.rs`'s own doc comment names this as an accepted
        /// trade, not previously measured against this cache's real
        /// access pattern).
        decode_ns: AtomicU64,
        lock_ns: AtomicU64,
    },
}

impl ModelWeights {
    /// Loads a model's weights from `dir`: if `model.safetensors.index.json`
    /// is present, loads every shard it names (each shard gets its own
    /// eager-vs-mmap decision against `ram_budget_bytes`, same as a
    /// single-file model); otherwise loads the single `model.safetensors`.
    /// `quantize`, if set, then converts the result per `Self::quantize`'s
    /// doc comment (issue #4) -- in which case BF16 caching is skipped
    /// entirely, since `--quantize` is an explicit request to minimize RAM,
    /// which caching back to `f32` would silently undo. Otherwise,
    /// `cache_bf16_lazily` gets a chance to cache any BF16 tensors
    /// (issue #43).
    pub fn load_dir(dir: &str, ram_budget_bytes: u64, quantize: bool) -> Result<ModelWeights, String> {
        let raw = Self::load_dir_raw(dir, ram_budget_bytes)?;
        if quantize { raw.quantize() } else { Ok(raw.cache_bf16_lazily(ram_budget_bytes)) }
    }

    fn load_dir_raw(dir: &str, ram_budget_bytes: u64) -> Result<ModelWeights, String> {
        let index_path = format!("{}/model.safetensors.index.json", dir.trim_end_matches('/'));
        match fs::read_to_string(&index_path) {
            Ok(index_src) => {
                let index = json::parse(&index_src)?;
                let weight_map = index
                    .get("weight_map")
                    .and_then(Value::as_obj)
                    .ok_or_else(|| format!("{index_path}: campo 'weight_map' mancante"))?;

                let mut shard_names: Vec<&str> = weight_map.values().filter_map(Value::as_str).collect();
                shard_names.sort_unstable();
                shard_names.dedup();

                let mut shard_index_by_name = HashMap::new();
                let mut shards = Vec::with_capacity(shard_names.len());
                for (i, &fname) in shard_names.iter().enumerate() {
                    let path = format!("{}/{fname}", dir.trim_end_matches('/'));
                    shards.push(SafeTensors::load(&path, ram_budget_bytes)?);
                    shard_index_by_name.insert(fname, i);
                }

                let mut tensor_shard = HashMap::with_capacity(weight_map.len());
                for (tensor_name, fname_v) in weight_map {
                    let fname = fname_v.as_str().ok_or_else(|| format!("{index_path}: shard non valido per '{tensor_name}'"))?;
                    let &i = shard_index_by_name.get(fname).ok_or_else(|| format!("{index_path}: shard '{fname}' non caricato"))?;
                    tensor_shard.insert(tensor_name.clone(), i);
                }

                Ok(ModelWeights::Sharded { shards, tensor_shard })
            }
            Err(_) => Ok(ModelWeights::Single(SafeTensors::load(&format!("{}/model.safetensors", dir.trim_end_matches('/')), ram_budget_bytes)?)),
        }
    }

    pub fn get_f32_view(&self, name: &str) -> Result<TensorView<'_>, String> {
        match self {
            ModelWeights::Single(st) => st.get_f32_view(name),
            ModelWeights::Sharded { shards, tensor_shard } => {
                let &i = tensor_shard.get(name).ok_or_else(|| format!("tensore mancante: {name}"))?;
                shards[i].get_f32_view(name)
            }
            ModelWeights::Quantized { quantized, passthrough } => {
                if let Some(qt) = quantized.get(name) {
                    Ok(TensorView::Owned(qt.dequantize()))
                } else if let Some(v) = passthrough.get(name) {
                    Ok(TensorView::Borrowed(v))
                } else {
                    Err(format!("tensore mancante: {name}"))
                }
            }
            // `inner.get_f32_view` can itself race here: two request
            // threads (`quern serve`'s `--max-concurrent`/
            // `--continuous-batching`, see `server.rs`'s own module doc
            // comment) missing the cache for the same name at once would
            // both decode it -- wasted work, not a correctness bug, and
            // the second one to insert just overwrites the first's
            // entry. Mirrors `gpu.rs`'s `cached_upload` exactly (down to
            // the `Arc::strong_count(v) <= 1` idle check, protecting an
            // entry another thread's in-flight `TensorView::Shared` is
            // still reading from eviction).
            ModelWeights::Cached { inner, cache, ram_cache_hits, ram_cache_misses, ram_cache_miss_bytes, decode_ns, lock_ns } => {
                use std::sync::atomic::Ordering::Relaxed;
                let lock_start = std::time::Instant::now();
                let hit = cache.lock().unwrap().get(name);
                lock_ns.fetch_add(lock_start.elapsed().as_nanos() as u64, Relaxed);
                if let Some(cached) = hit {
                    ram_cache_hits.fetch_add(1, Relaxed);
                    return Ok(TensorView::Shared(cached));
                }
                let decode_start = std::time::Instant::now();
                let view = inner.get_f32_view(name)?;
                match view {
                    // An already-F32 tensor never goes through this
                    // cache at all (see this variant's own doc comment)
                    // -- not a hit or a miss, since nothing was decoded.
                    // `decode_start` is discarded here: `Borrowed` means
                    // `inner.get_f32_view` just returned a zero-copy
                    // slice, not a real decode, so timing it would
                    // understate `decode_ns`'s own per-miss average.
                    TensorView::Borrowed(v) => Ok(TensorView::Borrowed(v)),
                    owned @ (TensorView::Owned(_) | TensorView::Shared(_)) => {
                        let decoded = Arc::new(owned.into_owned());
                        decode_ns.fetch_add(decode_start.elapsed().as_nanos() as u64, Relaxed);
                        let bytes = std::mem::size_of_val(decoded.as_slice()) as u64;
                        ram_cache_misses.fetch_add(1, Relaxed);
                        ram_cache_miss_bytes.fetch_add(bytes, Relaxed);
                        let lock_start = std::time::Instant::now();
                        let mut guard = cache.lock().unwrap();
                        if let Some(cached) = guard.get(name) {
                            lock_ns.fetch_add(lock_start.elapsed().as_nanos() as u64, Relaxed);
                            return Ok(TensorView::Shared(cached));
                        }
                        guard.insert_if_idle(name.to_string(), Arc::clone(&decoded), bytes, |v| Arc::strong_count(v) <= 1);
                        lock_ns.fetch_add(lock_start.elapsed().as_nanos() as u64, Relaxed);
                        Ok(TensorView::Shared(decoded))
                    }
                }
            }
        }
    }

    /// Returns just one row's own `row_len` f32 values out of tensor
    /// `name` (issue #112), *bypassing* `Cached`'s own whole-tensor
    /// decode cache entirely when `self` is that variant -- caching a
    /// single row under the same key a whole-tensor fetch would use
    /// doesn't make sense (a later whole-tensor read would see a
    /// short, wrong-sized "cached" value), and the whole point of this
    /// method is to never decode or hold the rest of the tensor in the
    /// first place.
    ///
    /// `Quantized` used to dequantize the *whole* tensor on every call
    /// just to slice one row out of it (accepted at the time as
    /// `quantize`'s own already-known cost -- see that function's doc
    /// comment) -- found on real hardware (RunPod, 2026-12-27, issue
    /// #118's own GPU diagnostic session) to be the dominant cost of
    /// `--quantize` entirely on its own, nothing to do with the GPU: on
    /// a dense `Qwen3-0.6B` checkpoint, the embedding lookup alone (one
    /// call to this method per decode step, against the ~155M-element
    /// embedding table) cost ~437ms/token, versus ~0.002ms/token for
    /// the BF16/`f32` paths, dwarfing every other per-token cost
    /// combined. Fixed the same way [`ModelWeights::get_int8_quantized`]
    /// (issue #118) already avoids a whole-tensor decode elsewhere:
    /// index straight into the raw int8 bytes and this row's own scale,
    /// dequantizing only `row_len` elements -- same per-row-scale
    /// layout `gpu.rs`'s own int8 widening kernel assumes, just
    /// computed on the CPU instead of the GPU. Falls back
    /// to the whole-tensor path only for a passthrough tensor (`Ok(None)`
    /// from `get_int8_quantized`) -- `quantize` never quantizes those
    /// (biases, LayerNorm/RMSNorm gains) in the first place, so there's
    /// no int8 data to index into; such a tensor is also always rank 1
    /// in practice, so "the whole tensor" and "one row" already coincide.
    pub fn get_f32_row(&self, name: &str, row: usize, row_len: usize) -> Result<TensorView<'_>, String> {
        match self {
            ModelWeights::Single(st) => st.get_f32_row(name, row, row_len),
            ModelWeights::Sharded { shards, tensor_shard } => {
                let &i = tensor_shard.get(name).ok_or_else(|| format!("tensore mancante: {name}"))?;
                shards[i].get_f32_row(name, row, row_len)
            }
            ModelWeights::Cached { inner, .. } => inner.get_f32_row(name, row, row_len),
            ModelWeights::Quantized { .. } => {
                if let Some((data, scales)) = self.get_int8_quantized(name)? {
                    let start = row * row_len;
                    let end = start + row_len;
                    if end > data.len() {
                        return Err(format!("riga {row} fuori range per il tensore '{name}'"));
                    }
                    let &scale = scales.get(row).ok_or_else(|| format!("riga {row} fuori range per gli scale di '{name}'"))?;
                    return Ok(TensorView::Owned(data[start..end].iter().map(|&v| v as f32 * scale).collect()));
                }
                let view = self.get_f32_view(name)?;
                let start = row * row_len;
                let end = start + row_len;
                if end > view.len() {
                    return Err(format!("riga {row} fuori range per il tensore '{name}'"));
                }
                Ok(TensorView::Owned(view[start..end].to_vec()))
            }
        }
    }

    /// Returns tensor `name`'s raw BF16 bit pattern (issue #111), or
    /// `Ok(None)` if it's F32 on disk -- see `SafeTensors::get_bf16_bits`'s
    /// own doc comment for why a caller falls back to the ordinary F32
    /// path on `None`, not an error. `Cached` delegates straight to
    /// `inner`, bypassing its own whole-tensor F32 decode cache entirely
    /// -- same reasoning as `get_f32_row`'s own doc comment: this path
    /// never produces an `f32` decode at all, so there's nothing of that
    /// cache's own shape to hit or miss. `Quantized` tensors are never
    /// BF16 by the time they reach this point (`quantize` consumes a
    /// `Single`/`Sharded` value and replaces every rank->=2 tensor with
    /// an int8 `QuantizedTensor` -- see that function's own doc comment),
    /// so this always returns `Ok(None)` for that variant.
    pub fn get_bf16_bits(&self, name: &str) -> Result<Option<Cow<'_, [u16]>>, String> {
        match self {
            ModelWeights::Single(st) => st.get_bf16_bits(name),
            ModelWeights::Sharded { shards, tensor_shard } => {
                let &i = tensor_shard.get(name).ok_or_else(|| format!("tensore mancante: {name}"))?;
                shards[i].get_bf16_bits(name)
            }
            ModelWeights::Cached { inner, .. } => inner.get_bf16_bits(name),
            ModelWeights::Quantized { .. } => Ok(None),
        }
    }

    /// Row-windowed counterpart to [`ModelWeights::get_bf16_bits`], same
    /// dispatch shape as [`ModelWeights::get_f32_row`]'s own: `Cached`
    /// delegates straight to `inner` (this never produces an `f32`
    /// decode to begin with, nothing of that cache's own shape to hit
    /// or miss), `Quantized` tensors are never BF16 by the time they
    /// reach this point, same reasoning as `get_bf16_bits`'s own.
    pub fn get_bf16_bits_row(&self, name: &str, row: usize, row_len: usize) -> Result<Option<Cow<'_, [u16]>>, String> {
        match self {
            ModelWeights::Single(st) => st.get_bf16_bits_row(name, row, row_len),
            ModelWeights::Sharded { shards, tensor_shard } => {
                let &i = tensor_shard.get(name).ok_or_else(|| format!("tensore mancante: {name}"))?;
                shards[i].get_bf16_bits_row(name, row, row_len)
            }
            ModelWeights::Cached { inner, .. } => inner.get_bf16_bits_row(name, row, row_len),
            ModelWeights::Quantized { .. } => Ok(None),
        }
    }

    /// Returns `name`'s on-disk dtype and shape (see
    /// `SafeTensors::tensor_info`'s own doc comment for why). `Cached`
    /// delegates straight to `inner`: this is pure metadata, nothing
    /// to decode or cache. `Quantized` errors rather than guessing --
    /// `quantize` replaces every rank->=2 tensor's bytes entirely (see
    /// its own doc comment), so there's no original dtype/shape left
    /// to report once a `ModelWeights` has reached that variant.
    pub fn tensor_info(&self, name: &str) -> Result<(&str, &[usize]), String> {
        match self {
            ModelWeights::Single(st) => st.tensor_info(name),
            ModelWeights::Sharded { shards, tensor_shard } => {
                let &i = tensor_shard.get(name).ok_or_else(|| format!("tensore mancante: {name}"))?;
                shards[i].tensor_info(name)
            }
            ModelWeights::Cached { inner, .. } => inner.tensor_info(name),
            ModelWeights::Quantized { .. } => Err(format!("tensor_info: '{name}' non disponibile su pesi quantizzati (--quantize sostituisce i byte originali)")),
        }
    }

    /// Returns `name`'s raw bytes exactly as stored on disk (see
    /// `SafeTensors::get_raw_bytes`'s own doc comment). Same `Cached`/
    /// `Quantized` reasoning as [`ModelWeights::tensor_info`] just
    /// above.
    pub fn get_raw_bytes(&self, name: &str) -> Result<&[u8], String> {
        match self {
            ModelWeights::Single(st) => st.get_raw_bytes(name),
            ModelWeights::Sharded { shards, tensor_shard } => {
                let &i = tensor_shard.get(name).ok_or_else(|| format!("tensore mancante: {name}"))?;
                shards[i].get_raw_bytes(name)
            }
            ModelWeights::Cached { inner, .. } => inner.get_raw_bytes(name),
            ModelWeights::Quantized { .. } => Err(format!("get_raw_bytes: '{name}' non disponibile su pesi quantizzati (--quantize sostituisce i byte originali)")),
        }
    }

    /// Returns tensor `name`'s raw int8 data and per-row scales (issue
    /// #118), zero-copy, or `Ok(None)` if `self` isn't `Quantized` or
    /// `name` is one of `quantize`'s own passthrough tensors (biases,
    /// LayerNorm/RMSNorm gains -- never quantized to begin with, see
    /// `quantize`'s own doc comment) -- a caller falls back to the
    /// ordinary F32 path on `None`, not an error, same contract as
    /// [`ModelWeights::get_bf16_bits`]. Unlike that method, this never
    /// delegates through `Cached`: `--quantize` and BF16 host-RAM
    /// caching are mutually exclusive (`quantize` consumes a
    /// `Single`/`Sharded` value directly, `cache_bf16_lazily` wraps one
    /// instead -- a `ModelWeights` is built as at most one of the two),
    /// so `Cached` never holds a `QuantizedTensor` to return here.
    /// Never decodes anything: `QuantizedTensor::dequantize` (the
    /// expensive, no-SIMD, scalar loop this issue's own GPU path exists
    /// to avoid paying on every call) is never invoked by this method.
    // `Result<Option<(&[i8], &[f32])>, String>` trips clippy's
    // complexity lint -- same shape as `get_bf16_bits`'s own
    // `Result<Option<Cow<'_, [u16]>>, String>` just above, not a sign
    // this needs its own named type for one method.
    #[allow(clippy::type_complexity)]
    pub fn get_int8_quantized(&self, name: &str) -> Result<Option<(&[i8], &[f32])>, String> {
        match self {
            ModelWeights::Quantized { quantized, passthrough } => {
                if let Some(qt) = quantized.get(name) {
                    Ok(Some((&qt.data, &qt.scales)))
                } else if passthrough.contains_key(name) {
                    Ok(None)
                } else {
                    Err(format!("tensore mancante: {name}"))
                }
            }
            ModelWeights::Single(_) | ModelWeights::Sharded { .. } | ModelWeights::Cached { .. } => Ok(None),
        }
    }

    /// Cumulative `(hits, misses, miss_bytes)` on the host-RAM BF16->F32
    /// decode cache since `self` was built, or `None` when `self` isn't
    /// a `Cached` variant at all (no BF16 tensors to cache -- see
    /// `cache_bf16_lazily`) -- issue #103's own profiling, mirroring
    /// `gpu::Matmul::gpu_cache_stats`'s shape so a caller (`qwen3.rs`'s
    /// `forward_batch`) can log both side by side without needing to
    /// know this type's internals.
    pub fn ram_cache_stats(&self) -> Option<(u64, u64, u64)> {
        use std::sync::atomic::Ordering::Relaxed;
        match self {
            ModelWeights::Cached { ram_cache_hits, ram_cache_misses, ram_cache_miss_bytes, .. } => {
                Some((ram_cache_hits.load(Relaxed), ram_cache_misses.load(Relaxed), ram_cache_miss_bytes.load(Relaxed)))
            }
            _ => None,
        }
    }

    /// Cumulative `(decode_ns, lock_ns)` on the host-RAM cache, or `None`
    /// when `self` isn't a `Cached` variant (issue #103) -- see the
    /// `Cached` variant's own doc comment for what each covers.
    pub fn ram_timing_stats(&self) -> Option<(u64, u64)> {
        use std::sync::atomic::Ordering::Relaxed;
        match self {
            ModelWeights::Cached { decode_ns, lock_ns, .. } => Some((decode_ns.load(Relaxed), lock_ns.load(Relaxed))),
            _ => None,
        }
    }

    /// Every tensor's name, dtype and shape currently backing `self` --
    /// `Single`/`Sharded` only (see `quantize`'s doc comment for why
    /// `Quantized`/`Cached` don't need this).
    fn entries(&self) -> Vec<(String, String, Vec<usize>)> {
        match self {
            ModelWeights::Single(st) => st.entries().map(|(n, dt, s)| (n.to_string(), dt.to_string(), s.to_vec())).collect(),
            ModelWeights::Sharded { shards, .. } => {
                shards.iter().flat_map(|st| st.entries().map(|(n, dt, s)| (n.to_string(), dt.to_string(), s.to_vec()))).collect()
            }
            ModelWeights::Quantized { .. } | ModelWeights::Cached { .. } => {
                unreachable!("quantize/cache_bf16_lazily are never called twice on their own output")
            }
        }
    }

    /// Converts every weight matrix (rank >= 2: the big attention/MLP/
    /// embedding tensors -- the ones that actually dominate a model's
    /// parameter count) to symmetric per-row int8 (`QuantizedTensor`,
    /// ~4x smaller than F32, ~2x smaller than BF16), and drops `self` --
    /// consuming it, not just reading from it, is what actually frees the
    /// RAM: quantizing without freeing the original F32/BF16 backing
    /// would just add a *second*, smaller copy alongside the first,
    /// saving nothing.
    ///
    /// Small vectors (rank < 2: biases, LayerNorm/RMSNorm gains) are left
    /// as plain `f32` instead of being quantized too: they're a
    /// negligible fraction of total parameters for every family `quern`
    /// supports, and symmetric int8 on a short vector -- often with
    /// values clustered near 1.0, as norm gains usually are -- risks
    /// visible accuracy loss for essentially no RAM saved. They still
    /// need to be copied out *before* `self` drops, though (see
    /// `passthrough` below), or they'd be lost along with everything
    /// else `self` owned.
    ///
    /// This is a RAM optimization, not a speed one: `get_f32_view`
    /// dequantizes a quantized tensor back to `f32` on every access (same
    /// cost shape as the existing BF16 decode-on-access path), so matmul
    /// itself runs at the same per-element cost as before. A real
    /// speedup would need an int8 matmul kernel (SIMD intrinsics),
    /// deliberately out of scope here and tracked separately in #11.
    fn quantize(self) -> Result<ModelWeights, String> {
        let entries = self.entries();
        let mut quantized = HashMap::with_capacity(entries.len());
        let mut passthrough = HashMap::new();
        let mut bytes_before = 0u64;
        let mut bytes_after = 0u64;
        for (name, _dtype, shape) in entries {
            let view = self.get_f32_view(&name)?;
            bytes_before += view.len() as u64 * 4;
            if shape.len() >= 2 {
                let qt = QuantizedTensor::quantize(&view, shape[0]);
                bytes_after += qt.data.len() as u64 + qt.scales.len() as u64 * 4;
                quantized.insert(name, qt);
            } else {
                bytes_after += view.len() as u64 * 4;
                passthrough.insert(name, view.into_owned());
            }
        }
        tracing::info!(
            tensors_quantized = quantized.len(),
            tensors_passthrough = passthrough.len(),
            before_mb = bytes_before / 1_000_000,
            after_mb = bytes_after / 1_000_000,
            "weights quantized to int8"
        );
        Ok(ModelWeights::Quantized { quantized, passthrough })
    }

    /// Wraps `self` in `Cached`, whenever it has at least one BF16
    /// tensor, so each one is decoded to `f32` on its first access and
    /// kept (up to `ram_budget_bytes`, evicting the least-recently-used
    /// one to make room for a new one past that) instead of being
    /// re-decoded on *every* `get_f32_view` call: BF16's two-byte
    /// elements can never be viewed in place as `f32` (see
    /// `SafeTensors::get_f32_view`'s module doc comment), so without
    /// this, every access decodes the whole tensor again from scratch.
    /// Measured on `Qwen2.5-0.5B` (issue #43): ~810ms to decode the
    /// entire model once, against a ~885ms *per token* decode step at
    /// the time -- i.e. the repeated re-decode was close to the *entire*
    /// per-token cost, not a minor overhead.
    ///
    /// Unlike this function's earlier all-or-nothing version (issue #98
    /// split this cache's bound-and-evict behavior off from #96, whose
    /// GPU-side half, `gpu.rs`'s own weight cache, already works this
    /// way): a model whose BF16 weights don't all fit `ram_budget_bytes`
    /// as `f32` used to get *no* caching at all, even for tensors used
    /// on every single token. Now it keeps whatever fits.
    ///
    /// Skipped when the caller asked for `--quantize` (never reaches this
    /// function at all, see `load_dir`): that's an explicit request to
    /// minimize RAM, which caching tensors back to full `f32` size would
    /// quietly undo.
    ///
    /// F32 tensors are left untouched either way: `get_f32_view` already
    /// hands them out zero-copy, so caching those too would only spend
    /// memory for no speed gain.
    fn cache_bf16_lazily(self, ram_budget_bytes: u64) -> ModelWeights {
        let has_bf16 = self.entries().into_iter().any(|(_, dtype, _)| dtype == "BF16");
        if !has_bf16 {
            return self;
        }
        tracing::info!(budget_mb = ram_budget_bytes / 1_000_000, "BF16 weights will be decoded lazily into a bounded f32 cache");
        ModelWeights::Cached {
            inner: Box::new(self),
            cache: Mutex::new(BoundedCache::new(ram_budget_bytes)),
            ram_cache_hits: AtomicU64::new(0),
            ram_cache_misses: AtomicU64::new(0),
            ram_cache_miss_bytes: AtomicU64::new(0),
            decode_ns: AtomicU64::new(0),
            lock_ns: AtomicU64::new(0),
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

    /// Writes a minimal valid single-tensor safetensors file: one BF16
    /// tensor named "w" with the given values. BF16 is just an F32 value's
    /// top 16 bits (sign + exponent + 7-bit mantissa), so for values whose
    /// low 16 mantissa bits are already zero (like small integers), the
    /// round trip through BF16 and back is exact -- no precision loss to
    /// account for in the test's expected values.
    fn write_tiny_bf16_safetensors(path: &std::path::Path, data: &[f32]) {
        let data_bytes: Vec<u8> = data.iter().flat_map(|f| { let b = f.to_le_bytes(); [b[2], b[3]] }).collect();
        let header = format!(r#"{{"w":{{"dtype":"BF16","shape":[{}],"data_offsets":[0,{}]}}}}"#, data.len(), data_bytes.len());
        let header_bytes = header.as_bytes();
        let mut file = fs::File::create(path).unwrap();
        file.write_all(&(header_bytes.len() as u64).to_le_bytes()).unwrap();
        file.write_all(header_bytes).unwrap();
        file.write_all(&data_bytes).unwrap();
    }

    #[test]
    fn decodes_bf16_tensors() {
        let path = std::env::temp_dir().join("quern_test_bf16.safetensors");
        write_tiny_bf16_safetensors(&path, &[1.0, 2.0, -3.5, 0.0]);
        let st = SafeTensors::load(path.to_str().unwrap(), u64::MAX).unwrap();
        assert_eq!(st.get_f32_view("w").unwrap().into_owned(), vec![1.0, 2.0, -3.5, 0.0]);
        fs::remove_file(&path).ok();
    }

    #[test]
    fn get_bf16_bits_returns_the_raw_bit_pattern_undecoded() {
        let path = std::env::temp_dir().join("quern_test_bf16_bits.safetensors");
        write_tiny_bf16_safetensors(&path, &[1.0, 2.0, -3.5, 0.0]);
        let st = SafeTensors::load(path.to_str().unwrap(), u64::MAX).unwrap();
        let bits = st.get_bf16_bits("w").unwrap().expect("w is BF16");
        // Each f32's own top 16 bits, little-endian, same encoding
        // `write_tiny_bf16_safetensors` wrote -- confirming this really
        // is the raw bit pattern, not a disguised f32 decode.
        let expected: Vec<u16> = [1.0f32, 2.0, -3.5, 0.0].iter().map(|f| (f.to_bits() >> 16) as u16).collect();
        assert_eq!(bits.as_ref(), expected.as_slice());
        fs::remove_file(&path).ok();
    }

    #[test]
    fn get_bf16_bits_returns_none_for_an_f32_tensor() {
        let path = std::env::temp_dir().join("quern_test_bf16_bits_on_f32.safetensors");
        write_tiny_safetensors(&path, 0);
        let st = SafeTensors::load(path.to_str().unwrap(), u64::MAX).unwrap();
        assert_eq!(st.get_bf16_bits("w").unwrap(), None, "w is F32 on disk, not BF16");
        fs::remove_file(&path).ok();
    }

    #[test]
    fn model_weights_get_bf16_bits_bypasses_the_ram_cache_entirely() {
        let path = std::env::temp_dir().join("quern_test_bf16_bits_cached");
        fs::create_dir_all(&path).unwrap();
        write_tiny_bf16_safetensors(&path.join("model.safetensors"), &[1.0, 2.0, -3.5, 0.0]);
        let w = ModelWeights::load_dir(path.to_str().unwrap(), u64::MAX, false).unwrap();
        assert_eq!(w.ram_cache_stats(), Some((0, 0, 0)), "nothing decoded yet");
        let bits = w.get_bf16_bits("w").unwrap().expect("w is BF16");
        let expected: Vec<u16> = [1.0f32, 2.0, -3.5, 0.0].iter().map(|f| (f.to_bits() >> 16) as u16).collect();
        assert_eq!(bits.as_ref(), expected.as_slice());
        assert_eq!(w.ram_cache_stats(), Some((0, 0, 0)), "get_bf16_bits must never touch the F32 RAM cache");
        // An ordinary whole-tensor F32 read afterward still works
        // correctly, and registers its own normal single miss -- proving
        // get_bf16_bits's bypass didn't leave the F32 path broken or
        // somehow pre-cache a wrongly-shaped entry under this key.
        assert_eq!(w.get_f32_view("w").unwrap().into_owned(), vec![1.0, 2.0, -3.5, 0.0]);
        assert_eq!(w.ram_cache_stats(), Some((0, 1, 16)));
        fs::remove_dir_all(&path).ok();
    }

    /// Writes a minimal two-tensor safetensors file: "w" (F32, rank 2 --
    /// `quantize` turns this into a `QuantizedTensor`) and "b" (F32,
    /// rank 1 -- `quantize`'s own passthrough case, see that function's
    /// doc comment), so a test can exercise
    /// [`ModelWeights::get_int8_quantized`]'s two different `Some`/`None`
    /// outcomes against a single real `Quantized` model.
    fn write_tiny_multi_rank_safetensors(path: &std::path::Path) {
        let w_data: [f32; 4] = [1.0, -2.0, 3.0, -4.0];
        let b_data: [f32; 2] = [5.0, -6.0];
        let w_bytes: Vec<u8> = w_data.iter().flat_map(|f| f.to_le_bytes()).collect();
        let b_bytes: Vec<u8> = b_data.iter().flat_map(|f| f.to_le_bytes()).collect();
        let header = format!(
            r#"{{"w":{{"dtype":"F32","shape":[2,2],"data_offsets":[0,{}]}},"b":{{"dtype":"F32","shape":[2],"data_offsets":[{},{}]}}}}"#,
            w_bytes.len(),
            w_bytes.len(),
            w_bytes.len() + b_bytes.len()
        );
        let header_bytes = header.as_bytes();
        let mut file = fs::File::create(path).unwrap();
        file.write_all(&(header_bytes.len() as u64).to_le_bytes()).unwrap();
        file.write_all(header_bytes).unwrap();
        file.write_all(&w_bytes).unwrap();
        file.write_all(&b_bytes).unwrap();
    }

    #[test]
    fn get_int8_quantized_returns_raw_data_and_per_row_scales_for_a_quantized_tensor() {
        let path = std::env::temp_dir().join("quern_test_int8_quantized");
        fs::create_dir_all(&path).unwrap();
        write_tiny_multi_rank_safetensors(&path.join("model.safetensors"));
        let w = ModelWeights::load_dir(path.to_str().unwrap(), u64::MAX, true).unwrap();

        let (data, scales) = w.get_int8_quantized("w").unwrap().expect("w is rank 2, so quantize() replaces it with a QuantizedTensor");
        assert_eq!(data.len(), 4);
        assert_eq!(scales.len(), 2, "one scale per row (shape[0] = 2)");
        // Dequantizing `data`/`scales` by hand (the same formula
        // `QuantizedTensor::dequantize` uses internally -- see its own
        // doc comment) must match `get_f32_view`'s own dequantized
        // result *exactly*, not just approximately: both paths read the
        // very same underlying `QuantizedTensor`, so this confirms
        // `get_int8_quantized` hands back the real data/scale buffers
        // feeding that other, already-tested path, not a placeholder or
        // mismatched copy.
        let dequantized_by_hand: Vec<f32> = data.iter().enumerate().map(|(i, &v)| v as f32 * scales[i / 2]).collect();
        let dequantized_via_f32_view = w.get_f32_view("w").unwrap().into_owned();
        assert_eq!(dequantized_by_hand, dequantized_via_f32_view);
        fs::remove_dir_all(&path).ok();
    }

    #[test]
    fn get_int8_quantized_returns_none_for_a_passthrough_tensor() {
        let path = std::env::temp_dir().join("quern_test_int8_quantized_passthrough");
        fs::create_dir_all(&path).unwrap();
        write_tiny_multi_rank_safetensors(&path.join("model.safetensors"));
        let w = ModelWeights::load_dir(path.to_str().unwrap(), u64::MAX, true).unwrap();

        assert_eq!(w.get_int8_quantized("b").unwrap(), None, "b is rank 1, quantize() keeps it as a plain f32 passthrough tensor");
        // The passthrough value itself is still intact via the ordinary
        // f32 path -- confirms this isn't silently dropping "b", just
        // correctly reporting it as not int8-quantized.
        assert_eq!(w.get_f32_view("b").unwrap().into_owned(), vec![5.0, -6.0]);
        fs::remove_dir_all(&path).ok();
    }

    #[test]
    fn get_int8_quantized_returns_none_for_an_unquantized_model() {
        let path = std::env::temp_dir().join("quern_test_int8_quantized_unquantized");
        fs::create_dir_all(&path).unwrap();
        write_tiny_multi_rank_safetensors(&path.join("model.safetensors"));
        let w = ModelWeights::load_dir(path.to_str().unwrap(), u64::MAX, false).unwrap();

        assert_eq!(w.get_int8_quantized("w").unwrap(), None, "no --quantize means no QuantizedTensor to return at all");
        fs::remove_dir_all(&path).ok();
    }

    #[test]
    fn get_f32_row_on_a_quantized_tensor_matches_the_corresponding_slice_of_get_f32_view() {
        // Regression test for the real-hardware finding this issue's
        // own doc comment on `get_f32_row` describes: before the fix,
        // this call dequantized the *whole* tensor just to slice one
        // row out of it. Can't directly assert "didn't decode the
        // whole tensor" from here (that's a cost, not an observable
        // return value) -- `gpu-wired-forward-pass-qwen2-llama.md`'s
        // own measured ~437ms/token on a real embedding table is the
        // evidence for that; this confirms the fixed, narrower path
        // still returns exactly the right values.
        let path = std::env::temp_dir().join("quern_test_get_f32_row_quantized");
        fs::create_dir_all(&path).unwrap();
        write_tiny_multi_rank_safetensors(&path.join("model.safetensors"));
        let w = ModelWeights::load_dir(path.to_str().unwrap(), u64::MAX, true).unwrap();

        let full = w.get_f32_view("w").unwrap().into_owned();
        for row in 0..2 {
            let via_row = w.get_f32_row("w", row, 2).unwrap().into_owned();
            assert_eq!(via_row, full[row * 2..row * 2 + 2], "row {row} must match the same slice of the whole-tensor dequantized view");
        }
        fs::remove_dir_all(&path).ok();
    }

    #[test]
    fn get_f32_row_on_a_quantized_models_passthrough_tensor_still_works() {
        let path = std::env::temp_dir().join("quern_test_get_f32_row_quantized_passthrough");
        fs::create_dir_all(&path).unwrap();
        write_tiny_multi_rank_safetensors(&path.join("model.safetensors"));
        let w = ModelWeights::load_dir(path.to_str().unwrap(), u64::MAX, true).unwrap();

        assert_eq!(w.get_f32_row("b", 0, 1).unwrap().into_owned(), vec![5.0]);
        assert_eq!(w.get_f32_row("b", 1, 1).unwrap().into_owned(), vec![-6.0]);
        fs::remove_dir_all(&path).ok();
    }

    #[test]
    fn dequantize_row_simd_matches_the_scalar_fallback_exactly_across_lane_boundaries() {
        // Issue #121's own stated bar: byte-identical, not just
        // approximately equal -- a per-row scale multiply is exact in
        // `f32` either way (int8 -> f32 widening is lossless, and a
        // single multiply has one correctly-rounded result regardless of
        // which instructions compute it), so there's no tolerance to
        // justify. Lengths span one full AVX2/NEON step (8) on both
        // sides, plus 0/1 (no SIMD lanes at all) and a length (100) with
        // a partial tail after several full steps.
        for n in [0usize, 1, 7, 8, 9, 15, 16, 17, 100] {
            let data: Vec<i8> = (0..n as i64).map(|i| ((i * 37) % 127 - 63) as i8).collect();
            let scale = 1.5f32;
            let mut via_dispatch = vec![0f32; n];
            dequantize_row(&mut via_dispatch, &data, scale);
            let mut via_scalar = vec![0f32; n];
            dequantize_row_scalar(&mut via_scalar, &data, scale);
            assert_eq!(via_dispatch, via_scalar, "n={n}: SIMD dispatch must match the scalar fallback exactly");
        }
    }

    #[test]
    fn rejects_unknown_dtype() {
        let path = std::env::temp_dir().join("quern_test_unknown_dtype.safetensors");
        let header = r#"{"w":{"dtype":"I64","shape":[1],"data_offsets":[0,8]}}"#;
        let mut file = fs::File::create(&path).unwrap();
        file.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
        file.write_all(header.as_bytes()).unwrap();
        file.write_all(&[0u8; 8]).unwrap();
        let st = SafeTensors::load(path.to_str().unwrap(), u64::MAX).unwrap();
        assert!(st.get_f32_view("w").is_err());
        fs::remove_file(&path).ok();
    }

    /// Writes a two-shard model directory: `a.safetensors` holding tensor
    /// "x", `b.safetensors` holding tensor "y", plus the
    /// `model.safetensors.index.json` that maps each tensor name to its
    /// shard filename (HF's sharding convention -- see module docs).
    fn write_sharded_model(dir: &std::path::Path) {
        fs::create_dir_all(dir).unwrap();
        let data_bytes = |v: f32| v.to_le_bytes().to_vec();
        for (fname, tensor_name, value) in [("a.safetensors", "x", 1.0f32), ("b.safetensors", "y", 2.0f32)] {
            let bytes = data_bytes(value);
            let header = format!(r#"{{"{tensor_name}":{{"dtype":"F32","shape":[1],"data_offsets":[0,{}]}}}}"#, bytes.len());
            let header_bytes = header.as_bytes();
            let mut file = fs::File::create(dir.join(fname)).unwrap();
            file.write_all(&(header_bytes.len() as u64).to_le_bytes()).unwrap();
            file.write_all(header_bytes).unwrap();
            file.write_all(&bytes).unwrap();
        }
        fs::write(dir.join("model.safetensors.index.json"), r#"{"weight_map":{"x":"a.safetensors","y":"b.safetensors"}}"#).unwrap();
    }

    #[test]
    fn model_weights_loads_a_sharded_model_dir() {
        let dir = std::env::temp_dir().join("quern_test_sharded_model");
        write_sharded_model(&dir);
        let w = ModelWeights::load_dir(dir.to_str().unwrap(), u64::MAX, false).unwrap();
        assert_eq!(w.get_f32_view("x").unwrap().into_owned(), vec![1.0]);
        assert_eq!(w.get_f32_view("y").unwrap().into_owned(), vec![2.0]);
        assert!(w.get_f32_view("z").is_err());
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn model_weights_loads_a_single_file_model_dir() {
        let dir = std::env::temp_dir().join("quern_test_single_model");
        fs::create_dir_all(&dir).unwrap();
        write_tiny_safetensors(&dir.join("model.safetensors"), 0);
        let w = ModelWeights::load_dir(dir.to_str().unwrap(), u64::MAX, false).unwrap();
        assert_eq!(w.get_f32_view("w").unwrap().into_owned(), vec![1.0, 2.0, 3.0, 4.0]);
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn model_weights_wraps_bf16_tensors_in_a_cache_regardless_of_budget_size() {
        let dir = std::env::temp_dir().join("quern_test_bf16_cache_fits");
        fs::create_dir_all(&dir).unwrap();
        write_tiny_bf16_safetensors(&dir.join("model.safetensors"), &[1.0, 2.0, -3.5, 0.0]);
        let w = ModelWeights::load_dir(dir.to_str().unwrap(), u64::MAX, false).unwrap();
        assert!(matches!(w, ModelWeights::Cached { .. }), "expected BF16 tensors to be wrapped in a cache");
        assert_eq!(w.get_f32_view("w").unwrap().into_owned(), vec![1.0, 2.0, -3.5, 0.0]);
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn model_weights_stays_correct_under_a_budget_too_tight_to_cache_anything() {
        let dir = std::env::temp_dir().join("quern_test_bf16_cache_over_budget");
        fs::create_dir_all(&dir).unwrap();
        write_tiny_bf16_safetensors(&dir.join("model.safetensors"), &[1.0, 2.0, -3.5, 0.0]);
        // 1 byte: nowhere near enough for this tensor's decoded f32 size.
        // Unlike the old all-or-nothing design, `Cached` still wraps here
        // (issue #98) -- the single oversized entry is simply evicted by
        // its own next insert (`BoundedCache`'s own documented behavior),
        // so this exercises the lazy-redecode-on-every-access path from
        // *inside* `Cached`, not from `cache_bf16_lazily` skipping the
        // wrapper the way it used to.
        let w = ModelWeights::load_dir(dir.to_str().unwrap(), 1, false).unwrap();
        assert!(matches!(w, ModelWeights::Cached { .. }), "expected the cache wrapper even under a tight budget");
        assert_eq!(w.get_f32_view("w").unwrap().into_owned(), vec![1.0, 2.0, -3.5, 0.0]);
        // Access it again: whether or not the first access's entry
        // survived, the result must still be correct.
        assert_eq!(w.get_f32_view("w").unwrap().into_owned(), vec![1.0, 2.0, -3.5, 0.0]);
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn model_weights_cache_hit_reuses_the_same_decoded_allocation() {
        let dir = std::env::temp_dir().join("quern_test_bf16_cache_hit_reuse");
        fs::create_dir_all(&dir).unwrap();
        write_tiny_bf16_safetensors(&dir.join("model.safetensors"), &[1.0, 2.0, -3.5, 0.0]);
        let w = ModelWeights::load_dir(dir.to_str().unwrap(), u64::MAX, false).unwrap();
        let first = match w.get_f32_view("w").unwrap() {
            TensorView::Shared(a) => a,
            other => panic!("expected a cache miss to still hand back a Shared view, got {other:?}"),
        };
        let second = match w.get_f32_view("w").unwrap() {
            TensorView::Shared(a) => a,
            other => panic!("expected a cache hit to hand back a Shared view, got {other:?}"),
        };
        assert!(Arc::ptr_eq(&first, &second), "a cache hit should reuse the exact same decoded allocation, not redecode");
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn model_weights_bf16_cache_evicts_the_least_recently_used_tensor_under_a_tight_budget() {
        // Two BF16 tensors, "a" and "b", 2 elements each (4 bytes BF16 on
        // disk, 8 bytes once decoded to f32). A budget of 10 fits exactly
        // one decoded tensor at a time, not both.
        let dir = std::env::temp_dir().join("quern_test_bf16_cache_eviction");
        fs::create_dir_all(&dir).unwrap();
        let a_bytes: Vec<u8> = [1.0f32, 2.0].iter().flat_map(|f| { let b = f.to_le_bytes(); [b[2], b[3]] }).collect();
        let b_bytes: Vec<u8> = [3.0f32, 4.0].iter().flat_map(|f| { let b = f.to_le_bytes(); [b[2], b[3]] }).collect();
        let header = format!(
            r#"{{"a":{{"dtype":"BF16","shape":[2],"data_offsets":[0,{}]}},"b":{{"dtype":"BF16","shape":[2],"data_offsets":[{},{}]}}}}"#,
            a_bytes.len(),
            a_bytes.len(),
            a_bytes.len() + b_bytes.len()
        );
        let header_bytes = header.as_bytes();
        let path = dir.join("model.safetensors");
        let mut file = fs::File::create(&path).unwrap();
        file.write_all(&(header_bytes.len() as u64).to_le_bytes()).unwrap();
        file.write_all(header_bytes).unwrap();
        file.write_all(&a_bytes).unwrap();
        file.write_all(&b_bytes).unwrap();

        let w = ModelWeights::load_dir(dir.to_str().unwrap(), 10, false).unwrap();
        assert_eq!(w.get_f32_view("a").unwrap().into_owned(), vec![1.0, 2.0]);
        // Reading "b" needs room this tight budget doesn't have alongside
        // "a", so "a" (the only, hence least-recently-used, entry) should
        // be evicted to make room.
        assert_eq!(w.get_f32_view("b").unwrap().into_owned(), vec![3.0, 4.0]);
        if let ModelWeights::Cached { cache, .. } = &w {
            assert_eq!(cache.lock().unwrap().len(), 1, "budget of 10 should only ever hold one 8-byte decoded tensor at a time");
        } else {
            panic!("expected a Cached wrapper");
        }
        // "a" was evicted, not lost: re-reading it must still be correct.
        assert_eq!(w.get_f32_view("a").unwrap().into_owned(), vec![1.0, 2.0]);
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn model_weights_leaves_pure_f32_models_unwrapped() {
        let dir = std::env::temp_dir().join("quern_test_f32_no_cache_wrapper");
        fs::create_dir_all(&dir).unwrap();
        write_tiny_safetensors(&dir.join("model.safetensors"), 0);
        let w = ModelWeights::load_dir(dir.to_str().unwrap(), u64::MAX, false).unwrap();
        assert!(matches!(w, ModelWeights::Single(_)), "a model with no BF16 tensors has nothing to cache");
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn model_weights_quantize_dequantizes_rank2_tensors_near_losslessly_and_passes_through_rank1() {
        let dir = std::env::temp_dir().join("quern_test_quantize_model");
        fs::create_dir_all(&dir).unwrap();
        // "w" is rank 2 (shape [2,2]): gets quantized. Add a rank-1 "b" to
        // the same file to check it's passed through unquantized instead.
        let path = dir.join("model.safetensors");
        let w_bytes: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0].iter().flat_map(|f| f.to_le_bytes()).collect();
        let b_bytes: Vec<u8> = [0.1f32, -0.2].iter().flat_map(|f| f.to_le_bytes()).collect();
        let header = format!(
            r#"{{"w":{{"dtype":"F32","shape":[2,2],"data_offsets":[0,{}]}},"b":{{"dtype":"F32","shape":[2],"data_offsets":[{},{}]}}}}"#,
            w_bytes.len(),
            w_bytes.len(),
            w_bytes.len() + b_bytes.len()
        );
        let header_bytes = header.as_bytes();
        let mut file = fs::File::create(&path).unwrap();
        file.write_all(&(header_bytes.len() as u64).to_le_bytes()).unwrap();
        file.write_all(header_bytes).unwrap();
        file.write_all(&w_bytes).unwrap();
        file.write_all(&b_bytes).unwrap();

        let w = ModelWeights::load_dir(dir.to_str().unwrap(), u64::MAX, true).unwrap();
        // Quantized: each row's own max defines its scale, so the largest
        // magnitude in each row round-trips exactly; the other value in a
        // 2-element row can be off by at most half a quantization step.
        let got = w.get_f32_view("w").unwrap();
        let expected = [1.0f32, 2.0, 3.0, 4.0];
        for (g, e) in got.iter().zip(expected) {
            assert!((g - e).abs() < 0.02, "w mismatch: {got:?} vs {expected:?}");
        }
        // Rank 1: untouched, exact.
        assert_eq!(w.get_f32_view("b").unwrap().into_owned(), vec![0.1, -0.2]);
        fs::remove_dir_all(&dir).ok();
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

    #[test]
    fn get_f32_row_matches_the_corresponding_slice_of_get_f32_view_for_f32_and_bf16() {
        let f32_path = std::env::temp_dir().join("quern_test_row_f32.safetensors");
        write_tiny_safetensors(&f32_path, 0);
        let f32_st = SafeTensors::load(f32_path.to_str().unwrap(), u64::MAX).unwrap();
        let whole = f32_st.get_f32_view("w").unwrap().into_owned();
        for row in 0..2 {
            let got = f32_st.get_f32_row("w", row, 2).unwrap().into_owned();
            assert_eq!(got, whole[row * 2..(row + 1) * 2], "F32 row {row} mismatch");
        }
        fs::remove_file(&f32_path).ok();

        // get_f32_row only cares about byte offsets derived from `row`/
        // `row_len`, not the tensor's own declared shape (every real
        // caller already knows and passes its own row_len) -- so
        // `write_tiny_bf16_safetensors`'s 1D, 4-element layout can be
        // read here as if it were shape [2,2].
        let bf16_path = std::env::temp_dir().join("quern_test_row_bf16.safetensors");
        write_tiny_bf16_safetensors(&bf16_path, &[1.0, 2.0, -3.5, 4.0]);
        let bf16_st = SafeTensors::load(bf16_path.to_str().unwrap(), u64::MAX).unwrap();
        let whole = bf16_st.get_f32_view("w").unwrap().into_owned();
        for row in 0..2 {
            let got = bf16_st.get_f32_row("w", row, 2).unwrap().into_owned();
            assert_eq!(got, whole[row * 2..(row + 1) * 2], "BF16 row {row} mismatch");
        }
        fs::remove_file(&bf16_path).ok();
    }

    #[test]
    fn get_f32_row_rejects_an_out_of_range_row() {
        let path = std::env::temp_dir().join("quern_test_row_oob.safetensors");
        write_tiny_safetensors(&path, 0);
        let st = SafeTensors::load(path.to_str().unwrap(), u64::MAX).unwrap();
        assert!(st.get_f32_row("w", 2, 2).is_err(), "row 2 is out of range for a 2-row tensor");
        fs::remove_file(&path).ok();
    }

    /// `get_bf16_bits_row`'s own counterpart to
    /// `get_f32_row_matches_the_corresponding_slice_of_get_f32_view_for_f32_and_bf16`'s
    /// BF16 half, but checking against `get_bf16_bits`'s whole-tensor
    /// raw bits directly (no `f32` decode on either side) -- issue
    /// #134's gpt-oss MoE weight-cache fix. `None` on an F32 tensor,
    /// same contract as `get_bf16_bits`.
    #[test]
    fn get_bf16_bits_row_matches_the_corresponding_slice_of_get_bf16_bits() {
        let bf16_path = std::env::temp_dir().join("quern_test_bf16_bits_row.safetensors");
        write_tiny_bf16_safetensors(&bf16_path, &[1.0, 2.0, -3.5, 4.0]);
        let st = SafeTensors::load(bf16_path.to_str().unwrap(), u64::MAX).unwrap();
        let whole = st.get_bf16_bits("w").unwrap().expect("BF16 tensor must have raw bits");
        for row in 0..2 {
            let got = st.get_bf16_bits_row("w", row, 2).unwrap().expect("BF16 row must have raw bits");
            assert_eq!(&*got, &whole[row * 2..(row + 1) * 2], "BF16 row {row} mismatch");
        }
        fs::remove_file(&bf16_path).ok();

        let f32_path = std::env::temp_dir().join("quern_test_bf16_bits_row_f32.safetensors");
        write_tiny_safetensors(&f32_path, 0);
        let f32_st = SafeTensors::load(f32_path.to_str().unwrap(), u64::MAX).unwrap();
        assert!(f32_st.get_bf16_bits_row("w", 0, 2).unwrap().is_none(), "an F32 tensor has no BF16 row bits");
        fs::remove_file(&f32_path).ok();
    }

    #[test]
    fn model_weights_get_f32_row_bypasses_the_ram_cache_entirely() {
        // Issue #112: a row-only read must never touch the whole-tensor
        // RAM decode cache -- caching one row under the whole tensor's
        // own key would make a later whole-tensor read see a short,
        // wrong-sized "cached" value, and the entire point of this path
        // is to never decode (or hold) the rest of the tensor at all.
        let dir = std::env::temp_dir().join("quern_test_row_bypasses_ram_cache");
        fs::create_dir_all(&dir).unwrap();
        write_tiny_bf16_safetensors(&dir.join("model.safetensors"), &[1.0, 2.0, -3.5, 4.0]);
        let w = ModelWeights::load_dir(dir.to_str().unwrap(), u64::MAX, false).unwrap();
        assert!(matches!(w, ModelWeights::Cached { .. }), "expected BF16 tensors to be wrapped in a cache");

        assert_eq!(w.get_f32_row("w", 0, 2).unwrap().into_owned(), vec![1.0, 2.0]);
        assert_eq!(w.get_f32_row("w", 1, 2).unwrap().into_owned(), vec![-3.5, 4.0]);
        assert_eq!(w.ram_cache_stats(), Some((0, 0, 0)), "get_f32_row must never register a RAM cache hit or miss");

        // The cache itself must still work correctly for an ordinary
        // whole-tensor read made afterwards -- get_f32_row bypassing it
        // must not have left it in some broken state.
        assert_eq!(w.get_f32_view("w").unwrap().into_owned(), vec![1.0, 2.0, -3.5, 4.0]);
        assert_eq!(w.ram_cache_stats(), Some((0, 1, 16)), "the whole-tensor read afterwards should be a genuine, ordinary miss");
        fs::remove_dir_all(&dir).ok();
    }
}
