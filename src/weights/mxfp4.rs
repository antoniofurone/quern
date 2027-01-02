//! MXFP4 (OCP Microscaling FP4: 4-bit E2M1 elements in blocks of 32,
//! each block sharing one 8-bit power-of-two scale) decode. Issue
//! #134's point 3: the official `openai/gpt-oss-20b` checkpoint ships
//! its expert weights this way (`quantization_config.quant_method:
//! "mxfp4"`, see `arch/gpt_oss.rs`'s module doc comment); this project
//! so far has only ever loaded a pre-dequantized BF16 mirror of it
//! instead. This module is step 1 of that issue's plan: the decode
//! math alone, verified against a reference, before any loader wiring
//! or GPU-side kernel work.
//!
//! Verified against two independent real sources, not from memory
//! alone:
//!
//! - **The exact dequantization formula**, from Hugging Face
//!   `transformers`' own `src/transformers/integrations/mxfp4.py`
//!   (`FP4_VALUES` and `_convert_moe_packed_tensors`, fetched directly
//!   from `main` this session): `value = FP4_VALUES[nibble] *
//!   2^(scale_byte - 127)`, low nibble of each packed byte at the
//!   even output index, high nibble at the odd one
//!   (`idx_lo = byte & 0xF` -> `out[2*i]`, `idx_hi = byte >> 4` ->
//!   `out[2*i+1]`).
//! - **The real checkpoint's own numbers**: `dequantize_block`'s unit
//!   tests below embed 5 real `(packed_byte, scale_byte)` pairs read
//!   directly from `openai/gpt-oss-20b`'s
//!   `model.layers.0.mlp.experts.down_proj_blocks`/`..._scales`
//!   (expert 0, several `(out_idx, block, byte)` positions spread
//!   across the tensor), each checked against the corresponding
//!   already-dequantized value in `unsloth/gpt-oss-20b-BF16`'s own
//!   `down_proj` tensor for the same expert (also fetched directly) --
//!   exact (bit-for-bit) matches, not approximate: a wider spot-check
//!   of 546 elements across 7 `out_idx` rows found zero elements
//!   differing at all between this module's formula and the mirror's
//!   stored BF16 values.
//!
//! Verified for both of the checkpoint's fused expert tensors, not
//! just one: the same real-vs-mirror check above was repeated against
//! `gate_up_proj_blocks`/`..._scales` (out_features=5760, a different
//! shape from `down_proj`'s 2880) -- also an exact match, and 5 more
//! golden `(packed_byte, scale_byte)` pairs from it are baked into
//! [`dequantize_block`]'s own test below alongside `down_proj`'s.
//!
//! Also confirms the layout mapping this module's [`dequantize_expert`]
//! relies on: one expert's raw `*_blocks`/`*_scales` are stored
//! `[out_features, in_features/BLOCK_SIZE, BLOCK_BYTES]` /
//! `[out_features, in_features/BLOCK_SIZE]` (confirmed from the real
//! checkpoint's safetensors header, e.g.
//! `down_proj_blocks: [32, 2880, 90, 16]` for `down_proj`'s 2880
//! `out_features`/2880 `in_features`), the *opposite* of
//! `gpt_oss.rs`'s own `[in_features, out_features]` "un-transposed"
//! convention for the already-dequantized tensor (confirmed from the
//! BF16 mirror's header, e.g. `down_proj: [32, 2880, 2880]` read as
//! `[expert, in, out]`) -- matching Hugging Face's own
//! `_convert_moe_packed_tensors`, which dequantizes in the raw
//! `[out, in]` order and then transposes before handing the tensor to
//! the rest of the model.
//!
//! [`Mxfp4ExpertTensor`] is the loader-facing half: it validates a
//! `blocks`/`scales` pair's dtype, shape, and byte length once (with
//! an explicit `Result`, not this module's own `assert_eq!`s, which
//! stay a hard panic -- a programmer-error contract for code that's
//! already validated its inputs, not the right response to a
//! malformed tensor read from disk), then decodes one expert at a
//! time on demand via [`Mxfp4ExpertTensor::decode_expert`] -- never
//! the whole fused tensor eagerly, so loading a checkpoint this way
//! doesn't materialize every expert's `f32` weights up front (which
//! would defeat MXFP4's entire memory point before a single token is
//! even generated). That decode is still this issue's correctness
//! reference/fallback, explicitly not its eventual performance path:
//! the real target, a GPU kernel consuming `blocks`/`scales` directly
//! without ever materializing a full `f32` matrix, is issue #134
//! point 3's separate, still-unwritten step 2 -- loading the
//! checkpoint this way does not by itself imply any throughput gain.

use crate::weights::safetensors::ModelWeights;

/// The 16 values a 4-bit E2M1 element can hold, indexed by its raw bit
/// pattern (sign in bit 3, 2-bit exponent in bits 2:1, 1-bit mantissa
/// in bit 0) -- no infinities or NaN in this format, unlike IEEE FP4
/// proposals with more exponent bits. Matches `transformers.
/// integrations.mxfp4.FP4_VALUES` exactly (see module doc comment).
pub const FP4_VALUES: [f32; 16] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0];

/// OCP Microscaling's fixed group size: this many consecutive elements
/// share one `E8M0` scale byte.
pub const BLOCK_SIZE: usize = 32;
/// Packed bytes per block: 2 4-bit elements per byte.
pub const BLOCK_BYTES: usize = BLOCK_SIZE / 2;

/// Decodes one 16-byte packed block (32 FP4 elements) plus its shared
/// `E8M0` scale byte into `out` (must be exactly [`BLOCK_SIZE`] long).
/// `scale_byte` is the raw, still-biased byte as stored on disk (bias
/// 127, i.e. the applied scale is `2^(scale_byte as i32 - 127)` for
/// every value 0..=254) -- not yet unbiased, so every caller in this
/// module takes the same raw byte the checkpoint stores, with no
/// separate "remember to subtract 127" step to get wrong.
///
/// `scale_byte == 0xFF` is the OCP Microscaling Formats spec's
/// reserved "this whole block is NaN" encoding, not "multiply by
/// 2^128" -- handled explicitly (the whole block becomes `f32::NAN`),
/// *not* by falling through to the `2^(255-127)` arithmetic below.
/// Hugging Face `transformers`' own reference dequant (module doc
/// comment) does not special-case this byte value at all: it calls
/// `torch.ldexp` with the unbiased exponent 128, which is out of
/// `f32`'s representable range. This module does not claim to know
/// exactly what that call produces -- `ldexp` is typically implemented
/// by adjusting a float's exponent bits directly, not by computing
/// `2^e` as its own value and multiplying, so its overflow behavior
/// isn't necessarily identical to this module's own `powi`-then-
/// multiply approach at this same out-of-range exponent, and neither
/// has been checked against the other specifically at this value. The
/// only verified fact here is what's true of *this module's* formula,
/// unguarded: `2f32.powi(128)` overflows to `f32::INFINITY`, which
/// then multiplies every nonzero `FP4_VALUES` entry to `+-inf` --
/// except the two `+-0.0` entries, where `0.0 * inf` is `NaN` by
/// IEEE-754's own rule, not `0.0` -- i.e. an unguarded version of
/// *this* formula would produce a block that's partly `+-inf` and
/// partly `NaN` depending on which nibble each byte happens to hold,
/// not the uniform `NaN` the spec calls for. Real checkpoints are not
/// expected to emit `0xFF` -- every scale byte in the small, specific
/// sample this module's tests check (expert 0's `down_proj`/
/// `gate_up_proj`, layer 0 of `openai/gpt-oss-20b`, see module doc
/// comment) falls in 117..=128 -- but that sample is nowhere near the
/// full checkpoint (32 experts x 24 layers x 2 tensors), so this is
/// not a claim that `0xFF` is absent everywhere in it, only that this
/// module handles the byte correctly per spec if it ever does appear,
/// rather than leaving that case to depend on unverified overflow
/// behavior either way.
///
/// For every other byte value, `2f32.powi(exp)` (not a lookup table or
/// an `ldexp` FFI call) computes the scale: exact for every power of
/// two in the valid unbiased range (`exp` in `-127..=127`, covering
/// `scale_byte` 0..=254), since neither end over/underflows `f32`
/// (`2^-127` is a representable subnormal, ~2^-149 being `f32`'s
/// smallest; `2^127` is within `f32`'s largest finite value, ~2^128) --
/// confirmed, not just asserted, by this module's own tests at both
/// extremes (`scale_byte` 0 and 254).
pub fn dequantize_block(packed: &[u8], scale_byte: u8, out: &mut [f32]) {
    assert_eq!(packed.len(), BLOCK_BYTES, "dequantize_block: packed must be {BLOCK_BYTES} bytes, got {}", packed.len());
    assert_eq!(out.len(), BLOCK_SIZE, "dequantize_block: out must be {BLOCK_SIZE} f32s, got {}", out.len());
    if scale_byte == 0xFF {
        out.fill(f32::NAN);
        return;
    }
    let scale = 2f32.powi(scale_byte as i32 - 127);
    for (i, &byte) in packed.iter().enumerate() {
        out[2 * i] = FP4_VALUES[(byte & 0x0F) as usize] * scale;
        out[2 * i + 1] = FP4_VALUES[(byte >> 4) as usize] * scale;
    }
}

/// Decodes one full row of blocks (everything one `out_features` index
/// of a raw MXFP4 tensor owns: `blocks_row.len() / BLOCK_BYTES` blocks,
/// each with its own scale byte in `scales_row`) into that row's
/// `in_features` values, in order.
pub fn dequantize_row(blocks_row: &[u8], scales_row: &[u8]) -> Vec<f32> {
    assert_eq!(
        blocks_row.len(),
        scales_row.len() * BLOCK_BYTES,
        "dequantize_row: blocks_row.len()={} doesn't match scales_row.len()={} * {BLOCK_BYTES}",
        blocks_row.len(),
        scales_row.len()
    );
    let mut out = vec![0.0f32; scales_row.len() * BLOCK_SIZE];
    for (g, &scale_byte) in scales_row.iter().enumerate() {
        let packed = &blocks_row[g * BLOCK_BYTES..(g + 1) * BLOCK_BYTES];
        dequantize_block(packed, scale_byte, &mut out[g * BLOCK_SIZE..(g + 1) * BLOCK_SIZE]);
    }
    out
}

/// Decodes one expert's full weight matrix from its own MXFP4
/// `blocks`/`scales` slices (raw layout `[out_features,
/// in_features/BLOCK_SIZE, BLOCK_BYTES]` / `[out_features,
/// in_features/BLOCK_SIZE]`, see module doc comment) into the
/// project's `[in_features, out_features]` row-major "un-transposed"
/// layout `gpt_oss.rs` already expects from a BF16 `down_proj`/
/// `gate_up_proj` tensor -- this function's output is meant to be a
/// drop-in replacement for reading that tensor directly off disk, not
/// a new layout callers need to learn.
pub fn dequantize_expert(blocks: &[u8], scales: &[u8], out_features: usize, in_features: usize) -> Vec<f32> {
    assert_eq!(in_features % BLOCK_SIZE, 0, "dequantize_expert: in_features={in_features} isn't a multiple of BLOCK_SIZE={BLOCK_SIZE}");
    let groups = in_features / BLOCK_SIZE;
    assert_eq!(
        blocks.len(),
        out_features * groups * BLOCK_BYTES,
        "dequantize_expert: blocks.len()={} doesn't match out_features={out_features} * groups={groups} * BLOCK_BYTES={BLOCK_BYTES}",
        blocks.len()
    );
    assert_eq!(
        scales.len(),
        out_features * groups,
        "dequantize_expert: scales.len()={} doesn't match out_features={out_features} * groups={groups}",
        scales.len()
    );
    let mut out = vec![0.0f32; in_features * out_features];
    let blocks_row_len = groups * BLOCK_BYTES;
    for o in 0..out_features {
        let row = dequantize_row(&blocks[o * blocks_row_len..(o + 1) * blocks_row_len], &scales[o * groups..(o + 1) * groups]);
        for (i, &v) in row.iter().enumerate() {
            out[i * out_features + o] = v;
        }
    }
    out
}

/// A checkpoint's MXFP4-packed `<name>_blocks`/`<name>_scales` pair
/// for one fused multi-expert weight tensor (gpt-oss's
/// `gate_up_proj`/`down_proj`), validated once against the real
/// tensors' own on-disk dtype/shape/byte-length (see
/// [`Mxfp4ExpertTensor::validate`]) -- so a loader's caller
/// (`arch/gpt_oss.rs`) gets one explicit, load-time error for a
/// malformed or unexpected-shape tensor instead of a panic or a wrong
/// answer discovered deep inside a forward pass, and never has to
/// re-check that metadata before every per-expert decode.
#[derive(Debug)]
pub struct Mxfp4ExpertTensor {
    blocks_name: String,
    scales_name: String,
    num_experts: usize,
    out_features: usize,
    in_features: usize,
    /// `out_features * (in_features / BLOCK_SIZE) * BLOCK_BYTES`,
    /// checked once in [`Mxfp4ExpertTensor::validate`] and reused as-is
    /// by [`Mxfp4ExpertTensor::decode_expert`] -- so the per-expert
    /// byte offset it computes from this is never itself a fresh,
    /// unchecked multiplication.
    blocks_per_expert: usize,
    /// `out_features * (in_features / BLOCK_SIZE)`, same role as
    /// `blocks_per_expert` for the `scales` tensor.
    scales_per_expert: usize,
}

/// `terms.iter().product()`, but returns `None` instead of silently
/// wrapping on overflow -- metadata here (`num_experts`,
/// `out_features`, `in_features`) ultimately comes from a checkpoint's
/// own header, which a malformed or adversarial file can set to
/// anything, so every product derived from it needs an explicit error
/// instead of a wrapped byte-length check that would compare wrong
/// against the tensor's real length, or a later out-of-range panic
/// inside [`Mxfp4ExpertTensor::decode_expert`].
fn checked_product(terms: &[usize]) -> Option<usize> {
    terms.iter().copied().try_fold(1usize, |acc, x| acc.checked_mul(x))
}

impl Mxfp4ExpertTensor {
    /// Validates `blocks_name`/`scales_name` (both fetched
    /// independently by name, via `weights`'s own dispatch -- they can
    /// legally live in two different shards of a sharded checkpoint:
    /// each is its own top-level entry in `model.safetensors.index.
    /// json`'s `weight_map`, with no requirement a sharder keeps a
    /// `_blocks`/`_scales` pair together) against the exact shape this
    /// fused tensor's own `num_experts`/`out_features`/`in_features`
    /// imply: `blocks` must be `U8` with shape `[num_experts,
    /// out_features, in_features/BLOCK_SIZE, BLOCK_BYTES]`, `scales`
    /// must be `U8` with shape `[num_experts, out_features,
    /// in_features/BLOCK_SIZE]` -- and each tensor's *actual* byte
    /// length must match what that shape implies, not just the
    /// header's own declared shape, so a safetensors header whose
    /// `data_offsets` don't really span `shape.product()` bytes is
    /// caught here, as an explicit error, rather than later as an
    /// out-of-range slice panic inside [`Mxfp4ExpertTensor::
    /// decode_expert`].
    pub fn validate(weights: &ModelWeights, blocks_name: &str, scales_name: &str, num_experts: usize, out_features: usize, in_features: usize) -> Result<Self, String> {
        if !in_features.is_multiple_of(BLOCK_SIZE) {
            return Err(format!("'{blocks_name}'/'{scales_name}': in_features={in_features} non e' un multiplo di BLOCK_SIZE={BLOCK_SIZE}"));
        }
        let groups = in_features / BLOCK_SIZE;

        let blocks_per_expert = checked_product(&[out_features, groups, BLOCK_BYTES])
            .ok_or_else(|| format!("'{blocks_name}': out_features={out_features} * groups={groups} * BLOCK_BYTES={BLOCK_BYTES} va in overflow su usize"))?;
        let scales_per_expert =
            checked_product(&[out_features, groups]).ok_or_else(|| format!("'{scales_name}': out_features={out_features} * groups={groups} va in overflow su usize"))?;
        let expect_blocks_bytes =
            num_experts.checked_mul(blocks_per_expert).ok_or_else(|| format!("'{blocks_name}': num_experts={num_experts} * (byte per esperto)={blocks_per_expert} va in overflow su usize"))?;
        let expect_scales_bytes =
            num_experts.checked_mul(scales_per_expert).ok_or_else(|| format!("'{scales_name}': num_experts={num_experts} * (byte per esperto)={scales_per_expert} va in overflow su usize"))?;
        // What `decode_expert`'s own `dequantize_expert` call will
        // allocate for one expert, decoded to F32 -- checked here too,
        // since a header can declare `out_features`/`in_features` far
        // beyond what `blocks`/`scales`'s own (much smaller, packed)
        // byte length would suggest is reasonable.
        let f32_output_elems =
            checked_product(&[out_features, in_features]).ok_or_else(|| format!("'{blocks_name}'/'{scales_name}': out_features={out_features} * in_features={in_features} va in overflow su usize"))?;
        if f32_output_elems.checked_mul(4).is_none_or(|bytes| bytes > isize::MAX as usize) {
            return Err(format!(
                "'{blocks_name}'/'{scales_name}': un esperto decodificato in F32 (out_features={out_features} * in_features={in_features} * 4 byte) supererebbe isize::MAX byte"
            ));
        }

        let (blocks_dtype, blocks_shape) = weights.tensor_info(blocks_name)?;
        if blocks_dtype != "U8" {
            return Err(format!("'{blocks_name}': dtype {blocks_dtype}, atteso U8 per blocchi MXFP4"));
        }
        let expect_blocks_shape = [num_experts, out_features, groups, BLOCK_BYTES];
        if blocks_shape != expect_blocks_shape {
            return Err(format!("'{blocks_name}': shape {blocks_shape:?}, attesa {expect_blocks_shape:?}"));
        }

        let (scales_dtype, scales_shape) = weights.tensor_info(scales_name)?;
        if scales_dtype != "U8" {
            return Err(format!("'{scales_name}': dtype {scales_dtype}, atteso U8 per le scale MXFP4"));
        }
        let expect_scales_shape = [num_experts, out_features, groups];
        if scales_shape != expect_scales_shape {
            return Err(format!("'{scales_name}': shape {scales_shape:?}, attesa {expect_scales_shape:?}"));
        }

        let blocks_bytes = weights.get_raw_bytes(blocks_name)?;
        if blocks_bytes.len() != expect_blocks_bytes {
            return Err(format!("'{blocks_name}': {} byte, attesi {expect_blocks_bytes} per shape {expect_blocks_shape:?}", blocks_bytes.len()));
        }
        let scales_bytes = weights.get_raw_bytes(scales_name)?;
        if scales_bytes.len() != expect_scales_bytes {
            return Err(format!("'{scales_name}': {} byte, attesi {expect_scales_bytes} per shape {expect_scales_shape:?}", scales_bytes.len()));
        }

        Ok(Mxfp4ExpertTensor { blocks_name: blocks_name.to_string(), scales_name: scales_name.to_string(), num_experts, out_features, in_features, blocks_per_expert, scales_per_expert })
    }

    /// Decodes just expert `expert_idx`'s own weight matrix (its own
    /// slice of `blocks`/`scales`, not the whole fused tensor -- see
    /// module doc comment on why this matters) into the project's
    /// `[in_features, out_features]` row-major layout, the same one a
    /// plain BF16 `down_proj`/`gate_up_proj` tensor would already be
    /// read as.
    pub fn decode_expert(&self, weights: &ModelWeights, expert_idx: usize) -> Result<Vec<f32>, String> {
        let (blocks, scales) = self.raw_expert_bytes(weights, expert_idx)?;
        Ok(dequantize_expert(blocks, scales, self.out_features, self.in_features))
    }

    /// Like [`Mxfp4ExpertTensor::decode_expert`], but returns expert
    /// `expert_idx`'s own raw, still-packed `blocks`/`scales` byte
    /// slices instead of decoding them -- issue #134 point 3 step 2's
    /// own GPU kernel (`gpu.rs`'s `matmul_wt_batched_cached_mxfp4_native`)
    /// widens these directly on the device, so nothing here should
    /// ever materialize a decoded `f32` value; this method's entire
    /// job is the *validated* slicing (bounds, not math), zero-copy.
    pub fn raw_expert_bytes<'a>(&self, weights: &'a ModelWeights, expert_idx: usize) -> Result<(&'a [u8], &'a [u8]), String> {
        if expert_idx >= self.num_experts {
            return Err(format!("raw_expert_bytes: expert_idx={expert_idx} fuori range (num_experts={})", self.num_experts));
        }
        let blocks_all = weights.get_raw_bytes(&self.blocks_name)?;
        let scales_all = weights.get_raw_bytes(&self.scales_name)?;
        // `blocks_per_expert`/`scales_per_expert` were already checked
        // once in `validate` (as factors of `num_experts * (...)`,
        // which didn't overflow); `expert_idx < self.num_experts` just
        // above makes this `checked_mul`/`checked_add` pair provably
        // safe too, but it's still spelled out explicitly rather than
        // a bare `*`/`+`, so a future change to either value can't
        // silently reintroduce an unchecked overflow here.
        let b_start = expert_idx.checked_mul(self.blocks_per_expert).ok_or_else(|| format!("'{}': offset calcolato per expert {expert_idx} va in overflow su usize", self.blocks_name))?;
        let b_end = b_start.checked_add(self.blocks_per_expert).ok_or_else(|| format!("'{}': offset calcolato per expert {expert_idx} va in overflow su usize", self.blocks_name))?;
        let s_start = expert_idx.checked_mul(self.scales_per_expert).ok_or_else(|| format!("'{}': offset calcolato per expert {expert_idx} va in overflow su usize", self.scales_name))?;
        let s_end = s_start.checked_add(self.scales_per_expert).ok_or_else(|| format!("'{}': offset calcolato per expert {expert_idx} va in overflow su usize", self.scales_name))?;
        let blocks = blocks_all.get(b_start..b_end).ok_or_else(|| format!("'{}': offset fuori range per expert {expert_idx}", self.blocks_name))?;
        let scales = scales_all.get(s_start..s_end).ok_or_else(|| format!("'{}': offset fuori range per expert {expert_idx}", self.scales_name))?;
        Ok((blocks, scales))
    }

    /// One expert's own raw `blocks`+`scales` byte count --
    /// `blocks_per_expert + scales_per_expert`, the same two already-
    /// checked quantities [`Mxfp4ExpertTensor::raw_expert_bytes`]
    /// itself slices with. For a diagnostic caller (`gpt_oss.rs`'s
    /// `MoeKeyDiag`) reporting how much data the MXFP4-native kernel's
    /// own cache actually holds per expert -- much smaller than the
    /// BF16 or F32 byte count the same caller reports for the other
    /// paths, since this is the still-packed size, not a decoded one.
    pub fn raw_expert_byte_len(&self) -> u64 {
        (self.blocks_per_expert + self.scales_per_expert) as u64
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    /// Writes a single-file safetensors with exactly the `U8` tensors
    /// given (name, shape, raw bytes) -- a minimal fixture builder for
    /// [`Mxfp4ExpertTensor`]'s own tests, not reusing `safetensors.rs`'s
    /// private F32/BF16 helpers (this module needs `U8`, which those
    /// don't write).
    fn write_u8_safetensors(path: &std::path::Path, tensors: &[(&str, &[usize], &[u8])]) {
        let mut offset = 0usize;
        let mut entries = Vec::new();
        let mut data = Vec::new();
        for (name, shape, bytes) in tensors {
            let shape_str = shape.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(",");
            entries.push(format!(r#""{name}":{{"dtype":"U8","shape":[{shape_str}],"data_offsets":[{offset},{}]}}"#, offset + bytes.len()));
            data.extend_from_slice(bytes);
            offset += bytes.len();
        }
        let header = format!("{{{}}}", entries.join(","));
        let header_bytes = header.as_bytes();
        let mut file = std::fs::File::create(path).unwrap();
        file.write_all(&(header_bytes.len() as u64).to_le_bytes()).unwrap();
        file.write_all(header_bytes).unwrap();
        file.write_all(&data).unwrap();
    }

    /// 1 expert, 1 out_feature, 1 block (32 in_features): the smallest
    /// well-formed `blocks`/`scales` pair, for tests that only care
    /// about validation succeeding/failing, not about decoding real
    /// values.
    fn tiny_valid_pair() -> (Vec<u8>, Vec<u8>) {
        (vec![0u8; BLOCK_BYTES], vec![127u8])
    }

    #[test]
    fn validate_accepts_a_well_formed_pair_and_decode_expert_matches_dequantize_expert() {
        let dir = std::env::temp_dir().join("quern_test_mxfp4_valid");
        std::fs::create_dir_all(&dir).unwrap();
        // 2 experts, 1 out_feature, 1 block each -- distinct nibble per
        // expert so decode_expert(1) can't accidentally read expert 0's
        // bytes.
        let mut blocks = vec![0u8; BLOCK_BYTES]; // expert 0: lo=0(0.0) hi=0(0.0)
        let mut expert1_block = vec![0u8; BLOCK_BYTES];
        expert1_block[0] = 0x21; // first byte only: lo=1(0.5) hi=2(1.0); the rest of the block stays 0x00 (both nibbles 0.0)
        blocks.extend(expert1_block);
        let scales = vec![127u8, 127u8];
        write_u8_safetensors(&dir.join("model.safetensors"), &[("w_blocks", &[2, 1, 1, BLOCK_BYTES], &blocks), ("w_scales", &[2, 1, 1], &scales)]);
        let weights = ModelWeights::load_dir(dir.to_str().unwrap(), u64::MAX, false).unwrap();

        let mx = Mxfp4ExpertTensor::validate(&weights, "w_blocks", "w_scales", 2, 1, BLOCK_SIZE).expect("well-formed pair must validate");
        let expert0 = mx.decode_expert(&weights, 0).unwrap();
        let expert1 = mx.decode_expert(&weights, 1).unwrap();
        assert_eq!(expert0, vec![0.0; BLOCK_SIZE]);
        let mut expect1 = vec![0.0f32; BLOCK_SIZE];
        expect1[0] = 0.5;
        expect1[1] = 1.0;
        assert_eq!(expert1, expect1);

        // Same result reachable the "raw" way (dequantize_expert called
        // directly on this expert's own byte slice), confirming
        // decode_expert's slicing picked the right expert, not just a
        // coincidentally-right answer.
        let raw_expert1 = dequantize_expert(&blocks[BLOCK_BYTES..], &scales[1..], 1, BLOCK_SIZE);
        assert_eq!(expert1, raw_expert1);

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn validate_rejects_wrong_dtype() {
        let dir = std::env::temp_dir().join("quern_test_mxfp4_wrong_dtype");
        std::fs::create_dir_all(&dir).unwrap();
        let (blocks, scales) = tiny_valid_pair();
        // blocks declared F32 instead of U8 -- same byte length, wrong
        // dtype string, which validate must catch before ever treating
        // these bytes as packed FP4.
        let header = format!(r#"{{"w_blocks":{{"dtype":"F32","shape":[1,1,1,{BLOCK_BYTES}],"data_offsets":[0,{}]}},"w_scales":{{"dtype":"U8","shape":[1,1,1],"data_offsets":[{},{}]}}}}"#, blocks.len(), blocks.len(), blocks.len() + scales.len());
        let mut data = blocks.clone();
        data.extend_from_slice(&scales);
        let header_bytes = header.as_bytes();
        let mut file = std::fs::File::create(dir.join("model.safetensors")).unwrap();
        file.write_all(&(header_bytes.len() as u64).to_le_bytes()).unwrap();
        file.write_all(header_bytes).unwrap();
        file.write_all(&data).unwrap();
        drop(file);
        let weights = ModelWeights::load_dir(dir.to_str().unwrap(), u64::MAX, false).unwrap();

        let err = Mxfp4ExpertTensor::validate(&weights, "w_blocks", "w_scales", 1, 1, BLOCK_SIZE).unwrap_err();
        assert!(err.contains("F32"), "error should name the unexpected dtype, got: {err}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn validate_rejects_wrong_shape() {
        let dir = std::env::temp_dir().join("quern_test_mxfp4_wrong_shape");
        std::fs::create_dir_all(&dir).unwrap();
        let (blocks, scales) = tiny_valid_pair();
        // Declared shape says 2 experts, but validate is asked to check
        // against num_experts=1 -- a real-world case of a checkpoint
        // whose header doesn't match the config.json num_local_experts
        // the loader expected.
        let mut blocks2 = blocks.clone();
        blocks2.extend_from_slice(&blocks);
        write_u8_safetensors(&dir.join("model.safetensors"), &[("w_blocks", &[2, 1, 1, BLOCK_BYTES], &blocks2), ("w_scales", &[1, 1, 1], &scales)]);
        let weights = ModelWeights::load_dir(dir.to_str().unwrap(), u64::MAX, false).unwrap();

        let err = Mxfp4ExpertTensor::validate(&weights, "w_blocks", "w_scales", 1, 1, BLOCK_SIZE).unwrap_err();
        assert!(err.contains("shape"), "error should mention the shape mismatch, got: {err}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn validate_rejects_missing_scales_tensor() {
        let dir = std::env::temp_dir().join("quern_test_mxfp4_missing_scales");
        std::fs::create_dir_all(&dir).unwrap();
        let (blocks, _scales) = tiny_valid_pair();
        write_u8_safetensors(&dir.join("model.safetensors"), &[("w_blocks", &[1, 1, 1, BLOCK_BYTES], &blocks)]);
        let weights = ModelWeights::load_dir(dir.to_str().unwrap(), u64::MAX, false).unwrap();

        let err = Mxfp4ExpertTensor::validate(&weights, "w_blocks", "w_scales", 1, 1, BLOCK_SIZE).unwrap_err();
        assert!(err.contains("w_scales"), "error should name the missing tensor, got: {err}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn validate_rejects_a_byte_length_that_does_not_match_the_declared_shape() {
        let dir = std::env::temp_dir().join("quern_test_mxfp4_byte_mismatch");
        std::fs::create_dir_all(&dir).unwrap();
        let (mut blocks, scales) = tiny_valid_pair();
        blocks.push(0u8); // one extra byte the declared shape doesn't account for
        // Write the header's declared shape as if it still matched the
        // *intended* (pre-corruption) length, but the actual data
        // segment is now longer -- a lying/corrupted header, which the
        // byte-length check (not just the shape check) must catch.
        let shape_str = format!("1,1,1,{BLOCK_BYTES}");
        let header = format!(
            r#"{{"w_blocks":{{"dtype":"U8","shape":[{shape_str}],"data_offsets":[0,{}]}},"w_scales":{{"dtype":"U8","shape":[1,1,1],"data_offsets":[{},{}]}}}}"#,
            blocks.len(),
            blocks.len(),
            blocks.len() + scales.len()
        );
        let mut data = blocks.clone();
        data.extend_from_slice(&scales);
        let header_bytes = header.as_bytes();
        let mut file = std::fs::File::create(dir.join("model.safetensors")).unwrap();
        file.write_all(&(header_bytes.len() as u64).to_le_bytes()).unwrap();
        file.write_all(header_bytes).unwrap();
        file.write_all(&data).unwrap();
        drop(file);
        let weights = ModelWeights::load_dir(dir.to_str().unwrap(), u64::MAX, false).unwrap();

        let err = Mxfp4ExpertTensor::validate(&weights, "w_blocks", "w_scales", 1, 1, BLOCK_SIZE).unwrap_err();
        assert!(err.contains("byte"), "error should mention the byte-length mismatch, got: {err}");
        std::fs::remove_dir_all(&dir).ok();
    }

    /// `blocks` and `scales` in two *different* shard files (see
    /// `Mxfp4ExpertTensor::validate`'s own doc comment on why this
    /// case matters: nothing in the safetensors/HF sharding convention
    /// guarantees a `_blocks`/`_scales` pair lands in the same shard).
    #[test]
    fn validate_and_decode_expert_work_across_two_different_shards() {
        let dir = std::env::temp_dir().join("quern_test_mxfp4_cross_shard");
        std::fs::create_dir_all(&dir).unwrap();
        let (blocks, scales) = tiny_valid_pair();
        write_u8_safetensors(&dir.join("shard0.safetensors"), &[("w_blocks", &[1, 1, 1, BLOCK_BYTES], &blocks)]);
        write_u8_safetensors(&dir.join("shard1.safetensors"), &[("w_scales", &[1, 1, 1], &scales)]);
        let index = r#"{"metadata":{"total_size":0},"weight_map":{"w_blocks":"shard0.safetensors","w_scales":"shard1.safetensors"}}"#;
        std::fs::write(dir.join("model.safetensors.index.json"), index).unwrap();
        let weights = ModelWeights::load_dir(dir.to_str().unwrap(), u64::MAX, false).unwrap();

        let mx = Mxfp4ExpertTensor::validate(&weights, "w_blocks", "w_scales", 1, 1, BLOCK_SIZE).expect("cross-shard pair must still validate");
        let decoded = mx.decode_expert(&weights, 0).unwrap();
        assert_eq!(decoded, vec![0.0; BLOCK_SIZE]); // all-zero blocks, scale_byte=127 -> all 0.0
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn decode_expert_rejects_an_out_of_range_expert_index() {
        let dir = std::env::temp_dir().join("quern_test_mxfp4_oob_expert");
        std::fs::create_dir_all(&dir).unwrap();
        let (blocks, scales) = tiny_valid_pair();
        write_u8_safetensors(&dir.join("model.safetensors"), &[("w_blocks", &[1, 1, 1, BLOCK_BYTES], &blocks), ("w_scales", &[1, 1, 1], &scales)]);
        let weights = ModelWeights::load_dir(dir.to_str().unwrap(), u64::MAX, false).unwrap();
        let mx = Mxfp4ExpertTensor::validate(&weights, "w_blocks", "w_scales", 1, 1, BLOCK_SIZE).unwrap();

        let err = mx.decode_expert(&weights, 1).unwrap_err(); // only expert 0 exists
        assert!(err.contains("fuori range"), "error should say the expert index is out of range, got: {err}");
        std::fs::remove_dir_all(&dir).ok();
    }

    /// `raw_expert_bytes` must slice out the *same* bytes
    /// `decode_expert` itself decodes (same bounds-checking helper,
    /// just stopping before the math) -- issue #134 point 3 step 2's
    /// GPU kernel calls this instead of `decode_expert`, so a bug that
    /// sliced the wrong expert here would silently feed the kernel a
    /// different expert's weights than the one it was asked for.
    #[test]
    fn raw_expert_bytes_matches_what_decode_expert_itself_slices() {
        let dir = std::env::temp_dir().join("quern_test_mxfp4_raw_bytes");
        std::fs::create_dir_all(&dir).unwrap();
        let mut expert0_block = vec![0u8; BLOCK_BYTES];
        expert0_block[0] = 0x12;
        let mut expert1_block = vec![0u8; BLOCK_BYTES];
        expert1_block[0] = 0x34;
        let mut blocks = expert0_block.clone();
        blocks.extend(&expert1_block);
        let scales = vec![120u8, 130u8];
        write_u8_safetensors(&dir.join("model.safetensors"), &[("w_blocks", &[2, 1, 1, BLOCK_BYTES], &blocks), ("w_scales", &[2, 1, 1], &scales)]);
        let weights = ModelWeights::load_dir(dir.to_str().unwrap(), u64::MAX, false).unwrap();
        let mx = Mxfp4ExpertTensor::validate(&weights, "w_blocks", "w_scales", 2, 1, BLOCK_SIZE).unwrap();

        let (raw_blocks1, raw_scales1) = mx.raw_expert_bytes(&weights, 1).unwrap();
        assert_eq!(raw_blocks1, expert1_block.as_slice(), "expert 1's raw blocks must not be expert 0's");
        assert_eq!(raw_scales1, &[130u8]);
        // decoding those same raw bytes by hand must match
        // `decode_expert(1)`'s own result, confirming the slice this
        // method hands back is the real input the kernel needs, not
        // just bytes of the right length.
        let expected = dequantize_expert(raw_blocks1, raw_scales1, 1, BLOCK_SIZE);
        assert_eq!(mx.decode_expert(&weights, 1).unwrap(), expected);

        let err = mx.raw_expert_bytes(&weights, 2).unwrap_err(); // only experts 0/1 exist
        assert!(err.contains("fuori range"), "error should say the expert index is out of range, got: {err}");
        std::fs::remove_dir_all(&dir).ok();
    }

    /// `validate` must reject overflowing metadata with an explicit
    /// error, not wrap the byte-length check into comparing against a
    /// wrong (wrapped) number or panic later inside `decode_expert`.
    /// This never reaches `weights.tensor_info` at all -- the checked
    /// products overflow purely from `num_experts`/`out_features`/
    /// `in_features` themselves, so any real (or nonexistent)
    /// checkpoint dir works here.
    #[test]
    fn validate_rejects_metadata_whose_byte_length_product_overflows_usize() {
        let dir = std::env::temp_dir().join("quern_test_mxfp4_overflow");
        std::fs::create_dir_all(&dir).unwrap();
        let (blocks, scales) = tiny_valid_pair();
        write_u8_safetensors(&dir.join("model.safetensors"), &[("w_blocks", &[1, 1, 1, BLOCK_BYTES], &blocks), ("w_scales", &[1, 1, 1], &scales)]);
        let weights = ModelWeights::load_dir(dir.to_str().unwrap(), u64::MAX, false).unwrap();

        let err = Mxfp4ExpertTensor::validate(&weights, "w_blocks", "w_scales", usize::MAX, usize::MAX, BLOCK_SIZE).unwrap_err();
        assert!(err.contains("overflow"), "error should say the product overflows, got: {err}");
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The F32-output-size check specifically (in_features/out_features
    /// whose product is well within `usize` but whose *byte* size, once
    /// multiplied by 4 for the eventual F32 allocation, isn't) -- a
    /// second overflow this module's own comment calls out separately
    /// from the blocks/scales byte-length one above.
    #[test]
    fn validate_rejects_dimensions_whose_f32_output_size_overflows() {
        let dir = std::env::temp_dir().join("quern_test_mxfp4_f32_overflow");
        std::fs::create_dir_all(&dir).unwrap();
        let (blocks, scales) = tiny_valid_pair();
        write_u8_safetensors(&dir.join("model.safetensors"), &[("w_blocks", &[1, 1, 1, BLOCK_BYTES], &blocks), ("w_scales", &[1, 1, 1], &scales)]);
        let weights = ModelWeights::load_dir(dir.to_str().unwrap(), u64::MAX, false).unwrap();

        // out_features * in_features (2^56 * 32 = 2^61) stays well
        // under usize::MAX (2^64-1), and so does blocks_per_expert/
        // expect_blocks_bytes (2^60) -- but the F32 byte size those
        // elements would need (2^61 * 4 = 2^63) exceeds isize::MAX
        // (2^63-1), which is the allocation this check exists to catch
        // before `decode_expert` ever gets there.
        let huge_out_features = 1usize << 56;
        let err = Mxfp4ExpertTensor::validate(&weights, "w_blocks", "w_scales", 1, huge_out_features, BLOCK_SIZE).unwrap_err();
        assert!(err.contains("isize::MAX"), "error should say the F32 output size exceeds isize::MAX, got: {err}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn fp4_values_cover_every_4_bit_pattern_with_no_duplicates_except_signed_zero() {
        // 16 entries, magnitudes {0,0.5,1,1.5,2,3,4,6} each appearing
        // once positive and once negative -- the full E2M1 range, no
        // infinities/NaN encodings (unlike wider FP formats).
        assert_eq!(FP4_VALUES.len(), 16);
        let mags: Vec<f32> = FP4_VALUES.iter().map(|v| v.abs()).collect();
        let mut expected = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        expected.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mut got = mags;
        got.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert_eq!(got, expected);
    }

    #[test]
    fn dequantize_block_rejects_wrong_length_input() {
        let out_ok = std::panic::catch_unwind(|| {
            let mut out = [0.0f32; BLOCK_SIZE];
            dequantize_block(&[0u8; BLOCK_BYTES], 127, &mut out);
        });
        assert!(out_ok.is_ok());
        let too_short = std::panic::catch_unwind(|| {
            let mut out = [0.0f32; BLOCK_SIZE];
            dequantize_block(&[0u8; BLOCK_BYTES - 1], 127, &mut out);
        });
        assert!(too_short.is_err());
    }

    #[test]
    fn dequantize_block_scale_byte_127_is_unscaled() {
        // 127 is E8M0's bias, so 2^(127-127) == 2^0 == 1.0: the decoded
        // block should be exactly the raw FP4_VALUES lookup.
        let packed = [0x10u8; BLOCK_BYTES]; // every byte: lo=0 (0.0), hi=1 (0.5)
        let mut out = [0.0f32; BLOCK_SIZE];
        dequantize_block(&packed, 127, &mut out);
        for pair in out.chunks(2) {
            assert_eq!(pair, [0.0, 0.5]);
        }
    }

    #[test]
    fn dequantize_block_scale_byte_shifts_by_a_power_of_two() {
        let packed = [0x21u8; BLOCK_BYTES]; // lo=1 (0.5), hi=2 (1.0)
        let mut out_scale_up = [0.0f32; BLOCK_SIZE];
        dequantize_block(&packed, 130, &mut out_scale_up); // 2^(130-127) = 8
        assert_eq!(out_scale_up[0], 4.0); // 0.5 * 8
        assert_eq!(out_scale_up[1], 8.0); // 1.0 * 8

        let mut out_scale_down = [0.0f32; BLOCK_SIZE];
        dequantize_block(&packed, 124, &mut out_scale_down); // 2^(124-127) = 0.125
        assert_eq!(out_scale_down[0], 0.0625); // 0.5 * 0.125
        assert_eq!(out_scale_down[1], 0.125); // 1.0 * 0.125
    }

    #[test]
    fn dequantize_block_negative_nibbles_use_the_signed_half_of_the_table() {
        let packed = [0x90u8; BLOCK_BYTES]; // lo=0 (+0.0), hi=9 (-0.5)
        let mut out = [0.0f32; BLOCK_SIZE];
        dequantize_block(&packed, 127, &mut out);
        assert_eq!(out[0], 0.0);
        assert_eq!(out[1], -0.5);
    }

    struct RealCase {
        packed_byte: u8,
        scale_byte: u8,
        expect_lo: f32,
        expect_hi: f32,
    }

    fn assert_real_cases(cases: &[RealCase]) {
        for c in cases {
            let mut packed = [0u8; BLOCK_BYTES];
            packed[0] = c.packed_byte;
            let mut out = [0.0f32; BLOCK_SIZE];
            dequantize_block(&packed, c.scale_byte, &mut out);
            assert_eq!(out[0], c.expect_lo, "low nibble of 0x{:02x} at scale_byte={}", c.packed_byte, c.scale_byte);
            assert_eq!(out[1], c.expect_hi, "high nibble of 0x{:02x} at scale_byte={}", c.packed_byte, c.scale_byte);
        }
    }

    /// Real bytes from the official `openai/gpt-oss-20b` checkpoint's
    /// `model.layers.0.mlp.experts.down_proj_blocks`/`..._scales`,
    /// expert 0 -- each `(out_idx, block_idx, byte_idx)` spread across
    /// the tensor (first block of the first row, a middle row, a far
    /// row, and the very last byte of the very last row) -- against
    /// the exact `f32` value the corresponding element holds in
    /// `unsloth/gpt-oss-20b-BF16`'s own already-dequantized `down_proj`
    /// tensor for the same expert (both fetched directly this session,
    /// see module doc comment). Not synthetic: this is this module's
    /// formula checked against the real model's real numbers, bit for
    /// bit.
    #[test]
    fn dequantize_block_matches_real_checkpoint_samples_down_proj() {
        assert_real_cases(&[
            // out_idx=0 block=0 byte=0
            RealCase { packed_byte: 0x7b, scale_byte: 121, expect_lo: -0.0234375, expect_hi: 0.09375 },
            // out_idx=0 block=0 byte=1
            RealCase { packed_byte: 0xdc, scale_byte: 121, expect_lo: -0.03125, expect_hi: -0.046875 },
            // out_idx=1 block=5 byte=3
            RealCase { packed_byte: 0x4d, scale_byte: 121, expect_lo: -0.046875, expect_hi: 0.03125 },
            // out_idx=17 block=42 byte=7
            RealCase { packed_byte: 0xba, scale_byte: 119, expect_lo: -0.00390625, expect_hi: -0.005859375 },
            // out_idx=2879 block=89 byte=15 (last byte of the last row)
            RealCase { packed_byte: 0x59, scale_byte: 121, expect_lo: -0.0078125, expect_hi: 0.046875 },
        ]);
    }

    /// Same check as the `down_proj` one above, but against
    /// `gate_up_proj_blocks`/`..._scales` (expert 0), the checkpoint's
    /// *other* fused MoE tensor -- a different `out_features` (5760 vs
    /// `down_proj`'s 2880) and a separately fetched/diffed real sample
    /// (see module doc comment), not just the same tensor re-checked.
    #[test]
    fn dequantize_block_matches_real_checkpoint_samples_gate_up_proj() {
        assert_real_cases(&[
            // out_idx=0 block=0 byte=0
            RealCase { packed_byte: 0x00, scale_byte: 122, expect_lo: 0.0, expect_hi: 0.0 },
            // out_idx=1 block=10 byte=5
            RealCase { packed_byte: 0xcb, scale_byte: 122, expect_lo: -0.046875, expect_hi: -0.0625 },
            // out_idx=99 block=50 byte=12
            RealCase { packed_byte: 0x95, scale_byte: 121, expect_lo: 0.046875, expect_hi: -0.0078125 },
            // out_idx=1000 block=3 byte=9
            RealCase { packed_byte: 0xda, scale_byte: 121, expect_lo: -0.015625, expect_hi: -0.046875 },
            // out_idx=5759 block=89 byte=15 (last byte of the last row)
            RealCase { packed_byte: 0xf5, scale_byte: 121, expect_lo: 0.046875, expect_hi: -0.09375 },
        ]);
    }

    /// Every one of the 16 possible nibble values, individually, with
    /// an unscaled (`scale_byte=127`) block -- `assert_eq!` on `f32`
    /// treats `+0.0 == -0.0`, which would hide a sign-bit bug in the
    /// `FP4_VALUES[0]` (`+0.0`) vs `FP4_VALUES[8]` (`-0.0`) entries;
    /// `to_bits()` compares the raw bit pattern instead, so a value
    /// that's numerically right but has the wrong sign of zero still
    /// fails this test.
    #[test]
    fn dequantize_block_every_nibble_matches_fp4_values_by_bit_pattern() {
        for nibble in 0u8..16 {
            let packed = [nibble | (nibble << 4); BLOCK_BYTES];
            let mut out = [0.0f32; BLOCK_SIZE];
            dequantize_block(&packed, 127, &mut out);
            let expect_bits = FP4_VALUES[nibble as usize].to_bits();
            for (i, v) in out.iter().enumerate() {
                assert_eq!(v.to_bits(), expect_bits, "nibble {nibble} at element {i}: got {v:?} (bits {:#010x}), want bits {:#010x}", v.to_bits(), expect_bits);
            }
        }
    }

    #[test]
    fn dequantize_block_scale_byte_zero_is_the_smallest_valid_exponent() {
        // scale_byte=0 -> exp=-127 -> 2^-127, a representable f32
        // subnormal (f32's smallest subnormal is 2^-149), not 0.0 or a
        // denormalized-to-zero result.
        let packed = [0x01u8; BLOCK_BYTES]; // lo=1 (0.5), hi=0 (0.0)
        let mut out = [0.0f32; BLOCK_SIZE];
        dequantize_block(&packed, 0, &mut out);
        let expect = 0.5f32 * 2f32.powi(-127);
        assert!(expect > 0.0 && expect.is_finite(), "test setup: 0.5*2^-127 should itself be a nonzero finite f32, got {expect:?}");
        assert_eq!(out[0], expect);
        assert_eq!(out[1].to_bits(), 0.0f32.to_bits()); // 0.0 * anything finite is +0.0, not NaN
    }

    #[test]
    fn dequantize_block_scale_byte_254_is_the_largest_valid_exponent() {
        // scale_byte=254 -> exp=127 -> 2^127, within f32's finite
        // range (max finite f32 is just under 2^128), not inf.
        let packed = [0x12u8; BLOCK_BYTES]; // lo=2 (1.0), hi=1 (0.5)
        let mut out = [0.0f32; BLOCK_SIZE];
        dequantize_block(&packed, 254, &mut out);
        let expect_lo = 1.0f32 * 2f32.powi(127);
        let expect_hi = 0.5f32 * 2f32.powi(127);
        assert!(expect_lo.is_finite() && expect_hi.is_finite(), "test setup: 2^127-scaled values should still be finite f32s");
        assert_eq!(out[0], expect_lo);
        assert_eq!(out[1], expect_hi);
    }

    #[test]
    fn dequantize_block_scale_byte_255_is_nan_for_the_whole_block_not_2_pow_128() {
        // Every nibble, including the two that encode +-0.0 (which,
        // under the naive "just overflow 2^(255-127) to inf" approach
        // this explicitly does NOT do, would produce 0.0*inf=NaN by
        // accident rather than by design, while every other nibble
        // would produce +-inf instead) -- this asserts every element
        // is NaN uniformly, not a mix of inf and accidental NaN.
        let mut packed = [0u8; BLOCK_BYTES];
        for (i, b) in packed.iter_mut().enumerate() {
            *b = ((i as u8) % 16) | (((i as u8 + 1) % 16) << 4);
        }
        let mut out = [0.0f32; BLOCK_SIZE];
        dequantize_block(&packed, 0xFF, &mut out);
        for (i, v) in out.iter().enumerate() {
            assert!(v.is_nan(), "element {i} should be NaN for scale_byte=0xFF, got {v:?}");
        }
    }

    #[test]
    fn dequantize_row_concatenates_its_blocks_in_order() {
        // 2 blocks, second one scaled up by 2^4 -- confirms block
        // boundaries land at exactly BLOCK_SIZE apart and scales don't
        // leak across them.
        let mut blocks_row = vec![0u8; 2 * BLOCK_BYTES];
        blocks_row[0] = 0x21; // block 0, byte 0: lo=1(0.5) hi=2(1.0)
        blocks_row[BLOCK_BYTES] = 0x21; // block 1, byte 0: same nibbles
        let scales_row = [127u8, 131u8]; // block 0 unscaled, block 1 * 2^4=16
        let row = dequantize_row(&blocks_row, &scales_row);
        assert_eq!(row.len(), 2 * BLOCK_SIZE);
        assert_eq!(row[0], 0.5);
        assert_eq!(row[1], 1.0);
        assert_eq!(row[BLOCK_SIZE], 8.0); // 0.5 * 16
        assert_eq!(row[BLOCK_SIZE + 1], 16.0); // 1.0 * 16
    }

    #[test]
    fn dequantize_expert_transposes_from_raw_out_in_to_project_in_out_layout() {
        // 2 out_features, 1 block (32 in_features) each -- out_idx 0
        // all zeros except a distinctive first element, out_idx 1 all
        // zeros except a distinctive second element; confirms the
        // transpose lands each out_idx's row at the right *column* of
        // the [in_features, out_features] output, not just that the
        // values are present somewhere.
        let out_features = 2;
        let in_features = BLOCK_SIZE;
        let mut blocks = vec![0u8; out_features * BLOCK_BYTES];
        blocks[0] = 0x02; // out_idx 0, byte 0: lo=2 (1.0) -> in_idx 0
        blocks[BLOCK_BYTES] = 0x20; // out_idx 1, byte 0: hi=2 (1.0) -> in_idx 1
        let scales = [127u8, 127u8];
        let out = dequantize_expert(&blocks, &scales, out_features, in_features);
        assert_eq!(out.len(), in_features * out_features);
        // [in_features, out_features] row-major: element (in=0, out=0) == 1.0
        assert_eq!(out[0], 1.0);
        assert_eq!(out[1], 0.0);
        // element (in=1, out=1) == 1.0
        assert_eq!(out[out_features], 0.0);
        assert_eq!(out[out_features + 1], 1.0);
    }

    #[test]
    fn dequantize_expert_rejects_in_features_not_a_multiple_of_block_size() {
        let result = std::panic::catch_unwind(|| dequantize_expert(&[], &[], 1, BLOCK_SIZE - 1));
        assert!(result.is_err());
    }

    /// `out_features != in_features` (non-square, like the real
    /// checkpoint's own tensors: `gate_up_proj` is 5760x2880), 2 blocks
    /// per row (64 `in_features`, not just 1 block's worth), and a
    /// different scale on every single block -- each out_idx's 2
    /// blocks get their own pair of scales, so this also confirms a
    /// scale never leaks across a block boundary *within* one row (not
    /// just across rows, which `dequantize_row_concatenates_its_
    /// blocks_in_order` above already covers in isolation) once
    /// `dequantize_expert`'s own row/transpose logic is involved too.
    #[test]
    fn dequantize_expert_handles_multiple_blocks_per_row_varying_scales_non_square() {
        let out_features = 3;
        let in_features = 2 * BLOCK_SIZE; // 2 blocks per row
        let groups = in_features / BLOCK_SIZE;
        let mut blocks = vec![0u8; out_features * groups * BLOCK_BYTES];
        let mut scales = vec![0u8; out_features * groups];
        // For out_idx `o`, block `g`: first packed byte's low nibble
        // encodes a distinctive value (o*2+g+1, wrapped into 1..=7 to
        // stay positive and nonzero), each block's scale is a distinct
        // power of two (127 + o*2 + g), so both the value and the
        // scale differ per (o, g) -- a bug that mixed up which scale
        // applies to which block, or which block belongs to which
        // out_idx, would show up as a wrong value at a specific (in,
        // out) coordinate.
        for o in 0..out_features {
            for g in 0..groups {
                let nibble = 1 + ((o * 2 + g) % 7) as u8;
                blocks[(o * groups + g) * BLOCK_BYTES] = nibble; // low nibble only; high nibble 0
                scales[o * groups + g] = 127 + (o * 2 + g) as u8;
            }
        }
        let out = dequantize_expert(&blocks, &scales, out_features, in_features);
        assert_eq!(out.len(), in_features * out_features);
        for o in 0..out_features {
            for g in 0..groups {
                let nibble = 1 + ((o * 2 + g) % 7) as u8;
                let scale_byte = 127 + (o * 2 + g) as u8;
                let expect = FP4_VALUES[nibble as usize] * 2f32.powi(scale_byte as i32 - 127);
                let in_idx = g * BLOCK_SIZE; // first element of this block
                let got = out[in_idx * out_features + o];
                assert_eq!(got, expect, "out_idx={o} block={g} (in_idx={in_idx}): expected this block's own nibble*scale, not another block's or out_idx's");
            }
        }
    }
}
