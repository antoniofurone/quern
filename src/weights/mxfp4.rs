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
//! **Not yet covered by this module, left to the caller for now**:
//! `dequantize_expert` eagerly decodes a whole expert to `f32`, which
//! is correct but defeats MXFP4's entire memory point if it's also
//! the *only* path a GPU-resident loader ever uses -- it is meant as
//! this step's correctness reference/fallback, not issue #134 point
//! 3's eventual performance path (a GPU kernel consuming the packed
//! `blocks`/`scales` directly, still to be written). Also not yet
//! done: validating a real tensor's dtype/shape/`blocks`-`scales`
//! pairing before calling any function here -- the loader integration
//! that follows this module needs to reject a malformed or
//! unexpected-shape tensor with an explicit error before reaching
//! this module's own `assert_eq!`s, which are deliberately a hard
//! panic (a programmer-error contract violation), not a recoverable
//! `Result`, for code that's already validated its inputs.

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
/// comment) does not special-case this byte at all: its `torch.ldexp`
/// call would overflow `2^128` to `+inf`, which then multiplies every
/// nonzero `FP4_VALUES` entry to `+-inf` -- except the two `+-0.0`
/// entries, where `0.0 * inf` is `NaN` by IEEE-754's own rule, not
/// `0.0`. So that reference's gap doesn't even produce a uniform wrong
/// answer (a block that's partly `+-inf` and partly `NaN` depending on
/// which nibble each byte happens to hold) -- real checkpoints never
/// emit `0xFF` (every sampled scale byte in the real
/// `openai/gpt-oss-20b` checkpoint's `down_proj`/`gate_up_proj`
/// tensors falls in 117..=128, see module doc comment), so this gap
/// has never been observed to matter in practice, but this module
/// handles it correctly per the spec rather than reproducing it.
///
/// For every other byte value, `2f32.powi(exp)` (not a lookup table or
/// an `ldexp` FFI call) computes the scale: exact for every power of
/// two in the valid unbiased range (`exp` in `-127..=127`, covering
/// `scale_byte` 0..=254), since neither end over/underflows `f32`
/// (`2^-127` is a representable subnormal, ~2^-149 being `f32`'s
/// smallest; `2^127` is within `f32`'s largest finite value, ~2^128) --
/// confirmed, not just asserted, by this module's own tests at both
/// extremes (`scale_byte` 0 and 254).
#[allow(dead_code)] // not yet wired into the loader -- see module doc comment, this is step 1's decode-only deliverable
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
#[allow(dead_code)] // not yet wired into the loader -- see module doc comment, this is step 1's decode-only deliverable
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
#[allow(dead_code)] // not yet wired into the loader -- see module doc comment, this is step 1's decode-only deliverable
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

#[cfg(test)]
mod tests {
    use super::*;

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
