//! Pseudo-random xorshift64* generator (no external dependency), used for
//! sampling the next token: for a given seed the result is always the same,
//! so generation stays reproducible across different runs.

pub struct Rng(u64);

impl Rng {
    /// `seed` can be any u64; it's made odd internally because xorshift64*
    /// requires a nonzero, odd initial state to guarantee maximum period.
    pub fn new(seed: u64) -> Self {
        Rng(seed | 1)
    }

    fn next(&mut self) -> u64 {
        // xorshift64*
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545F4914F6CDD1D)
    }

    /// Uniform in [0, 1).
    pub fn uniform(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
}
