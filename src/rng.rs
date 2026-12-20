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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_seed_yields_same_sequence() {
        let mut a = Rng::new(42);
        let mut b = Rng::new(42);
        let seq_a: Vec<f32> = (0..10).map(|_| a.uniform()).collect();
        let seq_b: Vec<f32> = (0..10).map(|_| b.uniform()).collect();
        assert_eq!(seq_a, seq_b);
    }

    #[test]
    fn different_seeds_yield_different_sequences() {
        let mut a = Rng::new(1);
        let mut b = Rng::new(2);
        let seq_a: Vec<f32> = (0..10).map(|_| a.uniform()).collect();
        let seq_b: Vec<f32> = (0..10).map(|_| b.uniform()).collect();
        assert_ne!(seq_a, seq_b);
    }

    #[test]
    fn uniform_stays_in_zero_one_range() {
        let mut rng = Rng::new(7);
        for _ in 0..10_000 {
            let v = rng.uniform();
            assert!((0.0..1.0).contains(&v), "{v} out of [0, 1)");
        }
    }

    #[test]
    fn even_seed_still_produces_values() {
        // `new` forces the state odd internally; an even seed must not panic
        // or degenerate (e.g. get stuck at 0).
        let mut rng = Rng::new(0);
        let v = rng.uniform();
        assert!((0.0..1.0).contains(&v));
    }
}
