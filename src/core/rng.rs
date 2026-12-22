//! Deterministic pure-integer PRNG (`xorshift64*`).
//!
//! Contains ZERO floating-point arithmetic so runs are bit-exact across
//! x86_64, ARM64, and WASM targets.

#[derive(Clone, Copy, Debug)]
pub struct Rng {
    state: u64,
}

impl Rng {
    /// Create a seeded generator (mixing `seed` via SplitMix64 so small seeds
    /// like `0`, `1`, `42` start with well-distributed bits).
    pub fn new(seed: u32) -> Self {
        let mut z = (seed as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        if z == 0 {
            z = 0xD1B5_4A32_D192_ED03;
        }
        Self { state: z }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    /// Uniform integer in `0..bound` (returns `0` if `bound <= 1`).
    /// Computed in `u64` before casting to `usize` so `wasm32` and 64-bit
    /// native targets stay bit-for-bit identical.
    #[inline]
    pub fn usize_below(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }
        (self.next_u64() % (bound as u64)) as usize
    }
}
