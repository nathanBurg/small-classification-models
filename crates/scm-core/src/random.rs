//! SplitMix64 and Fisher–Yates. Bounded sampling rejects the biased tail.

/// Seeded generator for reproducible permutations.
pub struct SplitMix64(u64);

impl SplitMix64 {
    /// Initialize the generator from a seed.
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// Shuffle values in place.
    pub fn shuffle<T>(&mut self, values: &mut [T]) {
        for i in (1..values.len()).rev() {
            let bound = i as u64 + 1;
            let threshold = bound.wrapping_neg() % bound;
            let index = loop {
                self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
                let mut z = self.0;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
                z ^= z >> 31;
                if z >= threshold {
                    break (z % bound) as usize;
                }
            };
            values.swap(i, index);
        }
    }
}
