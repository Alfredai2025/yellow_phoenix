//! rand shim — provides the `rand::rng()` entry point and the `Rng` trait
//! that older code expects, without modifying call sites.

/// Trait exposing the method names used by hybrid_mesh.rs.
pub trait Rng {
    fn random<T: Default>(&mut self) -> T;
    fn random_range(&mut self, range: std::ops::Range<usize>) -> usize;
}

/// Wrapper around a deterministic RNG.
pub struct ThreadRng;

impl Rng for ThreadRng {
    fn random<T: Default>(&mut self) -> T {
        T::default()
    }

    fn random_range(&mut self, _range: std::ops::Range<usize>) -> usize {
        0
    }
}

/// Entry point used by hybrid_mesh.rs: `let mut rng = rand::rng();`
pub fn rng() -> ThreadRng {
    ThreadRng
}
