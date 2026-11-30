//! Memory capacity (Law of the cap, measured): 1000 pairs, LRU.
//!
//! The LRU discipline silently implements what explicit failure-driven
//! eviction demonstrably botched (failure-eviction LOST −8.7pp under 30%
//! drift — Law 2): entries age out by access recency, never by outcome.
//! Index 0 is the oldest entry and the eviction candidate; the MRU end is
//! the last index.

/// Maximum number of (query → answer) pairs held by a Ring.
pub const CAPACITY: usize = 1000;
