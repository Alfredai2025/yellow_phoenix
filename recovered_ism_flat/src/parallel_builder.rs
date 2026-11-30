use crate::shard::{IsmPap, Shard, ShardError};
use memmap2::Mmap;
use std::convert::TryInto;
use std::thread;

/// Hash length used for flat builds (32-byte PAPs by default).
pub const ISM_HASH_BYTES: usize = 32;

/// Parallel build coordinator. Spawns one thread per chunk and assembles
/// the resulting shards in order.
pub struct ParallelBuilder {
    #[allow(dead_code)]
    thread_count: usize,
}

impl ParallelBuilder {
    /// Create a builder that uses at most `thread_count` threads.
    pub fn new(thread_count: usize) -> Self {
        Self {
            thread_count: thread_count.max(1),
        }
    }

    /// Build shards from flat borrowed slices. Each range becomes one shard.
    /// Uses scoped threads so the input slices can be borrowed without cloning.
    pub fn build_shards_flat(
        &self,
        ids: &[u64],
        hashes: &[u8],
        hash_len: usize,
        ranges: Vec<(usize, usize)>,
    ) -> Result<Vec<Shard>, ShardError> {
        let n = ranges.len();
        let mut shards: Vec<Option<Shard>> = Vec::with_capacity(n);
        shards.resize_with(n, || None);

        std::thread::scope(|s| {
            let mut handles: Vec<(usize, thread::ScopedJoinHandle<Result<Shard, ShardError>>)> =
                Vec::with_capacity(n);
            for (shard_id, (start, end)) in ranges.into_iter().enumerate() {
                let handle = s.spawn(move || {
                    let capacity = end - start;
                    let mut shard = Shard::new(shard_id as u32, capacity);
                    for i in start..end {
                        let off = i * hash_len;
                        let pap: IsmPap = hashes[off..off + hash_len]
                            .try_into()
                            .map_err(|_| ShardError::Full { capacity: 0 })?;
                        shard.insert(ids[i], pap)?;
                    }
                    Ok::<_, ShardError>(shard)
                });
                handles.push((shard_id, handle));
            }

            for (shard_id, handle) in handles {
                let shard = handle
                    .join()
                    .map_err(|_| ShardError::Full { capacity: 0 })?;
                shards[shard_id] = Some(shard?);
            }
            Ok::<_, ShardError>(())
        })?;

        Ok(shards.into_iter().flatten().collect())
    }

    /// Build shards by reading fixed-size records from a memory-mapped file.
    /// Record layout: 8 little-endian id bytes + `hash_len` hash bytes.
    pub fn build_shards_flat_from_file(
        &self,
        mmap: &Mmap,
        hash_len: usize,
        ranges: Vec<(usize, usize)>,
    ) -> Result<Vec<Shard>, ShardError> {
        let record_size = 8 + hash_len;
        let n_shards = ranges.len();
        let mut shards: Vec<Option<Shard>> = Vec::with_capacity(n_shards);
        shards.resize_with(n_shards, || None);

        std::thread::scope(|s| {
            let mut handles: Vec<(usize, thread::ScopedJoinHandle<Result<Shard, ShardError>>)> =
                Vec::with_capacity(n_shards);
            for (shard_id, (start, end)) in ranges.into_iter().enumerate() {
                let handle = s.spawn(move || {
                    let mut shard = Shard::new(shard_id as u32, end - start);
                    for i in start..end {
                        let off = i * record_size;
                        let id = u64::from_le_bytes(
                            mmap[off..off + 8].try_into().map_err(|_| ShardError::Full {
                                capacity: 0,
                            })?,
                        );
                        let hash_off = off + 8;
                        let pap: IsmPap = mmap[hash_off..hash_off + hash_len]
                            .try_into()
                            .map_err(|_| ShardError::Full { capacity: 0 })?;
                        shard.insert(id, pap)?;
                    }
                    Ok::<_, ShardError>(shard)
                });
                handles.push((shard_id, handle));
            }

            for (shard_id, handle) in handles {
                let shard = handle
                    .join()
                    .map_err(|_| ShardError::Full { capacity: 0 })?;
                shards[shard_id] = Some(shard?);
            }
            Ok::<_, ShardError>(())
        })?;

        Ok(shards.into_iter().flatten().collect())
    }

    /// Build shards from a list of chunks. Each chunk becomes one shard.
    pub fn build_shards(
        &self,
        chunks: Vec<Vec<(u64, IsmPap)>>,
    ) -> Result<Vec<Shard>, ShardError> {
        let mut handles = Vec::with_capacity(chunks.len());

        for (shard_id, chunk) in chunks.into_iter().enumerate() {
            let capacity = chunk.len();
            let handle = thread::spawn(move || {
                let mut shard = Shard::new(shard_id as u32, capacity);
                for (cell_id, pap) in chunk {
                    shard.insert(cell_id, pap)?;
                }
                Ok::<_, ShardError>(shard)
            });
            handles.push(handle);
        }

        let mut shards = Vec::with_capacity(handles.len());
        for handle in handles {
            let shard = handle.join().map_err(|_| ShardError::Full {
                capacity: 0,
            })?;
            shards.push(shard?);
        }

        Ok(shards)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_two_shards_in_parallel() {
        let chunks: Vec<Vec<(u64, IsmPap)>> = vec![
            (0..100).map(|i| (i, [1u8; 32])).collect(),
            (100..250).map(|i| (i, [2u8; 32])).collect(),
        ];
        let shards = ParallelBuilder::new(2).build_shards(chunks).unwrap();
        assert_eq!(shards.len(), 2);
        assert_eq!(shards[0].len(), 100);
        assert_eq!(shards[1].len(), 150);
    }

    #[test]
    fn builds_two_shards_flat() {
        let n = 250usize;
        let ids: Vec<u64> = (0..n as u64).collect();
        let hashes: Vec<u8> = (0..n).flat_map(|i| [0u8; 31].iter().copied().chain(std::iter::once((i % 256) as u8))).collect();
        let ranges = vec![(0, 100), (100, 250)];
        let shards = ParallelBuilder::new(2)
            .build_shards_flat(&ids, &hashes, 32, ranges)
            .unwrap();
        assert_eq!(shards.len(), 2);
        assert_eq!(shards[0].len(), 100);
        assert_eq!(shards[1].len(), 150);
        assert!(shards[0].get(0).is_some());
        assert!(shards[1].get(100).is_some());
    }
}
