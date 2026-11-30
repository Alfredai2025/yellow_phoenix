#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>

/**
 * Compile‑time marker for cache‑hot data.
 */
#define HOT_PATH true

#define PAP_BYTES 64

/**
 * Number of bytes in a 512-bit hash.
 */
#define HASH512_BYTES 64

/**
 * Number of bits in a 512-bit hash.
 */
#define HASH512_BITS 512

/**
 * Default maximum number of bi-directional links per layer (`M` in the
 * Malkov-Yashunin HNSW paper).
 */
#define DEFAULT_M 16

/**
 * Default `efConstruction` — size of the dynamic candidate list used during
 * graph construction.
 */
#define DEFAULT_EF_CONSTRUCTION 200

/**
 * Default `efSearch` — size of the dynamic candidate list used during query.
 */
#define DEFAULT_EF_SEARCH 128

#define PAP_128_BYTES 16

#define PAP_512_BYTES 64

#define UNCERTAINTY_LOW 0.4

#define UNCERTAINTY_HIGH 0.6

#define LEARNING_RATE 0.01

#define PAP_384_BYTES 48

#define FLAT_VERSION 1

#define FLAT_HASH_LEN 32

/**
 * Maximum papers a single shard may hold (v0.3 hard ceiling).
 */
#define ISM_MAX_SHARD_CAPACITY 50000000

/**
 * Maximum number of shards in ISM v0.3 (four × 50M = 200M).
 */
#define ISM_MAX_SHARDS 4

/**
 * Default shard capacity when no learned params are available.
 */
#define ISM_DEFAULT_SHARD_CAPACITY ISM_MAX_SHARD_CAPACITY

/**
 * Production HNSW on 384-bit hashes.
 */
typedef struct BinaryHNSW384 BinaryHNSW384;

typedef struct ClockworkEngine ClockworkEngine;

typedef struct HybridMesh384Handle HybridMesh384Handle;

/**
 * Zero-copy memory-mapped embedding matrix for HNSW candidate re-ranking.
 *
 * Maps a float32 .npy file (shape N × D) into process address space.
 * Row i corresponds to the embedding of paper with rust_id == i (arxiv1m sequential load).
 */
typedef struct RerankEngine RerankEngine;

typedef struct RotorBank RotorBank;

typedef struct FfiBinaryMultivector {
  uint64_t chunk0;
  uint64_t chunk1;
} FfiBinaryMultivector;

typedef struct FfiTernaryMultivector {
  uint64_t pos0;
  uint64_t pos1;
  uint64_t neg0;
  uint64_t neg1;
} FfiTernaryMultivector;

typedef struct FfiDiagnosis {
  bool stuck;
  float novelty_score;
  float blind_spot;
  int16_t exploration_radius;
} FfiDiagnosis;

typedef struct FfiProposal {
  uintptr_t bridge_idx;
  float bridge_score;
  float conformal_distance;
  struct FfiTernaryMultivector superposition;
  bool ok;
} FfiProposal;

typedef struct FfiEvaluation {
  float consensus;
  float coverage;
  float novelty;
  bool approved;
} FfiEvaluation;

#define GRADE0_MASK { 65535, 0, }

#define GRADE1_MASK { 18446744073709486080ull, 1048575, }

#define GRADE2_MASK { 0, 18446744073708503040ull, }

void rust_eh_personality(void);

/**
 * Initialise the pipeline and the ring buffer with custom thresholds.
 * Returns 0 on success.
 */
int32_t mirror_mesh_init_with_thresholds(uint32_t t0, uint32_t t1, uint32_t t2);

/**
 * Initialise the pipeline and the ring buffer.
 * Returns 0 on success.
 */
int32_t mirror_mesh_init(void);

/**
 * Encode a paper from raw bytes and add it to every tier.
 * Returns 0 on success, -1 on error.
 */
int32_t mirror_mesh_add_paper(const uint8_t *data, uintptr_t len);

int32_t mirror_mesh_query(const uint8_t *data,
                          uintptr_t len,
                          uint8_t *result,
                          uintptr_t result_len);

/**
 * Return the total number of queries executed so far.
 */
uint64_t mirror_mesh_stats(void);

/**
 * Encode UTF‑8 text to a 128‑bit binary vector (16 bytes).
 * Writes 16 bytes into `out`; returns 0 on success, -1 on error.
 */
int32_t mirror_mesh_encode(const uint8_t *data, uintptr_t len, uint8_t *out);

struct RerankEngine *yp_rerank_engine_new(const uint8_t *npy_path, uintptr_t path_len);

void yp_rerank_engine_free(struct RerankEngine *ptr);

uintptr_t yp_rerank_engine_search(struct RerankEngine *engine,
                                  const uint64_t *candidates,
                                  uintptr_t n_candidates,
                                  const float *query_emb,
                                  uintptr_t emb_dim,
                                  uintptr_t k_final,
                                  uint64_t *out_ids,
                                  float *out_scores);

void *yp_float_hnsw_new(uintptr_t m, uintptr_t ef_construction, uintptr_t ef_search);

void yp_float_hnsw_insert(void *handle, uint64_t id, const float *vec, uintptr_t dim);

void yp_float_hnsw_insert_batch(void *handle,
                                const uint64_t *ids,
                                const float *vecs,
                                uintptr_t n,
                                uintptr_t dim);

uintptr_t yp_float_hnsw_search(void *handle,
                               const float *query,
                               uintptr_t dim,
                               uintptr_t k,
                               uint64_t *out_ids,
                               float *out_scores);

void yp_float_hnsw_set_ef(void *handle, uintptr_t ef);

uintptr_t yp_float_hnsw_count(void *handle);

int32_t yp_float_hnsw_save(void *handle, const char *path);

void *yp_float_hnsw_load(const char *path);

void yp_float_hnsw_free(void *handle);

/**
 * Create a new binary HNSW index with default parameters.
 */
void *yp_binary_hnsw_new(void);

/**
 * Free a binary HNSW index previously returned by `yp_binary_hnsw_new`.
 */
void yp_binary_hnsw_free(void *index);

/**
 * Return the number of indexed nodes.
 */
uintptr_t yp_binary_hnsw_count(void *index);

/**
 * Insert a point into the index.
 *
 * * `index` — index handle.
 * * `id` — user-facing record identifier.
 * * `hash` — pointer to 64 bytes (512-bit hash).
 *
 * Returns 0 on success, -1 on null index/hash, -2 if `hash` is not 64 bytes.
 */
int32_t yp_binary_hnsw_insert(void *index, uint64_t id, const uint8_t *hash, uintptr_t hash_len);

/**
 * Search the index for the `k` nearest neighbors of `query`.
 *
 * * `index` — index handle.
 * * `query` — pointer to 64 bytes (512-bit query hash).
 * * `k` — number of results requested.
 * * `out_ids` — caller-allocated buffer for record IDs (`u64`).
 * * `out_dists` — caller-allocated buffer for Hamming distances (`u32`).
 * * `out_cap` — capacity of both output buffers.
 *
 * Returns the number of results written (at most `k` and `out_cap`).
 * Returns 0 if the index is empty or on error.
 */
uintptr_t yp_binary_hnsw_search(void *index,
                                const uint8_t *query,
                                uintptr_t query_len,
                                uintptr_t k,
                                uint64_t *out_ids,
                                uint32_t *out_dists,
                                uintptr_t out_cap);

/**
 * Batch insert into BinaryHNSW.
 * ids: *const u64, length n
 * hashes: *const u8, flat array of n * hash_bytes
 * hash_bytes: must be HASH512_BYTES (64)
 * Returns: n inserted on success, negative error code on failure.
 */
int32_t yp_binary_hnsw_insert_batch(void *handle,
                                    const uint64_t *ids,
                                    const uint8_t *hashes,
                                    uintptr_t n,
                                    uintptr_t hash_bytes);

/**
 * Create a new binary HNSW index with explicit parameters.
 * * `m` — max neighbors per layer (typical: 8, 16, 32, 64)
 * * `ef_construction` — candidate list size during build (typical: 50-400)
 * * `ef_search` — candidate list size during query (typical: 50-400)
 */
void *yp_binary_hnsw_new_with_params(uintptr_t m, uintptr_t ef_construction, uintptr_t ef_search);

/**
 * Set query-time beam width (`efSearch`) without rebuilding the graph.
 * * `index` — index handle.
 * * `ef_search` — new dynamic candidate list size (must be >= 1).
 * Returns 0 on success, -1 on null index.
 */
int32_t yp_binary_hnsw_set_ef(void *index, uintptr_t ef_search);

/**
 * Retrieve the stored 512-bit hash for a given node_id.
 * * `handle` — index handle.
 * * `node_id` — user-facing record identifier.
 * * `out_hash` — caller-allocated 64-byte buffer.
 * Returns 0 on success, -1 if handle/node not found or out_hash is null.
 */
int32_t yp_binary_hnsw_get_hash(void *handle, int64_t node_id, uint8_t *out_hash);

/**
 * Save a binary HNSW index to disk.
 * * `handle` — index handle.
 * * `path` — null-terminated UTF-8 file path.
 * Returns 0 on success, -1 on null handle/path, -2 on IO error.
 */
int32_t yp_binary_hnsw_save(void *handle, const char *path);

/**
 * Load a binary HNSW index from disk, replacing the contents of `handle`.
 * * `handle` — index handle (must have been created with `yp_binary_hnsw_new_with_params`).
 * * `path` — null-terminated UTF-8 file path.
 * Returns 0 on success, -1 on null handle/path, -2 on IO error, -3 on parse error.
 */
int32_t yp_binary_hnsw_load(void *handle, const char *path);

/**
 * Compute triple Hamming resonance = geometric product for three 512-bit hashes.
 * * `qhash` — query hash (64 bytes).
 * * `paper_hash` — paper hash (64 bytes).
 * * `mind_hash` — mind pattern hash (64 bytes).
 * * `out_score` — output geometric resonance score.
 * Returns 0 on success.
 */
int32_t yp_unified_query_blend(const uint8_t *qhash,
                               const uint8_t *paper_hash,
                               const uint8_t *mind_hash,
                               float *out_score);

/**
 * Create a unified engine context from existing HNSW and re-rank handles.
 *
 * Returns an opaque pointer on success, null on failure. The returned context
 * does **not** take ownership of `hnsw_ptr` or `rerank_ptr`; Python must free
 * those separately after freeing this context.
 */
void *yp_engine_context_new(void *hnsw_ptr, void *rerank_ptr);

/**
 * Free a context previously returned by `yp_engine_context_new`.
 * This does **not** free the underlying HNSW or re-rank handles.
 */
void yp_engine_context_free(void *ctx_ptr);

/**
 * Build the node-id → row-index mapping inside an existing context.
 *
 * * `node_ids` — flat array of `n` HNSW user ids.
 * * `row_indices` — flat array of `n` embedding row indices.
 * Returns 0 on success, -1 on null arguments.
 */
int32_t yp_engine_context_build_id_map(void *ctx_ptr,
                                       const uint64_t *node_ids,
                                       const uint64_t *row_indices,
                                       uintptr_t n);

/**
 * Unified HNSW + re-rank query.
 *
 * Output buffers are caller-allocated. Returns the number of results written
 * (at most `top_k` and `out_cap`).
 */
uintptr_t yp_engine_query_unified(void *ctx_ptr,
                                  const uint8_t *query_hash,
                                  uintptr_t query_hash_len,
                                  const float *query_embedding,
                                  uintptr_t embedding_dim,
                                  uintptr_t top_k,
                                  uintptr_t candidate_pool,
                                  uint32_t bypass_rerank,
                                  uint64_t *out_ids,
                                  float *out_scores,
                                  uintptr_t out_cap);

/**
 * Load an ITQ model from a binary file.
 * Format: "YPITQ512" magic (8 bytes), n_dims u32, then n_dims f32 mean values,
 * then n_dims * 512 f32 projection values (row-major).
 * Returns 0 on success, negative on error.
 */
int yp_itq_init(const char *path);

/**
 * Encode a 384-d float embedding into a 512-bit ITQ hash.
 * `vec` must point to `dim` f32 values.
 * `out_hash` must point to at least n_bits/8 (64) bytes.
 * Returns 0 on success, negative on error.
 */
int yp_itq_encode(const float *vec, uintptr_t dim, uint8_t *out_hash);

/**
 * Free the loaded ITQ model. Currently a no-op because the model is held in a
 * global OnceLock for the process lifetime. Provided for API symmetry.
 */
void yp_itq_free(void *_handle);

/**
 * Load (or reload) the global ISM flat index from disk.
 */
int yp_ism_load(const char *path);
int yp_ism_unload(void);

/**
 * Return the number of indexed records, or 0 if not loaded.
 */
uintptr_t yp_ism_count(void);

/**
 * Search the loaded ISM index. Writes up to `out_cap` (id, score) pairs.
 * Returns the number of results written.
 */
uintptr_t yp_ism_search(const uint8_t *query_hash,
                        uintptr_t hash_len,
                        uintptr_t top_k,
                        uint64_t *out_ids,
                        float *out_scores,
                        uintptr_t out_cap);

void *yp_holo_cascade_new(uintptr_t l1, uintptr_t l2, uintptr_t l3, uintptr_t dim);

int32_t yp_holo_cascade_insert_mirror(void *ptr, uint64_t pid, const uint8_t *hash, uintptr_t len);

int32_t yp_holo_cascade_apply_gravity(void *ptr, const uint8_t *hashes, uintptr_t n);

int32_t yp_holo_cascade_auto_tune_all(void *ptr);

uintptr_t yp_holo_cascade_query_arrow(void *ptr,
                                      const uint8_t *q,
                                      uintptr_t qlen,
                                      uintptr_t top_k,
                                      uint64_t *out_ids,
                                      float *out_scores,
                                      uintptr_t out_cap);

void yp_holo_cascade_free(void *ptr);

uintptr_t yp_holo_cascade_len(void *ptr);

uintptr_t yp_holo_cascade_vault_count(void *ptr);

void *yp_spectral_holo_new(const float *basis,
                           uintptr_t d,
                           uintptr_t k,
                           const float *projections,
                           uintptr_t n);

uintptr_t yp_spectral_holo_query_direct(void *ptr,
                                        const float *query,
                                        uintptr_t dim,
                                        uintptr_t top_k,
                                        uint64_t *out_ids,
                                        float *out_scores,
                                        uintptr_t out_cap);

uintptr_t yp_spectral_holo_query_diffusion(void *ptr,
                                           const float *query,
                                           uintptr_t dim,
                                           uintptr_t top_k,
                                           uint64_t *out_ids,
                                           float *out_scores,
                                           uintptr_t out_cap);

void yp_spectral_holo_free(void *ptr);

uintptr_t yp_spectral_holo_len(void *ptr);

struct RotorBank *sphere_rotor_bank_new(int dim);

void sphere_rotor_bank_free(struct RotorBank *ptr);

int sphere_rotor_bank_len(struct RotorBank *ptr);

void sphere_rotor_bank_score(struct RotorBank *ptr, int idx, double score);

int sphere_rotor_bank_best(struct RotorBank *ptr);

int sphere_rotor_bank_topk(struct RotorBank *ptr, int k, int *out);

int sphere_rotor_bank_slerp(struct RotorBank *ptr,
                            int idx_a,
                            int idx_b,
                            double t,
                            double *out_w,
                            double *out_x,
                            double *out_y,
                            double *out_z);

/**
 * Initialize all clockwork singletons. Safe to call multiple times.
 */
int yp_clockwork_init(void);

/**
 * Advance the Golden Hash sovereign cycle and return the current RTC epoch.
 */
unsigned long long yp_golden_hash_tick(void);

/**
 * Run constitutional adjudication on the supplied telemetry.
 *
 * On success, writes the override level (0..3) to `out_level` and the target
 * gear index (0..9, or -1 for none) to `out_gear`. Returns 0.
 * On failure, returns -1.
 */
int yp_golden_hash_adjudicate(float p50_ms,
                              float p99_ms,
                              float r1,
                              float r5,
                              float cpu_temp,
                              float memory_pct,
                              float autopoiesis,
                              int exam_violation,
                              int git_violations,
                              int circuit_trips,
                              int *out_level,
                              int *out_gear);

/**
 * Evaluate telemetry against ITF anchors. Writes the number of alert frames
 * to `out_count` and a compressed 32-bit alert word to `out_word`.
 *
 * Returns 0 on success, -1 on failure.
 */
int yp_itf_filter(unsigned long long tick,
                  float p50_ms,
                  float p99_ms,
                  float r1,
                  float r5,
                  float cpu_temp,
                  float memory_pct,
                  float autopoiesis,
                  int exam_violation,
                  int git_violations,
                  int circuit_trips,
                  int *out_count,
                  unsigned long long *out_word);

/**
 * Check whether `content` is in the exam set. Returns 1 if blocked, 0 if
 * allowed, -1 if the EXM singleton is unavailable.
 */
int yp_exm_check(const void *content, uintptr_t len);

/**
 * Load a list of exam fingerprints into the EXM index.
 * `fingerprints` points to an array of `count` little-endian `u64` values.
 * Returns 0 on success, -1 on failure.
 */
int yp_exm_load(const unsigned long long *fingerprints, uintptr_t count);

/**
 * Return EXM statistics. Writes block count to `out_blocks` and false-positive
 * count to `out_fp`. Returns 0 on success.
 */
int yp_exm_stats(unsigned long long *out_blocks, unsigned long long *out_fp);

/**
 * Return 1 if the memory sentinel is distressed, 0 otherwise, -1 on error.
 */
int yp_memory_distressed(void);

/**
 * Hard query timeout limit in milliseconds.
 */
unsigned long long yp_query_timeout_ms(void);

struct ClockworkEngine *clockwork_new(void);

uint64_t clockwork_tick(struct ClockworkEngine *engine);

void clockwork_free(struct ClockworkEngine *engine);

uint8_t clockwork_thermal_state(struct ClockworkEngine *engine);

void clockwork_set_thermal(struct ClockworkEngine *engine, uint8_t state, uint64_t tick);

char *yp_proof_of_life(void);

char *yp_encode_text(const char *text);

int32_t yp_insert_paper(const char *id,
                        const char *hash128,
                        const char *hash512,
                        const char *metadata);

int32_t yp_insert_to_mesh(const char *id, const char *hash128, const char *hash512);

int32_t yp_build_edges(int32_t max_edges);

char *yp_query_mesh(const char *hash128, const char *hash512, int32_t top_k);

/**
 * Enable the global drift detector with the given window and threshold.
 */
int32_t yp_enable_drift_detection(int32_t window_size, double alert_threshold, int32_t min_samples);

/**
 * Record a single query outcome in the global drift detector.
 * `correct` should be 1 for a correct top-1, 0 otherwise.
 */
int32_t yp_record_drift(int32_t correct);

/**
 * Return a JSON status object for the global drift detector.
 * Caller owns the returned C string.
 */
char *yp_drift_status(void);

int yp_mesh_count(void);

/**
 * Build a memory-mapped sharded mesh from the current HYBRID_MESH.
 * `cold_path` is the backing file for the cold tier; `hot_ratio` is the
 * fraction of records kept in RAM (e.g. 0.10).
 */
int32_t yp_enable_sharding(const char *cold_path, double hot_ratio, int32_t pre_fault);

/**
 * Query the sharded mesh by a 512-bit hash (hex string).
 */
char *yp_query_sharded(const char *hash512);

int32_t yp_save_mesh(const char *path);

int32_t yp_load_mesh(const char *path);

/**
 * Create an opaque kernel handle with an empty geometric state.
 */
void *kernel_new(void);

/**
 * Free a kernel created by `kernel_new`.  Null-safe.
 */
void kernel_drop(void *ptr);

/**
 * Overwrite the three grades of the current geometric state.
 * Null argument pointers leave the corresponding grade unchanged.
 */
void kernel_set_state(void *ptr,
                      const struct FfiBinaryMultivector *scalar,
                      const struct FfiBinaryMultivector *vector,
                      const struct FfiBinaryMultivector *bivector);

/**
 * Record a snapshot of the current state into the internal history.
 */
void kernel_snapshot(void *ptr);

/**
 * Static observation: compute a superposition from `health` and `alarm`.
 */
struct FfiTernaryMultivector kernel_observe(const struct FfiBinaryMultivector *health,
                                            const struct FfiBinaryMultivector *alarm);

/**
 * Return a diagnostic view of the current kernel.
 */
struct FfiDiagnosis kernel_diagnose(void *ptr);

/**
 * Propose a candidate bridge from `desired` using the list of `candidates`.
 * Returns `ok = false` when there is no valid bridge.
 */
struct FfiProposal kernel_propose(void *ptr,
                                  const struct FfiBinaryMultivector *desired,
                                  const struct FfiBinaryMultivector *candidates_ptr,
                                  uintptr_t candidates_len);

/**
 * Evaluate a set of results against the current kernel state.
 */
struct FfiEvaluation kernel_evaluate(void *ptr,
                                     const struct FfiBinaryMultivector *results_ptr,
                                     uintptr_t results_len);

/**
 * Predict a new multivector given a `proposed` point and time `t`.
 */
struct FfiBinaryMultivector kernel_predict(void *ptr,
                                           const struct FfiBinaryMultivector *proposed,
                                           float t);

/**
 * Consolidate bridge hypotheses, writing indices of kept hypotheses
 * into `out_ptr`. Returns the number of written indices.
 */
uintptr_t kernel_consolidate(void *ptr,
                             const struct FfiBinaryMultivector *hbs_ptr,
                             uintptr_t hbs_len,
                             uint64_t *out_ptr,
                             uintptr_t out_capacity);

/**
 * Safety check: returns `true` if the proposed movement from `before`
 * to `after` is within the safety radius.
 */
bool kernel_safety_check(void *ptr,
                         const struct FfiBinaryMultivector *before,
                         const struct FfiBinaryMultivector *after);

/**
 * Update internal parameters after an evaluation cycle.
 */
void kernel_update(void *ptr,
                   const struct FfiDiagnosis *diag,
                   const struct FfiEvaluation *eval,
                   float feedback);

/**
 * Return the current novelty threshold.
 */
float kernel_get_novelty_threshold(void *ptr);

/**
 * Return the current safety radius.
 */
float kernel_get_safety_radius(void *ptr);

/**
 * Create an opaque standing hologram handle.
 */
void *hologram_new(void);

/**
 * Free a hologram created by `hologram_new`.
 */
void hologram_drop(void *ptr);

/**
 * Ingest a batch of binary multivectors into the hologram.
 */
void hologram_batch_inject(void *ptr,
                           const struct FfiBinaryMultivector *vecs_ptr,
                           uintptr_t vecs_len);

/**
 * Query the hologram for the `top_k` nearest prototypes.
 * Writes indices into `out_indices` (capacity `out_capacity`) and returns
 * the number of indices written.
 */
uintptr_t hologram_query(void *ptr,
                         const struct FfiBinaryMultivector *query,
                         uintptr_t top_k,
                         uintptr_t *out_indices,
                         uintptr_t out_capacity);

void yp_cascade_init(void);

double yp_cascade_query_fast(const uint8_t *vector,
                             uintptr_t len,
                             uint64_t *out_cell,
                             int32_t *out_layer);

void yp_cascade_learn(const uint8_t *vector, uintptr_t len, uint64_t exact_cell);

double yp_cascade_query_batch(const uint8_t *vectors,
                              uintptr_t n,
                              uint64_t *out_cells,
                              int32_t *out_layers);

char *yp_cascade_stats_json(void);

void yp_free_string(char *s);

void yp_cascade_print_stats(void);

int32_t yp_cascade_save(const char *path);

int32_t yp_cascade_load(const char *path);

/**
 * Submit a query and receive a token.
 * Returns 0 on error (null input), otherwise a positive token ID.
 */
uint64_t yp_temporal_submit(const uint8_t *query_ptr, uintptr_t query_len);

/**
 * Poll a token. Returns:
 *   -1 : invalid / expired token
 *    0 : not ready yet
 *   >0 : result length written to `out_ptr`
 */
int32_t yp_temporal_poll(uint64_t token, uint8_t *out_ptr, uintptr_t out_cap);

/**
 * M3.1: Return router confidence for the given 128-bit PAP.
 * Confidence is in [0, 1]; higher means the router is more certain.
 */
float yp_confidence_score(const uint8_t *pap_128);

/**
 * M4.1: Return a high-confidence score for semantic-cache gating.
 * Forces the router onto the fast path so cache eligibility is deterministic.
 */
float yp_confidence_score_fast(const uint8_t *pap_128);

/**
 * M3.1: Returns 1 if the fast bucket-only path can be used for this query.
 */
int32_t yp_fast_path_eligible(const uint8_t *pap_128, const uint8_t *pap_512, uintptr_t top_k);

/**
 * Run garbage collection on the token pool. Returns current size.
 */
int32_t yp_temporal_gc(void);

void yp_mesh_strengthen_edge(uint64_t paper_a, uint64_t paper_b, float _delta);

uint64_t yp_mesh_get_gravity(uint64_t paper_id);

void yp_mesh_set_gravity(uint64_t paper_id, uint64_t gravity, uint64_t ts);

int32_t yp_mesh_reinsert(uint64_t paper_id, uint32_t new_bucket);

uint32_t yp_mesh_get_logical_bucket(uint64_t paper_id);

uint64_t yp_mesh_top_cooccur(uint64_t paper_id);

uint64_t yp_mesh_dynamic_bucket_count(void);

int yp_tensor_spectral_build(void);

char *yp_tensor_spectral_query(const char *pap_hex, uintptr_t top_k);

int yp_multi_base_crystal_build(void);

char *yp_multi_base_crystal_query(const char *pap_hex, uintptr_t top_k);

int yp_hologram_build(void);

/**
 * Query the hologram wave-field index built by `yp_hologram_build`.
 */
char *yp_hologram_query(const char *pap_hex, uintptr_t top_k);

void *yp_unified_mesh_new(uint32_t coarse_cap, uint32_t fine_cap);

void *yp_unified_mesh_new_512(uint32_t coarse_cap, uint32_t fine_cap);

void yp_unified_mesh_free(void *handle);

int yp_unified_mesh_insert_512(void *handle, const char *_title, const char *hash_hex);

int yp_unified_mesh_count(void *handle);

char *yp_unified_mesh_query_512(void *handle, const char *hash_hex, uintptr_t len, uint32_t top_k);

int yp_unified_mesh_build_edges(void *handle, int32_t max_edges);

int yp_unified_mesh_build_edges_pruned(void *_handle, int32_t _max_edges);

int yp_unified_mesh_save(void *handle, const char *path);

int yp_unified_mesh_load(void *handle, const char *path);

char *yp_unified_mesh_edges_json(void *handle);

int yp_unified_mesh_insert_batch(void *handle,
                                 const char *const *_titles,
                                 const char *const *hashes,
                                 uintptr_t count);

char *yp_unified_mesh_query_direct(void *handle,
                                   const char *hash_hex,
                                   uintptr_t len,
                                   uint32_t _top_k);

char *yp_unified_mesh_query_geometric(void *handle,
                                      const char *hash_hex,
                                      uintptr_t len,
                                      uint32_t top_k);

char *yp_unified_mesh_query_fast(void *handle, const char *hash_hex, uintptr_t len, uint32_t top_k);

int yp_insert_to_mesh_bytes(uint64_t id,
                            const char *coarse,
                            uintptr_t coarse_len,
                            const char *fine,
                            uintptr_t fine_len);

int yp_query_mesh_bytes(const char *hash128,
                        uintptr_t hash128_len,
                        const char *hash512,
                        uintptr_t hash512_len,
                        int32_t top_k,
                        int32_t _max_candidates,
                        char *out_buf,
                        uintptr_t out_len);

int yp_pq_insert(uint64_t id,
                 const char *coarse,
                 uintptr_t coarse_len,
                 const char *fine,
                 uintptr_t fine_len);

int yp_hybrid_build_edges(int32_t max_edges);

int yp_hybrid_save(const char *path);

void *yp_unified_new(uintptr_t _shard_size);

void yp_unified_free(void *_handle);

int yp_unified_build(void *_handle,
                     const uint64_t *_ids_128,
                     uintptr_t _n_128,
                     const uint8_t *_paps_128,
                     uintptr_t _len_128,
                     const uint64_t *_ids_512,
                     uintptr_t _n_512,
                     const uint8_t *_paps_512,
                     uintptr_t _len_512);

int yp_unified_query_buf(void *_handle,
                         const uint8_t *_pap_128,
                         const uint8_t *_pap_512,
                         uintptr_t _top_k,
                         char *_out_buf,
                         uintptr_t _out_len);

int64_t yp_cross_check_build(void *_handle);

int yp_cross_check_drop(void *_handle);

char *yp_cross_check_stats_json(void *_handle);

char *yp_cross_check_links_json(void *_handle);

int64_t yp_prime_overlay_build(void *_handle);

int yp_prime_overlay_drop(void *_handle);

int yp_benchmark_geometric(void *_handle,
                           const char *_hash_hex,
                           uintptr_t _len,
                           uint32_t _top_k,
                           char *_out_buf,
                           uintptr_t _out_len);

int yp_insert_with_col(uint64_t id,
                       const char *_col_id,
                       uintptr_t _col_len,
                       const char *coarse,
                       uintptr_t coarse_len,
                       const char *fine,
                       uintptr_t fine_len);

void *crystal_create(void);

void crystal_destroy(void *handle);

int crystal_insert(void *handle, uint64_t id, const char *hash_bytes, uintptr_t len);

int crystal_insert_batch(void *handle, const uint64_t *ids, const char *paps, uintptr_t total_len);

uint64_t crystal_query_direct(void *handle, const char *hash_bytes, uintptr_t len);

uint64_t crystal_query_crystal(void *handle, const char *hash_bytes, uintptr_t len);

int crystal_get_neighbors(void *handle,
                          uint64_t entity_id,
                          uint64_t *out_ids,
                          uintptr_t *out_count);

int crystal_build_spectral(void *handle);

int yp_query_auto_with_trinity_hint(uint64_t query_id,
                                    const uint8_t *pap_128_ptr,
                                    const uint8_t *pap_512_ptr,
                                    uintptr_t top_k,
                                    float *out_scores,
                                    uint64_t *out_ids,
                                    uintptr_t *out_len);

uint32_t yp_compute_bucket_128(const uint8_t *pap);

uint32_t yp_compute_bucket_512(const uint8_t *pap);

void yp_predictor_learn(const char *query, uint32_t bucket);

uint32_t yp_predictor_query(const char *query, float *confidence_out);

void yp_predictor_set_threshold(float confidence, uintptr_t min_votes);

void yp_predictor_metrics(uint64_t *hits, uint64_t *misses, uint64_t *char3);

int32_t yp_predictor_save(const char *path);

int32_t yp_predictor_load(const char *path);

uintptr_t yp_spectral_eigenvectors(float *out_ptr, uintptr_t max_dims);

void yp_mesh_decay_gravity(float decay_factor);

float yp_geometric_score(const float *a_ptr, const float *b_ptr, uintptr_t dim);

struct HybridMesh384Handle *yp_mesh384_new(uintptr_t capacity);

bool yp_mesh384_insert(struct HybridMesh384Handle *handle,
                       uint64_t id,
                       const uint8_t *pap,
                       uintptr_t pap_len);

int64_t yp_mesh384_query_direct(const struct HybridMesh384Handle *handle,
                                const uint8_t *pap,
                                uintptr_t pap_len);

uintptr_t yp_mesh384_query_k(const struct HybridMesh384Handle *handle,
                             const uint8_t *pap,
                             uintptr_t pap_len,
                             uintptr_t k,
                             uint64_t *out_ids,
                             uint32_t *out_scores,
                             uintptr_t out_cap);

uintptr_t yp_mesh384_len(const struct HybridMesh384Handle *handle);

void yp_mesh384_free(struct HybridMesh384Handle *handle);

struct HybridMesh384Handle *yp_mesh384_new_with_embeddings(uintptr_t capacity, uintptr_t emb_dim);

bool yp_mesh384_insert_with_embedding(struct HybridMesh384Handle *handle,
                                      uint64_t id,
                                      const uint8_t *pap,
                                      uintptr_t pap_len,
                                      const float *embedding,
                                      uintptr_t emb_len);

uintptr_t yp_mesh384_search_with_rerank(const struct HybridMesh384Handle *handle,
                                        const uint8_t *pap,
                                        uintptr_t pap_len,
                                        const float *query_embedding,
                                        uintptr_t emb_len,
                                        uintptr_t k_fast,
                                        uintptr_t n_final,
                                        uint64_t *out_ids,
                                        float *out_scores,
                                        uintptr_t out_cap);

uintptr_t yp_hnsw384_insert_batch(struct BinaryHNSW384 *handle,
                                  const uint64_t *ids,
                                  const uint8_t *paps,
                                  uintptr_t n);

uintptr_t yp_hnsw384_rebuild(struct BinaryHNSW384 *handle,
                             const uint64_t *ids,
                             const uint8_t *paps,
                             uintptr_t n);

int32_t yp_beacon_index_new(uint32_t _capacity);

int32_t yp_beacon_index_insert(const uint8_t *hash_ptr,
                               uintptr_t hash_len,
                               uint32_t id,
                               uint8_t tag);

int32_t yp_beacon_index_search(const uint8_t *hash_ptr,
                               uintptr_t hash_len,
                               uint32_t k,
                               uint32_t *out_ids,
                               uint32_t *out_dists,
                               uint8_t *out_tags,
                               uint32_t *out_count);

uint32_t yp_beacon_index_count(void);

/**
 * Retrieve the stored 512-bit hash for a beacon node_id.
 * Returns 0 on success, -1 if beacon index is empty or node not found.
 */
int32_t yp_beacon_index_get_hash(uint32_t node_id, uint8_t *out_hash);

int32_t yp_sah_eigenvector_to_hash(const float *vec_ptr,
                                   uintptr_t vec_len,
                                   const float *rot_ptr,
                                   uintptr_t rot_len,
                                   uint8_t *out_hash);

int32_t yp_sah_batch_eigenvector_to_hash(const float *vecs_ptr,
                                         uintptr_t count,
                                         uintptr_t vec_dim,
                                         const float *rot_ptr,
                                         uintptr_t rot_len,
                                         uint8_t *out_hashes);

int32_t yp_beacon_index_save(const uint8_t *path_ptr, uintptr_t path_len);

int32_t yp_beacon_index_load(const uint8_t *path_ptr, uintptr_t path_len);

char *yp_health_snapshot(void);

void yp_free_health_snapshot(char *ptr);

int yp_congruence_bucket_gate(int _bucket_id, const char *_hash_prefix, size_t _len);

int yp_congruence_pap_agreement(const char *_pap1, size_t _len1, const char *_pap2, size_t _len2);

void *learned_router_new(uintptr_t _capacity);

void learned_router_drop(void *handle);

int learned_router_insert(void *handle, uint64_t id, const char *vec, uintptr_t vec_len);

char *learned_router_query(void *handle, const char *_vec, uintptr_t _vec_len, uintptr_t k);

void *self_tuner_new(double threshold_us);

void self_tuner_drop(void *handle);

int self_tuner_submit_observation(void *handle, double metric, double cost);

char *self_tuner_propose(void *handle);

void *drift_detector_new(uintptr_t window_size);

void drift_detector_drop(void *handle);

int drift_detector_record(void *handle, const char *vec, uintptr_t vec_len);

char *drift_detector_status(void *handle);

void *result_cache_new(uintptr_t _capacity);

void result_cache_drop(void *handle);

int result_cache_insert(void *handle,
                        const char *key,
                        uintptr_t key_len,
                        const char *value,
                        uintptr_t value_len);

char *result_cache_get(void *handle, const char *key, uintptr_t key_len);

void result_cache_free_value(char *ptr);

void *engine_feeder_new(uintptr_t capacity);

void engine_feeder_drop(void *handle);

int engine_feeder_submit(void *handle, const char *vec, uintptr_t vec_len, uint64_t id);

void *spectral_coords_build(const char *data, uintptr_t n, uintptr_t dim);

void spectral_coords_drop(void *handle);

char *spectral_coords_query(void *handle, const char *qdata, uintptr_t q_len, uintptr_t k);

void *spectral_stage_build(const char *data, uintptr_t n, uintptr_t dim);

void spectral_stage_drop(void *handle);

char *spectral_stage_query(void *handle, const char *qdata, uintptr_t q_len, uintptr_t k);

void *query_build(const char *data, uintptr_t n, uintptr_t dim);

void query_drop(void *handle);

char *query_search(void *handle, const char *qdata, uintptr_t q_len, uintptr_t k);

void *yp_tensor_spectral_512_new(void);

int yp_tensor_spectral_512_build(void *_handle,
                                 const uint8_t *hashes,
                                 const uint64_t *ids,
                                 size_t n);

size_t yp_tensor_spectral_512_query(void *_handle,
                                    const uint8_t *query_hash,
                                    size_t top_k,
                                    uint64_t *out_ids,
                                    float *out_scores);

void yp_tensor_spectral_512_free(void *_handle);

void *yp_trinity_init(void);

char *yp_trinity_wallet_status(void);

int yp_trinity_is_canonicalized(const char *pattern_json);

int yp_trinity_record_query(const char *query_json);

int yp_trinity_inject_conjecture(const char *json_ptr);

char *yp_trinity_conjecture_report(void);

uint64_t yp_trinity_canonicalized_count(void);

uint64_t yp_trinity_provenance_chain_len(void);

void yp_trinity_free_string(char *s);

int yp_trinity_predict_bucket(uint64_t query_id);

void yp_trinity_record_result(uint64_t query_id, int predicted, int actual);

/**
 * Export Trinity predictor trace as JSON string for CGT rerank.
 * Caller must free the returned pointer with yp_trinity_free_string.
 */
char *yp_trinity_predictor_trace(uint64_t query_id);

void *yp_tuner_new(double threshold_us);

void yp_tuner_free(void *ptr);

int8_t *yp_tuner_submit_observation(void *ptr, const int8_t *json);

int8_t *yp_tuner_propose(void *ptr);

int8_t *yp_tuner_submit_evaluation(void *ptr, const int8_t *json);

void yp_tuner_free_string(int8_t *ptr);

/**
 * Initialise (or reset) the global flat array singleton.
 */
int yp_flat_init(void);

/**
 * Build the flat array from a memory-mapped file of fixed-size records.
 * Each record is 8-byte LE id + 32-byte hash.
 */
int yp_flat_build_from_file(const char *path, unsigned int n);

/**
 * Query a single cell id. Returns a hex-encoded hash or null if not found / not initialized.
 */
char *yp_flat_query(uint64_t cell_id);

/**
 * Query a batch of cell ids. Returns a JSON array of hex strings / nulls.
 */
char *yp_flat_query_batch(const uint64_t *cell_ids, unsigned int count);

/**
 * Return JSON stats: hits, misses, avg_time_ns, batch_count, total_papers.
 */
char *yp_flat_stats(void);

/**
 * Return JSON health report.
 */
char *yp_flat_health(void);

/**
 * Persist the current flat array to disk atomically.
 */
int yp_flat_persist(const char *path);

/**
 * Free a string returned by this FFI module.
 */
void yp_flat_free_string(char *s);

/**
 * Progressive loader: attempt to load up to `max_docs` documents from a binary
 * HNSW index file. The loaded index is stored in a global slot and can be
 * queried with `yp_index_doc_count(NULL)`. Returns the number of documents
 * actually loaded (capped by `max_docs`, 0 on error).
 */
uint64_t yp_load_index_chunk(const char *path, uint64_t max_docs);

/**
 * Return the document count for an opaque index handle.
 * Pass NULL to query the currently-loaded HNSW chunk (loaded by
 * `yp_load_index_chunk`). Non-null handles are not yet supported.
 */
uint64_t yp_index_doc_count(void *handle);

/**
 * Search the currently-loaded HNSW chunk.
 * * `query_hash` — pointer to 64 bytes (512-bit query hash).
 * * `hash_len` — length of the query hash (must be 64).
 * * `k` — number of results requested.
 * * `out_ids` — caller-allocated buffer for record IDs (`u64`).
 * * `out_dists` — caller-allocated buffer for Hamming distances (`u32`).
 * * `out_cap` — capacity of both output buffers.
 * Returns the number of results written (at most `k` and `out_cap`).
 */
uintptr_t yp_hnsw_search(const uint8_t *query_hash,
                         uintptr_t hash_len,
                         uintptr_t k,
                         uint64_t *out_ids,
                         uint32_t *out_dists,
                         uintptr_t out_cap);

/**
 * Initialise (or reset) the global ISM singleton.
 */
int yp_ism_init(void);

/**
 * Build the ISM from parallel arrays of ids and 32-byte hashes.
 *
 * `ids` points to `count` little-endian u64 ids.
 * `hashes` points to `count * 32` bytes of hash data.
 */
int yp_ism_build_flat(const uint64_t *ids, const uint8_t *hashes, unsigned int count);

/**
 * Build the ISM from parallel arrays with the intelligent watchdog enabled.
 * Returns 0 on success, -3 if the watchdog killed the build.
 */
int yp_ism_build_with_watchdog_flat(const uint64_t *ids, const uint8_t *hashes, unsigned int count);

/**
 * Build the ISM from a memory-mapped file of fixed-size records.
 *
 * `path` is a null-terminated UTF-8 file path. The file must contain exactly
 * `n` records of `8 + hash_len` bytes: a little-endian u64 id followed by the
 * hash bytes. `sequential` selects single-threaded shard construction (set to
 * 1 for deterministic, low-memory builds) vs parallel shard construction.
 */
int yp_ism_build_from_file(const char *path, unsigned int n, unsigned int hash_len, int sequential);

/**
 * Build the ISM from a packed byte buffer.
 *
 * Layout: for each of `count` papers, 8 little-endian id bytes followed by
 * 32 hash bytes (40 bytes total per paper).
 */
int yp_ism_build(const uint8_t *paps, unsigned int count);

/**
 * Query the ISM by cell id. Returns a JSON array of matches; caller frees
 * the returned string with `yp_ism_free_string`.
 */
char *yp_ism_query(uint64_t cell_id);

/**
 * Single-shard query the ISM by cell id. Returns a JSON array of matches;
 * caller frees the returned string with `yp_ism_free_string`.
 */
char *yp_ism_query_single(uint64_t cell_id);

/**
 * Return JSON status: shard count, total papers, build time, learned params.
 */
char *yp_ism_status(void);

/**
 * Return the last watchdog advice if the build was killed, otherwise empty.
 */
char *yp_ism_watchdog_status(void);

/**
 * Free a string returned by this FFI module.
 */
void yp_ism_free_string(char *s);

int yp_temporal_record(int handle, int pid, const char *event_type, int timestamp);

char *yp_temporal_trending(int handle, int _n);

char *yp_temporal_history(int handle, int pid);

int yp_temporal_new(void);

int yp_energy_energize(int handle, int pid, int amount);

int yp_energy_decay(int handle, int pid, int amount);

int yp_energy_get(int handle, int pid);

int yp_energy_total(int handle);

int yp_energy_new(void);

char *yp_mesh_snapshot(int handle);

int yp_mesh_restore(int handle, const char *snapshot, uintptr_t len);

char *yp_mesh_delta(int handle, int other);

int yp_mesh_snapshot_new(void);

int yp_predictor_set_congruence_filter(int handle, int enable);

int yp_dynamic_mesh_new(int _dim, int _capacity);

int yp_dynamic_mesh_drop(int handle);

int yp_dynamic_mesh_insert(int handle, const char *vec, uintptr_t len, int id);

char *yp_dynamic_mesh_query(int handle, const char *_vec, uintptr_t _len, uintptr_t k);

int yp_shard_new(int _n_shards, int _dim, int _capacity);

int yp_shard_drop(int handle);

int yp_shard_insert(int handle, const char *vec, uintptr_t len, int id);

char *yp_shard_query(int handle, const char *_vec, uintptr_t _len, uintptr_t k);

int yp_cascade_new(int _depth, int _width);

int yp_cascade_drop(int handle);

int yp_cascade_insert(int handle, const char *vec, uintptr_t len, int id);

char *yp_cascade_query(int handle, const char *_vec, uintptr_t _len, uintptr_t k);

/**
 * Create a new 128-dim wave-field hologram.
 */
void *yp_wave_new(void);

/**
 * Inject a 128-bit paper into the wave field.
 * `bits` must point to 16 bytes (128 bits).
 */
int32_t yp_wave_inject(void *ptr, const uint8_t *bits, uintptr_t len);

/**
 * Query the wave field with a 128-bit pattern.
 * Returns the signed resonance score (clamped to non-negative).
 */
int32_t yp_wave_query(void *ptr, const uint8_t *bits, uintptr_t len);

/**
 * Free the hologram.
 */
void yp_wave_free(void *ptr);

/**
 * Return number of injected papers (count from wave amplitude stats).
 */
uintptr_t yp_wave_count(void *ptr);

/* ═══════════════════════════════════════════════════════════════
 * iOS 12-feature completion exports
 * ═══════════════════════════════════════════════════════════════ */

// Domain detection
typedef enum {
    YP_DOMAIN_GENERAL = 0,
    YP_DOMAIN_CS = 1,
    YP_DOMAIN_MEDICAL = 2,
    YP_DOMAIN_LEGAL = 3,
} YPDomainShard;

YPDomainShard yp_detect_domain(const char *query_text);
int yp_load_shard_index(YPDomainShard shard, const char *hnsw_path, const char *ism_path);

// SAH beacon short-circuit
unsigned int yp_sah_search(const char *query_text,
                           unsigned int *beacon_hits_out,
                           float *beacon_scores_out,
                           size_t max_beacons);

// Adaptive cascade prefix filter
typedef struct {
    unsigned int candidate_count;
    float recall_estimate;
} YPPrefixResult;

YPPrefixResult yp_cascade_prefix_search(const unsigned char *query_hash,
                                        unsigned int prefix_bits,
                                        float top_percentile,
                                        unsigned int *candidates_out,
                                        size_t candidates_cap);

// PQ/OPQ discovery tier (renamed to avoid collision with existing yp_pq_search)
unsigned int yp_pq_search_tiered(const float *query_vec,
                                 size_t dim,
                                 unsigned char tier,
                                 size_t top_k,
                                 unsigned int *ids_out,
                                 float *scores_out);
void yp_set_discovery_mode(bool enabled);
bool yp_get_discovery_mode(void);

// Thermal throttling
void yp_set_thermal_state(int state);
int yp_get_thermal_state(void);
int yp_thermal_throttle_ef(int default_ef);


// DirectIndex — Flat Array / YP Direct tier (O(1) exact-match lookup)
// Added 2026-09-21 for the three-tier cascade bench (watch/iPhone/Mac).
void *yp_direct_new(void);
int32_t yp_direct_load(void *handle, const char *path);
int32_t yp_direct_load_lookup(void *handle, const char *path);
int32_t yp_direct_query_lookup(void *handle, const uint8_t *hash, uint64_t *out_id);
int32_t yp_direct_query(void *handle, const uint8_t *hash, uint64_t *out_id);
int32_t yp_direct_insert(void *handle, uint64_t id, const uint8_t *hash);
uint64_t yp_direct_count(void *handle);
void yp_direct_free(void *handle);

/**
 * P8 on-device parity bench (added 2026-10-10; body mirrors yp_ann/flat_ruler_bench.rs).
 * pack_dir: folder with codes.bin/books.f32/mu.f32/queries.f32/gt.i32 (glove1183_b1 pack).
 * Returns recall@10 (nq*10 basis); -1.0 on failure. wall time written to out_wall_us.
 */
double yp_flat_pack_bench(const char *pack_dir, uintptr_t nq, uint64_t *out_wall_us);

/**
 * Crown engine FFI (Step 5, 2026-10-11; src/crown.rs, rung-4 spec Entry 796).
 * Opaque pack handle from a slim crown pack directory.
 */
void *crown_ffi_load(const char *dir);
double crown_ffi_guard_flat(const void *handle, uintptr_t nq);
double crown_ffi_bench(const void *handle, uintptr_t nq, uint64_t *out_wall_us);
int32_t crown_ffi_query_top10(const void *handle, const float *q, uint32_t *out);
void crown_ffi_free(void *handle);
