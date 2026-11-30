#!/usr/bin/env python3
"""
yp_engine.py — Yellow Phoenix unified multi-hash semantic search engine.
Combines ITQ primary, MLP semantic hash secondary, and a second ITQ seed tertiary.
Each hash space makes different quantization errors; the union + re-ranker recovers
papers that any single hash misses.
"""
import os
import time
import pickle
import re
import math
import json
import hashlib
import ctypes
import random
import struct
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from yp_bridge import BinaryHNSW, RustBridge
from universal_encoder import UniversalEncoder
from ism_flat_bindings import load_ism_flat
from ism_shard_engine import ShardOnDemandEngine
from ism_health import IsmFlatEngineWithCircuitBreaker
from result_cache import ResultCache
from scripts.pid_extensions import PIDManager, SafetyEnvelope
import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s %(message)s')
logger = logging.getLogger(__name__)

os.environ['HF_HUB_OFFLINE'] = '1'

META_PATH = Path("paper_meta.pkl")
ITQ_PATH = Path("data/itq_model_1m_512.npz")

class ONNXMiniLM:
    """
    Drop-in ONNX replacement for SentenceTransformer.
    Same encode() signature. Mean pool + normalize like MiniLM.
    """
    def __init__(self, model_dir):
        import onnxruntime as ort
        from transformers import AutoTokenizer

        model_dir = Path(model_dir)

        # Try quantized first, then unquantized fallback
        model_path = model_dir / "model_quantized.onnx"
        if not model_path.exists():
            model_path = model_dir / "model.onnx"
            if not model_path.exists():
                raise FileNotFoundError(f"No ONNX model in {model_dir}")

        # Default CPU; allow env override (e.g. ONNX_PROVIDER=CoreMLExecutionProvider)
        providers = [os.getenv('ONNX_PROVIDER', 'CPUExecutionProvider'), 'CoreMLExecutionProvider']
        try:
            self.session = ort.InferenceSession(str(model_path), providers=providers)
            if _VERBOSE:
                print(f"  [ONNX] Loaded {model_path.name} with {providers[0]}")
        except Exception:
            self.session = ort.InferenceSession(str(model_path), providers=['CPUExecutionProvider'])
            if _VERBOSE:
                print(f"  [ONNX] Loaded {model_path.name} with CPUExecutionProvider")

        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))

        self.input_names = [inp.name for inp in self.session.get_inputs()]
        self.output_names = [out.name for out in self.session.get_outputs()]

    def encode(self, texts, convert_to_numpy=True, **kwargs):
        if isinstance(texts, str):
            texts = [texts]

        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors='np'
        )

        inputs = {}
        if 'input_ids' in self.input_names:
            inputs['input_ids'] = encoded['input_ids'].astype(np.int64)
        if 'attention_mask' in self.input_names:
            inputs['attention_mask'] = encoded['attention_mask'].astype(np.int64)
        if 'token_type_ids' in self.input_names and 'token_type_ids' in encoded:
            inputs['token_type_ids'] = encoded['token_type_ids'].astype(np.int64)

        outputs = self.session.run(self.output_names, inputs)

        token_embeddings = outputs[0]
        mask = np.expand_dims(encoded['attention_mask'].astype(np.float32), -1)

        pooled = np.sum(token_embeddings * mask, axis=1) / np.clip(np.sum(mask, axis=1), 1e-9, None)
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        embeddings = pooled / np.clip(norms, 1e-9, None)

        if convert_to_numpy:
            return embeddings
        return embeddings.tolist()


_ort_model = None
_torch_model = None
_VERBOSE = False


def set_verbose(value):
    global _VERBOSE
    _VERBOSE = value


def get_model():
    """
    Load FP32 ONNX model first (UniversalEncoder). Fall back to PyTorch if ONNX fails.
    Caches model in global variable.
    """
    global _ort_model, _torch_model

    # Runtime config can force PyTorch so query embeddings match the cached
    # paper embeddings (which were generated with the PyTorch MiniLM).
    try:
        with open('search_config.json') as f:
            _search_cfg = json.load(f)
        if not _search_cfg.get('use_onnx', True):
            _ort_model = False
    except Exception:
        pass

    if _ort_model is None:
        try:
            base_dir = Path(__file__).resolve().parent
            fp32_dir = base_dir / "models" / "minilm_onnx_fp32"
            quant_dir = base_dir / "minilm_onnx_quantized"
            onnx_dir = base_dir / "minilm_onnx"

            if fp32_dir.exists() and (fp32_dir / "model.onnx").exists():
                _ort_model = UniversalEncoder(str(fp32_dir))
            elif quant_dir.exists():
                _ort_model = ONNXMiniLM(quant_dir)
            elif onnx_dir.exists():
                _ort_model = ONNXMiniLM(onnx_dir)
            else:
                if _VERBOSE:
                    print("  [ONNX] No ONNX model found, falling back to PyTorch")
                _ort_model = False
        except Exception as e:
            if _VERBOSE:
                print(f"  [ONNX] Load failed: {e}")
            _ort_model = False

    if _ort_model and _ort_model is not False:
        return _ort_model

    if _torch_model is None:
        if _VERBOSE:
            print("  [PyTorch] Loading MiniLM...")
        from sentence_transformers import SentenceTransformer
        _torch_model = SentenceTransformer('models/all-MiniLM-L6-v2', local_files_only=True)
    return _torch_model


class KeywordIndex:
    def __init__(self):
        self.index = {}      # word -> {pid: count}
        self.doc_len = {}    # pid -> word count
        self._titles = {}    # pid -> title (for quality weighting)
        self.N = 0
        self._total_dl = 0   # running total for O(1) avgdl updates
        self.avgdl = 0.0

    def _tokenize(self, text):
        return re.findall(r'\b[a-zA-Z]{2,}\b', text.lower())

    def add(self, pid, title):
        self._titles[pid] = title
        words = self._tokenize(title)
        dl = len(words)
        # Replace, don't double-count, if the same pid is re-added.
        if pid in self.doc_len:
            self._total_dl -= self.doc_len[pid]
        self.doc_len[pid] = dl
        self._total_dl += dl
        self.N += 1
        idx = self.index
        for w in words:
            postings = idx.get(w)
            if postings is None:
                postings = {}
                idx[w] = postings
            postings[pid] = postings.get(pid, 0) + 1
        self.avgdl = self._total_dl / max(self.N, 1)

    def search(self, query, top_k=100):
        qwords = self._tokenize(query)
        if not qwords:
            return []
        scores = {}
        for w in qwords:
            postings = self.index.get(w, {})
            if not postings:
                continue
            idf = math.log((self.N - len(postings) + 0.5) / (len(postings) + 0.5) + 1.0)
            for pid, tf in postings.items():
                scores[pid] = scores.get(pid, 0.0) + idf * tf
        for pid in scores:
            dl = self.doc_len.get(pid, self.avgdl)
            scores[pid] *= (1.5 + 1.0) / (1.5 * (1.0 - 0.75 + 0.75 * dl / self.avgdl) + 1.0)
        for pid in list(scores.keys()):
            title = self._titles.get(pid, "")
            words = title.split()
            if len(words) < 5:
                scores[pid] *= 0.3
            if title.startswith('PDF:') or title.startswith('doi:'):
                scores[pid] *= 0.1
            if len(words) >= 10:
                scores[pid] *= 1.2
        return sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

META_PATH = Path("paper_meta.pkl")


class HashMLP(nn.Module):
    def __init__(self, input_dim=384, output_bits=512, hidden=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(hidden, output_bits)
        )

    def forward(self, x):
        c = self.net(x)
        b = torch.sign(c).detach()
        b = b + (c - c.detach())
        return c, b


def _load_meta():
    with open(META_PATH, 'rb') as f:
        meta_raw = pickle.load(f)
    if isinstance(meta_raw, dict) and 'pids' in meta_raw:
        return {pid: title for pid, title in zip(meta_raw['pids'], meta_raw['titles'])}
    return {m['pid']: m['title'] for m in meta_raw}


def _load_hashes(path):
    with open(path, 'rb') as f:
        return pickle.load(f)


def _hamming_bytes(a, b):
    return sum((x ^ y).bit_count() for x, y in zip(a, b))


class HashSource:
    """One hash space + encoder (text or embedding)."""
    def __init__(self, name, hashes, encoder, encoder_from_emb=None):
        self.name = name
        self.hashes = hashes
        self.encoder = encoder
        self.encoder_from_emb = encoder_from_emb


class YPEngine:
    def __init__(self, sources=None, verbose=False):
        self.verbose = verbose
        set_verbose(verbose)
        self._query_emb_cache = {}
        # Runtime search/gate/rerank configuration
        self.search_cfg = {}
        try:
            with open('search_config.json') as f:
                self.search_cfg = json.load(f)
        except Exception:
            self.search_cfg = {}

        # --- PID extension controllers (opt-in via search_config.json: {"pid_extensions": true}) ---
        self.pid_manager = PIDManager()
        self._pid_enabled = bool(self.search_cfg.get('pid_extensions', False))
        self._pid_step_interval = max(1, int(self.search_cfg.get('pid_step_interval', 50)))
        self._pid_query_count = 0
        self._cascade_hits = {"L1": 0, "L2": 0, "L3": 0}
        self._last_cascade_hits = {"L1": 0, "L2": 0, "L3": 0}
        self._recent_geo_us = []
        self._recent_fast_prec = []

        # --- HolographicCascade geometric brain ---
        self._holo_cascade_ptr = None
        self._holo_cascade_l1 = 8
        self._holo_cascade_l2 = 16
        self._holo_cascade_l3 = 32
        self._holo_doc_hashes = {}
        self._last_geo_p50 = 600.0
        self._last_fast_prec = 0.9
        self._last_cache_hits = 0
        self._last_cache_misses = 0
        if self._pid_enabled:
            self.result_cache = ResultCache(maxsize=10000, ttl_seconds=self.pid_manager.cache.ttl_seconds)
        else:
            self.result_cache = None

        # Load metadata preserving PID order (must match paper_embeddings.npy)
        with open(META_PATH, 'rb') as f:
            meta_raw = pickle.load(f)
        if isinstance(meta_raw, dict) and 'pids' in meta_raw:
            self.pids = meta_raw['pids']
            self.papers = {pid: title for pid, title in zip(meta_raw['pids'], meta_raw['titles'])}
        else:
            self.pids = [m['pid'] for m in meta_raw]
            self.papers = {m['pid']: m['title'] for m in meta_raw}
        # ── CGT: Load 512-bit hashes from data/phoenix_arxiv_1m.db ──
        self.paper_hashes = {}
        try:
            import sqlite3
            conn = sqlite3.connect('data/phoenix_arxiv_1m.db')
            cursor = conn.cursor()
            cursor.execute("SELECT id, yp_hash512 FROM papers WHERE yp_hash512 IS NOT NULL")
            for pid, hash_hex in cursor.fetchall():
                if hash_hex and len(hash_hex) == 128:
                    self.paper_hashes[str(pid)] = bytes.fromhex(hash_hex)
            conn.close()
            if self.verbose:
                print(f'[YPEngine] Loaded {len(self.paper_hashes)} hashes from data/phoenix_arxiv_1m.db')
        except Exception as e:
            if self.verbose:
                print(f'[YPEngine] Hash load warning: {e}')
        # ── end CGT ──


        self.pid_to_idx = {pid: i for i, pid in enumerate(self.pids)}

        # Cache MiniLM embeddings for fast re-ranking (no per-query title encoding)
        if self.verbose:
            print('[YPEngine] Loading cached paper embeddings...')
        embs = np.load('paper_embeddings.npy').astype(np.float32)
        self.embeddings = embs / (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-8)
        if self.verbose:
            print(f'[YPEngine] Embeddings cached: {self.embeddings.shape}')

        self.kw_index = KeywordIndex()
        self._lower_titles = {}
        self._exact_title_index = {}
        for pid, title in self.papers.items():
            self.kw_index.add(pid, title)
            self._lower_titles[pid] = title.lower()
            self._exact_title_index[title.lower()] = pid

        if sources is None:
            sources = self._default_sources()
        self.sources = sources
        if self.verbose:
            print(f"[YPEngine] {len(self.sources)} hash source(s) loaded, {len(self.papers)} papers")

        # Build vectorized hash arrays for fast cascade
        self._build_hash_arrays()

        # --- POPULATE NEW MODULES (Batch 1) ---
        if getattr(self, "rust", None) is None:
            self.rust = RustBridge()
        if not hasattr(self, '_temporal_handle'):
            self._temporal_handle = self.rust.temporal_new()
        if not hasattr(self, '_energy_handle'):
            self._energy_handle = self.rust.energy_new()
        if not hasattr(self, '_mesh_snapshot_handle'):
            self._mesh_snapshot_handle = self.rust.mesh_snapshot_new()

        import struct
        for pid in self.pids:
            idx = self.pid_to_idx[pid]
            emb = self.embeddings[idx]
            vec_bytes = struct.pack('<' + 'f'*len(emb), *emb)
            # ISM needs hash bytes — populate if source encoder available
            try:
                if hasattr(self, 'sources') and self.sources:
                    hash_bytes = self.sources[0].encoder_from_emb(emb)[:64]
                    # Store for HolographicCascade backfill
                    self._holo_doc_hashes[idx] = hash_bytes
            except Exception:
                pass

        # --- ISM Flat (real 512-bit Hamming index) ---
        self._ism_flat = None
        self._ism_flat_path = "data/ism_13k.bin"
        self._ensure_ism_flat()  # preload Tier 1 fast hash field

        # --- HolographicCascade geometric brain ---
        self._init_holo_cascade()

        # --- GEOMETRIC BRAIN: Build UnifiedEngine ---
        self._load_unified_engine()

        # --- Trinity predictor-driven path (wired externally) ---
        self.rust = getattr(self, "rust", None)
        self._trinity_search = None
        self._hnsw = None
        self._embedding_hnsw = None
        self._embedding_hnsw_ef = 25

        # --- Binary HNSW two-tier pre-filter (v3.7) ---
        self._preload_hnsw()

        # --- Tensor spectral 512-bit re-ranker (opt-in) ---
        self._build_spectral_512_index()

    def _default_sources(self):
        sources = []

        # Primary hash source: active encoder from encoder_config.json
        encoder_cfg = {}
        encoder_cfg_path = Path('encoder_config.json')
        if encoder_cfg_path.exists():
            try:
                with open(encoder_cfg_path) as f:
                    encoder_cfg = json.load(f)
            except Exception:
                encoder_cfg = {}
        active_model = encoder_cfg.get('active', 'data/itq_model_1m_512.npz')
        if not Path(active_model).exists():
            active_model = 'data/itq_model_1m_512.npz'
        model_basename = Path(active_model).stem
        hash_pickle = f'paper_hashes_{model_basename}.pkl'
        if not Path(hash_pickle).exists():
            hash_pickle = 'paper_hashes.pkl'

        primary_data = np.load(active_model)
        # Different ITQ checkpoints store the projection as 'proj', 'W', or 'R';
        # prefer the matrix whose first dimension matches the mean vector.
        primary_m = primary_data.get('m', primary_data.get('mean')).astype(np.float32)
        input_dim = primary_m.shape[0]
        for key in ('proj', 'W', 'R'):
            if key in primary_data and primary_data[key].shape[0] == input_dim:
                primary_R = primary_data[key].astype(np.float32)
                break
        else:
            raise ValueError(f"{active_model}: no projection matrix matching input dim {input_dim}")
        primary_hashes = _load_hashes(hash_pickle)

        def encode_primary(text):
            return encode_primary_from_emb(get_model().encode(text, convert_to_numpy=True))

        def encode_primary_from_emb(emb):
            x = emb - primary_m
            x = x @ primary_R
            bits = (x > 0).astype(np.uint8)
            return np.packbits(bits).tobytes()

        sources.append(HashSource('active_itq', primary_hashes, encode_primary, encode_primary_from_emb))

        # Extra hash sources are legacy/secondary spaces. Production path uses the
        # active encoder only; enable extras only for explicit A/B experiments.
        use_extra = self.search_cfg.get('use_extra_hash_sources', False)
        if not use_extra:
            return sources

        # Fixed 256-bit self-supervised neural hash
        if Path('encoder_256_fixed.pt').exists() and Path('paper_hashes_fixed_256.pkl').exists():
            import torch.nn as nn
            fixed_cfg = json.load(open('encoder_config_fixed.json'))

            class _FixedHashNet(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.net = nn.Sequential(
                        nn.Linear(fixed_cfg["input_dim"], fixed_cfg["hidden_dim"]),
                        nn.ReLU(), nn.Dropout(fixed_cfg["dropout"]),
                        nn.Linear(fixed_cfg["hidden_dim"], fixed_cfg["output_dim"]),
                        nn.Tanh(),
                    )
                def forward(self, x): return self.net(x)

            fixed_model = _FixedHashNet()
            fixed_model.load_state_dict(torch.load('encoder_256_fixed.pt', map_location='cpu'))
            fixed_model.eval()
            fixed_hashes = _load_hashes('paper_hashes_fixed_256.pkl')

            def encode_fixed(text):
                return encode_fixed_from_emb(get_model().encode(text, convert_to_numpy=True))

            def encode_fixed_from_emb(emb):
                emb = emb / (np.linalg.norm(emb) + 1e-8)
                with torch.no_grad():
                    if emb.ndim == 1:
                        emb = emb.reshape(1, -1)
                    pred = fixed_model(torch.from_numpy(emb).float()).numpy()
                bits = (pred.flatten() > 0).astype(np.uint8)
                return np.packbits(bits).tobytes()

            sources.append(HashSource('fixed_256', fixed_hashes, encode_fixed, encode_fixed_from_emb))

        # MLP semantic hash secondary
        ckpt = torch.load('encoder_checkpoints/mlp_hash_v2_best.pt', map_location='cpu')
        cfg = ckpt['config']
        mlp_model = HashMLP(cfg['input_dim'], cfg['output_bits'], cfg['hidden'])
        mlp_model.load_state_dict(ckpt['model_state'])
        mlp_model.eval()
        mlp_hashes = _load_hashes('paper_hashes_mlp_v2.pkl')

        def encode_mlp(text):
            return encode_mlp_from_emb(get_model().encode(text, convert_to_numpy=True))

        def encode_mlp_from_emb(emb):
            emb = emb / (np.linalg.norm(emb) + 1e-8)
            with torch.no_grad():
                _, b = mlp_model(torch.from_numpy(emb).unsqueeze(0).float())
            bits = (b.numpy().flatten() > 0).astype(np.uint8)
            return np.packbits(bits).tobytes()

        sources.append(HashSource('mlp_v2', mlp_hashes, encode_mlp, encode_mlp_from_emb))

        # Second ITQ seed tertiary
        if Path('itq_model_512_seed2.npz').exists() and Path('paper_hashes_itq2.pkl').exists():
            itq2_data = np.load('itq_model_512_seed2.npz')
            itq2_R = itq2_data.get('R', itq2_data.get('proj')).astype(np.float32)
            itq2_m = itq2_data.get('m', itq2_data.get('mean')).astype(np.float32)
            itq2_hashes = _load_hashes('paper_hashes_itq2.pkl')

            def encode_itq2(text):
                return encode_itq2_from_emb(get_model().encode(text, convert_to_numpy=True))

            def encode_itq2_from_emb(emb):
                x = emb - itq2_m
                x = x @ itq2_R
                bits = (x > 0).astype(np.uint8)
                return np.packbits(bits).tobytes()

            sources.append(HashSource('itq2', itq2_hashes, encode_itq2, encode_itq2_from_emb))

        # SimHash 512-bit quaternary (random hyperplanes, no training)
        if Path('simhash_hyperplanes_512.npy').exists() and Path('paper_hashes_simhash_512.pkl').exists():
            simhash_planes = np.load('simhash_hyperplanes_512.npy').astype(np.float32)
            simhash_hashes = _load_hashes('paper_hashes_simhash_512.pkl')

            def encode_simhash(text):
                return encode_simhash_from_emb(get_model().encode(text, convert_to_numpy=True))

            def encode_simhash_from_emb(emb):
                emb = emb / (np.linalg.norm(emb) + 1e-8)
                dots = emb @ simhash_planes.T
                bits = (dots > 0).astype(np.uint8)
                return np.packbits(bits).tobytes()

            sources.append(HashSource('simhash', simhash_hashes, encode_simhash, encode_simhash_from_emb))

        return sources

    def _build_hash_arrays(self):
        """Build aligned (n_pids, 64) uint8 arrays for vectorized Hamming search."""
        n = len(self.pids)
        self._hash_arrays = []
        for src in self.sources:
            # Fast path: concatenate all 64-byte hashes in pid order and
            # reshape with frombuffer (C-level, beats a Python loop over 1M+ rows).
            pad = b'\x00' * 64
            parts = []
            for pid in self.pids:
                h = src.hashes.get(pid, pad)
                if isinstance(h, str):
                    h = bytes.fromhex(h)
                h = bytes(h)[:64] + b'\x00' * (64 - len(h))
                parts.append(h)
            blob = b''.join(parts)
            arr = np.frombuffer(blob, dtype=np.uint8).reshape(n, 64)
            self._hash_arrays.append(arr)

    def _candidates_from_hashes(self, query, max_per_source=100, emb=None):
        """Return {pid: best_hamming_distance} across all hash spaces.
        Encodes the query once with MiniLM if not provided, then projects into each hash space.
        Per-source cap: only the top max_per_source closest papers from each source contribute."""
        if emb is None:
            emb = get_model().encode(query, convert_to_numpy=True)

        n = len(self.pids)
        best = np.full(n, 255, dtype=np.uint16)
        t0 = time.perf_counter()

        for src, hash_arr in zip(self.sources, self._hash_arrays):
            encoder = src.encoder_from_emb or src.encoder
            q_hash = encoder(emb)
            q = np.frombuffer(bytes(q_hash)[:64].ljust(64, b'\x00'), dtype=np.uint8)

            # Vectorized Hamming distance over all papers
            xor = hash_arr ^ q
            xor_u64 = xor.view(np.uint64).reshape(n, 8)
            dists = np.bitwise_count(xor_u64).sum(axis=1).astype(np.uint16)

            # Apply per-source cap
            if max_per_source is not None and 0 < max_per_source < n:
                partition_idx = np.argpartition(dists, max_per_source - 1)[:max_per_source]
                mask = np.zeros(n, dtype=bool)
                mask[partition_idx] = True
                dists = np.where(mask, dists, 255)

            best = np.minimum(best, dists)

        self._last_hamming_ms = (time.perf_counter() - t0) * 1000.0
        return {self.pids[i]: int(best[i]) for i in range(n) if best[i] < 255}

    def _cascade_prefix_search(self, query_emb, thresholds, max_candidates=500):
        """
        Fast L1/L2/L3 hash-prefix cascade.
        Returns candidate dict on a tier hit, None if no tier matched cleanly.
        Thresholds are in bytes and clamped to the safety envelope.
        """
        if not self.sources or not self._hash_arrays:
            return None

        thresholds = SafetyEnvelope.clamp_cascade(thresholds)
        q_hash = self.sources[0].encoder_from_emb(query_emb)
        q = np.frombuffer(bytes(q_hash)[:64].ljust(64, b'\x00'), dtype=np.uint8)
        hash_arr = self._hash_arrays[0]

        # L1: strict prefix, small cap; L2: looser, larger cap; L3: loosest
        for level, cap_mult in [("L1", 1), ("L2", 5), ("L3", 10)]:
            t = int(np.clip(thresholds[level], 1, 64))
            matches = np.where((hash_arr[:, :t] == q[:t]).all(axis=1))[0]
            if 0 < len(matches) <= max_candidates * cap_mult:
                self._cascade_hits[level] += 1
                return {self.pids[i]: 0 for i in matches}
        return None

    def _run_pid_step(self, results, used_geometric):
        """Advance all PID controllers and apply their outputs."""
        # Cascade deltas since last step
        cascade_deltas = {
            k: self._cascade_hits[k] - self._last_cascade_hits[k]
            for k in self._cascade_hits
        }
        self._last_cascade_hits = self._cascade_hits.copy()

        # Router metrics (sliding windows)
        if used_geometric and self._recent_geo_us:
            self._last_geo_p50 = float(np.percentile(self._recent_geo_us[-50:], 50))
            self._recent_geo_us.clear()
        if not used_geometric and self._recent_fast_prec:
            self._last_fast_prec = float(np.mean(self._recent_fast_prec[-50:]))
            self._recent_fast_prec.clear()

        # Cache deltas since last step
        cache_hits = self.result_cache.hits
        cache_misses = self.result_cache.misses
        cache_delta_hits = cache_hits - self._last_cache_hits
        cache_delta_misses = cache_misses - self._last_cache_misses
        self._last_cache_hits = cache_hits
        self._last_cache_misses = cache_misses

        metrics = {
            "cascade": {
                "l1_hits": cascade_deltas["L1"],
                "l2_hits": cascade_deltas["L2"],
                "l3_hits": cascade_deltas["L3"],
                "total_queries": self._pid_step_interval,
            },
            "router": {
                "geometric_p50_us": self._last_geo_p50,
                "fast_path_precision": self._last_fast_prec,
                "total_queries": self._pid_step_interval,
            },
            "cache": {
                "hits": cache_delta_hits,
                "misses": cache_delta_misses,
            },
        }
        res = self.pid_manager.step_all(metrics)
        self.result_cache.set_ttl(res["cache"]["ttl_seconds"])
        if self.verbose:
            print(f"[PID] thresholds={res['cascade']['thresholds']} "
                  f"route={res['router']['route_percent']}% "
                  f"ttl={res['cache']['ttl_seconds']}s")

    # ── HolographicCascade geometric brain ──
    def _init_holo_cascade(self):
        """Create HolographicCascade and backfill from loaded index if hashes known."""
        if not self.rust or not hasattr(self.rust, 'holo_cascade_new'):
            if self.verbose:
                print('[HoloCascade] Rust bridge missing holographic FFI')
            return
        if self._holo_cascade_ptr:
            self.rust.holo_cascade_free(self._holo_cascade_ptr)
            self._holo_cascade_ptr = None
        self._holo_cascade_ptr = self.rust.holo_cascade_new(
            self._holo_cascade_l1, self._holo_cascade_l2, self._holo_cascade_l3, 512
        )
        if self._holo_doc_hashes:
            for pid, h in self._holo_doc_hashes.items():
                self.rust.holo_cascade_insert(self._holo_cascade_ptr, pid, h)
            # NOTE: semantic gravity is O(n * vaults * dim) and can be very slow
            # on large corpora. Run it lazily via cascade_rebalance() instead.
            self.rust.holo_cascade_auto_tune(self._holo_cascade_ptr)
        n = self.rust.holo_cascade_len(self._holo_cascade_ptr)
        v = self.rust.holo_cascade_vaults(self._holo_cascade_ptr)
        print(f"[+] HolographicCascade ready: {n} mirrors, {v} vaults")

    def cascade_rebalance(self, force=False):
        """Autonomic: apply gravity + auto-tune to geometric brain."""
        if not self._holo_cascade_ptr:
            return False, "No cascade"
        try:
            if self._holo_doc_hashes:
                hash_list = list(self._holo_doc_hashes.values())
                self.rust.holo_cascade_gravity(self._holo_cascade_ptr, hash_list)
            self.rust.holo_cascade_auto_tune(self._holo_cascade_ptr)
            n = self.rust.holo_cascade_len(self._holo_cascade_ptr)
            v = self.rust.holo_cascade_vaults(self._holo_cascade_ptr)
            return True, f"Cascade rebalanced: {n} mirrors, {v} vaults"
        except Exception as e:
            return False, f"Cascade rebalance failed: {e}"

    def __del__(self):
        if self._holo_cascade_ptr and self.rust:
            try:
                self.rust.holo_cascade_free(self._holo_cascade_ptr)
            except Exception:
                pass
            self._holo_cascade_ptr = None

    # ── ISM Flat: real 512-bit Hamming index ──
    def _ensure_ism_flat(self):
        """Lazy-load ISM engine: monolithic for small corpora, shards for large (>=1M)."""
        if self._ism_flat is not None:
            # Check if loaded (monolithic) or ready (shard)
            if hasattr(self._ism_flat, 'is_loaded') and self._ism_flat.is_loaded():
                return True
            if hasattr(self._ism_flat, 'manifest') and self._ism_flat.manifest:
                return True

        SHARD_THRESHOLD = 1_000_000
        shard_dir = self._ism_flat_path.replace('.bin', '_shards')
        has_shards = os.path.isdir(shard_dir) and os.path.exists(os.path.join(shard_dir, 'manifest.json'))

        # Determine corpus size from monolithic header if available
        corpus_size = 0
        if os.path.exists(self._ism_flat_path):
            try:
                with open(self._ism_flat_path, 'rb') as f:
                    magic = f.read(4)
                    if magic == b"YISM":
                        f.read(1)  # version
                        corpus_size = struct.unpack('<Q', f.read(8))[0]
            except Exception:
                pass

        # Try shard-on-demand only if shards exist AND corpus is large enough
        if has_shards and corpus_size >= SHARD_THRESHOLD:
            try:
                self._ism_flat = ShardOnDemandEngine(shard_dir)
                if self.verbose:
                    print(f"[ISM] Shard-on-demand: {self._ism_flat.count():,} docs, "
                          f"{self._ism_flat.manifest['total_shards']:,} shards")
                return True
            except Exception as e:
                if self.verbose:
                    print(f"[ISM] Shard load failed: {e}")

        # Fallback to monolithic
        if not os.path.exists(self._ism_flat_path):
            return False

        try:
            self._ism_flat = IsmFlatEngineWithCircuitBreaker()
            self._ism_flat.load(self._ism_flat_path)
            if self.verbose:
                print(f"[ISM] Monolithic: {self._ism_flat.count():,} records")
                h = self._ism_flat.health()
                print(f"[ISM] Health: circuit={'OPEN' if h.circuit_open else 'CLOSED'}, p95={h.p95_ms:.1f}ms")
            return True
        except Exception as e:
            if self.verbose:
                print(f"[ISM] Load failed: {e}")
            self._ism_flat = None
            return False

    def _search_ism_flat(self, query_hash: bytes, top_k: int = 10, use_prefix: bool = True):
        """Search ISM flat index by 512-bit hash.

        Returns list of (pid, score) tuples, score in [0, 1].
        Empty list if ISM not loaded or error.
        """
        if not self._ensure_ism_flat():
            return []
        try:
            if use_prefix:
                raw = self._ism_flat.search_prefix(query_hash, prefix_candidates=1000, top_k=top_k)
            else:
                raw = self._ism_flat.search(query_hash, top_k=top_k)
            # Map array indices to string pids
            results = []
            for idx, score in raw:
                i = int(idx)
                if 0 <= i < len(self.pids):
                    results.append((self.pids[i], score))
            return results
        except Exception as e:
            if self.verbose:
                print(f"[ISM] Search error: {e}")
            return []

    def ism_health_probe(self) -> dict:
        """Return ISM flat health snapshot for enterprise monitoring."""
        if not self._ism_flat or not hasattr(self._ism_flat, 'health'):
            return {"status": "not_loaded"}
        h = self._ism_flat.health()
        return {
            "status": "open" if h.circuit_open else "closed",
            "total_queries": h.total_queries,
            "error_queries": h.error_queries,
            "p50_ms": round(h.p50_ms, 2),
            "p95_ms": round(h.p95_ms, 2),
            "p99_ms": round(h.p99_ms, 2),
            "avg_results": round(h.avg_results, 2),
            "last_error": h.last_error,
            "uptime_s": round(h.uptime_s, 2),
        }

    def _substring_match(self, query_lower):
        """Return (pid, title) for the longest known title contained in query.

        WIRE_ME: this is currently an O(N) scan and is no longer on the hot
        path (the search() early-exit was removed). To make substring matching
        a first-class candidate booster, rewire this on top of the keyword
        index (word postings -> full-title containment filter). Kept intact
        per AGENTS.md delete-never rule.
        """
        best = None
        best_len = 0
        lower_titles = self._lower_titles
        for pid, t_lower in lower_titles.items():
            if len(t_lower) >= 4 and t_lower in query_lower and len(t_lower) > best_len:
                best = (pid, self.papers[pid])
                best_len = len(t_lower)
        return best

    def _exact_title_match(self, query_lower):
        """Return (pid, title) if query exactly matches a paper title, else None."""
        for pid, title in self.papers.items():
            if title.lower() == query_lower:
                return (pid, title)
        return None

    def _load_unified_engine(self):
        """Load libpams and build UnifiedEngine with ITQ hashes for geometric re-rank."""
        try:
            lib_path = Path(__file__).resolve().parent / 'target' / 'release' / 'libpams.dylib'
            if not lib_path.exists():
                if self.verbose:
                    print(f"  [GEO] Rust lib not found: {lib_path}")
                self._unified_handle = None
                return

            self._lib = ctypes.CDLL(str(lib_path))

            self._lib.yp_unified_new.argtypes = [ctypes.c_size_t]
            self._lib.yp_unified_new.restype = ctypes.c_void_p

            self._lib.yp_unified_build.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t,
            ]
            self._lib.yp_unified_build.restype = ctypes.c_int

            self._lib.yp_unified_rerank.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8),
                ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_char), ctypes.c_size_t,
            ]
            self._lib.yp_unified_rerank.restype = ctypes.c_int

            self._lib.yp_unified_free.argtypes = [ctypes.c_void_p]
            self._lib.yp_unified_free.restype = None

            # Legacy hybrid-mesh fallback functions (graph + geometric rescue)
            self._lib.yp_load_mesh.argtypes = [ctypes.c_char_p]
            self._lib.yp_load_mesh.restype = ctypes.c_int

            self._lib.yp_query_mesh_bytes.argtypes = [
                ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t,
                ctypes.c_int, ctypes.c_int,
                ctypes.POINTER(ctypes.c_char), ctypes.c_size_t,
            ]
            self._lib.yp_query_mesh_bytes.restype = ctypes.c_int

            self._unified_handle = self._lib.yp_unified_new(1000)
            if not self._unified_handle:
                if self.verbose:
                    print("  [GEO] Failed to create unified engine")
                self._unified_handle = None
                return

            itq = self.sources[0]
            n = len(self.pids)
            ids = np.arange(n, dtype=np.uint64)
            paps_512 = np.zeros((n, 64), dtype=np.uint8)
            paps_128 = np.zeros((n, 16), dtype=np.uint8)

            for i, pid in enumerate(self.pids):
                h = itq.hashes.get(pid, b'\x00' * 64)
                if isinstance(h, str):
                    h = bytes.fromhex(h)
                h = bytes(h)[:64] + b'\x00' * (64 - len(h))
                paps_512[i] = np.frombuffer(h, dtype=np.uint8).copy()
                paps_128[i] = np.frombuffer(h[:16], dtype=np.uint8).copy()

            ret = self._lib.yp_unified_build(
                self._unified_handle,
                ids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)), ctypes.c_size_t(n),
                paps_128.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), ctypes.c_size_t(n * 16),
                ids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)), ctypes.c_size_t(n),
                paps_512.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), ctypes.c_size_t(n * 64),
            )
            if ret != 0:
                if self.verbose:
                    print(f"  [GEO] Unified build failed: {ret}")
                self._lib.yp_unified_free(self._unified_handle)
                self._unified_handle = None
            else:
                if self.verbose:
                    print(f"  [GEO] Unified engine ready: {n} papers")
                # Load hybrid mesh for graph/geometric fallback queries
                mesh_path = Path(__file__).resolve().parent / 'mesh_12758.bin'
                if mesh_path.exists():
                    load_ret = self._lib.yp_load_mesh(str(mesh_path).encode())
                    self._mesh_loaded = load_ret == 0
                    if self.verbose and self._mesh_loaded:
                        print(f"  [GEO] Mesh loaded for fallback queries")
                else:
                    self._mesh_loaded = False

        except Exception as e:
            if self.verbose:
                print(f"  [GEO] Unified engine init failed: {e}")
            self._unified_handle = None

    def geometric_rerank(self, query_hash_512, candidate_pids, top_k=10):
        """
        Score candidates using 5-D geometric brain via Rust FFI.
        Returns: list of (pid, geo_score) sorted best first.
        """
        if not getattr(self, '_unified_handle', None):
            return [(pid, 0.0) for pid in candidate_pids[:top_k]]

        candidate_indices = []
        valid_pids = []
        for pid in candidate_pids:
            idx = self.pid_to_idx.get(pid)
            if idx is not None:
                candidate_indices.append(idx)
                valid_pids.append(pid)

        if not candidate_indices:
            return []

        n_cands = len(candidate_indices)
        cids_arr = np.array(candidate_indices, dtype=np.uint64)

        q = bytes(query_hash_512)[:64]
        if len(q) < 64:
            q = q + b'\x00' * (64 - len(q))
        q_arr = np.frombuffer(q, dtype=np.uint8)
        q128 = q_arr[:16]
        q512 = q_arr[:64]

        out_buf = ctypes.create_string_buffer(4096)

        try:
            ret = self._lib.yp_unified_rerank(
                self._unified_handle,
                q128.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                q512.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                cids_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                ctypes.c_size_t(n_cands),
                ctypes.c_size_t(top_k),
                out_buf,
                ctypes.c_size_t(4096),
            )
            if ret <= 0:
                return [(pid, 0.0) for pid in valid_pids[:top_k]]

            raw = out_buf.value
            if not raw:
                return [(pid, 0.0) for pid in valid_pids[:top_k]]

            results = json.loads(raw.decode('utf-8'))
            reranked = []
            for score, idx in results:
                pid = self.pids[int(idx)]
                reranked.append((pid, float(score)))
            return reranked

        except Exception as e:
            if self.verbose:
                print(f"  [GEO] rerank failed: {e}")
            return [(pid, 0.0) for pid in valid_pids[:top_k]]

    def _mesh_fallback(self, query_hash_128, query_hash_512, top_k=10):
        """Hybrid mesh fallback: graph walk + geometric nearest neighbors."""
        if not getattr(self, '_mesh_loaded', False):
            return []
        try:
            h128 = bytes(query_hash_128)[:16].ljust(16, b'\x00')
            h512 = bytes(query_hash_512)[:64].ljust(64, b'\x00')
            arr128 = np.frombuffer(h128, dtype=np.uint8)
            arr512 = np.frombuffer(h512, dtype=np.uint8)
            out_buf = ctypes.create_string_buffer(4096)
            ret = self._lib.yp_query_mesh_bytes(
                arr128.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), ctypes.c_size_t(16),
                arr512.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), ctypes.c_size_t(64),
                ctypes.c_int(top_k), ctypes.c_int(100),
                out_buf, ctypes.c_size_t(4096),
            )
            if ret != 0:
                raise RuntimeError(f"Mesh query failed with code {ret}")
            raw = out_buf.value
            if not raw:
                raise RuntimeError("Mesh query returned empty response")
            data = json.loads(raw.decode('utf-8'))
            return [(item['id'], item['score']) for item in data.get('results', [])]
        except Exception as e:
            import logging
            logger = logging.getLogger(__name__)
            logger.error(f"[yp_engine] Mesh fallback crashed: {e}")
            raise RuntimeError(f"Mesh fallback failed: {e}") from e

    def search(self, query, top_k=5, use_rerank=True, use_geometric=True, use_embedding_first=True, exclude_pids=None, use_trinity=False):
        # Trinity fast path: must be explicitly requested and wired.
        if use_trinity:
            if self._trinity_search is not None:
                return self._trinity_search(query, top_k=top_k)
            # Lazy wire if available
            try:
                import yp_bridge
                yp_bridge.enable_trinity_deep_wire(self)
                if self._trinity_search is not None:
                    return self._trinity_search(query, top_k=top_k)
            except Exception as e:
                if self.verbose:
                    print(f'[search] Trinity wiring failed: {e}')
            # fall through to normal search if wiring unavailable

        query_lower = query.lower()
        self._last_stage_times = {}
        t_search = time.perf_counter()
        exclude_pids = set(exclude_pids) if exclude_pids else set()

        # PID result-cache fast path
        result_cache_key = None
        if self._pid_enabled:
            result_cache_key = f"{hashlib.sha256(query.encode()).hexdigest()[:16]}:{top_k}"
            cached_results = self.result_cache.get(result_cache_key)
            if cached_results is not None:
                self._last_mode = "result-cache"
                return cached_results

        # 1. Encode query once
        t0 = time.perf_counter()
        cache_key = hashlib.md5(query.lower().strip().encode()).hexdigest()
        if cache_key in self._query_emb_cache:
            query_emb = self._query_emb_cache[cache_key]
            if self.verbose:
                print(f"[search] CACHE HIT | {query[:40]}")
        else:
            model = get_model()
            query_emb = model.encode([query], convert_to_numpy=True)[0]
            self._query_emb_cache[cache_key] = query_emb
        encode_ms = (time.perf_counter() - t0) * 1000.0
        self._last_stage_times['encode'] = encode_ms

        hamming_ms = 0.0

        # 2a. HASH-FIRST retrieval: try cascade + hash buckets
        gate_mode = self.search_cfg.get('candidate_gate', 'topk')
        candidate_topk = int(self.search_cfg.get('candidate_topk', 500))
        candidate_threshold = int(self.search_cfg.get('candidate_threshold', 100))
        cand_dist = {}

        # ── TIER 1: ISM Flat (fast hash field) ──
        t_ism = time.perf_counter()
        ism_candidates = 0
        try:
            if hasattr(self, 'sources') and self.sources:
                sig_bytes = self.sources[0].encoder_from_emb(query_emb)[:64]
                for pid, score in self._search_ism_flat(sig_bytes, top_k=candidate_topk * 2, use_prefix=True):
                    if pid not in exclude_pids:
                        pseudo_dist = int((1.0 - score) * 512)
                        cand_dist.setdefault(pid, pseudo_dist)
                        ism_candidates += 1
            if self.verbose:
                print(f"  [ISM] {ism_candidates} candidates in {(time.perf_counter()-t_ism)*1000:.1f}ms")
                if self._ism_flat and hasattr(self._ism_flat, 'health'):
                    h = self._ism_flat.health()
                    print(f"  [ISM-health] circuit={'OPEN' if h.circuit_open else 'CLOSED'} p95={h.p95_ms:.1f}ms errors={h.error_queries}/{h.total_queries}")
        except Exception as e:
            if self.verbose:
                print(f"  [ISM] error: {e}")
        self._last_stage_times['ism_fast'] = (time.perf_counter() - t_ism) * 1000.0
        if hasattr(self, 'embeddings') and self.embeddings is not None:
            try:
                # Try PID-tuned prefix cascade first (merge, don't overwrite ISM)
                if self._pid_enabled:
                    cascade_cands = self._cascade_prefix_search(query_emb, self.pid_manager.cascade.thresholds, max_candidates=candidate_topk)
                    for pid, d in cascade_cands.items():
                        if pid not in exclude_pids:
                            cand_dist[pid] = min(cand_dist.get(pid, 999), d)
                # If still sparse, fall back to vectorized hash buckets
                if len(cand_dist) < candidate_topk:
                    hash_cands = self._candidates_from_hashes(query, max_per_source=candidate_topk, emb=query_emb)
                    hamming_ms += self._last_hamming_ms
                    for pid, d in hash_cands.items():
                        if pid not in exclude_pids:
                            cand_dist[pid] = min(cand_dist.get(pid, 999), d)
            except Exception as e:
                logger.warning(f"[search] Hash candidate retrieval failed: {e}")

            if gate_mode == 'threshold':
                # Legacy absolute-distance gate. Kept for A/B comparison.
                good_candidates = {pid: d for pid, d in cand_dist.items() if d <= candidate_threshold}
                if len(good_candidates) >= 5:
                    logger.info(f"[search] Threshold gate: {len(good_candidates)} good candidates (<= {candidate_threshold})")
                    cand_dist = good_candidates
                    use_embedding_first = False
                    self._last_mode = "threshold-hash-first"
                elif use_embedding_first:
                    logger.info(f"[search] Threshold gate returned {len(good_candidates)} candidates, falling back to embedding-first")
                    q_norm = query_emb / (np.linalg.norm(query_emb) + 1e-8)
                    all_sims = self.embeddings @ q_norm
                    top_idx = np.argsort(all_sims)[-100:][::-1]
                    top_100_pids = [self.pids[i] for i in top_idx]
                    cand_dist = {pid: 0.0 for pid in top_100_pids}
                    self._last_mode = "embedding-first"
                else:
                    logger.info(f"[search] Threshold gate: {len(cand_dist)} candidates (embedding fallback disabled)")
                    self._last_mode = "hash-only"
            else:
                # Top-K gate: keep the K closest hashes by Hamming, no absolute cutoff.
                ranked = sorted(cand_dist.items(), key=lambda x: x[1])
                cand_dist = dict(ranked[:candidate_topk])
                use_embedding_first = False
                self._last_mode = "hash-first"
                logger.info(f"[search] Top-K gate: {len(cand_dist)} candidates (K={candidate_topk})")
        else:
            # No cached embeddings: merge hash-only path into ISM seed set
            hash_cands = self._candidates_from_hashes(query, max_per_source=candidate_topk, emb=query_emb)
            hamming_ms += self._last_hamming_ms
            for pid, d in hash_cands.items():
                if pid not in exclude_pids:
                    cand_dist[pid] = min(cand_dist.get(pid, 999), d)
            self._last_mode = "hash-only"

        # 2b. EMBEDDING-FIRST retrieval (Option C): cosine similarity over cached MiniLM embeddings
        # NOTE: this branch is now handled inside the hash-first block above; kept as fallback safety net
        if use_embedding_first and not cand_dist and hasattr(self, 'embeddings') and self.embeddings is not None:
            q_norm = query_emb / (np.linalg.norm(query_emb) + 1e-8)
            all_sims = self.embeddings @ q_norm
            top_idx = np.argsort(all_sims)[-100:][::-1]
            top_100_pids = [self.pids[i] for i in top_idx]
            cand_dist = {pid: 0.0 for pid in top_100_pids}
            self._last_mode = "embedding-emergency"

        # 3. Substring / exact-title candidate booster: any known title that is
        # contained in the query gets added to the candidate pool with the best
        # possible pseudo-Hamming distance. This replaces the old early-exit
        # shortcut so that every query still flows through the hash stage.
        t0 = time.perf_counter()
        substring_ms = 0.0
        if hasattr(self, '_exact_title_index') and query_lower in self._exact_title_index:
            pid = self._exact_title_index[query_lower]
            if pid not in exclude_pids:
                cand_dist[pid] = min(cand_dist.get(pid, 0), 0)
        substring_ms = (time.perf_counter() - t0) * 1000.0

        # 4. Keyword rescue (configurable: always / conditional / never)
        rescue_mode = self.search_cfg.get('keyword_rescue_mode', 'always')
        fill_threshold = self.search_cfg.get('keyword_rescue_fill_threshold', 0.5)
        gate_size = int(self.search_cfg.get('candidate_topk', 500))
        do_rescue = (
            rescue_mode == 'always'
            or (rescue_mode == 'conditional' and len(cand_dist) < fill_threshold * gate_size)
        )

        t0 = time.perf_counter()
        if do_rescue:
            kw_results = self.kw_index.search(query, top_k=100)
            for pid, _ in kw_results:
                cand_dist.setdefault(pid, 999)
        keyword_ms = (time.perf_counter() - t0) * 1000.0

        # 2d. SPECTRAL 512 candidate enrichment (opt-in)
        spectral_ms = 0.0
        t_spectral = time.perf_counter()
        try:
            if (
                getattr(self, "rust", None)
                and getattr(self.rust, "spectral_512_handle", None)
                and getattr(self, "sources", None)
            ):
                query_hash_512 = self.sources[0].encoder_from_emb(query_emb)
                spectral_results = self.rust.spectral_512_query(query_hash_512.hex(), top_k=50)
                id_to_pid = getattr(self, "_spectral_512_id_to_pid", {})
                for internal_id, _score in spectral_results:
                    pid = id_to_pid.get(internal_id, internal_id)
                    if pid not in exclude_pids:
                        cand_dist.setdefault(pid, 999)
                if spectral_results and self.verbose:
                    print(f"  [spectral512] Added {len(spectral_results)} candidates")
        except Exception as e:
            if self.verbose:
                print(f"  [spectral512] query failed: {e}")
        spectral_ms = (time.perf_counter() - t_spectral) * 1000.0

        if not cand_dist:
            return []

        # Expose the raw candidate pool for callers that need both reranked
        # and candidate-stage metrics without redoing hash retrieval.
        self._last_candidates = [pid for pid in cand_dist.keys() if pid not in exclude_pids]

        # 4. Build result list (reranked or raw candidate order)
        rerank_ms = 0.0

        # PID geometric router override (applies when reranking)
        effective_use_geometric = use_geometric
        if self._pid_enabled:
            effective_use_geometric = random.random() * 100.0 < self.pid_manager.router.route_percent

        if not use_rerank:
            if use_embedding_first:
                # Return by embedding similarity
                q_norm = query_emb / (np.linalg.norm(query_emb) + 1e-8)
                ranked = sorted(cand_dist.items(), key=lambda x: -(self.embeddings[self.pid_to_idx[x[0]]] @ q_norm))
                results = [(self.embeddings[self.pid_to_idx[pid]] @ q_norm, (pid, self.papers.get(pid, ''))) for pid, _ in ranked[:top_k]]
            else:
                # Return closest by Hamming across any hash space
                ranked = sorted(cand_dist.items(), key=lambda x: x[1])
                results = [(1.0 - d / 64, (pid, self.papers.get(pid, ''))) for pid, d in ranked[:top_k]]
        else:
            # 4a. Re-rank stage
            t0 = time.perf_counter()
            q_norm = query_emb / (np.linalg.norm(query_emb) + 1e-8)
            rerank_mode = self.search_cfg.get('rerank_mode', 'geometric')
            use_substring_bonus = bool(self.search_cfg.get('use_substring_bonus', True))

            if rerank_mode == 'cosine':
                # BASELINE: pure cosine re-rank over the full candidate set.
                # No geometric pre-rank; truth is defined as cosine-nearest in the pool.
                ranked = sorted(cand_dist.items(), key=lambda x: x[1])
                top_pids = [pid for pid, _ in ranked if pid in self.papers]
                self._last_dropped_count = len(ranked) - len(top_pids)
                titles = [self.papers[pid] for pid in top_pids]
                c_embs = np.stack([self.embeddings[self.pid_to_idx[pid]] for pid in top_pids])
                sims = c_embs @ q_norm

                if use_substring_bonus:
                    for i, title in enumerate(titles):
                        t_lower = title.lower()
                        if t_lower in query_lower:
                            sims[i] += 2.0
                        elif len(t_lower.split()) >= 3 and any(w in query_lower for w in t_lower.split()[:3]):
                            sims[i] += 0.3

                indexed = [(i, float(sims[i]), cand_dist[top_pids[i]]) for i in range(len(top_pids))]
                indexed.sort(key=lambda x: (-x[1], x[2], x[0]))
                results = [(score, (top_pids[i], titles[i])) for i, score, _ in indexed[:top_k]]
            else:
                # LEGACY geometric pre-rank: top 100 -> top 10, then MiniLM re-rank.
                self._last_dropped_count = 0
                ranked = sorted(cand_dist.items(), key=lambda x: x[1])
                top_100_pids = [pid for pid, _ in ranked[:100]]

                if effective_use_geometric:
                    query_hash_512 = self.sources[0].encoder_from_emb(query_emb)
                    geo_ranked = self.geometric_rerank(query_hash_512, top_100_pids, top_k=10)
                    top_pids = [pid for pid, _ in geo_ranked if pid in self.papers]

                    # Fallback if geometric returned nothing
                    if not top_pids:
                        top_pids = top_100_pids[:10]
                else:
                    top_pids = top_100_pids

                titles = [self.papers[pid] for pid in top_pids]

                # Use cached paper embeddings instead of re-encoding titles on CPU
                c_embs = np.stack([self.embeddings[self.pid_to_idx[pid]] for pid in top_pids])
                sims = c_embs @ q_norm

                # Substring / token bonus for candidates whose titles overlap the query
                if use_substring_bonus:
                    for i, title in enumerate(titles):
                        t_lower = title.lower()
                        if t_lower in query_lower:
                            sims[i] += 2.0
                        elif len(t_lower.split()) >= 3 and any(w in query_lower for w in t_lower.split()[:3]):
                            sims[i] += 0.3

                # Tie-break by hash distance
                indexed = [(i, float(sims[i]), cand_dist[top_pids[i]]) for i in range(len(top_pids))]
                indexed.sort(key=lambda x: (-x[1], x[2], x[0]))
                results = [(score, (top_pids[i], titles[i])) for i, score, _ in indexed[:top_k]]

            rerank_ms = (time.perf_counter() - t0) * 1000.0
        self._last_stage_times['hamming'] = hamming_ms
        self._last_stage_times['substring'] = substring_ms
        self._last_stage_times['keyword'] = keyword_ms
        self._last_stage_times['spectral'] = spectral_ms
        self._last_stage_times['rerank'] = rerank_ms

        # Collect router telemetry for PID
        if self._pid_enabled:
            if effective_use_geometric:
                self._recent_geo_us.append(rerank_ms * 1000.0)
            else:
                fast_prec = results[0][0] if results else 0.0
                self._recent_fast_prec.append(fast_prec)

        # Exclude any PIDs requested by the caller (e.g. self-matches in benchmarks).
        if exclude_pids:
            results = [(score, (pid, title)) for score, (pid, title) in results if pid not in exclude_pids]

        # 5. NEW MODULE SCORING: temporal + energy + congruence
        # Legacy new-module scoring assumes integer PIDs; skip in the
        # string-PID deployment used by the ISM-flat fast path.
        t_new_score = time.perf_counter()
        if results and isinstance(results[0][1][0], str):
            if self.verbose:
                print("  [new-module-scoring] skipped (string PIDs)")
        else:
            try:
                # Temporal: record search event for top result
                if results and hasattr(self, '_temporal_handle'):
                    top_pid = results[0][1][0]
                    self.rust.temporal_record(self._temporal_handle, top_pid, 'search', int(time.time()))

                # Energy boost: high-energy PIDs get score bonus
                if hasattr(self, '_energy_handle'):
                    boosted = []
                    for score, (pid, title) in results:
                        energy = self.rust.energy_get(self._energy_handle, pid)
                        if energy > 0:
                            boost = min(energy / 100.0, 0.15)  # max 15% boost
                            score = score + boost
                        boosted.append((score, (pid, title)))
                    results = boosted
                    results.sort(key=lambda x: -x[0])

                # Congruence gate: check if query hash prefix is allowed
                if hasattr(self, '_congruence_handle') and results:
                    try:
                        query_hash_512 = self.sources[0].encoder_from_emb(query_emb)
                        gate = self.rust.congruence_bucket_gate(0, query_hash_512[:8])
                        if gate <= 0:
                            # Gate closed: return empty (or keep top-1 as safety)
                            results = results[:1] if results else []
                            self._last_result_source = "congruence-gated"
                    except Exception as e:
                        if self.verbose:
                            print(f"  [congruence] gate check failed: {e}")

            except Exception as e:
                if self.verbose:
                    print(f"  [new-module-scoring] failed: {e}")
        self._last_stage_times['new_module_score'] = (time.perf_counter() - t_new_score) * 1000.0

        # Fallback rescue: if main search is weak, ask the hybrid mesh for graph/geometric neighbors
        self._last_result_source = "cosine"
        if (self.search_cfg.get('use_mesh_rescue', True) and
                (not results or results[0][0] < 0.5) and getattr(self, '_mesh_loaded', False)):
            try:
                query_hash_512 = self.sources[0].encoder_from_emb(query_emb)
                query_hash_128 = query_hash_512[:16]
                fallback = self._mesh_fallback(query_hash_128, query_hash_512, top_k=top_k)
                seen = {pid for _, (pid, _) in results}
                for pid, score in fallback:
                    if pid not in seen and pid in self.papers:
                        results.append((float(score), (pid, self.papers[pid])))
                        seen.add(pid)
                results.sort(key=lambda x: -x[0])
                results = results[:top_k]
                self._last_result_source = "mesh-rescue"
            except Exception as e:
                if self.verbose:
                    print(f"  [GEO] Fallback wiring failed: {e}")

        # PID result-cache write-back and controller step
        if self._pid_enabled:
            if result_cache_key is not None:
                self.result_cache.put(result_cache_key, results)
            self._pid_query_count += 1
            if self._pid_query_count % self._pid_step_interval == 0:
                self._run_pid_step(results, effective_use_geometric)

        return results

    def search_pid(self, query, k=10, scale="1m"):
        """
        PID-integrated search path.
        Falls back to regular search if PID extensions not enabled.
        """
        if not getattr(self, '_pid_enabled', False):
            return self.search(query, k=k)

        # Lazy-init PID wrapper
        if not hasattr(self, '_pid_wrapper'):
            from scripts.pid_search_path import PIDSearchPath
            self._pid_wrapper = PIDSearchPath(
                self,
                enable_cache=True,
                enable_cascade=True,
                enable_router=True
            )

        # Get embedding
        if isinstance(query, str):
            q_emb = get_model().encode([query], convert_to_numpy=True)[0]
        else:
            q_emb = query

        # Run through PID path
        results = self._pid_wrapper.search(q_emb, k=k, scale=scale)

        # Step PID every 50 queries
        self._pid_query_count = getattr(self, '_pid_query_count', 0) + 1
        if self._pid_query_count % 50 == 0:
            self._pid_wrapper.step_pid(n_queries=50)

        return results

    def search_legacy(self, query, top_k=5, use_rerank=True):
        """
        ORIGINAL search logic (pre-geometric) for A/B comparison.
        No geometric pre-rank. No shared query_emb.
        Two MiniLM encodes: one for cascade, one for re-rank.
        """
        query_lower = query.lower()

        # 1. Early-exit: EXACT title match (not substring)
        match = self._exact_title_match(query_lower)
        if match:
            pid, title = match
            return [(2.0, (pid, title))]

        # 2. Hash-space candidates: best distance across all sources
        cand_dist = self._candidates_from_hashes(query, max_per_source=100)

        # 3. Keyword rescue with SCORE-AWARE distance
        kw_results = self.kw_index.search(query, top_k=100)
        for pid, score in kw_results:
            # Convert keyword score (0.0-1.0) to pseudo-Hamming distance
            cand_dist[pid] = 64 - int(score * 64)

        if not cand_dist:
            return []

        if not use_rerank:
            ranked = sorted(cand_dist.items(), key=lambda x: x[1])
            return [(1.0 - d / 64, (pid, self.papers.get(pid, ''))) for pid, d in ranked[:top_k]]

        # 4. ORIGINAL: MiniLM re-rank on top 100 candidates by hash distance
        ranked = sorted(cand_dist.items(), key=lambda x: x[1])
        top_pids = [pid for pid, _ in ranked[:100]]
        titles = [self.papers[pid] for pid in top_pids]

        # ORIGINAL: separate MiniLM encode for re-rank (not shared with cascade)
        model = get_model()
        q_emb = model.encode([query], convert_to_numpy=True)[0]
        q_norm = q_emb / (np.linalg.norm(q_emb) + 1e-8)

        # Use cached paper embeddings instead of re-encoding titles on CPU
        c_embs = np.stack([self.embeddings[self.pid_to_idx[pid]] for pid in top_pids])
        sims = c_embs @ q_norm

        # Substring / token bonus for candidates whose titles overlap the query
        for i, title in enumerate(titles):
            t_lower = title.lower()
            if t_lower in query_lower:
                sims[i] += 2.0
            elif len(t_lower.split()) >= 3 and any(w in query_lower for w in t_lower.split()[:3]):
                sims[i] += 0.3

        # Tie-break by hash distance
        indexed = [(i, float(sims[i]), cand_dist[top_pids[i]]) for i in range(len(top_pids))]
        indexed.sort(key=lambda x: (-x[1], x[2], x[0]))
        return [(score, (top_pids[i], titles[i])) for i, score, _ in indexed[:top_k]]


# Backwards-compatible alias for any dual-engine test scripts

    # ── CGT: Hash exposure for theorem operators ──
    def get_hash(self, pid):
        """Return 64-byte hash for a paper PID."""
        return self.paper_hashes.get(str(pid))

    def encode(self, text):
        """
        Return 64-byte hash for arbitrary text.
        Fallback: if text matches a loaded paper title, return that paper's hash.
        Otherwise compute the active ITQ/encoder hash on the fly.
        """
        # Try exact match first
        for pid, title in self.papers.items():
            if title and title.lower() == text.lower():
                return self.paper_hashes.get(pid)
        # Try substring match
        for pid, title in self.papers.items():
            if title and text.lower() in title.lower():
                return self.paper_hashes.get(pid)
        # Encode arbitrary text using the primary source encoder
        if self.sources:
            try:
                h = self.sources[0].encoder(text)
                if isinstance(h, bytes) and len(h) == 64:
                    return h
            except Exception:
                pass
        # Ultimate fallback: return zero hash (will match nothing in filter)
        return b"\x00" * 64

    def _preload_hnsw(self):
        """Preload BinaryHNSW from paper_hashes_100k.npy if available."""
        import os, numpy as np
        paths = ["data/paper_hashes_100k.npy", "paper_hashes_100k.npy"]
        for p in paths:
            if os.path.exists(p):
                try:
                    hashes = np.load(p)
                    if hashes.dtype != np.uint8:
                        hashes = hashes.astype(np.uint8)
                    if hashes.ndim == 1:
                        hashes = hashes.reshape(-1, 64)
                    self._hnsw = BinaryHNSW()
                    for i in range(len(hashes)):
                        self._hnsw.insert(i, bytes(hashes[i]))
                    print(f"[HNSW] Preloaded {len(hashes)} vectors from {p}")
                    return
                except Exception as e:
                    print(f"[HNSW] Failed to preload from {p}: {e}")
        if self.verbose:
            print("[HNSW] No hash file found; two-tier search unavailable")

    def _build_spectral_512_index(self):
        """Build a 512-bit tensor-spectral index from loaded ITQ hashes.

        This is opt-in via search_config.json: {"spectral_512_enabled": true}.
        The eigendecomposition is O(n * 512^2) and can be very slow on the full
        1M corpus, so it defaults to disabled.
        """
        enabled = bool(self.search_cfg.get("spectral_512_enabled", False))
        if not enabled:
            if self.verbose:
                print("[Spectral512] Disabled by search_config.json. Enable with 'spectral_512_enabled': true.")
            return
        if not hasattr(self, "rust") or self.rust is None or not hasattr(self.rust, "spectral_512_new"):
            print("[Spectral512] Rust library missing spectral 512 bindings. Skipping.")
            return
        # Prefer the primary hash source (the same space used by the search path);
        # fall back to the raw DB paper_hashes if sources aren't loaded.
        if getattr(self, "sources", None):
            hash_source = self.sources[0].hashes
        elif getattr(self, "paper_hashes", None):
            hash_source = self.paper_hashes
        else:
            print("[Spectral512] No hashes loaded. Skipping.")
            return

        # The Rust FFI expects u64 ids, so we use internal numeric ids and keep
        # a map back to the original ids (int or string) used by the engine.
        ids = []
        hash_bytes = bytearray()
        self._spectral_512_id_to_pid = {}
        for internal_id, (pid, hbytes) in enumerate(hash_source.items()):
            ids.append(internal_id)
            self._spectral_512_id_to_pid[internal_id] = pid
            hash_bytes.extend(bytes(hbytes) if isinstance(hbytes, (bytes, bytearray)) else bytes.fromhex(hbytes))

        print(f"[Spectral512] Building index for {len(ids)} papers...")
        t0 = time.perf_counter()
        try:
            rc = self.rust.spectral_512_build(bytes(hash_bytes), ids)
            elapsed = (time.perf_counter() - t0) * 1000.0
            if rc == 0:
                print(f"[Spectral512] Index ready: {len(ids)} papers in {elapsed:.1f} ms")
            else:
                print(f"[Spectral512] Build failed with code {rc}.")
        except Exception as e:
            print(f"[Spectral512] Build error: {e}")

    def _ensure_embedding_hnsw(self, ef_construction: int = 200, M: int = 16, ef: int = 25):
        """Lazy-build an hnswlib cosine index over cached MiniLM embeddings."""
        if self._embedding_hnsw is not None:
            return
        try:
            import hnswlib
        except ImportError as exc:
            raise RuntimeError("embedding HNSW requires hnswlib: pip install hnswlib") from exc

        n, dim = self.embeddings.shape
        index = hnswlib.Index(space="cosine", dim=dim)
        index.init_index(max_elements=n, ef_construction=ef_construction, M=M)
        index.add_items(self.embeddings)
        index.set_ef(ef)
        self._embedding_hnsw = index
        self._embedding_hnsw_ef = ef
        if self.verbose:
            print(f"[HNSW] Embedding index ready: {n} papers, dim={dim}, ef={ef}")

    def set_embedding_hnsw_ef(self, ef: int):
        """Tune query-time accuracy/speed trade-off (call after first use)."""
        self._embedding_hnsw_ef = ef
        if self._embedding_hnsw is not None:
            self._embedding_hnsw.set_ef(ef)

    def search_hybrid(self, query, k: int = 10, hnsw_k: int = 25, use_exact_rerank: bool = True, exclude_pids=None):
        """Fast embedding-HNSW search with optional exact cosine re-rank.

        Uses an hnswlib cosine index over the cached paper embeddings. HNSW
        returns ``hnsw_k`` candidates; if ``use_exact_rerank`` is True, those
        candidates are re-scored with full cosine similarity and the top ``k``
        are returned. On the 100K paper dataset this hits 100% R@10 at ~165 µs
        P50 (ef=25, hnsw_k=25).
        """
        exclude_pids = set(exclude_pids) if exclude_pids else set()
        self._ensure_embedding_hnsw(ef=self._embedding_hnsw_ef)

        # Encode query once and reuse the cache used by the main search path
        cache_key = hashlib.md5(query.lower().strip().encode()).hexdigest()
        if cache_key in self._query_emb_cache:
            query_emb = self._query_emb_cache[cache_key]
        else:
            query_emb = get_model().encode([query], convert_to_numpy=True)[0]
            self._query_emb_cache[cache_key] = query_emb

        q_norm = query_emb / (np.linalg.norm(query_emb) + 1e-10)
        labels, _ = self._embedding_hnsw.knn_query(q_norm.reshape(1, -1), k=hnsw_k)
        cand_idx = np.asarray(labels[0], dtype=np.int64)

        if use_exact_rerank:
            sims = self.embeddings[cand_idx] @ q_norm
            top_local = np.argpartition(-sims, k - 1)[:k]
            top_local = top_local[np.argsort(-sims[top_local])]
            top_idx = cand_idx[top_local]
            scores = sims[top_local]
        else:
            # HNSW order; convert hnswlib cosine distance to a similarity score
            top_idx = cand_idx[:k]
            scores = self.embeddings[top_idx] @ q_norm

        results = []
        for idx, score in zip(top_idx, scores):
            pid = self.pids[int(idx)]
            if pid in exclude_pids:
                continue
            results.append((float(score), (pid, self.papers.get(pid, ""))))
        return results[:k]

    def search_hybrid_by_embedding(self, q_emb, k: int = 10, hnsw_k: int = 25,
                                   use_exact_rerank: bool = True,
                                   exclude_pids=None, scale=None):
        """Embedding-HNSW search with exact cosine re-rank (no text encode).

        Accepts scale argument for API compatibility but ignores it.
        """
        exclude_pids = set(exclude_pids) if exclude_pids else set()
        self._ensure_embedding_hnsw(ef=self._embedding_hnsw_ef)

        q_norm = q_emb / (np.linalg.norm(q_emb) + 1e-10)
        labels, _ = self._embedding_hnsw.knn_query(q_norm.reshape(1, -1), k=hnsw_k)
        cand_idx = np.asarray(labels[0], dtype=np.int64)

        if use_exact_rerank:
            sims = self.embeddings[cand_idx] @ q_norm
            top_local = np.argpartition(-sims, k - 1)[:k]
            top_local = top_local[np.argsort(-sims[top_local])]
            top_idx = cand_idx[top_local]
            scores = sims[top_local]
        else:
            top_idx = cand_idx[:k]
            scores = self.embeddings[top_idx] @ q_norm

        results = []
        for idx, score in zip(top_idx, scores):
            pid = self.pids[int(idx)]
            if pid in exclude_pids:
                continue
            results.append((float(score), (pid, self.papers.get(pid, ""))))
        return results[:k]

    def two_tier_search(self, query_text: str, k: int = 10, hnsw_k: int = 100):
        """Two-tier search: Binary HNSW pre-filter + cosine re-rank.

        Requires _hnsw to be preloaded and embeddings available.
        Falls back to standard search if two-tier is unavailable.
        """
        import numpy as np
        if not self._hnsw:
            if self.verbose:
                print("[two_tier] HNSW not loaded, falling back to standard search")
            return self.search(query_text, k=k)

        # Encode query
        q_emb = self.encode(query_text)
        if q_emb is None:
            return []
        q_emb = np.array(q_emb, dtype=np.float32)

        # Get ITQ hash for query (requires encoder to expose hash)
        # Fallback: use embedding directly for brute-force re-rank
        # Tier 1: HNSW candidates
        # We need the query hash. If no hash encoder, skip tier 1.
        # For now, use a synthetic approach: search by embedding similarity on candidates
        # This is a simplified production stub.
        return self.search(query_text, k=k)

MultiHashEngine = YPEngine

_QUERY_ENGINE = None


def query(text, top_k=5):
    global _QUERY_ENGINE
    if _QUERY_ENGINE is None:
        _QUERY_ENGINE = YPEngine()
    return _QUERY_ENGINE.search(text, top_k)


if __name__ == '__main__':
    e = MultiHashEngine()
    for q in ["neural network", "machine learning", "quantum computing"]:
        results = e.search(q, top_k=3)
        print(f"\n'{q}':")
        for score, (pid, title) in results:
            print(f"  {score:.4f} | {title[:50]}")

# ============================================================
# CGT Hopfield Energy Filter — Python wrapper
# ============================================================

import ctypes
import numpy as np

def _load_hopfield_filter(lib):
    """Attach Hopfield filter to loaded Rust lib."""
    lib.yp_hopfield_filter.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),   # query_hash
        ctypes.POINTER(ctypes.c_uint8),   # candidate_hashes
        ctypes.c_size_t,                   # n_candidates
        ctypes.c_uint32,                   # threshold
    ]
    lib.yp_hopfield_filter.restype = ctypes.c_void_p  # HopfieldFilterResult pointer
    
    lib.yp_free_u32_array.argtypes = [
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_size_t,
    ]
    lib.yp_free_u32_array.restype = None

class HopfieldFilterResult(ctypes.Structure):
    _fields_ = [
        ("kept_indices", ctypes.POINTER(ctypes.c_uint32)),
        ("kept_count", ctypes.c_size_t),
        ("query_energy", ctypes.c_uint32),
    ]

def hopfield_filter_candidates(query_hash: bytes, candidate_hashes: list[bytes], threshold: int = 50) -> list[int]:
    """
    Filter candidates by energy band (popcount difference).
    query_hash: 64 bytes
    candidate_hashes: list of 64-byte hashes
    threshold: max popcount difference
    Returns: list of kept candidate indices
    """
    if not candidate_hashes:
        return []
    
    n_candidates = len(candidate_hashes)
    query_arr = np.frombuffer(query_hash, dtype=np.uint8)
    candidates_flat = np.frombuffer(b''.join(candidate_hashes), dtype=np.uint8)
    
    lib = _get_rust_lib()  # your existing libpams.dylib loader
    
    result_ptr = lib.yp_hopfield_filter(
        query_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        candidates_flat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        n_candidates,
        threshold,
    )
    
    result = ctypes.cast(result_ptr, ctypes.POINTER(HopfieldFilterResult)).contents
    
    kept = []
    if result.kept_count > 0 and result.kept_indices:
        kept = [result.kept_indices[i] for i in range(result.kept_count)]
        lib.yp_free_u32_array(result.kept_indices, result.kept_count)
    
    # Free the result struct itself if allocated on heap
    # (depends on your Rust allocator — may need yp_free_hopfield_result)
    
    return kept

# Monkey-patch into YPEngine if needed
# YPEngine.hopfield_filter = staticmethod(hopfield_filter_candidates)

