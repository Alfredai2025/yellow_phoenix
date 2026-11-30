#!/usr/bin/env python3
"""Phase 2 smoke tests for Crystal Sphere query router."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import tempfile
import os

from yp.crystal.sphere_query_router import SphereQueryRouter
from yp.crystal.sphere_trainer import SphereTrainer


def mock_search_fn(query, k=10):
    """Mock search that returns nearest neighbors from a fake index."""
    db = np.random.randn(100, len(query)).astype(np.float32)
    db[0] = query
    db[0] += np.random.randn(len(query)) * 0.01
    scores = -np.linalg.norm(db - query, axis=1)
    topk = np.argsort(scores)[-k:][::-1]
    return [(int(i), float(scores[i])) for i in topk]


def test_router_policy():
    router = SphereQueryRouter(embed_dim=64, search_fns={'binary_hnsw': mock_search_fn})
    q = np.random.randn(64).astype(np.float32)
    q = q / np.linalg.norm(q)
    
    rotor_probs, tier_probs = router.policy(q)
    assert rotor_probs.shape == (60,)
    assert tier_probs.shape == (4,)
    assert abs(rotor_probs.sum() - 1.0) < 1e-6
    assert abs(tier_probs.sum() - 1.0) < 1e-6
    print("test_router_policy PASSED")


def test_router_route():
    router = SphereQueryRouter(embed_dim=64, search_fns={'binary_hnsw': mock_search_fn})
    q = np.random.randn(64).astype(np.float32)
    q = q / np.linalg.norm(q)
    
    result = router.route(q, ground_truth_pid=0, k=10)
    assert 'results' in result
    assert 'rotor_idx' in result
    assert 'reward' in result
    print(f"  Reward: {result['reward']}")
    print("test_router_route PASSED")


def test_router_train():
    router = SphereQueryRouter(embed_dim=64, search_fns={'binary_hnsw': mock_search_fn}, lr=0.01)
    
    batch_size = 16
    embeddings = np.random.randn(batch_size, 64).astype(np.float32)
    embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
    pids = list(range(batch_size))
    
    pre_reward = 0.0
    for i in range(batch_size):
        r = router.route(embeddings[i], pids[i], deterministic=True)
        pre_reward += r['reward']
    pre_reward /= batch_size
    print(f"  Pre-train R@1: {pre_reward:.3f}")
    
    for _ in range(50):
        metrics = router.train_step(embeddings, pids)
    
    post_reward = 0.0
    for i in range(batch_size):
        r = router.route(embeddings[i], pids[i], deterministic=True)
        post_reward += r['reward']
    post_reward /= batch_size
    print(f"  Post-train R@1: {post_reward:.3f}")
    
    assert post_reward >= pre_reward
    print("test_router_train PASSED")


def test_trainer_integration():
    with tempfile.TemporaryDirectory() as td:
        n = 200
        emb = np.random.randn(n, 64).astype(np.float32)
        emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
        pids = np.arange(n)
        
        emb_path = os.path.join(td, "exam_embeddings.npy")
        pid_path = os.path.join(td, "exam_pids.npy")
        np.save(emb_path, emb)
        np.save(pid_path, pids)
        
        router = SphereQueryRouter(embed_dim=64, search_fns={'binary_hnsw': mock_search_fn})
        trainer = SphereTrainer(
            router=router,
            exam_embeddings_path=emb_path,
            exam_pids_path=pid_path,
            val_split=0.1,
            batch_size=8,
            max_steps=20,
            eval_every=10,
        )
        
        trainer.train()
        assert trainer.step == 19
        print("test_trainer_integration PASSED")


if __name__ == "__main__":
    test_router_policy()
    test_router_route()
    test_router_train()
    test_trainer_integration()
    print("\nAll Phase 2 smoke tests passed.")
