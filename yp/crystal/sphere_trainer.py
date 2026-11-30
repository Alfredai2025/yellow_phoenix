#!/usr/bin/env python3
"""
sphere_trainer.py
Training loop for Crystal Sphere query router using the frozen exam set.
"""

import os
import time
import random
from pathlib import Path
from typing import Dict, List, Optional, Any
import numpy as np

from yp.crystal.sphere_enterprise import AtomicState, AuditChain, KillSwitch
from yp.crystal.sphere_query_router import SphereQueryRouter


class SphereTrainer:
    def __init__(
        self,
        router: SphereQueryRouter,
        exam_embeddings_path: str = "data/exam_embeddings.npy",
        exam_pids_path: str = "data/exam_pids.npy",
        val_split: float = 0.1,
        batch_size: int = 32,
        max_steps: int = 10000,
        eval_every: int = 100,
        checkpoint_every: int = 500,
        checkpoint_path: str = "data/sphere_trainer_state.npz",
    ):
        self.router = router
        self.exam_embeddings_path = exam_embeddings_path
        self.exam_pids_path = exam_pids_path
        self.val_split = val_split
        self.batch_size = batch_size
        self.max_steps = max_steps
        self.eval_every = eval_every
        self.checkpoint_every = checkpoint_every
        self.checkpoint_path = checkpoint_path
        
        self._audit = AuditChain("data/sphere_trainer_audit.log")
        self._atomic = AtomicState()
        
        self.train_embeddings = None
        self.train_pids = None
        self.val_embeddings = None
        self.val_pids = None
        self._load_exam()
        
        self.step = 0
        self.best_val_reward = 0.0
        
    def _load_exam(self):
        if not os.path.exists(self.exam_embeddings_path):
            print(f"WARNING: Exam embeddings not found at {self.exam_embeddings_path}")
            self.train_embeddings = np.zeros((100, self.router.embed_dim), dtype=np.float32)
            self.train_pids = [f"pid_{i}" for i in range(100)]
            return
        
        embeddings = np.load(self.exam_embeddings_path).astype(np.float32)
        pids = np.load(self.exam_pids_path, allow_pickle=True)
        
        n = len(embeddings)
        n_val = int(n * self.val_split)
        indices = list(range(n))
        random.shuffle(indices)
        
        val_idx = indices[:n_val]
        train_idx = indices[n_val:]
        
        self.val_embeddings = embeddings[val_idx]
        self.val_pids = [str(p) for p in pids[val_idx]]
        self.train_embeddings = embeddings[train_idx]
        self.train_pids = [str(p) for p in pids[train_idx]]
        
        print(f"Loaded exam set: {len(self.train_embeddings)} train, {len(self.val_embeddings)} val")
    
    def _sample_batch(self):
        indices = random.sample(range(len(self.train_embeddings)), self.batch_size)
        return self.train_embeddings[indices], [self.train_pids[i] for i in indices]
    
    def evaluate(self, deterministic: bool = True) -> Dict[str, float]:
        if self.val_embeddings is None or len(self.val_embeddings) == 0:
            return {'val_r1': 0.0, 'val_count': 0}
        
        rewards = []
        for i in range(len(self.val_embeddings)):
            q = self.val_embeddings[i]
            gt = self.val_pids[i]
            result = self.router.route(q, gt, deterministic=deterministic)
            rewards.append(result['reward'])
        
        r1 = sum(rewards) / len(rewards) if rewards else 0.0
        return {
            'val_r1': r1,
            'val_count': len(rewards),
            'val_mean_reward': float(np.mean(rewards)),
        }
    
    def train(self):
        print(f"Starting Sphere training. Max steps: {self.max_steps}")
        
        for self.step in range(self.max_steps):
            if KillSwitch.check():
                print("Kill switch engaged. Stopping training.")
                break
            
            batch_emb, batch_pids = self._sample_batch()
            metrics = self.router.train_step(batch_emb, batch_pids)
            
            if self.step % 10 == 0:
                print(f"Step {self.step}: mean_reward={metrics['mean_reward']:.4f}, "
                      f"baseline={metrics['baseline']:.4f}, "
                      f"rotor_entropy={metrics['rotor_entropy']:.3f}")
            
            if self.step % self.eval_every == 0 and self.step > 0:
                eval_metrics = self.evaluate()
                print(f"  >> Validation R@1: {eval_metrics['val_r1']:.4f}")
                
                if eval_metrics['val_r1'] > self.best_val_reward:
                    self.best_val_reward = eval_metrics['val_r1']
                    self.router.save()
                    print(f"  >> New best! Saved checkpoint.")
                
                self._audit.append("trainer", "eval",
                                   {'step': self.step},
                                   eval_metrics)
            
            if self.step % self.checkpoint_every == 0 and self.step > 0:
                self._save_trainer_state()
        
        print(f"Training complete. Best val R@1: {self.best_val_reward:.4f}")
        self.router.save()
        self._save_trainer_state()
    
    def _save_trainer_state(self):
        self._atomic.save(self.checkpoint_path, {
            'step': np.array([self.step]),
            'best_val_reward': np.array([self.best_val_reward]),
        }, meta={'version': '2.0', 'module': 'sphere_trainer'})
    
    def load(self) -> bool:
        arrays, meta = self._atomic.load(self.checkpoint_path)
        if arrays is None:
            return False
        self.step = int(arrays['step'][0])
        self.best_val_reward = float(arrays['best_val_reward'][0])
        return True
