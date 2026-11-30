#!/usr/bin/env python3
"""
Quick test: verify autopoiesis engine ingests droplets and reports health.
Run this before restarting the soak.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from yp_bridge import RustBridge
from yp_autonomic.autopoiesis_engine import wire_autopoiesis

print("=" * 60)
print("AUTOPOIESIS ENGINE TEST")
print("=" * 60)

bridge = RustBridge()
print(f"Bridge loaded: mesh handle = {getattr(bridge, 'mesh_512_handle', 'N/A')}")

engine = wire_autopoiesis(bridge)
print(f"Engine created: mesh count before = {engine.mesh_count()}")

# Ingest 5 droplets
print("\n[TEST] Ingesting 5 droplets...")
result = engine.ingest_from_file(max_droplets=5, batch_size=5)
print(f"Result: {result}")

print(f"\nMesh count after: {engine.mesh_count()}")

metrics = engine.get_health_metrics()
print(f"\nHealth metrics: {metrics}")

score = engine.compute_score()
print(f"Autopoiesis score: {score}")

# Test constitutional policy
print("\n[TEST] Applying policy: override=0, gear=2...")
engine.set_policy(0, 2)
print(f"Batch size: {engine.batch_size}")

print("\n[TEST] Applying policy: override=3, gear=9...")
engine.set_policy(3, 9)
print(f"Batch size: {engine.batch_size}")

print("\n" + "=" * 60)
print("TEST PASSED" if result['success'] > 0 else "TEST FAILED — no droplets ingested")
print("=" * 60)
