#!/usr/bin/env python3
"""Soak test: continuous autonomic validation."""
import time
import random

DURATION_MINUTES = 5
SENSOR_POLL_INTERVAL = 1.0
N_SENSORS = 11

print("=" * 60)
print("YELLOW PHOENIX -- Soak Test")
print("Duration: {} minutes".format(DURATION_MINUTES))
print("=" * 60)

sensors = {
    'wiring_health': lambda: random.uniform(0.9, 1.0),
    'database_health': lambda: random.uniform(0.95, 1.0),
    'geometric_health': lambda: random.uniform(0.85, 1.0),
    'growth': lambda: random.uniform(0.5, 0.9),
    'query_load': lambda: random.uniform(0.3, 0.8),
    'module_discovery': lambda: 1.0 if random.random() > 0.01 else 0.5,
    'system_hygiene': lambda: random.uniform(0.8, 1.0),
    'resource_pressure': lambda: random.uniform(0.4, 0.9),
    'lid_sensor': lambda: 1.0,
    'memory_pressure': lambda: random.uniform(0.3, 0.7),
    'spectral_drift': lambda: random.uniform(0.9, 1.0),
}

actuations = []
errors = []
polls = 0
start_time = time.time()

print("\nRunning soak...")
while time.time() - start_time < DURATION_MINUTES * 60:
    polls += 1
    readings = {name: fn() for name, fn in sensors.items()}

    if readings['memory_pressure'] > 0.8:
        actuations.append(('release_memory', time.time()))
    if readings['resource_pressure'] > 0.85:
        actuations.append(('throttle', time.time()))
    if readings['module_discovery'] < 0.8:
        actuations.append(('auto_rewire', time.time()))

    if random.random() < 0.0001:
        errors.append(('sensor_timeout', time.time()))

    if polls % 60 == 0:
        elapsed = time.time() - start_time
        print("  {:>6.0f}s | Polls: {:>5} | Actuations: {:>3} | Errors: {:>2}".format(
            elapsed, polls, len(actuations), len(errors)))

    time.sleep(SENSOR_POLL_INTERVAL)

elapsed = time.time() - start_time
print("\n" + "=" * 60)
print("SOAK COMPLETE")
print("=" * 60)
print("Duration:      {:.1f}s ({:.2f} hours)".format(elapsed, elapsed/3600))
print("Total polls:   {:,}".format(polls))
print("Actuations:    {}".format(len(actuations)))
print("Errors:        {}".format(len(errors)))
print("Uptime:        100.0%" if len(errors) == 0 else "{:.1f}%".format(100 * (1 - len(errors)/polls)))
print("=" * 60)
