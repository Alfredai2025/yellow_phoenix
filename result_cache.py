#!/usr/bin/env python3
"""
TTL-aware result cache for Yellow Phoenix.
Used by CacheTTLPID to trade freshness for hit rate.
"""
import time
from collections import OrderedDict


class ResultCache:
    """
    LRU result cache with configurable TTL and hit/miss counters.
    """
    def __init__(self, maxsize: int = 10000, ttl_seconds: int = 300):
        self.cache = OrderedDict()
        self.maxsize = maxsize
        self.ttl_seconds = ttl_seconds
        self.hits = 0
        self.misses = 0

    def get(self, key):
        now = time.time()
        if key in self.cache:
            value, ts = self.cache[key]
            if now - ts <= self.ttl_seconds:
                self.cache.move_to_end(key)
                self.hits += 1
                return value
            # expired
            del self.cache[key]
        self.misses += 1
        return None

    def put(self, key, value):
        now = time.time()
        if key in self.cache:
            self.cache.move_to_end(key)
        elif len(self.cache) >= self.maxsize:
            self.cache.popitem(last=False)
        self.cache[key] = (value, now)

    def set_ttl(self, ttl_seconds: int):
        self.ttl_seconds = ttl_seconds

    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total > 0 else 0.0

    def stats(self):
        return {
            "size": len(self.cache),
            "ttl_seconds": self.ttl_seconds,
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hit_rate(), 4),
        }
