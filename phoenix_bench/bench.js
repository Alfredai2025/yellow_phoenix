/**
 * Phoenix Bench — Test Runner + Scoring
 * Runs each test 3×, drops worst, averages remaining.
 */

const Bench = {
  config: {
    runs: 3,
    warmupMs: 500,
    tests: ['npc_memory', 'open_world', 'procedural_search'],
  },

  results: {},
  onProgress: null,

  async runAll(progressCallback) {
    this.onProgress = progressCallback || (() => {});
    this.results = {};
    let totalSteps = this.config.tests.length * this.config.runs;
    let step = 0;

    for (const testName of this.config.tests) {
      const scores = [];
      for (let r = 0; r < this.config.runs; r++) {
        this.onProgress(
          Math.round((step / totalSteps) * 100),
          `Running ${testName} (${r + 1}/${this.config.runs})...`
        );
        await this.sleep(this.config.warmupMs);
        const score = await this[testName]();
        scores.push(score);
        step++;
      }
      scores.sort((a, b) => a - b);
      const bestTwo = scores.slice(0, 2);
      this.results[testName] = {
        raw: scores,
        final: Math.round(bestTwo.reduce((a, b) => a + b, 0) / bestTwo.length),
      };
    }

    this.onProgress(100, 'Done');
    return this.computeTotal();
  },

  // --- Test 1: NPC Memory ---
  async npc_memory() {
    const facts = this.generateFacts(100);
    const t0 = performance.now();
    let correct = 0;
    for (const fact of facts) await this.simulateStore(fact);
    for (let i = 0; i < 50; i++) {
      const q = facts[Math.floor(Math.random() * facts.length)];
      if (await this.simulateQuery(q)) correct++;
    }
    const elapsed = performance.now() - t0;
    return Math.round((correct / elapsed) * 10000);
  },

  // --- Test 2: Open World ---
  async open_world() {
    const batchSize = 1000;
    const t0 = performance.now();
    for (let i = 0; i < batchSize; i++) {
      await this.simulateStore(`item_${i}`);
      if (i % 10 === 0) {
        await this.simulateQuery(`item_${Math.floor(Math.random() * i)}`);
      }
    }
    const elapsed = performance.now() - t0;
    return Math.round((batchSize / elapsed) * 1000);
  },

  // --- Test 3: Procedural Search ---
  async procedural_search() {
    const docs = this.generateFacts(5000);
    const queries = docs.filter((_, i) => i % 50 === 0);
    for (const doc of docs) await this.simulateStore(doc);
    const t0 = performance.now();
    let totalRecall = 0;
    for (const q of queries) {
      const results = await this.simulateQueryTopK(q, 10);
      if (results.includes(q)) totalRecall++;
    }
    const elapsed = performance.now() - t0;
    const recallRate = totalRecall / queries.length;
    return Math.round(recallRate * 10000 + (queries.length / elapsed) * 1000);
  },

  computeTotal() {
    const weights = { npc_memory: 0.4, open_world: 0.3, procedural_search: 0.3 };
    let total = 0;
    for (const [name, weight] of Object.entries(weights)) {
      total += (this.results[name]?.final || 0) * weight;
    }
    this.results.total = Math.round(total);
    this.results.tier = this.tierFromScore(this.results.total);
    return this.results;
  },

  tierFromScore(score) {
    if (score >= 8000) return { name: 'Phoenix', color: '#ff6b35', icon: '🔥' };
    if (score >= 6000) return { name: 'Gold', color: '#ffd700', icon: '🥇' };
    if (score >= 4000) return { name: 'Silver', color: '#c0c0c0', icon: '🥈' };
    if (score >= 2000) return { name: 'Bronze', color: '#cd7f32', icon: '🥉' };
    return { name: 'Coal', color: '#4a4a4a', icon: '⚫' };
  },

  // --- Simulators (wire to real YP API later) ---
  async simulateStore(fact) {
    return new Promise(r => setTimeout(r, 0.1));
  },
  async simulateQuery(fact) {
    return Math.random() > 0.1;
  },
  async simulateQueryTopK(fact, k) {
    return Math.random() > 0.2 ? [fact] : [];
  },
  generateFacts(n) {
    return Array.from({ length: n }, (_, i) => `fact_${i}_${Math.random().toString(36).slice(2, 8)}`);
  },
  sleep(ms) {
    return new Promise(r => setTimeout(r, ms));
  },
};

if (typeof window !== 'undefined') window.PhoenixBench = Bench;
export default Bench;
