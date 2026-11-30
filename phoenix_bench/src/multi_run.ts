// Phoenix Bench: run test N times, return average + std dev
export interface RunResult {
  score: number;
  latencyMs: number;
}

export function averageRuns(runs: RunResult[]): { avgScore: number; avgLatency: number; stdDev: number } {
  const n = runs.length;
  if (n === 0) return { avgScore: 0, avgLatency: 0, stdDev: 0 };
  
  const avgScore = runs.reduce((s, r) => s + r.score, 0) / n;
  const avgLatency = runs.reduce((s, r) => s + r.latencyMs, 0) / n;
  const variance = runs.reduce((s, r) => s + Math.pow(r.score - avgScore, 2), 0) / n;
  
  return {
    avgScore: Math.round(avgScore),
    avgLatency: Math.round(avgLatency * 100) / 100,
    stdDev: Math.round(Math.sqrt(variance) * 100) / 100
  };
}
