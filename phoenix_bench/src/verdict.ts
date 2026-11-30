// Phoenix Bench: verdict badge based on score percentile
export function getVerdict(percentile: number): { badge: string; color: string } {
  if (percentile >= 95) return { badge: 'ELITE', color: '#FFD700' };
  if (percentile >= 80) return { badge: 'EXPERT', color: '#C0C0C0' };
  if (percentile >= 60) return { badge: 'SOLID', color: '#CD7F32' };
  if (percentile >= 40) return { badge: 'FAIR', color: '#4A90E2' };
  return { badge: 'STARTER', color: '#888888' };
}
