// Phoenix Bench: auto-detect device category
export function detectDevice(): { type: string; tier: string } {
  const ua = navigator.userAgent;
  const mem = (navigator as any).deviceMemory || 4;
  const cores = navigator.hardwareConcurrency || 4;
  
  if (/iPhone|iPad|iPod|Android/.test(ua)) {
    if (mem <= 4 || cores <= 4) return { type: 'mobile', tier: 'standard' };
    return { type: 'mobile', tier: 'pro' };
  }
  if (/Macintosh|Windows|Linux/.test(ua)) {
    if (cores >= 8 && mem >= 8) return { type: 'desktop', tier: 'high_end' };
    if (cores >= 4 && mem >= 4) return { type: 'desktop', tier: 'mid' };
    return { type: 'desktop', tier: 'entry' };
  }
  return { type: 'unknown', tier: 'standard' };
}
