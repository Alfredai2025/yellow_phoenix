// Phoenix Bench: percentile ranking against Supabase leaderboard
export async function getPercentile(supabase: any, score: number, deviceType: string): Promise<number> {
  const { data, error, count } = await supabase
    .from('scores')
    .select('*', { count: 'exact', head: true })
    .eq('device_type', deviceType)
    .lte('score', score);
  
  if (error || !count) return 50; // fallback
  
  const { count: total } = await supabase
    .from('scores')
    .select('*', { count: 'exact', head: true })
    .eq('device_type', deviceType);
  
  if (!total || total === 0) return 50;
  return Math.round((count / total) * 100);
}
