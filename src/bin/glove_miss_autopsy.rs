// glove_miss_autopsy.rs — H1-on-glove miss-surface autopsy + measurement map.
// Pre-registered: ~/yp_ann/PREREG_GLOVE_MISS_AUTOPSY_20261127.md
// ANALYSIS ONLY. Reads graph+queries+gt, writes glove_miss_map.jsonl + summary.json.
// Usage: glove_miss_autopsy <graph.bin> <queries.f32> <gt100.npy> [ef] [nq] [k] [out_dir]
use std::collections::HashMap;
use std::io::Write;

fn l2(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| (x - y) * (x - y)).sum::<f32>().sqrt()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 4 {
        eprintln!("usage: glove_miss_autopsy <graph.bin> <queries.f32> <gt100.npy> [ef] [nq] [k] [out_dir]");
        std::process::exit(2);
    }
    let ef: usize = a.get(4).map(|s| s.parse().unwrap()).unwrap_or(128);
    let nq: usize = a.get(5).map(|s| s.parse().unwrap()).unwrap_or(1000);
    let k: usize = a.get(6).map(|s| s.parse().unwrap()).unwrap_or(100);
    let out_dir = a.get(7).cloned().unwrap_or_else(|| ".".into());

    let g = pams::float_hnsw::FloatHNSW::load(&a[1]).expect("graph load");
    let dim = g.dim_of();
    println!("[autopsy] graph n={} dim={} ef={} nq={} k={}", g.len(), dim, ef, nq, k);

    let qb = std::fs::read(&a[2]).expect("queries");
    assert!(qb.len() >= nq * dim * 4 && qb.len() % (dim * 4) == 0,
        "LoudFail: queries file {} bytes not a multiple of dim*4={} or < nq*dim*4", qb.len(), dim * 4);
    let queries: Vec<Vec<f32>> = (0..nq).map(|j| qb[j * dim * 4..(j + 1) * dim * 4]
        .chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()).collect();

    let gb = std::fs::read(&a[3]).expect("gt");
    let hlen = u16::from_le_bytes(gb[8..10].try_into().unwrap()) as usize;
    let off = 10 + hlen;
    let gt: Vec<Vec<u64>> = (0..nq).map(|j| (0..10)
        .map(|t| i64::from_le_bytes(gb[off + (j * 100 + t) * 8..off + (j * 100 + t) * 8 + 8].try_into().unwrap()) as u64)
        .collect()).collect();

    let idmap = g.id_index_map();
    let mut mapf = std::io::BufWriter::new(
        std::fs::File::create(format!("{}/glove_miss_map.jsonl", out_dir)).unwrap());

    let (mut total_miss, mut edged_n, mut q_with_miss) = (0u64, 0u64, 0u64);
    let mut repair_source_counts: HashMap<u32, u64> = HashMap::new();
    let mut edged_ranks: Vec<f64> = vec![];
    let mut edged_margins: Vec<f64> = vec![];

    for qi in 0..nq {
        let q = &queries[qi];
        let (_topk, vis, adj) = g.autopsy_walk(q, ef, k);
        let vis_set: std::collections::HashSet<u32> = vis.iter().copied().collect();
        let mut adj_union: std::collections::HashSet<u32> = std::collections::HashSet::new();
        for (_, ns) in &adj { for &t in ns { adj_union.insert(t); } }

        // exact distances of visited pool (for rank + repair source)
        let vis_d: Vec<(u32, f32)> = vis.iter().map(|&u| (u, l2(g.vec_of_idx(u), q))).collect();
        let mut sorted_d: Vec<f32> = vis_d.iter().map(|&(_, d)| d).collect();
        sorted_d.sort_by(|x, y| x.partial_cmp(y).unwrap());
        let d10 = *sorted_d.get(9).unwrap_or(&f32::MAX);

        let misses: Vec<u32> = gt[qi].iter()
            .filter_map(|id| idmap.get(id).copied())
            .filter(|v| !vis_set.contains(v)).collect();
        if !misses.is_empty() { q_with_miss += 1; }

        for v in misses {
            total_miss += 1;
            let dv = l2(g.vec_of_idx(v), q);
            let edged = adj_union.contains(&v);
            if edged { edged_n += 1; }
            // exact rank of miss among visited pool (1 = would be top1)
            let rank = sorted_d.iter().take_while(|&&d| d < dv).count() + 1;
            let margin = dv - d10;
            if edged { edged_ranks.push(rank as f64); edged_margins.push(margin as f64); }
            // best repair source: nearest visited node to the miss
            let (mut bu, mut bd) = (0u32, f32::MAX);
            for &(u, _) in &vis_d {
                let d = l2(g.vec_of_idx(u), g.vec_of_idx(v));
                if d < bd { bd = d; bu = u; }
            }
            *repair_source_counts.entry(bu).or_insert(0) += 1;
            // source edge-length scale: median edge len of bu
            let mut el: Vec<f32> = g.neighbors_of_idx(bu).iter()
                .map(|&t| l2(g.vec_of_idx(bu), g.vec_of_idx(t))).collect();
            el.sort_by(|x, y| x.partial_cmp(y).unwrap());
            let med = if el.is_empty() { 0.0 } else { el[el.len() / 2] };
            writeln!(mapf, "{{\"q\":{},\"miss\":{},\"d\":{:.6},\"edged\":{},\"exact_rank_in_visited\":{},\"margin_vs_d10\":{:.6},\"repair_src\":{},\"repair_d\":{:.6},\"repair_d_over_mededge\":{:.4},\"miss_degree\":{},\"src_degree\":{}}}",
                qi, g.id_of_idx(v), dv, edged, rank, margin, g.id_of_idx(bu), bd,
                if med > 0.0 { bd / med } else { 0.0 }, g.degree_of_idx(v), g.degree_of_idx(bu)).unwrap();
        }
        if qi % 100 == 0 { println!("[autopsy] q={} misses={} edged={}", qi, total_miss, edged_n); }
    }

    edged_ranks.sort_by(|x, y| x.partial_cmp(y).unwrap());
    edged_margins.sort_by(|x, y| x.partial_cmp(y).unwrap());
    let med = |v: &Vec<f64>| if v.is_empty() { 0.0 } else { v[v.len() / 2] };
    let share = if total_miss > 0 { edged_n as f64 / total_miss as f64 } else { 0.0 };
    let verdict = if share >= 0.50 { "ESTIMATOR/RANKING WALL (edged>=50%) — interaction-pruning NOT justified" }
        else if share <= 0.30 { "TOPOLOGY ROOM (edged<=30%) — second-order interaction probe JUSTIFIED" }
        else { "MIXED (30-50%) — see edged exact-rank/margin medians" };
    let mut src_hist: Vec<(u32, u64)> = repair_source_counts.into_iter().collect();
    src_hist.sort_by_key(|&(_, c)| std::cmp::Reverse(c));
    let top_src: Vec<String> = src_hist.iter().take(10).map(|&(s, c)| format!("{}:{}", s, c)).collect();

    let summary = format!(
        "{{\"nq\":{},\"ef\":{},\"total_miss\":{},\"miss_per_q\":{:.4},\"q_with_miss\":{},\"q_with_miss_share\":{:.4},\"edged\":{},\"edged_share\":{:.4},\"edged_exact_rank_median\":{:.1},\"edged_margin_median\":{:.6},\"unique_repair_sources\":{},\"top_repair_sources\":\"{}\",\"verdict\":\"{}\"}}",
        nq, ef, total_miss, total_miss as f64 / nq as f64, q_with_miss, q_with_miss as f64 / nq as f64,
        edged_n, share, med(&edged_ranks), med(&edged_margins), src_hist.len(),
        top_src.join(","), verdict);
    std::fs::write(format!("{}/summary.json", out_dir), &summary).unwrap();
    println!("[autopsy] SUMMARY {}", summary);
    println!("=== AUTOPSY DONE ===");
}
