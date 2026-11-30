// glove_dump_vectors.rs — dump graph vectors to raw f32 (analysis only).
// Usage: glove_dump_vectors <graph.bin> <out.f32> <out_ids.u64>
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let g = pams::float_hnsw::FloatHNSW::load(&a[1]).expect("graph load");
    let dim = g.dim_of();
    let n = g.len();
    let mut vf = std::io::BufWriter::new(std::fs::File::create(&a[2]).unwrap());
    let mut idf = std::io::BufWriter::new(std::fs::File::create(&a[3]).unwrap());
    use std::io::Write;
    for i in 0..n as u32 {
        for &x in g.vec_of_idx(i) { vf.write_all(&x.to_le_bytes()).unwrap(); }
        idf.write_all(&g.id_of_idx(i).to_le_bytes()).unwrap();
    }
    println!("[dump] n={} dim={} done", n, dim);
}
