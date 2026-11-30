// SPDX-License-Identifier: AGPL-3.0-or-later
// gf_rot_design.rs — THE ROTATION PROGRAM (protocol gf-rot-v1): write the
// two candidate rotations as f32 row-major 128x128 files for the numpy pack
// stage:
//   gf_rot_P_l4.f32     the deterministic kissing-design rotation (polar)
//   gf_rot_P_haar.f32   the fresh seeded-Haar rotation (seed 20261026)
// plus the +-kissing direction set itself (gf_rot_kiss.f32, 196560 x 24 f32,
// the quadrature grid for BAR 2's design-based bound).
// usage: gf_rot_design <out_dir>

#[path = "../gf_rot.rs"]
mod gf_rot;

use gf_rot::*;
use std::io::Write;

fn write_f32(path: &str, data: &[f64]) {
    let b: Vec<u8> = data
        .iter()
        .flat_map(|v| (*v as f32).to_le_bytes())
        .collect();
    let mut f = std::fs::File::create(path).unwrap();
    f.write_all(&b).unwrap();
    println!("[gf_rot design] wrote {} ({} f64 -> f32, {} bytes)", path, data.len(), b.len());
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    assert!(a.len() >= 2, "usage: gf_rot_design <out_dir>");
    let out = &a[1];
    std::fs::create_dir_all(out).unwrap();
    println!("[gf_rot design] argv={:?} (protocol gf-rot-v1)", a);

    let (p, lb, ub) = design_p_l4();
    println!("[gf_rot design] P_L4: sigma(M) in [{:.4}, {:.4}], orth {:.3e}", lb, ub, orth_err(&p, D));
    write_f32(&format!("{}/gf_rot_P_l4.f32", out), &p);

    let q = haar(20261026, D);
    println!("[gf_rot design] P_haar: orth {:.3e}", orth_err(&q, D));
    write_f32(&format!("{}/gf_rot_P_haar.f32", out), &q);

    let dirs = kissing_directions();
    let flat: Vec<f64> = dirs.iter().flatten().copied().collect();
    write_f32(&format!("{}/gf_rot_kiss.f32", out), &flat);

    let manifest = format!(
        "{{\n  \"protocol\": \"gf-rot-v1\",\n  \"stage\": \"design\",\n  \"d\": 128,\n  \"files\": {{\n    \"P_l4\": \"{out}/gf_rot_P_l4.f32\",\n    \"P_haar\": \"{out}/gf_rot_P_haar.f32\",\n    \"kissing_dirs\": \"{out}/gf_rot_kiss.f32\"\n  }},\n  \"construction_l4\": \"K = 128 strided full-support Leech minimal vectors (unit), row r at cyclic window cols (24r mod 128)..+24; M = K @ (H_128/sqrt(128)) Sylvester; P_L4 = polar(M) via Newton\",\n  \"construction_haar\": \"MGS-QR of seeded Gaussian (xorshift64*, Box-Muller), seed 20261026\",\n  \"sigma_M_l4_gershgorin\": [{lb:.6}, {ub:.6}]\n}}\n"
    );
    std::fs::write(format!("{}/gf_rot_design_manifest.json", out), &manifest).unwrap();
    println!("=== GF_ROT DESIGN COMPLETE ===");
}
