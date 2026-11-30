// gf_b_fnv.rs — standalone FNV-1a-64 file hasher (TRACK B tripwire helper).
// usage: gf_b_fnv <file>...  -> prints "<hex64>  <path>" per file.
// FNV-1a: h = 0xcbf29ce484222325; h = (h ^ b) * 0x100000001b3 (mod 2^64).
use std::env;
use std::fs::File;
use std::io::Read;

fn fnv1a64(path: &str) -> std::io::Result<u64> {
    let mut f = File::open(path)?;
    let mut h: u64 = 0xcbf29ce484222325;
    let mut buf = [0u8; 1 << 20];
    loop {
        let k = f.read(&mut buf)?;
        if k == 0 { break; }
        for &b in &buf[..k] {
            h = (h ^ b as u64).wrapping_mul(0x100000001b3);
        }
    }
    Ok(h)
}

fn main() {
    for p in env::args().skip(1) {
        match fnv1a64(&p) {
            Ok(h) => println!("{h:016x}  {p}"),
            Err(e) => {
                eprintln!("FNV FAIL {p}: {e}");
                std::process::exit(1);
            }
        }
    }
}
