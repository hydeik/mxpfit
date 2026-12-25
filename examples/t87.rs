use mxpfit::diag_sums as d;
use std::{hint::black_box, time::Instant};
fn main() {
    for p in [12, 17, 19, 21] {
        let n = 1usize << p;
        // head-heavy, like a Lanczos vector of the sinc samples; and flat
        for (name, g) in [("decay", (|k: usize| (k as f64 * 0.37).cos() / (1.0 + k as f64 / 16.0)) as fn(usize) -> f64), ("flat", |k| (k as f64 * 0.785398).cos())] {
            let v: Vec<f64> = (0..n).map(g).collect();
            let s = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            let v: Vec<f32> = v.iter().map(|x| (x / s) as f32).collect();
            let v64: Vec<f64> = v.iter().map(|&x| x as f64).collect();
            let exact = d::wide_seq(&v, &v);
            print!("2^{p} {name:5}");
            for m in ["seq", "lanes16", "pairwise", "wide", "widelanes", "comp"] {
                let reps = (1 << 24) / n;
                let t = Instant::now();
                for _ in 0..reps { black_box(d::by_mode(m, black_box(&v), black_box(&v))); }
                let e = t.elapsed().as_secs_f64() / reps as f64 * 1e6;
                print!(" | {m} {:.1e} {e:.1}us", ((d::by_mode(m, &v, &v) - exact) / exact).abs());
            }
            let reps = (1 << 24) / n;
            let t = Instant::now();
            for _ in 0..reps { black_box(d::by_mode("pairwise", black_box(&v64), black_box(&v64))); }
            println!(" | f64pair {:.1}us", t.elapsed().as_secs_f64() / reps as f64 * 1e6);
        }
    }
}
