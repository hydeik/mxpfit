//! PROTOTYPE (issue #11): complex division in Rust against the oracle's
//! `std::complex` division (`target/divprobe_*.txt`, written by divprobe.cpp).
//!
//! Variants:
//! - `/`      : num_complex `Div`, the textbook formula with `|w|^2`
//! - `fdiv`   : num_complex `fdiv`, `z * (conj(w) / |w| / |w|)` with `hypot`
//! - `scaled` : port of compiler-rt `__divsc3` / `__divdc3` (scale by a power
//!              of two, then the textbook formula), which is what clang calls
//!              for `std::complex` division
//! - `scaled+fma`: the same with the sums of products contracted

#[path = "../scalar.rs"]
#[allow(dead_code)]
mod scalar;

use num_complex::Complex;
use scalar::Scalar;

macro_rules! probe {
    ($name:ident, $r:ty, $u:ty, $ilogb:path, $scalbn:path, $file:literal) => {
        fn $name() {
            fn scaled(z: Complex<$r>, w: Complex<$r>, fma: bool) -> Complex<$r> {
                let (a, b, mut c, mut d) = (z.re, z.im, w.re, w.im);
                let mut ilogbw = 0;
                let m = c.abs().max(d.abs());
                if m.is_finite() && m != 0.0 {
                    ilogbw = $ilogb(m);
                    c = $scalbn(c, -ilogbw);
                    d = $scalbn(d, -ilogbw);
                }
                let (denom, re, im) = if fma {
                    (c.mul_add(c, d * d), a.mul_add(c, b * d), b.mul_add(c, -(a * d)))
                } else {
                    (c * c + d * d, a * c + b * d, b * c - a * d)
                };
                Complex::new($scalbn(re / denom, -ilogbw), $scalbn(im / denom, -ilogbw))
            }
            // Reference quotient in f64 with exact scaling; good to ~1e-16.
            fn reference(z: Complex<$r>, w: Complex<$r>) -> Complex<f64> {
                let m = (w.re.abs().max(w.im.abs())) as f64;
                let e = libm::ilogb(m);
                let s = |v: $r| libm::scalbn(v as f64, -e);
                Complex::new(s(z.re), s(z.im)) / Complex::new(s(w.re), s(w.im))
            }

            let text = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/", $file)).unwrap();
            let names = ["/", "fdiv", "scaled", "scaled+fma"];
            let cats = ["ordinary", "|w|^2 underflows", "|w|^2 overflows"];
            // [category][variant] -> (bit-identical, bad, max err vs C++)
            let mut stat = [[(0usize, 0usize, 0.0f64); 4]; 3];
            let mut acc = [[0.0f64; 5]; 3]; // max err vs f64 reference; last = C++
            let mut mul = (0usize, 0.0f64);
            let mut special = (0usize, 0usize);
            scalar::DIV_MODE.store(2, std::sync::atomic::Ordering::Relaxed);
            let eps = <$r>::EPSILON as f64;
            let rel = |g: Complex<$r>, w: Complex<f64>| {
                (Complex::new(g.re as f64, g.im as f64) - w).norm() / w.norm() / eps
            };
            for line in text.lines() {
                let v: Vec<u64> = line.split(' ').map(|s| s.parse().unwrap()).collect();
                let cat = v[0] as usize;
                let f = |i: usize| <$r>::from_bits(v[i] as $u);
                let (z, w) = (Complex::new(f(1), f(2)), Complex::new(f(3), f(4)));
                let cxx = Complex::new(f(5), f(6));
                if cat == 3 {
                    // Special operands: the kernel's own division (`Scalar::cdiv`).
                    let q = z.cdiv(w);
                    let same = |g: $r, c: $r| g.to_bits() == c.to_bits() || (g.is_nan() && c.is_nan());
                    special.1 += 1;
                    if same(q.re, cxx.re) && same(q.im, cxx.im) {
                        special.0 += 1;
                    } else if special.0 + 5 > special.1 {
                        println!("  mismatch: {z:?} / {w:?}: rust {q:?}, c++ {cxx:?}");
                    }
                    continue;
                }
                let cxx64 = Complex::new(cxx.re as f64, cxx.im as f64);
                let got = [z / w, z.fdiv(w), scaled(z, w, false), scaled(z, w, true)];
                let exact = reference(z, w);
                for (k, g) in got.iter().enumerate() {
                    let s = &mut stat[cat][k];
                    if g.re.to_bits() == cxx.re.to_bits() && g.im.to_bits() == cxx.im.to_bits() {
                        s.0 += 1;
                    }
                    let e = rel(*g, cxx64);
                    if !e.is_finite() || e > 1.0e3 {
                        s.1 += 1;
                    } else {
                        s.2 = s.2.max(e);
                    }
                    if <$r>::EPSILON > 1.0e-10 {
                        let e = rel(*g, exact);
                        if e.is_finite() && e <= 1.0e3 {
                            acc[cat][k] = acc[cat][k].max(e);
                        }
                    }
                }
                if <$r>::EPSILON > 1.0e-10 {
                    acc[cat][4] = acc[cat][4].max(rel(cxx, exact));
                }
                if cat == 0 {
                    let p = z * w;
                    let pc = Complex::new(f(7), f(8));
                    if p.re.to_bits() == pc.re.to_bits() && p.im.to_bits() == pc.im.to_bits() {
                        mul.0 += 1;
                    }
                    let e = ((p.re - pc.re) / pc.re).abs().max(((p.im - pc.im) / pc.im).abs()) as f64 / eps;
                    mul.1 = mul.1.max(e);
                }
            }
            println!("\n== {} (100000 quotients per category) ==", stringify!($r));
            for (c, cname) in cats.iter().enumerate() {
                for (k, name) in names.iter().enumerate() {
                    let s = stat[c][k];
                    print!(
                        "| {cname:17} | {name:10} | bit-identical to C++ {:6.2}% | wrong (>1000 eps, 0, inf, nan) {:6} | else max dev from C++ {:5.2} eps |",
                        s.0 as f64 / 1000.0, s.1, s.2
                    );
                    if <$r>::EPSILON > 1.0e-10 {
                        print!(" max err vs exact {:5.2} eps (C++ itself {:5.2}) |", acc[c][k], acc[c][4]);
                    }
                    println!();
                }
            }
            println!(
                "| special operands  | Scalar::cdiv | identical to C++ (NaN = NaN) {} of {} |",
                special.0, special.1
            );
            println!(
                "| ordinary          | `*`        | bit-identical to C++ {:6.2}% | max componentwise dev {:.2e} eps |",
                mul.0 as f64 / 1000.0,
                mul.1
            );
        }
    };
}

probe!(probe_f32, f32, u32, libm::ilogbf, libm::scalbnf, "target/divprobe_f32.txt");
probe!(probe_f64, f64, u64, libm::ilogb, libm::scalbn, "target/divprobe_f64.txt");

fn main() {
    probe_f32();
    probe_f64();
}
