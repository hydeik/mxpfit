//! PROTOTYPE (#115), throwaway: the miss of `Esprit` in single precision for
//! `x^2 exp(-x^2/2)`, seen on the way. Public API only.
use mxpfit::{Esprit, FastEsprit, Grid};
fn main() {
    let f = |x: f64| x * x * (-x * x / 2.0).exp();
    println!(
        "| N | window | cut below | Esprit f32: terms | residual | Esprit f64: terms | residual | FastEsprit f32: terms | residual |\n|---|---|---|---|---|---|---|---|---|"
    );
    for n in [64usize, 128, 200, 256, 512] {
        for w in [n / 2, n / 4] {
            for cut in [0.0, 1.2e-38, 1e-19, 1e-9] {
                let s64: Vec<f64> = (0..n)
                    .map(|k| f(20.0 * k as f64 / n as f64))
                    .map(|v| if v < cut { 0.0 } else { v })
                    .collect();
                let s32: Vec<f32> = s64.iter().map(|&v| v as f32).collect();
                let g32 = Grid {
                    x0: 0.0f32,
                    delta: 1.0,
                };
                let g64 = Grid {
                    x0: 0.0f64,
                    delta: 1.0,
                };
                let big = s64.iter().fold(0.0f64, |a, &b| a.max(b));
                let r32 = |s: Result<
                    mxpfit::ExponentialSum<mxpfit::Complex<f32>>,
                    mxpfit::Error,
                >| match s {
                    Ok(s) => format!(
                        "{} | {:.1e}",
                        s.as_ref().len(),
                        (0..n)
                            .map(|k| ((s.as_ref().eval(k as f32) - s32[k]).norm()) as f64)
                            .fold(0.0, f64::max)
                            / big
                    ),
                    Err(e) => format!("- | {e}"),
                };
                let a = r32(Esprit::<f32>::new(n, w, 16).unwrap().fit(&s32, g32, 1e-4));
                let b = Esprit::<f64>::new(n, w, 16)
                    .unwrap()
                    .fit(&s64, g64, 1e-4)
                    .unwrap();
                let rb = (0..n)
                    .map(|k| (b.as_ref().eval(k as f64) - s64[k]).norm())
                    .fold(0.0, f64::max)
                    / big;
                let c = r32(FastEsprit::<f32>::new(n, w, 16)
                    .unwrap()
                    .fit(&s32, g32, 1e-4));
                println!(
                    "| {n} | {w} | {cut:.0e} | {a} | {} | {rb:.1e} | {c} |",
                    b.as_ref().len()
                );
            }
        }
    }
}
