//! MEASUREMENT ONLY (issue #72), not to be merged.
//!
//! The Rust counterpart of `oracle/benchmark.cpp`: the same cases, the same
//! timing loop, the same arguments and the same output, so that both programs
//! can run in turns on one machine.
//!
//! Usage: bench72 [example1] [example3] [f32] [c32] [f64] [c64] [n=<N>]
//!                [start=default|uniform|cpp] [seed=<S>] [time=<SECONDS>]
//!                [runs=<N>] [warmup=0|1] [ftz]
//!
//! `start` is the starting vector of the Lanczos bidiagonalization: that of
//! the crate, one with components uniform in `[-1, 1)` drawn with the seed,
//! or the one the C++ version draws with `std::srand(seed)`.

use std::env;
use std::fs;
use std::hint::black_box;
use std::path::PathBuf;
use std::time::Instant;

use mxpfit::{BalancedTruncation, Complex, ExponentialSum, FastEsprit, Grid};

unsafe extern "C" {
    fn srand(seed: u32);
    fn rand() -> i32;
}
#[cfg(target_os = "macos")]
const RAND_MAX: i32 = 0x7fff_ffff;
#[cfg(not(target_os = "macos"))]
const RAND_MAX: i32 = 2_147_483_647;

struct Options {
    names: Vec<String>,
    only_n: usize,
    start: String,
    seed: u32,
    seconds: f64,
    runs: usize,
    warmup: bool,
}

impl Options {
    fn has(&self, name: &str) -> bool {
        self.names.iter().any(|n| n == name)
    }

    fn scalar(&self, name: &str) -> bool {
        self.has(name) || !["f32", "c32", "f64", "c64"].iter().any(|s| self.has(s))
    }
}

/// Flushes subnormal operands and results to zero (FTZ and DAZ).
fn flush_subnormals() {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: only the two flags of the control register change.
    unsafe {
        let mut csr = 0u32;
        std::arch::asm!("stmxcsr [{}]", in(reg) &mut csr, options(nostack));
        csr |= 0x8040;
        std::arch::asm!("ldmxcsr [{}]", in(reg) &csr, options(nostack));
    }
    #[cfg(not(target_arch = "x86_64"))]
    panic!("ftz is for x86_64 only");
}

fn measure(options: &Options, name: &str, mut f: impl FnMut()) {
    if options.warmup {
        f();
    }
    let mut times = Vec::new();
    let mut total = 0.0;
    while times.len() < options.runs || total < options.seconds * 1e6 {
        let start = Instant::now();
        f();
        let us = start.elapsed().as_secs_f64() * 1e6;
        times.push(us);
        total += us;
    }
    times.sort_by(f64::total_cmp);
    let n = times.len();
    let median = if n % 2 == 1 {
        times[n / 2]
    } else {
        0.5 * (times[n / 2 - 1] + times[n / 2])
    };
    println!(
        "{name:<44} runs {n:6}  min {:12.2}  median {median:12.2}  mean {:12.2} us",
        times[0],
        total / n as f64
    );
}

fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-4 {
        1.0 - x * x / 6.0
    } else {
        x.sin() / x
    }
}

/// SplitMix64, the generator of the default starting vector of the crate.
fn uniform(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((z ^ (z >> 31)) >> 40) as f64 / 8_388_608.0 - 1.0
}

macro_rules! example1 {
    ($options:expr, $real:ident, $accuracy:expr) => {{
        let options: &Options = $options;
        for log2_n in 8..=18 {
            let n = 1usize << log2_n;
            if options.only_n != 0 && options.only_n != n {
                continue;
            }
            let window = n / 2;
            let samples: Vec<$real> = (0..n).map(|k| sinc(k as f64 / 16.0) as $real).collect();
            let grid = Grid {
                x0: 0.0,
                delta: 1.0 / 16.0,
            };
            let mut solver = FastEsprit::<$real>::new(n, window, window.min(500)).unwrap();
            let cols = n - window + 1;
            match options.start.as_str() {
                "default" => {}
                "uniform" => {
                    let mut state = options.seed as u64;
                    let start: Vec<$real> = (0..cols).map(|_| uniform(&mut state) as $real).collect();
                    solver.set_start_vector(&start).unwrap();
                }
                // `setRandom` of Eigen 3.4, then the first component as in
                // `partial_lanczos_bidiagonalization.hpp`.
                "cpp" => {
                    // SAFETY: nothing else uses the generator of the C library.
                    let mut start: Vec<$real> = unsafe {
                        srand(options.seed);
                        (0..cols)
                            .map(|_| -1.0 + 2.0 * rand() as $real / RAND_MAX as $real)
                            .collect()
                    };
                    start[0] = 1.0 / $real::EPSILON.sqrt();
                    solver.set_start_vector(&start).unwrap();
                }
                other => panic!("unknown start: {other}"),
            }
            let mut result = Ok(0);
            let name = format!("example1_fast_esprit_sinc/{}/{n}", stringify!($real));
            measure(options, &name, || {
                result = solver
                    .fit(black_box(&samples), grid, $accuracy)
                    .map(|sum| black_box(sum).as_ref().exponents().len());
            });
            match result {
                Ok(terms) => println!("    terms: {terms}"),
                Err(error) => println!("    FAILED: {error}"),
            }
        }
    }};
}

fn fixture(scalar: &str) -> [Vec<(f64, f64)>; 2] {
    let root = env::var_os("MXPFIT_ROOT").map_or(env!("CARGO_MANIFEST_DIR").into(), PathBuf::from);
    let path = root.join(format!(
        "tests/fixtures/end_to_end/balanced_truncation_{scalar}.json"
    ));
    let json: serde_json::Value = serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap();
    ["exponents", "weights"].map(|key| {
        json["input"][key]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| match v.as_array() {
                Some(p) => (p[0].as_f64().unwrap(), p[1].as_f64().unwrap()),
                None => (v.as_f64().unwrap(), 0.0),
            })
            .collect()
    })
}

macro_rules! example3 {
    ($options:expr, $name:literal, $accuracy:expr, $convert:expr) => {{
        let [exponents, weights] = fixture($name);
        let sum = ExponentialSum::new(
            exponents.into_iter().map($convert).collect(),
            weights.into_iter().map($convert).collect(),
        )
        .unwrap();
        let mut truncation = BalancedTruncation::new();
        let mut terms = 0;
        measure($options, concat!("example3_balanced_truncation/", $name), || {
            let truncated = truncation.truncate(black_box(sum.as_ref()), $accuracy).unwrap();
            terms = black_box(truncated).as_ref().exponents().len();
        });
        println!("    terms: {terms}");
    }};
}

fn main() {
    let mut options = Options {
        names: Vec::new(),
        only_n: 0,
        start: "default".into(),
        seed: 1,
        seconds: 2.0,
        runs: 10,
        warmup: true,
    };
    for arg in env::args().skip(1) {
        match arg.split_once('=') {
            Some(("n", v)) => options.only_n = v.parse().unwrap(),
            Some(("start", v)) => options.start = v.into(),
            Some(("seed", v)) => options.seed = v.parse().unwrap(),
            Some(("time", v)) => options.seconds = v.parse().unwrap(),
            Some(("runs", v)) => options.runs = v.parse().unwrap(),
            Some(("warmup", v)) => options.warmup = v != "0",
            None if arg == "ftz" => flush_subnormals(),
            None if ["example1", "example3", "f32", "c32", "f64", "c64"].contains(&&*arg) => {
                options.names.push(arg)
            }
            _ => panic!("unknown argument: {arg}"),
        }
    }
    let o = &options;
    let any = !o.has("example1") && !o.has("example3");
    if any || o.has("example1") {
        if o.scalar("f32") {
            example1!(o, f32, 1e-4);
        }
        if o.scalar("f64") {
            example1!(o, f64, 1e-12);
        }
    }
    if o.has("example3") || (any && o.only_n == 0) {
        if o.scalar("f32") {
            example3!(o, "f32", 1e-4, |(re, _)| re as f32);
        }
        if o.scalar("c32") {
            example3!(o, "c32", 1e-4, |(re, im)| Complex::new(re as f32, im as f32));
        }
        if o.scalar("f64") {
            example3!(o, "f64", 1e-12, |(re, _)| re);
        }
        if o.scalar("c64") {
            example3!(o, "c64", 1e-12, |(re, im)| Complex::new(re, im));
        }
    }
}
