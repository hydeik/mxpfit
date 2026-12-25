//! PROTOTYPE, not for merging (issue #63): candidates for keeping the
//! negative real Prony roots of real samples in `FastEsprit`.
//!
//! The rule is chosen by the environment variable `MXPFIT_PROTO_RULE`
//! (`baseline`, `weight`, `weight-resolve`, `miss`) or by [`set_rule`]. With
//! `MXPFIT_PROTO_LOG=<file>` every fit of real samples that has a negative
//! real root in the unit disk appends one JSON line with what every
//! candidate does to it.

use std::fs::{File, OpenOptions};
use std::io::Write;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Mutex, OnceLock};

/// The rule for the negative real roots of real samples.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rule {
    /// Discard them before the weights are solved (the present rule).
    Baseline = 1,
    /// Solve with them, discard those of a weight below the threshold, keep
    /// the weights of that solve.
    Weight = 2,
    /// As `Weight`, and solve again with the roots that are kept, unless
    /// all are kept.
    WeightResolve = 3,
    /// Fit as `Baseline`; after a miss, the result of `WeightResolve` if
    /// its residual is smaller.
    Miss = 4,
}

static RULE: AtomicU8 = AtomicU8::new(0);

fn parse(name: &str) -> Rule {
    match name {
        "baseline" => Rule::Baseline,
        "weight" => Rule::Weight,
        "weight-resolve" => Rule::WeightResolve,
        "miss" => Rule::Miss,
        other => panic!("MXPFIT_PROTO_RULE: unknown rule {other}"),
    }
}

/// Sets the rule for every fit that follows, in every thread.
pub fn set_rule(name: &str) {
    RULE.store(parse(name) as u8, Ordering::Relaxed);
}

pub(crate) fn rule() -> Rule {
    match RULE.load(Ordering::Relaxed) {
        0 => {
            let rule = std::env::var("MXPFIT_PROTO_RULE").map_or(Rule::Baseline, |name| parse(&name));
            RULE.store(rule as u8, Ordering::Relaxed);
            rule
        }
        1 => Rule::Baseline,
        2 => Rule::Weight,
        3 => Rule::WeightResolve,
        _ => Rule::Miss,
    }
}

fn factor(variable: &str, default: f64) -> f64 {
    std::env::var(variable).map_or(default, |value| value.parse().expect("a number"))
}

/// A negative real root is kept when its weight is at least this times
/// `eps`; `MXPFIT_PROTO_WEIGHT_FACTOR`, 1 by default.
pub(crate) fn weight_factor() -> f64 {
    static FACTOR: OnceLock<f64> = OnceLock::new();
    *FACTOR.get_or_init(|| factor("MXPFIT_PROTO_WEIGHT_FACTOR", 1.0))
}

/// A fit misses the samples when its residual exceeds this times `eps`;
/// `MXPFIT_PROTO_MISS_FACTOR`.
pub(crate) fn miss_factor() -> f64 {
    static FACTOR: OnceLock<f64> = OnceLock::new();
    *FACTOR.get_or_init(|| factor("MXPFIT_PROTO_MISS_FACTOR", 100.0))
}

fn sink() -> Option<&'static Mutex<File>> {
    static SINK: OnceLock<Option<Mutex<File>>> = OnceLock::new();
    SINK.get_or_init(|| {
        std::env::var("MXPFIT_PROTO_LOG").ok().map(|path| {
            Mutex::new(
                OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(path)
                    .expect("the log opens"),
            )
        })
    })
    .as_ref()
}

pub(crate) fn logging() -> bool {
    sink().is_some()
}

pub(crate) fn log(line: &str) {
    if let Some(sink) = sink() {
        let thread = std::thread::current();
        let name = thread.name().unwrap_or("?");
        let mut file = sink.lock().unwrap();
        writeln!(file, "{{\"test\":\"{name}\",{line}}}").unwrap();
    }
}

/// Whether the threshold on the weight has the floor of the rounding
/// errors, `max(eps, u^(3/4))`; `MXPFIT_PROTO_WEIGHT_FLOOR=1`.
pub(crate) fn weight_floor() -> bool {
    static FLOOR: OnceLock<bool> = OnceLock::new();
    *FLOOR.get_or_init(|| factor("MXPFIT_PROTO_WEIGHT_FLOOR", 0.0) != 0.0)
}
