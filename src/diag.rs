//! [DEBUG-86] Audit of the sums over long vectors (diagnostic branch only).
//!
//! Every audited sum is computed a second time from the same inputs in double
//! precision. `DIAG_MEASURE` records the difference, `DIAG_WIDE=a,b,...`
//! puts the double precision value in the place of the computed one.
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::sync::OnceLock;

use num_complex::Complex;
use num_traits::{Float, NumCast};

use crate::scalar::{Real, Scalar};

pub(crate) type C64 = Complex<f64>;

thread_local! {
    static RECORDS: RefCell<BTreeMap<(&'static str, usize), Vec<f64>>> =
        const { RefCell::new(BTreeMap::new()) };
}

pub(crate) fn measure() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("DIAG_MEASURE").is_some())
}

pub(crate) fn wide(place: &str) -> bool {
    static LIST: OnceLock<Vec<String>> = OnceLock::new();
    LIST.get_or_init(|| {
        std::env::var("DIAG_WIDE")
            .map(|s| s.split(',').map(str::to_owned).collect())
            .unwrap_or_default()
    })
    .iter()
    .any(|s| s == place)
}

/// Whether the sum `place` has to be computed in double precision as well.
pub(crate) fn audited<T: Scalar>(place: &str) -> bool {
    r(Real::<T>::epsilon()) > 1e-10 && (measure() || wide(place))
}

pub(crate) fn record(place: &'static str, len: usize, error: f64) {
    if measure() {
        RECORDS.with_borrow_mut(|m| m.entry((place, len)).or_default().push(error));
    }
}

/// Prints and clears the records.
pub(crate) fn report() {
    RECORDS.with_borrow_mut(|m| {
        for ((place, len), errors) in m.iter_mut() {
            errors.sort_by(f64::total_cmp);
            println!(
                "[SUM-86] {place} {len} calls {} median {:.2e} max {:.2e}",
                errors.len(),
                errors[errors.len() / 2],
                errors[errors.len() - 1]
            );
        }
        m.clear();
    });
}

pub(crate) fn r<R: Float>(x: R) -> f64 {
    <f64 as NumCast>::from(x).unwrap()
}

pub(crate) fn w<T: Scalar>(x: T) -> C64 {
    C64::new(r(x.real()), r(x.imag()))
}

pub(crate) fn n<T: Scalar>(x: C64) -> T {
    T::from_re_im(
        <Real<T> as NumCast>::from(x.re).unwrap(),
        <Real<T> as NumCast>::from(x.im).unwrap(),
    )
}

pub(crate) fn dot<T: Scalar>(a: impl Iterator<Item = T>, b: impl Iterator<Item = T>) -> C64 {
    a.zip(b).map(|(x, y)| w(x).conj() * w(y)).sum()
}

pub(crate) fn sum2<T: Scalar>(a: &[T]) -> f64 {
    a.iter().map(|&x| w(x).norm_sqr()).sum()
}

/// Audits a computed sum of squares.
pub(crate) fn squares<T: Scalar>(place: &'static str, v: &[T], computed: Real<T>) -> Real<T> {
    if !audited::<T>(place) {
        return computed;
    }
    let exact = sum2(v);
    if exact > 0.0 {
        record(place, v.len(), (r(computed) - exact).abs() / exact);
    }
    if wide(place) {
        <Real<T> as NumCast>::from(exact).unwrap()
    } else {
        computed
    }
}
