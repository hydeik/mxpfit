//! PROTOTYPE (issue #13): three shapes of the public API, to react to.
//!
//! Signatures only: every numerical body is `todo!()`. The examples under
//! `examples/` are checked with `cargo check --examples`; they are the thing
//! to read.
//!
//! - [`variant_a`]: planned solver structs, slices in and out, `Result`.
//! - [`variant_b`]: free functions with an options struct and a fit report.
//! - [`variant_c`]: faer-native (`ColRef`, `Par`, `MemStack` in the API).

pub mod chosen;
pub mod scalar;
pub mod variant_a;
pub mod variant_b;
pub mod variant_c;

pub use num_complex::Complex;
