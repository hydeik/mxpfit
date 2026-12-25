# Truncate the Lanczos subspace to the maximum number of terms

The fast ESPRIT method runs the partial Lanczos bidiagonalization for up to `M + 5` steps, where `M` is the maximum number of terms. When the Lanczos rank `k` exceeds `M`, mxpfit computes the SVD of the `k × k` bidiagonal matrix `B`, keeps its `M` dominant right singular vectors `V_M`, and forms the spectral matrix from `Q V_M` instead of `Q`, so that exactly `M` Prony roots are computed. When `k <= M` nothing changes. The C++ implementation computed all `k` eigenvalues and kept the first `M` in the order Eigen's eigenvalue solver returned them; that order is an accident of the solver, and with another starting vector of the Lanczos process it split conjugate pairs (an imaginary part of `7e-2` in the fit of real samples of the sinc function) and kept a spurious root near zero in place of a signal root (maximum error `2.2e-1` instead of `1.1e-3`). It is treated as a defect: the oracle receives the same correction, and the fixtures of Example 2, the only ones with `k > M`, are regenerated.

This is a deliberate change of the algorithm in a port that otherwise makes none. It brings the fast method in line with the plain ESPRIT method, which has always used the `M` dominant singular vectors of the Hankel matrix.

## Considered options

Measured on the C++ implementation for Example 2 of the paper, the sinc function and a Gaussian with `M` too small, and a damped sum with noise, each with several starting vectors.

- **Reproduce the order of Eigen's eigenvalue solver.** Rejected: it ties the port to the deflation order of one solver and returns wrong fits for some starting vectors.
- **Keep the `M` roots of largest modulus.** Rejected: it finds the signal roots of Example 2, which lie on the unit circle, but for decaying functions it is as poor as the old rule (Gaussian, `M = 8`: maximum error `2.8e-2` against `4.2e-8` for the truncated subspace).
- **Keep the `M` roots of largest weight**, with or without the norm of the Vandermonde column. Rejected: it needs a least-squares solve for all `k` roots, and in Example 2 it prefers roots near zero that the noise produces to the signal roots (maximum error up to `339` against `3.2`).

## Consequences

- The five extra Lanczos steps stay a private constant; they are what makes the `M` dominant directions accurate.
- Roots outside the unit disk, and negative real roots for real samples, are still discarded after the truncation and are not replaced, so a fit may have fewer than `M` terms. (Since ADR 0007 negative real roots are put back after a miss, and split.) (Since ADR 0009 a root outside the unit disk is discarded only when its growth `|z|^(N-1)` leaves the range of the scalar.)
- Example 2 is compared with the regenerated fixtures by the end-to-end criterion of ADR 0001. The oracle uses Eigen's Jacobi SVD for `B` and the port uses faer's; an exception is made only if the port shows that it is needed.
- Fits with `k <= M` take the path of the C++ implementation unchanged, so all other fixtures remain valid.
