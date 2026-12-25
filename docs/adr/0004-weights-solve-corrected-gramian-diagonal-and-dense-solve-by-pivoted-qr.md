# Weights solve: corrected Gramian diagonal, and a dense solve by pivoted QR and SVD

The weights of a fitted exponential sum are the least-squares solution of a Vandermonde system in the Prony roots. mxpfit solves it by a conjugate gradient iteration preconditioned with the `L D L^H` factorization of the Gramian (Algorithm C of Demeure 1989) and falls back to a dense solve when the iteration does not converge. Both parts differ from the original C++ implementation, in two different ways.

**The diagonal of the Gramian factorization is corrected (a correction).** For a root `z_k` with `|1 - |z_k|^2| < cbrt(eps)`, mxpfit computes `sigma_k^2 = h_kk - sum_{j<k} |L(k,j)|^2 D(j)`, with `h_kk` the diagonal entry of the Gramian, and the quotient formula otherwise. The C++ implementation departed from Algorithm C twice: the sum used `real(ldlt(k, k))`, which is not yet set, in place of `sigma_j^2`, and the branch was taken only for a difference that is exactly zero, so that next to the unit circle the quotient is rounding noise and the iteration fails (`1 - |z| <= 1e-7` in double precision, `<= 1e-5` in single precision). It is treated as a defect: the oracle receives the same correction. With this threshold the weights of the existing kernel fixtures are unchanged to the last bit. (Since ADR 0008 the factorization of single precision fits runs in `f64`, with the `eps` of that precision in the threshold, and the iteration gives up after 5 iterations.)

**The dense solve is faer's column-pivoted QR, then faer's SVD of the triangular factor, truncated by the rule of Eigen's `SVDBase::rank()`** (singular values below `max(n * eps * s_max, min)` are dropped) **(a departure).** The C++ implementation uses Eigen's Jacobi SVD. The oracle keeps it, so this path is compared with the oracle on the rank and on the fitted values, not on the weights. (Since ADR 0009 the columns of the Vandermonde matrix are divided by their largest modulus before the factorization.)

## Considered options

For the diagonal:

- **Reproduce the formula of the C++ implementation.** Rejected: a well conditioned system with roots on the unit circle, or within `1e-7` of it in double precision (`1e-5` in single precision), always falls back to the dense solve. Example 2 of the paper, whose exact roots lie on the unit circle, escapes the fallback only because the noise moves the fitted roots about `1e-6` away from it; the quotient is inaccurate there all the same (the error estimate of the iteration is `1e-11` to `4e-9` in double precision, against `4e-15` to `5e-13` with the correction, and single precision needs 1 to 3 iterations where the correction mostly needs none).
- **Correct the port only and leave the oracle as it is.** Rejected: the port would then take another path than the oracle for these roots, and no fixture could check it.

For the dense solve, measured on 24 systems run through the oracle:

- **faer's SVD alone.** Rejected: in single precision its smallest singular values are wrong by about `100 eps * s_max`, so it drops one or two terms the oracle keeps in 6 of 12 cases.
- **Column-pivoted QR without truncation.** Rejected: the weights blow up on a rank deficient system.
- **mxpfit's own one-sided Jacobi SVD.** Rejected: 5 to 80 times slower, and it runs to its sweep limit on a matrix that is rank deficient to working precision.

## Consequences

- The fallback is a main path, above all in single precision, so the dense solve is covered by fixtures of its own.
- The correction is checked independently of the oracle: `L D L^H` must reproduce the Gramian computed in closed form for roots on the unit circle, on both sides of the threshold and well inside the disk, and known weights must be recovered by the iteration without the fallback.
- On systems with a condition number of `1e13` and above the dense solve is compared with the oracle by its residual only (the bounds are in ADR 0001).
- The complete list of corrections and departures is kept in the crate documentation ("Differences from the C++ version"), not in an ADR.
