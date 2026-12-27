# Reorthogonalize a second time when the first pass cancels, and stop on a breakdown

The partial Lanczos bidiagonalization of the fast ESPRIT method orthogonalizes each new vector once against those before it, by classical Gram-Schmidt, as the C++ implementation does. When the products with the Hankel matrix `H` are proportional to one vector without any rounding error, the new vector is nothing but the rounding error of that one pass and is parallel to its predecessor; it was normalized all the same, the Lanczos vectors lost their orthogonality, the bidiagonalization took all the steps it was allowed, and the fit was an `Ok` that missed the samples. This is a breakdown. It was met with constant samples, `(-1)^k` and `i^k` when their number is the FFT length (issue #43), and with 16 constant samples and `window_len = 4`, the case ADR 0005 left open.

mxpfit makes a second pass when the first left the vector below `1/sqrt(2)` of the norm it had before the pass, the criterion of Daniel, Gragg, Kaufman and Stewart. When the second pass shrinks the vector below `1/sqrt(2)` again, the vector is taken to be zero and the bidiagonalization stops:

- a right vector that collapsed (`beta_k`) is dropped, and the Lanczos rank is `k`;
- a left vector that collapsed (`alpha_k`) is set to zero, with `alpha_k = 0`; the right vector of its step is kept, and the Lanczos rank is `k + 1`, unless the step meets the accuracy, in which case the bidiagonalization ends as it did before.

The right vector of a step whose left vector collapsed is kept because the Prony roots are taken from the right vectors and it is part of the row space of `H`: one mode then has the Lanczos rank 2, as it has with a number of samples that is zero padded.

A bidiagonalization that stopped on a breakdown is not restarted for it (ADR 0005): its right vectors span the row space already, and it has taken fewer steps than `H` has rows and columns. The one stop that has not is that of a left vector in the last step `H` allows, where the Lanczos rank `k + 1` is the smaller dimension of `H`. The number of steps does not tell it from a bidiagonalization that ran out of them, and the test of ADR 0005 decides as for any other. With more columns than rows the coefficient `beta` of the step that would follow is exactly zero, the left vector being zero, and there is no restart. With as many steps as columns the right vectors span every vector, breakdown or not, and the restart is needed: 16 constant samples with `window_len = 15`, two columns, are fitted by a restart that stops on a breakdown itself, at the Lanczos rank 1, and were an `Ok` with the error 1 or an `Error::NumericalBreakdown` when the restart was suppressed.

This is a departure: the C++ tree is retired and the oracle is not changed. A fit in which no first pass cancels takes the path of the oracle unchanged, to the last bit. (Since the norms of the Lanczos vectors are taken by pairwise summation, issue #99, it agrees up to rounding.)

## Considered options

Measured on a prototype (issue #52) with the three signals at FFT lengths from 16 to 256 in the four scalars and 20 starting vectors (189 fits per scalar and signal, of which `master` fitted 30 to 118), on 92 fits without a breakdown per scalar, on all fixtures and tests, and on the benchmark of Example 1. Every candidate repaired all 189 fits and passed every fixture with its present tolerance.

- **A second pass always.** Rejected: it changes nearly every fit within rounding (7 to 11 of 92 bit-identical) and costs up to 1.34 times, against a limit of 1.1.
- **A conditional second pass without a stop.** Rejected, though the fits are right and 78 to 80 of 92 are bit-identical: the collapsed left vector stays parallel to its predecessor and is normalized (`P^H P - I` of 1), and the fits are right only because the roots come from the right vectors and the next step meets the accuracy.
- **A stop when `alpha_k` or `beta_k` is at most `t * epsilon * ||H||_F`**, with or without the conditional second pass. Rejected: with `t = 1` it stops in fits without a breakdown and changes their Lanczos rank (15 to 5 for four modes with `eps = 1e-17`); with `t = 100` two kernel-level fixtures and one end-to-end fixture fail and single precision loses up to a factor 929; with `t = 1e4` double precision loses up to a factor 116. No threshold separates a breakdown from the small coefficients that the accuracy needs. The test of the second pass is relative to the vector itself and needs none.
- **`Error::NumericalBreakdown` when the loss of orthogonality is detected**, the documented limit kept otherwise. Not needed: it was the floor in case no candidate repaired the fits.
- **A random restart on breakdown**, as PROPACK and ARPACK make. Rejected: it serves the search for more singular triplets of a matrix of full rank; the Hankel matrix of a few terms has none to find.

## Consequences

- The fits whose first pass cancels without a breakdown change: those with an `eps` below the rounding errors, 12 to 14 of 92 per scalar in the prototype. Most get better (`f32`: `2.9e-3` to `8.8e-7`; `f64`: `6.3e-8` to `4.4e-16`); the worst ratio is 2.2, at rounding level. None of them stopped.
- No fixture changes, and no fixture checks the second pass or the stop.
- The cost is one more pass of classical Gram-Schmidt in the steps that cancel: at most 1.05 times in the benchmark of Example 1.
- The Lanczos rank is no longer always the number of steps after which the accuracy was reached: after a stop it counts the steps taken, one of which may have a zero coefficient `alpha` and a zero left vector.
- The consequence of ADR 0005 "the limit on constant samples at an FFT length stays" no longer holds, and the case it left open (16 samples, `window_len = 4`) is fitted, by a stop at the Lanczos rank 2.
- The constant `1/sqrt(2)` is private. The public API is unchanged: no field of `FastEspritFitInfo` and no variant of `Error` tells a fit that stopped on a breakdown, which is a right `Ok`.
- Real samples `(-1)^k` are still an `Ok` that misses them. Their bidiagonalization is sound after this change; the root `-1` is discarded as a negative real root of real samples, which is a rule of the root selection ported from the C++ version and not part of this decision. (No longer so since ADR 0007, which puts the root back and splits it.)
