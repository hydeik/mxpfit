# Put the negative real roots of real samples back after a miss, and split them

The fast ESPRIT method discards the negative real Prony roots of real samples before it solves for the weights, as the C++ implementation does: such a root has an exponent with the imaginary part `pi / delta` and no conjugate partner, so its term is not real. Samples that hold such a root, `(-1)^k` for one, were returned as an `Ok` with an error of about the size of the samples (issue #55), where the plain ESPRIT method fits them by splitting the root into two terms with conjugate exponents and half the weight each.

Most negative real roots do not belong to the samples. They appear when the Lanczos rank exceeds the number of terms: of 94 fits of the test suite with a negative real root in the unit disk, 74 have spurious ones only, and so do 8 of the 9 fits of Example 1. The modulus does not tell them apart (up to `0.9996` for a spurious root). The residual of the fit without them does.

mxpfit fits as before. Only when that fit discarded a negative real root, it looks for a miss, on the samples scaled by a power of two and with `tol = max(eps, u^(3/4))` for the machine epsilon `u`, the accuracy of a restart (ADR 0005):

1. The fit is a miss when its residual `max_k |f_k - fit_k|` exceeds `100 tol`.
2. After a miss the weights are solved for with every discarded negative real root put back. The roots whose term reaches `100 tol` on the grid are kept, `|w_j| max(1, |z_j|^(N-1)) >= 100 tol`; if some but not all are kept, the weights are solved for again with those.
3. The second fit is taken when its residual is at most one tenth of the first, and the roots kept are split as in `Esprit`. Otherwise, or when no root is kept, the first fit is returned.

`max_terms` bounds the Prony roots of a fit, and a split root counts once: a sum has at most `max_terms` terms plus one for each split root, and never more than `2 max_terms`. `FastEspritFitInfo::split_roots` is the number of roots split in the sum returned.

This is a departure: the C++ tree is retired and the oracle is not changed. A fit that discards no negative real root, or is not a miss, is bit-identical to the one before.

## Why these criteria

- **The maximum norm of the scaled samples.** The term of a decaying root sits in the first samples, and a 2-norm dilutes it with `N`. In the maximum norm the amplitude of a missing term appears in the residual nearly as it is, so one threshold serves the miss and the selection. The criterion depends neither on the size of the samples nor on `x0`.
- **The floor `u^(3/4)`.** Without it every fit with an `eps` below the rounding errors is a miss (residuals of up to `6e10 eps` in the test suite).
- **The factor 100.** With the floor the residual of the 74 fits is at most `15.4 tol`, that of the misses of the suite at least `1e4 tol`. A factor of 1000 would leave a root of amplitude 0.1 discarded in single precision with `eps = 1e-4`.
- **The term on the grid, not the weight.** Roots up to `|z| = 1 + sqrt(eps)` are kept, and the last sample of such a term exceeds its weight by `|z|^(N-1)`, about `7e8` for `eps = 1e-4` and `N = 2048`. (Since ADR 0009 the bound `1 + sqrt(eps)` is gone and a root is kept up to the range of the scalar; the criterion is the same.)
- **One tenth, not "smaller".** More columns nearly always lower a least-squares residual a little, so "smaller" would let spurious roots into fits whose residual is large for another reason. In the scenarios of the prototype, whose rule took any smaller residual and selected by the weight, 66 second fits were taken. In 54 of them the residual falls to at most 0.081 of the first, and in the other 12 to 0.43 or more. The largest accepted ratio, close to the limit, is that of 12 terms cut to 8 in single precision with noise of `1e-3`; the next is 0.033. The 12 that one tenth refuses are three terms plus `0.3 (-1)^k` cut to a maximum of 3 or 4.

## Considered options

Measured on a prototype (issue #63, branch `prototype/negative-real-roots`).

- **Split every negative real root, as `Esprit` does.** Rejected: it adds two terms to each of the 12 fixture fits with a spurious root, so that the oracle comparison fails on the number of terms, and pairs of meaningless terms to ordinary fits.
- **Select by the weight:** keep the roots through the solve for the weights and discard those with a weight below `eps`. Rejected: fixtures of the oracle fail (9 terms against 7), also with the threshold `100 max(eps, u^(3/4))` (19 against 17). The weight of a spurious root exceeds `eps` where `eps` is below the accuracy a fit can reach, and the extra columns disturb the solve (from 1 to 23 iterations, and a residual from `5.5e-13` to `1.0e-9`, in the fixture with `eps = 1e-14`). Solving again after the selection fails as well and costs 20 to 30 % on Example 1 for `N` from 2048 to 8192.
- **Keep the documented limit.** Rejected: a wrong sum returned as an `Ok` cannot be noticed by the caller.
- **Return an error or a flag after a miss.** Rejected: the detection costs the same residual, and the roots that repair the fit are at hand.
- **Count a split root twice against `max_terms`, and drop other roots or refuse the split.** Rejected: dropping needs a rule for the roots that give way and one more solve, and refusing leaves a miss in the fits that are cut. What the maximum limits is the size of the eigenvalue problem, to which a split adds nothing. Renaming it to `max_roots` breaks the public API for an exception.
- **Report discarded roots, or a miss that remains, in `FastEspritFitInfo`.** Rejected: discarded roots are nearly always spurious and would be a false alarm, and as the residual is taken only when a root was discarded, a flag that is `false` would not mean that there is no miss. (The last reason no longer holds since ADR 0010: the residual is taken in every fit, and `FastEspritFitInfo` reports it. There is still no flag.)
- **Skip the test when the maximum number of terms cuts the fit.** Rejected: such fits can hold a root of the samples, and a false detection costs one or two solves for the weights only.
- **Give `Esprit` the same rule.** Rejected: `Esprit` is the reference, and the way to fit a root below the threshold. With the rule, 48 of 192 fits of a sum plus `c (-1)^k`, `c` from `1e-8` to `1e-2`, get a residual more than 10 times larger. Its spurious pairs (in 101 of 384 fits of samples without a negative real root) cost terms, not accuracy on the grid. It keeps splitting every negative real root. (`Espira`, ADRs 0011 and 0012, is a reference too and splits every negative real root as well.)

## Consequences

- No fixture and no tolerance changes, and no fixture checks a second fit.
- A smaller limit stays: a negative real root whose term is below the threshold is discarded, and the error of such an `Ok` can reach `100 max(eps, u^(3/4))` relative to the largest sample, not `eps`. `Esprit`, or a fit in a complex scalar, picks up such a root.
- A miss can remain, where no root is kept or the second fit is refused, as in the 12 cases above. It is an `Ok` that nothing reports; a caller who needs to know evaluates the sum on the grid. (Since ADR 0010 `FastEspritFitInfo` reports the residual of every fit.)
- When the second fit is taken and one of its weights overflows as it is scaled back to the size of the samples or shifted by `x0`, the fit is `Error::NumericalBreakdown`. The first fit is not returned in its place, also where its weights are finite: it is known to miss the samples.
- In a fit that is cut, a negative real root that does not belong to the samples can be put back: 12 terms cut to 8 go from 7 terms and an error of `1.5e-2` to 9 terms and `3.5e-4`.
- The two terms of a split root oscillate at the Nyquist frequency of the grid. The accuracy of a fit holds on the grid; between its points a split root that does not belong to the samples gives no guarantee. `split_roots > 0` tells the caller.
- A caller that allocates for `max_terms` terms has to allow for `2 max_terms`.
- The cost is one residual in each fit that discards a negative real root: 2 to 5 % on Example 1 for `N <= 16384`, within the noise of the measurement above. After a miss, one or two more solves for the weights. (Since ADR 0010 every fit takes the residual, whether it discards such a root or not.)
- `FastEspritFitInfo` is `#[non_exhaustive]`, so the new field does not break the public API.
- The last consequence of ADR 0006, that real samples `(-1)^k` are an `Ok` that misses them, no longer holds once this is implemented.
