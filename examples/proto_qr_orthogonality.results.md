# Results: can the loss of orthogonality of the updated QR be detected and repaired cheaply?

Prototype for [#170](https://github.com/hydeik/mxpfit/issues/170) of 2026-12-29, on top of `prototype/fast-espira` (6b386b8). Apple M4 Pro, one thread. Not to be merged. No method is chosen here.

`u` is the machine epsilon of the type, `K` the stored matrix for `Q^H Q`, `K = S^H S`, `eta = |S^-H (K - Q^H Q) S^-1|_F`, which bounds the relative error of every singular value of `R`. The true errors are computed in double precision in every step.

## Answers

1. **Cause.** `K` becomes nearly singular while its smallest pivot stays above the threshold `1e-2`, so no rebuild is triggered. The smallest eigenvalue fell to `2e-16` (`Complex<f64>`, Dirichlet kernel) and `3e-11` (`f64`, Bessel). The zeros stored in `K` are not the main cause: with `Q^H v` stored the breakdown remains.
2. **Detection.** `lambda = 1 / (trace(K^-1) - (m - 1))` is a lower bound of the smallest eigenvalue of `K`, as its eigenvalues are at most one up to rounding. It costs `O(m^3)` and nothing in `N`. With a rebuild below `1e-2` no fit had `eta > 1e4 u`, in any of the configurations with this test: 504 fits and 4900 to 10500 steps for each type and configuration.
3. **Repair.** A rebuild from the columns of `L` was needed in 1 to 4 % of the steps for `1e-2`, and in 8 to 17 % for `1e-1`. A Cholesky QR of `Q` is no clear gain, and still needs the rebuild when `K` is singular.
4. **Cost.** Test and rebuild, with `Q^H v` stored, take the median gain over a new QR in every step from 1.70 to 1.61 (`f64` and `Complex<f64>`, I and II, `N >= 1000`).

## Caveats

- **The least gain of the map (1.5) is met only for the pooled median.** By type and variant it is 1.44 and 1.29 for `f64` (I, II), 2.21 and 1.67 for `Complex<f64>`. The gain grows with `N` and the number of points; the choice of the samples decides the median. For `N = 120` the update is up to 7 % slower than the new QR, but faster than the present code.
- **The QR of faer cannot serve as the new QR as it is.** `qr::no_pivoting` skips a column whose rest is below about `16 (N - row) u` times its norm. Small singular values are lost: errors of 500 to 7500 `u |L|` in `|L w|`. The block size does not matter. The unblocked Householder QR of the prototype has an excess of at most 5 `u |L|`. A blocked one of our own was not written, so its speed is not known; that of faer was not faster below `N = 16384`.
- **The observation of #164 was not reproduced as stated.** The Dirichlet kernel in `f64` with `eps` of `1e-10` and `1e-17` had `|K - Q^H Q| <= 5e-15` in every step here. The breakdown did show for the samples named above.
- **`|L w|` shows none of this**: its excess is at most 5.5 `u |L|` in all configurations with an updated QR.
- For `Complex<f32>` and peaks on DFT frequencies the singular values of `R` are off by up to 69 `u` for `1e-2`, 5 `u` for `1e-1` and 3 `u` for a new QR.
- Only arm64 and ESPIRA-I for the errors. The accuracy of whole fits belongs to #169. No timings in single precision.

## Existing tests

With `PROTO="2 1 0 1 1 1 2"` (Cholesky QR, threshold `1e-2`): 468 of 470 pass. `analytic_functions_are_fitted::f32` and `the_selection_stops_at_eps_in_all_scalars` fail. The first fails with a new QR in every step as well; the second was not run with it.

## Largest errors, samples moved by about one unit in the last place

`compare TYPE 4 INDEX`:

```text
c32|stored, lambda 1e-1, CholQR|gap 4e-6|eta/u 1.5e2 (random 11)|fits with eta > 1e4 u 0|L-QG 2|sigma err 10.7|excess 3.4|lambda 1e-1|probe/eta >= 0.46|rebuilds 8 repairs 725 of 9331|passes 1.90|failed 0
c32|zeros, lambda 1e-2|gap 3e-5|eta/u 1.2e3 (peaks on bins)|fits with eta > 1e4 u 0|L-QG 1|sigma err 95.2|excess 4.8|lambda 1e-2|probe/eta >= 0.16|rebuilds 66 repairs 0 of 9301|passes 1.90|failed 0
c32|stored, lambda 1e-2|gap 2e-6|eta/u 1.7e2 (peaks on bins)|fits with eta > 1e4 u 0|L-QG 1|sigma err 69.2|excess 3.2|lambda 1e-2|probe/eta >= 0.03|rebuilds 70 repairs 0 of 9317|passes 1.90|failed 0
c32|stored, lambda 1e-1|gap 2e-6|eta/u 4.6e1 (dirichlet)|fits with eta > 1e4 u 0|L-QG 1|sigma err 5.1|excess 3.2|lambda 1e-1|probe/eta >= 1.00|rebuilds 725 repairs 0 of 9304|passes 1.88|failed 0
c32|stored, lambda 1e-2, CholQR|gap 5e-6|eta/u 1.5e2 (random 14)|fits with eta > 1e4 u 0|L-QG 1|sigma err 35.6|excess 3.3|lambda 1e-2|probe/eta >= 0.39|rebuilds 9 repairs 74 of 9337|passes 1.90|failed 0
c64|stored, lambda 1e-1, CholQR|gap 9e-15|eta/u 6.0e1 (dirichlet)|fits with eta > 1e4 u 0|L-QG 2|sigma err 17.7|excess 4.6|lambda 1e-1|probe/eta >= 1.00|rebuilds 14 repairs 895 of 10506|passes 1.91|failed 0
c64|zeros, lambda 1e-2|gap 1e-14|eta/u 1.6e2 (random 13)|fits with eta > 1e4 u 0|L-QG 2|sigma err 24.6|excess 3.9|lambda 1e-2|probe/eta >= 0.07|rebuilds 136 repairs 0 of 10510|passes 1.91|failed 0
c64|stored, lambda 1e-2|gap 9e-15|eta/u 1.6e2 (random 17)|fits with eta > 1e4 u 0|L-QG 2|sigma err 25.5|excess 4.6|lambda 1e-2|probe/eta >= 0.10|rebuilds 132 repairs 0 of 10484|passes 1.91|failed 0
c64|stored, lambda 1e-1|gap 9e-15|eta/u 7.1e1 (dirichlet)|fits with eta > 1e4 u 0|L-QG 1|sigma err 16.1|excess 4.6|lambda 1e-1|probe/eta >= 1.00|rebuilds 892 repairs 0 of 10505|passes 1.89|failed 0
c64|stored, lambda 1e-2, CholQR|gap 9e-15|eta/u 1.6e2 (random 17)|fits with eta > 1e4 u 0|L-QG 2|sigma err 24.6|excess 4.6|lambda 1e-2|probe/eta >= 0.10|rebuilds 13 repairs 134 of 10505|passes 1.91|failed 0
f32|stored, lambda 1e-1, CholQR|gap 4e-6|eta/u 6.8e1 (dirichlet)|fits with eta > 1e4 u 0|L-QG 1|sigma err 8.3|excess 3.8|lambda 1e-1|probe/eta >= 1.00|rebuilds 3 repairs 765 of 4900|passes 1.90|failed 0
f32|zeros, lambda 1e-2|gap 3e-6|eta/u 1.7e2 (random 17)|fits with eta > 1e4 u 0|L-QG 1|sigma err 17.6|excess 4.8|lambda 1e-2|probe/eta >= 0.08|rebuilds 173 repairs 0 of 4898|passes 1.89|failed 0
f32|stored, lambda 1e-2|gap 3e-6|eta/u 1.5e2 (random 17)|fits with eta > 1e4 u 0|L-QG 1|sigma err 14.6|excess 3.8|lambda 1e-2|probe/eta >= 0.12|rebuilds 170 repairs 0 of 4893|passes 1.89|failed 0
f32|stored, lambda 1e-1|gap 4e-6|eta/u 5.8e1 (dirichlet)|fits with eta > 1e4 u 0|L-QG 1|sigma err 8.0|excess 5.5|lambda 1e-1|probe/eta >= 1.00|rebuilds 782 repairs 0 of 4902|passes 1.87|failed 0
f32|stored, lambda 1e-2, CholQR|gap 4e-6|eta/u 1.8e2 (dirichlet)|fits with eta > 1e4 u 0|L-QG 1|sigma err 14.6|excess 3.8|lambda 1e-2|probe/eta >= 0.12|rebuilds 3 repairs 174 of 4896|passes 1.90|failed 0
f64|stored, lambda 1e-1, CholQR|gap 1e-14|eta/u 6.4e1 (dirichlet)|fits with eta > 1e4 u 0|L-QG 2|sigma err 23.6|excess 4.6|lambda 1e-1|probe/eta >= 1.00|rebuilds 6 repairs 920 of 5548|passes 1.91|failed 0
f64|zeros, lambda 1e-2|gap 5e-15|eta/u 2.0e2 (random 1)|fits with eta > 1e4 u 0|L-QG 1|sigma err 27.3|excess 4.2|lambda 1e-2|probe/eta >= 0.12|rebuilds 207 repairs 0 of 5540|passes 1.90|failed 0
f64|stored, lambda 1e-2|gap 5e-15|eta/u 1.4e2 (random 1)|fits with eta > 1e4 u 0|L-QG 1|sigma err 26.4|excess 4.6|lambda 1e-2|probe/eta >= 0.08|rebuilds 208 repairs 0 of 5546|passes 1.90|failed 0
f64|stored, lambda 1e-1|gap 4e-15|eta/u 5.1e1 (dirichlet)|fits with eta > 1e4 u 0|L-QG 1|sigma err 20.2|excess 4.6|lambda 1e-1|probe/eta >= 1.00|rebuilds 918 repairs 0 of 5546|passes 1.89|failed 0
f64|stored, lambda 1e-2, CholQR|gap 4e-15|eta/u 1.8e2 (random 1)|fits with eta > 1e4 u 0|L-QG 2|sigma err 26.4|excess 4.6|lambda 1e-2|probe/eta >= 0.08|rebuilds 6 repairs 206 of 5540|passes 1.91|failed 0
```

All configurations, one trial, `compare TYPE 1`:

```text
c32|fresh|gap 0e0|eta/u 0.0e0 (random 23)|fits with eta > 1e4 u 0|L-QG 0|sigma err 3.2|excess 3.2|lambda 1e0|probe/eta >= 1.00|rebuilds 0 repairs 0 of 2343|passes 0.00|failed 0
c32|fresh blocked|gap 0e0|eta/u 0.0e0 (random 17)|fits with eta > 1e4 u 0|L-QG 0|sigma err 2392.2|excess 2146.8|lambda 1e0|probe/eta >= 1.00|rebuilds 0 repairs 0 of 3156|passes 0.00|failed 0
c32|zeros, pivot 1e-2 (#164)|gap 2e-6|eta/u 4.2e2 (peaks on bins)|fits with eta > 1e4 u 0|L-QG 1|sigma err 202.2|excess 4.8|lambda 2e-3|probe/eta >= 0.62|rebuilds 3 repairs 0 of 2322|passes 1.90|failed 0
c32|zeros, strict stop|gap 2e-6|eta/u 4.1e2 (peaks on bins)|fits with eta > 1e4 u 0|L-QG 1|sigma err 202.2|excess 4.8|lambda 2e-3|probe/eta >= 0.62|rebuilds 3 repairs 0 of 2295|passes 1.91|failed 0
c32|zeros, lambda 1e-2|gap 2e-6|eta/u 2.7e2 (peaks on bins)|fits with eta > 1e4 u 0|L-QG 1|sigma err 95.2|excess 4.8|lambda 1e-2|probe/eta >= 0.38|rebuilds 15 repairs 0 of 2325|passes 1.90|failed 0
c32|stored, pivot 1e-2|gap 1e-6|eta/u 3.1e2 (peaks on bins)|fits with eta > 1e4 u 0|L-QG 1|sigma err 154.6|excess 2.5|lambda 2e-3|probe/eta >= 0.24|rebuilds 6 repairs 0 of 2337|passes 1.90|failed 0
c32|stored, lambda 1e-4|gap 1e-6|eta/u 3.1e2 (peaks on bins)|fits with eta > 1e4 u 0|L-QG 1|sigma err 154.7|excess 2.5|lambda 2e-3|probe/eta >= 0.24|rebuilds 3 repairs 0 of 2343|passes 1.91|failed 0
c32|stored, lambda 1e-2|gap 1e-6|eta/u 1.6e2 (peaks on bins)|fits with eta > 1e4 u 0|L-QG 1|sigma err 67.2|excess 2.5|lambda 1e-2|probe/eta >= 0.04|rebuilds 15 repairs 0 of 2325|passes 1.90|failed 0
c32|stored, lambda 1e-1|gap 2e-6|eta/u 4.2e1 (dirichlet)|fits with eta > 1e4 u 0|L-QG 1|sigma err 3.2|excess 2.5|lambda 1e-1|probe/eta >= 1.00|rebuilds 186 repairs 0 of 2337|passes 1.88|failed 0
c32|stored, lambda 1e-2, CholQR|gap 1e-6|eta/u 8.9e1 (peaks on bins)|fits with eta > 1e4 u 0|L-QG 1|sigma err 35.4|excess 2.5|lambda 1e-2|probe/eta >= 1.00|rebuilds 3 repairs 15 of 2325|passes 1.90|failed 0
c32|stored, lambda 1e-1, CholQR|gap 4e-6|eta/u 5.8e1 (dirichlet)|fits with eta > 1e4 u 0|L-QG 1|sigma err 5.5|excess 2.5|lambda 1e-1|probe/eta >= 1.00|rebuilds 0 repairs 177 of 2328|passes 1.90|failed 0
c32|stored, strict, lambda 1e-1|gap 2e-6|eta/u 4.2e1 (dirichlet)|fits with eta > 1e4 u 0|L-QG 1|sigma err 3.2|excess 2.5|lambda 1e-1|probe/eta >= 1.00|rebuilds 183 repairs 0 of 2334|passes 1.88|failed 0
c32|K formed anew, pivot 1e-2|gap 4e-6|eta/u 6.9e2 (random 19)|fits with eta > 1e4 u 0|L-QG 1|sigma err 13.7|excess 4.1|lambda 2e-3|probe/eta >= 0.26|rebuilds 0 repairs 0 of 2343|passes 1.90|failed 0
c64|fresh|gap 0e0|eta/u 0.0e0 (white noise)|fits with eta > 1e4 u 0|L-QG 0|sigma err 16.5|excess 3.6|lambda 1e0|probe/eta >= 1.00|rebuilds 0 repairs 0 of 2629|passes 0.00|failed 0
c64|fresh blocked|gap 0e0|eta/u 0.0e0 (dirichlet)|fits with eta > 1e4 u 0|L-QG 0|sigma err 695.2|excess 501.1|lambda 1e0|probe/eta >= 1.00|rebuilds 0 repairs 0 of 2679|passes 0.00|failed 0
c64|zeros, pivot 1e-2 (#164)|gap 6e-4|eta/u 1.0e16 (dirichlet)|fits with eta > 1e4 u 4|L-QG 1|sigma err 1773026.5|excess 3.9|lambda 2e-16|probe/eta >= 0.07|rebuilds 3 repairs 0 of 2630|passes 1.91|failed 0
c64|zeros, strict stop|gap 1e-13|eta/u 2.1e13 (sinc)|fits with eta > 1e4 u 4|L-QG 1|sigma err 70.1|excess 3.9|lambda 7e-14|probe/eta >= 0.17|rebuilds 4 repairs 0 of 2630|passes 1.92|failed 0
c64|zeros, lambda 1e-2|gap 9e-15|eta/u 1.2e2 (random 1)|fits with eta > 1e4 u 0|L-QG 1|sigma err 24.1|excess 3.9|lambda 1e-2|probe/eta >= 0.38|rebuilds 36 repairs 0 of 2635|passes 1.91|failed 0
c64|stored, pivot 1e-2|gap 9e-15|eta/u 3.2e11 (dirichlet)|fits with eta > 1e4 u 4|L-QG 1|sigma err 48.7|excess 2.9|lambda 3e-12|probe/eta >= 0.10|rebuilds 5 repairs 0 of 2624|passes 1.91|failed 0
c64|stored, lambda 1e-4|gap 9e-15|eta/u 3.9e2 (random 29)|fits with eta > 1e4 u 0|L-QG 1|sigma err 48.7|excess 2.9|lambda 2e-3|probe/eta >= 0.10|rebuilds 11 repairs 0 of 2624|passes 1.91|failed 0
c64|stored, lambda 1e-2|gap 9e-15|eta/u 1.5e2 (random 20)|fits with eta > 1e4 u 0|L-QG 1|sigma err 24.6|excess 2.9|lambda 1e-2|probe/eta >= 0.10|rebuilds 32 repairs 0 of 2616|passes 1.91|failed 0
c64|stored, lambda 1e-1|gap 9e-15|eta/u 7.1e1 (dirichlet)|fits with eta > 1e4 u 0|L-QG 1|sigma err 13.1|excess 2.9|lambda 1e-1|probe/eta >= 1.00|rebuilds 223 repairs 0 of 2622|passes 1.89|failed 0
c64|stored, lambda 1e-2, CholQR|gap 9e-15|eta/u 1.5e2 (random 20)|fits with eta > 1e4 u 0|L-QG 2|sigma err 22.8|excess 2.9|lambda 1e-2|probe/eta >= 0.10|rebuilds 3 repairs 33 of 2625|passes 1.91|failed 0
c64|stored, lambda 1e-1, CholQR|gap 9e-15|eta/u 5.5e1 (dirichlet)|fits with eta > 1e4 u 0|L-QG 2|sigma err 13.1|excess 2.9|lambda 1e-1|probe/eta >= 1.00|rebuilds 3 repairs 221 of 2625|passes 1.91|failed 0
c64|stored, strict, lambda 1e-1|gap 9e-15|eta/u 7.1e1 (dirichlet)|fits with eta > 1e4 u 0|L-QG 1|sigma err 13.1|excess 2.9|lambda 1e-1|probe/eta >= 1.00|rebuilds 223 repairs 0 of 2622|passes 1.89|failed 0
c64|K formed anew, pivot 1e-2|gap 9e-15|eta/u 1.9e7 (dirichlet)|fits with eta > 1e4 u 2|L-QG 1|sigma err 970492.1|excess 3.0|lambda 4e-16|probe/eta >= 1.00|rebuilds 4 repairs 0 of 2623|passes 1.91|failed 0
f32|fresh|gap 0e0|eta/u 0.0e0 (dirichlet)|fits with eta > 1e4 u 0|L-QG 0|sigma err 3.4|excess 2.4|lambda 1e0|probe/eta >= 1.00|rebuilds 0 repairs 0 of 1236|passes 0.00|failed 0
f32|fresh blocked|gap 0e0|eta/u 0.0e0 (random 8)|fits with eta > 1e4 u 0|L-QG 0|sigma err 5881.4|excess 7542.0|lambda 1e0|probe/eta >= 1.00|rebuilds 0 repairs 0 of 1635|passes 0.00|failed 0
f32|zeros, pivot 1e-2 (#164)|gap 1e-6|eta/u 7.8e2 (random 21)|fits with eta > 1e4 u 0|L-QG 1|sigma err 14.8|excess 2.4|lambda 3e-4|probe/eta >= 0.15|rebuilds 6 repairs 0 of 1215|passes 1.89|failed 0
f32|zeros, strict stop|gap 1e-6|eta/u 7.7e2 (random 21)|fits with eta > 1e4 u 0|L-QG 1|sigma err 14.8|excess 2.4|lambda 3e-4|probe/eta >= 0.15|rebuilds 6 repairs 0 of 1215|passes 1.90|failed 0
f32|zeros, lambda 1e-2|gap 2e-6|eta/u 1.4e2 (random 24)|fits with eta > 1e4 u 0|L-QG 1|sigma err 14.6|excess 4.8|lambda 1e-2|probe/eta >= 0.35|rebuilds 45 repairs 0 of 1218|passes 1.89|failed 0
f32|stored, pivot 1e-2|gap 1e-6|eta/u 2.9e3 (random 21)|fits with eta > 1e4 u 0|L-QG 1|sigma err 14.9|excess 2.2|lambda 3e-4|probe/eta >= 0.35|rebuilds 6 repairs 0 of 1221|passes 1.89|failed 0
f32|stored, lambda 1e-4|gap 1e-6|eta/u 6.1e3 (peaks on bins)|fits with eta > 1e4 u 0|L-QG 1|sigma err 2578.0|excess 4.2|lambda 3e-4|probe/eta >= 0.35|rebuilds 0 repairs 0 of 1221|passes 1.90|failed 0
f32|stored, lambda 1e-2|gap 1e-6|eta/u 6.6e1 (random 6)|fits with eta > 1e4 u 0|L-QG 1|sigma err 14.6|excess 2.2|lambda 1e-2|probe/eta >= 1.00|rebuilds 39 repairs 0 of 1221|passes 1.89|failed 0
f32|stored, lambda 1e-1|gap 1e-6|eta/u 4.7e1 (dirichlet)|fits with eta > 1e4 u 0|L-QG 1|sigma err 3.1|excess 2.2|lambda 1e-1|probe/eta >= 1.00|rebuilds 195 repairs 0 of 1221|passes 1.87|failed 0
f32|stored, lambda 1e-2, CholQR|gap 2e-6|eta/u 9.4e1 (random 19)|fits with eta > 1e4 u 0|L-QG 1|sigma err 14.6|excess 2.2|lambda 1e-2|probe/eta >= 1.00|rebuilds 0 repairs 39 of 1221|passes 1.89|failed 0
f32|stored, lambda 1e-1, CholQR|gap 3e-6|eta/u 5.2e1 (dirichlet)|fits with eta > 1e4 u 0|L-QG 1|sigma err 7.3|excess 3.6|lambda 1e-1|probe/eta >= 1.00|rebuilds 0 repairs 186 of 1227|passes 1.90|failed 0
f32|stored, strict, lambda 1e-1|gap 1e-6|eta/u 4.7e1 (dirichlet)|fits with eta > 1e4 u 0|L-QG 1|sigma err 3.1|excess 2.2|lambda 1e-1|probe/eta >= 1.00|rebuilds 195 repairs 0 of 1221|passes 1.87|failed 0
f32|K formed anew, pivot 1e-2|gap 3e-6|eta/u 1.4e3 (bessel)|fits with eta > 1e4 u 0|L-QG 1|sigma err 9.6|excess 3.9|lambda 3e-4|probe/eta >= 0.29|rebuilds 6 repairs 0 of 1227|passes 1.90|failed 0
f64|fresh|gap 0e0|eta/u 0.0e0 (white noise)|fits with eta > 1e4 u 0|L-QG 0|sigma err 23.1|excess 5.0|lambda 1e0|probe/eta >= 1.00|rebuilds 0 repairs 0 of 1387|passes 0.00|failed 0
f64|fresh blocked|gap 0e0|eta/u 0.0e0 (dirichlet)|fits with eta > 1e4 u 0|L-QG 0|sigma err 498.4|excess 471.9|lambda 1e0|probe/eta >= 1.00|rebuilds 0 repairs 0 of 1395|passes 0.00|failed 0
f64|zeros, pivot 1e-2 (#164)|gap 7e-10|eta/u 3.4e10 (bessel)|fits with eta > 1e4 u 1|L-QG 1|sigma err 21.2|excess 4.2|lambda 3e-11|probe/eta >= 0.12|rebuilds 17 repairs 0 of 1385|passes 1.91|failed 0
f64|zeros, strict stop|gap 5e-15|eta/u 3.2e10 (bessel)|fits with eta > 1e4 u 1|L-QG 1|sigma err 21.2|excess 4.2|lambda 3e-11|probe/eta >= 0.12|rebuilds 17 repairs 0 of 1387|passes 1.91|failed 0
f64|zeros, lambda 1e-2|gap 5e-15|eta/u 1.1e2 (random 29)|fits with eta > 1e4 u 0|L-QG 1|sigma err 21.2|excess 4.2|lambda 1e-2|probe/eta >= 0.12|rebuilds 53 repairs 0 of 1386|passes 1.90|failed 0
f64|stored, pivot 1e-2|gap 4e-15|eta/u 2.9e11 (sinc)|fits with eta > 1e4 u 2|L-QG 1|sigma err 18.7|excess 4.6|lambda 5e-12|probe/eta >= 0.08|rebuilds 17 repairs 0 of 1384|passes 1.91|failed 0
f64|stored, lambda 1e-4|gap 4e-15|eta/u 3.9e3 (random 21)|fits with eta > 1e4 u 0|L-QG 1|sigma err 902.7|excess 4.6|lambda 3e-4|probe/eta >= 0.08|rebuilds 9 repairs 0 of 1390|passes 1.91|failed 0
f64|stored, lambda 1e-2|gap 5e-15|eta/u 1.4e2 (random 24)|fits with eta > 1e4 u 0|L-QG 1|sigma err 18.7|excess 4.6|lambda 1e-2|probe/eta >= 0.08|rebuilds 54 repairs 0 of 1387|passes 1.90|failed 0
f64|stored, lambda 1e-1|gap 4e-15|eta/u 4.6e1 (dirichlet)|fits with eta > 1e4 u 0|L-QG 1|sigma err 17.0|excess 4.6|lambda 1e-1|probe/eta >= 1.00|rebuilds 232 repairs 0 of 1389|passes 1.89|failed 0
f64|stored, lambda 1e-2, CholQR|gap 4e-15|eta/u 1.4e2 (random 24)|fits with eta > 1e4 u 0|L-QG 1|sigma err 18.7|excess 4.6|lambda 1e-2|probe/eta >= 0.08|rebuilds 2 repairs 52 of 1387|passes 1.91|failed 0
f64|stored, lambda 1e-1, CholQR|gap 4e-15|eta/u 4.0e1 (random 29)|fits with eta > 1e4 u 0|L-QG 2|sigma err 15.3|excess 4.6|lambda 1e-1|probe/eta >= 1.00|rebuilds 2 repairs 231 of 1389|passes 1.91|failed 0
f64|stored, strict, lambda 1e-1|gap 4e-15|eta/u 4.6e1 (dirichlet)|fits with eta > 1e4 u 0|L-QG 1|sigma err 17.0|excess 4.6|lambda 1e-1|probe/eta >= 1.00|rebuilds 232 repairs 0 of 1389|passes 1.89|failed 0
f64|K formed anew, pivot 1e-2|gap 4e-15|eta/u 9.3e4 (sinc)|fits with eta > 1e4 u 1|L-QG 1|sigma err 20.7|excess 3.1|lambda 5e-12|probe/eta >= 1.00|rebuilds 17 repairs 0 of 1392|passes 1.91|failed 0
```

## Median time of a fit in ms, support points in parentheses

`timing TYPE` and `timing TYPE 0,2,4,7,9`:

```text
f64|1/(1+x)|I|svd 0.036 (6)|fresh 0.027 (6)|fresh blocked 0.030 (6)|zeros, pivot 1e-2 (#164) 0.029 (6)|stored, lambda 1e-2 0.029 (6)|stored, lambda 1e-1 0.030 (6)|stored, lambda 1e-1, CholQR 0.030 (6)
f64|1/(1+x)|II|svd 0.048 (6)|fresh 0.039 (6)|fresh blocked 0.042 (6)|zeros, pivot 1e-2 (#164) 0.041 (6)|stored, lambda 1e-2 0.041 (6)|stored, lambda 1e-1 0.042 (6)|stored, lambda 1e-1, CholQR 0.042 (6)
f64|noise N=200 M=20|I|svd 0.598 (22)|fresh 0.423 (22)|fresh blocked 0.490 (22)|zeros, pivot 1e-2 (#164) 0.402 (22)|stored, lambda 1e-2 0.411 (22)|stored, lambda 1e-1 0.429 (22)|stored, lambda 1e-1, CholQR 0.420 (22)
f64|noise N=200 M=20|II|svd 0.742 (22)|fresh 0.567 (22)|fresh blocked 0.635 (22)|zeros, pivot 1e-2 (#164) 0.548 (22)|stored, lambda 1e-2 0.555 (22)|stored, lambda 1e-1 0.573 (22)|stored, lambda 1e-1, CholQR 0.565 (22)
f64|sinc|I|svd 2.076 (20)|fresh 1.061 (20)|fresh blocked 1.357 (20)|zeros, pivot 1e-2 (#164) 0.892 (20)|stored, lambda 1e-2 1.031 (20)|stored, lambda 1e-1 1.053 (20)|stored, lambda 1e-1, CholQR 0.980 (20)
f64|sinc|II|svd 2.594 (20)|fresh 1.578 (20)|fresh blocked 1.877 (20)|zeros, pivot 1e-2 (#164) 1.413 (20)|stored, lambda 1e-2 1.547 (20)|stored, lambda 1e-1 1.567 (20)|stored, lambda 1e-1, CholQR 1.496 (20)
f64|dirichlet|I|svd 36.471 (52)|fresh 14.028 (50)|fresh blocked 17.681 (54)|zeros, pivot 1e-2 (#164) 8.072 (50)|stored, lambda 1e-2 9.019 (50)|stored, lambda 1e-1 14.362 (52)|stored, lambda 1e-1, CholQR 11.540 (52)
f64|dirichlet|II|svd 42.330 (52)|fresh 19.013 (50)|fresh blocked 23.411 (54)|zeros, pivot 1e-2 (#164) 13.119 (50)|stored, lambda 1e-2 14.122 (50)|stored, lambda 1e-1 19.740 (52)|stored, lambda 1e-1, CholQR 16.735 (52)
f64|bessel N=4096|I|svd 17.536 (28)|fresh 7.300 (28)|fresh blocked 9.296 (28)|zeros, pivot 1e-2 (#164) 4.871 (28)|stored, lambda 1e-2 5.054 (28)|stored, lambda 1e-1 5.414 (28)|stored, lambda 1e-1, CholQR 5.238 (28)
f64|bessel N=4096|II|svd 21.103 (28)|fresh 10.855 (28)|fresh blocked 12.903 (28)|zeros, pivot 1e-2 (#164) 8.542 (28)|stored, lambda 1e-2 8.676 (28)|stored, lambda 1e-1 9.013 (28)|stored, lambda 1e-1, CholQR 8.838 (28)
f64|noise N=1024 M=20|I|svd 2.281 (21)|fresh 1.157 (21)|fresh blocked 1.475 (21)|zeros, pivot 1e-2 (#164) 0.970 (21)|stored, lambda 1e-2 0.996 (21)|stored, lambda 1e-1 0.994 (21)|stored, lambda 1e-1, CholQR 0.995 (21)
f64|noise N=1024 M=20|II|svd 2.845 (21)|fresh 1.720 (21)|fresh blocked 2.035 (21)|zeros, pivot 1e-2 (#164) 1.528 (21)|stored, lambda 1e-2 1.556 (21)|stored, lambda 1e-1 1.556 (21)|stored, lambda 1e-1, CholQR 1.555 (21)
f64|noise N=1024 M=60|I|svd 29.893 (61)|fresh 14.908 (61)|fresh blocked 15.399 (61)|zeros, pivot 1e-2 (#164) 9.944 (61)|stored, lambda 1e-2 10.134 (61)|stored, lambda 1e-1 10.206 (61)|stored, lambda 1e-1, CholQR 10.150 (61)
f64|noise N=1024 M=60|II|svd 33.885 (61)|fresh 18.730 (61)|fresh blocked 19.357 (61)|zeros, pivot 1e-2 (#164) 13.917 (61)|stored, lambda 1e-2 14.123 (61)|stored, lambda 1e-1 14.075 (61)|stored, lambda 1e-1, CholQR 14.068 (61)
f64|noise N=4096 M=20|I|svd 8.982 (22)|fresh 4.149 (22)|fresh blocked 5.436 (22)|zeros, pivot 1e-2 (#164) 3.033 (22)|stored, lambda 1e-2 3.138 (22)|stored, lambda 1e-1 3.133 (22)|stored, lambda 1e-1, CholQR 3.139 (22)
f64|noise N=4096 M=20|II|svd 11.363 (22)|fresh 6.530 (22)|fresh blocked 7.806 (22)|zeros, pivot 1e-2 (#164) 5.398 (22)|stored, lambda 1e-2 5.494 (22)|stored, lambda 1e-1 5.503 (22)|stored, lambda 1e-1, CholQR 5.512 (22)
f64|noise N=4096 M=60|I|svd 112.833 (62)|fresh 44.879 (62)|fresh blocked 44.799 (62)|zeros, pivot 1e-2 (#164) 21.118 (62)|stored, lambda 1e-2 22.019 (62)|stored, lambda 1e-1 22.084 (62)|stored, lambda 1e-1, CholQR 22.081 (62)
f64|noise N=4096 M=60|II|svd 127.817 (62)|fresh 60.422 (62)|fresh blocked 60.337 (62)|zeros, pivot 1e-2 (#164) 36.667 (62)|stored, lambda 1e-2 37.572 (62)|stored, lambda 1e-1 37.765 (62)|stored, lambda 1e-1, CholQR 37.784 (62)
f64|noise N=16384 M=60|I|svd 513.448 (62)|fresh 182.825 (62)|fresh blocked 178.491 (62)|zeros, pivot 1e-2 (#164) 70.691 (62)|stored, lambda 1e-2 74.729 (62)|stored, lambda 1e-1 74.816 (62)|stored, lambda 1e-1, CholQR 74.786 (62)
f64|noise N=16384 M=60|II|svd 585.533 (62)|fresh 256.229 (62)|fresh blocked 251.578 (62)|zeros, pivot 1e-2 (#164) 144.518 (62)|stored, lambda 1e-2 148.956 (62)|stored, lambda 1e-1 148.169 (62)|stored, lambda 1e-1, CholQR 148.732 (62)
c64|1/(1+x)|I|svd 0.049 (6)|fresh 0.037 (6)|fresh blocked 0.045 (6)|zeros, pivot 1e-2 (#164) 0.038 (6)|stored, lambda 1e-2 0.039 (6)|stored, lambda 1e-1 0.039 (6)|stored, lambda 1e-1, CholQR 0.039 (6)
c64|1/(1+x)|II|svd 0.075 (6)|fresh 0.062 (6)|fresh blocked 0.071 (6)|zeros, pivot 1e-2 (#164) 0.063 (6)|stored, lambda 1e-2 0.064 (6)|stored, lambda 1e-1 0.064 (6)|stored, lambda 1e-1, CholQR 0.064 (6)
c64|noise N=200 M=20|I|svd 1.027 (21)|fresh 0.728 (21)|fresh blocked 0.929 (21)|zeros, pivot 1e-2 (#164) 0.571 (21)|stored, lambda 1e-2 0.591 (21)|stored, lambda 1e-1 0.608 (21)|stored, lambda 1e-1, CholQR 0.602 (21)
c64|noise N=200 M=20|II|svd 1.345 (21)|fresh 1.048 (21)|fresh blocked 1.246 (21)|zeros, pivot 1e-2 (#164) 0.889 (21)|stored, lambda 1e-2 0.913 (21)|stored, lambda 1e-1 0.927 (21)|stored, lambda 1e-1, CholQR 0.921 (21)
c64|sinc|I|svd 4.123 (20)|fresh 2.401 (20)|fresh blocked 3.561 (20)|zeros, pivot 1e-2 (#164) 1.381 (20)|stored, lambda 1e-2 1.485 (20)|stored, lambda 1e-1 1.810 (20)|stored, lambda 1e-1, CholQR 1.690 (20)
c64|sinc|II|svd 5.521 (20)|fresh 3.777 (20)|fresh blocked 4.923 (20)|zeros, pivot 1e-2 (#164) 2.763 (20)|stored, lambda 1e-2 2.864 (20)|stored, lambda 1e-1 3.203 (20)|stored, lambda 1e-1, CholQR 3.062 (20)
c64|dirichlet|I|svd 83.726 (51)|fresh 52.712 (52)|fresh blocked 50.897 (48)|zeros, pivot 1e-2 (#164) 15.153 (52)|stored, lambda 1e-2 24.108 (52)|stored, lambda 1e-1 29.231 (50)|stored, lambda 1e-1, CholQR 31.412 (52)
c64|dirichlet|II|svd 96.846 (51)|fresh 66.049 (52)|fresh blocked 62.228 (48)|zeros, pivot 1e-2 (#164) 29.568 (52)|stored, lambda 1e-2 38.387 (52)|stored, lambda 1e-1 42.623 (50)|stored, lambda 1e-1, CholQR 45.502 (52)
c64|bessel N=4096|I|svd 37.617 (28)|fresh 20.400 (28)|fresh blocked 29.438 (28)|zeros, pivot 1e-2 (#164) 8.173 (28)|stored, lambda 1e-2 8.939 (28)|stored, lambda 1e-1 10.787 (28)|stored, lambda 1e-1, CholQR 10.109 (28)
c64|bessel N=4096|II|svd 46.234 (28)|fresh 29.413 (28)|fresh blocked 37.694 (28)|zeros, pivot 1e-2 (#164) 17.187 (28)|stored, lambda 1e-2 18.034 (28)|stored, lambda 1e-1 19.870 (28)|stored, lambda 1e-1, CholQR 19.110 (28)
c64|noise N=1024 M=20|I|svd 4.479 (21)|fresh 2.603 (21)|fresh blocked 3.858 (21)|zeros, pivot 1e-2 (#164) 1.455 (21)|stored, lambda 1e-2 1.567 (21)|stored, lambda 1e-1 1.564 (21)|stored, lambda 1e-1, CholQR 1.566 (21)
c64|noise N=1024 M=20|II|svd 6.008 (21)|fresh 4.096 (21)|fresh blocked 5.379 (21)|zeros, pivot 1e-2 (#164) 2.948 (21)|stored, lambda 1e-2 3.058 (21)|stored, lambda 1e-1 3.061 (21)|stored, lambda 1e-1, CholQR 3.043 (21)
c64|noise N=1024 M=60|I|svd 69.450 (61)|fresh 44.704 (61)|fresh blocked 48.529 (61)|zeros, pivot 1e-2 (#164) 16.533 (61)|stored, lambda 1e-2 17.505 (61)|stored, lambda 1e-1 19.521 (61)|stored, lambda 1e-1, CholQR 18.612 (61)
c64|noise N=1024 M=60|II|svd 79.485 (61)|fresh 54.806 (61)|fresh blocked 58.765 (61)|zeros, pivot 1e-2 (#164) 26.821 (61)|stored, lambda 1e-2 27.832 (61)|stored, lambda 1e-1 29.866 (61)|stored, lambda 1e-1, CholQR 29.165 (61)
c64|noise N=4096 M=20|I|svd 18.808 (21)|fresh 10.305 (21)|fresh blocked 15.691 (21)|zeros, pivot 1e-2 (#164) 5.005 (21)|stored, lambda 1e-2 5.398 (21)|stored, lambda 1e-1 5.439 (21)|stored, lambda 1e-1, CholQR 5.455 (21)
c64|noise N=4096 M=20|II|svd 24.376 (21)|fresh 15.818 (21)|fresh blocked 21.362 (21)|zeros, pivot 1e-2 (#164) 10.774 (21)|stored, lambda 1e-2 11.179 (21)|stored, lambda 1e-1 11.237 (21)|stored, lambda 1e-1, CholQR 11.199 (21)
c64|noise N=4096 M=60|I|svd 272.197 (61)|fresh 163.886 (61)|fresh blocked 175.620 (61)|zeros, pivot 1e-2 (#164) 37.328 (61)|stored, lambda 1e-2 41.022 (61)|stored, lambda 1e-1 55.876 (61)|stored, lambda 1e-1, CholQR 49.011 (61)
c64|noise N=4096 M=60|II|svd 309.773 (61)|fresh 201.142 (61)|fresh blocked 213.213 (61)|zeros, pivot 1e-2 (#164) 77.140 (61)|stored, lambda 1e-2 80.956 (61)|stored, lambda 1e-1 95.386 (61)|stored, lambda 1e-1, CholQR 88.921 (61)
c64|noise N=16384 M=60|I|svd 1146.426 (61)|fresh 653.006 (61)|fresh blocked 712.489 (61)|zeros, pivot 1e-2 (#164) 123.596 (61)|stored, lambda 1e-2 137.705 (61)|stored, lambda 1e-1 137.354 (61)|stored, lambda 1e-1, CholQR 136.933 (61)
c64|noise N=16384 M=60|II|svd 1322.447 (61)|fresh 829.932 (61)|fresh blocked 889.413 (61)|zeros, pivot 1e-2 (#164) 296.846 (61)|stored, lambda 1e-2 312.975 (61)|stored, lambda 1e-1 313.721 (61)|stored, lambda 1e-1, CholQR 314.729 (61)
f64|1/(1+x)|I|fresh 0.027 (6)|zeros, pivot 1e-2 (#164) 0.029 (6)|zeros, lambda 1e-2 0.029 (6)|stored, lambda 1e-2 0.029 (6)|stored, lambda 1e-2, CholQR 0.029 (6)
f64|1/(1+x)|II|fresh 0.039 (6)|zeros, pivot 1e-2 (#164) 0.041 (6)|zeros, lambda 1e-2 0.041 (6)|stored, lambda 1e-2 0.041 (6)|stored, lambda 1e-2, CholQR 0.041 (6)
f64|noise N=200 M=20|I|fresh 0.421 (22)|zeros, pivot 1e-2 (#164) 0.400 (22)|zeros, lambda 1e-2 0.400 (22)|stored, lambda 1e-2 0.407 (22)|stored, lambda 1e-2, CholQR 0.406 (22)
f64|noise N=200 M=20|II|fresh 0.567 (22)|zeros, pivot 1e-2 (#164) 0.547 (22)|zeros, lambda 1e-2 0.546 (22)|stored, lambda 1e-2 0.553 (22)|stored, lambda 1e-2, CholQR 0.554 (22)
f64|sinc|I|fresh 1.051 (20)|zeros, pivot 1e-2 (#164) 0.883 (20)|zeros, lambda 1e-2 0.979 (20)|stored, lambda 1e-2 1.019 (20)|stored, lambda 1e-2, CholQR 0.959 (20)
f64|sinc|II|fresh 1.573 (20)|zeros, pivot 1e-2 (#164) 1.404 (20)|zeros, lambda 1e-2 1.496 (20)|stored, lambda 1e-2 1.537 (20)|stored, lambda 1e-2, CholQR 1.473 (20)
f64|dirichlet|I|fresh 13.960 (50)|zeros, pivot 1e-2 (#164) 7.987 (50)|zeros, lambda 1e-2 10.711 (52)|stored, lambda 1e-2 8.942 (50)|stored, lambda 1e-2, CholQR 10.087 (52)
f64|dirichlet|II|fresh 18.816 (50)|zeros, pivot 1e-2 (#164) 12.970 (50)|zeros, lambda 1e-2 15.809 (52)|stored, lambda 1e-2 13.922 (50)|stored, lambda 1e-2, CholQR 15.152 (52)
f64|bessel N=4096|I|fresh 7.238 (28)|zeros, pivot 1e-2 (#164) 4.879 (28)|zeros, lambda 1e-2 4.886 (28)|stored, lambda 1e-2 5.087 (28)|stored, lambda 1e-2, CholQR 5.088 (28)
f64|bessel N=4096|II|fresh 10.842 (28)|zeros, pivot 1e-2 (#164) 8.500 (28)|zeros, lambda 1e-2 8.502 (28)|stored, lambda 1e-2 8.673 (28)|stored, lambda 1e-2, CholQR 8.671 (28)
f64|noise N=1024 M=20|I|fresh 1.154 (21)|zeros, pivot 1e-2 (#164) 0.965 (21)|zeros, lambda 1e-2 0.963 (21)|stored, lambda 1e-2 0.990 (21)|stored, lambda 1e-2, CholQR 0.990 (21)
f64|noise N=1024 M=20|II|fresh 1.719 (21)|zeros, pivot 1e-2 (#164) 1.528 (21)|zeros, lambda 1e-2 1.529 (21)|stored, lambda 1e-2 1.554 (21)|stored, lambda 1e-2, CholQR 1.555 (21)
f64|noise N=1024 M=60|I|fresh 14.743 (61)|zeros, pivot 1e-2 (#164) 9.945 (61)|zeros, lambda 1e-2 9.936 (61)|stored, lambda 1e-2 10.172 (61)|stored, lambda 1e-2, CholQR 10.207 (61)
f64|noise N=1024 M=60|II|fresh 18.732 (61)|zeros, pivot 1e-2 (#164) 13.900 (61)|zeros, lambda 1e-2 13.894 (61)|stored, lambda 1e-2 13.994 (61)|stored, lambda 1e-2, CholQR 14.055 (61)
f64|noise N=4096 M=20|I|fresh 4.183 (22)|zeros, pivot 1e-2 (#164) 3.012 (22)|zeros, lambda 1e-2 3.008 (22)|stored, lambda 1e-2 3.125 (22)|stored, lambda 1e-2, CholQR 3.134 (22)
f64|noise N=4096 M=20|II|fresh 6.544 (22)|zeros, pivot 1e-2 (#164) 5.378 (22)|zeros, lambda 1e-2 5.352 (22)|stored, lambda 1e-2 5.474 (22)|stored, lambda 1e-2, CholQR 5.493 (22)
f64|noise N=4096 M=60|I|fresh 44.722 (62)|zeros, pivot 1e-2 (#164) 21.083 (62)|zeros, lambda 1e-2 21.145 (62)|stored, lambda 1e-2 22.002 (62)|stored, lambda 1e-2, CholQR 22.078 (62)
f64|noise N=4096 M=60|II|fresh 60.525 (62)|zeros, pivot 1e-2 (#164) 36.664 (62)|zeros, lambda 1e-2 36.658 (62)|stored, lambda 1e-2 37.420 (62)|stored, lambda 1e-2, CholQR 37.364 (62)
f64|noise N=16384 M=60|I|fresh 184.664 (62)|zeros, pivot 1e-2 (#164) 70.782 (62)|zeros, lambda 1e-2 70.831 (62)|stored, lambda 1e-2 75.889 (62)|stored, lambda 1e-2, CholQR 74.868 (62)
f64|noise N=16384 M=60|II|fresh 260.435 (62)|zeros, pivot 1e-2 (#164) 145.673 (62)|zeros, lambda 1e-2 145.790 (62)|stored, lambda 1e-2 148.754 (62)|stored, lambda 1e-2, CholQR 149.189 (62)
c64|1/(1+x)|I|fresh 0.038 (6)|zeros, pivot 1e-2 (#164) 0.038 (6)|zeros, lambda 1e-2 0.038 (6)|stored, lambda 1e-2 0.039 (6)|stored, lambda 1e-2, CholQR 0.039 (6)
c64|1/(1+x)|II|fresh 0.062 (6)|zeros, pivot 1e-2 (#164) 0.063 (6)|zeros, lambda 1e-2 0.063 (6)|stored, lambda 1e-2 0.064 (6)|stored, lambda 1e-2, CholQR 0.064 (6)
c64|noise N=200 M=20|I|fresh 0.735 (21)|zeros, pivot 1e-2 (#164) 0.578 (21)|zeros, lambda 1e-2 0.575 (21)|stored, lambda 1e-2 0.596 (21)|stored, lambda 1e-2, CholQR 0.599 (21)
c64|noise N=200 M=20|II|fresh 1.060 (21)|zeros, pivot 1e-2 (#164) 0.903 (21)|zeros, lambda 1e-2 0.897 (21)|stored, lambda 1e-2 0.919 (21)|stored, lambda 1e-2, CholQR 0.923 (21)
c64|sinc|I|fresh 2.398 (20)|zeros, pivot 1e-2 (#164) 1.383 (20)|zeros, lambda 1e-2 1.375 (20)|stored, lambda 1e-2 1.481 (20)|stored, lambda 1e-2, CholQR 1.476 (20)
c64|sinc|II|fresh 3.789 (20)|zeros, pivot 1e-2 (#164) 2.756 (20)|zeros, lambda 1e-2 2.737 (20)|stored, lambda 1e-2 2.840 (20)|stored, lambda 1e-2, CholQR 2.857 (20)
c64|dirichlet|I|fresh 52.152 (52)|zeros, pivot 1e-2 (#164) 15.254 (52)|zeros, lambda 1e-2 20.927 (52)|stored, lambda 1e-2 24.186 (52)|stored, lambda 1e-2, CholQR 22.647 (50)
c64|dirichlet|II|fresh 66.194 (52)|zeros, pivot 1e-2 (#164) 29.560 (52)|zeros, lambda 1e-2 35.478 (52)|stored, lambda 1e-2 38.308 (52)|stored, lambda 1e-2, CholQR 35.780 (50)
c64|bessel N=4096|I|fresh 20.140 (28)|zeros, pivot 1e-2 (#164) 8.105 (28)|zeros, lambda 1e-2 8.087 (28)|stored, lambda 1e-2 8.896 (28)|stored, lambda 1e-2, CholQR 8.872 (28)
c64|bessel N=4096|II|fresh 29.857 (28)|zeros, pivot 1e-2 (#164) 17.879 (28)|zeros, lambda 1e-2 17.680 (28)|stored, lambda 1e-2 18.606 (28)|stored, lambda 1e-2, CholQR 18.652 (28)
c64|noise N=1024 M=20|I|fresh 2.704 (21)|zeros, pivot 1e-2 (#164) 1.505 (21)|zeros, lambda 1e-2 1.502 (21)|stored, lambda 1e-2 1.625 (21)|stored, lambda 1e-2, CholQR 1.621 (21)
c64|noise N=1024 M=20|II|fresh 4.200 (21)|zeros, pivot 1e-2 (#164) 3.007 (21)|zeros, lambda 1e-2 2.983 (21)|stored, lambda 1e-2 3.047 (21)|stored, lambda 1e-2, CholQR 3.114 (21)
c64|noise N=1024 M=60|I|fresh 44.638 (61)|zeros, pivot 1e-2 (#164) 16.563 (61)|zeros, lambda 1e-2 16.460 (61)|stored, lambda 1e-2 17.403 (61)|stored, lambda 1e-2, CholQR 17.364 (61)
c64|noise N=1024 M=60|II|fresh 54.779 (61)|zeros, pivot 1e-2 (#164) 26.586 (61)|zeros, lambda 1e-2 26.623 (61)|stored, lambda 1e-2 27.573 (61)|stored, lambda 1e-2, CholQR 27.563 (61)
c64|noise N=4096 M=20|I|fresh 9.944 (21)|zeros, pivot 1e-2 (#164) 4.897 (21)|zeros, lambda 1e-2 4.884 (21)|stored, lambda 1e-2 5.335 (21)|stored, lambda 1e-2, CholQR 5.344 (21)
c64|noise N=4096 M=20|II|fresh 15.643 (21)|zeros, pivot 1e-2 (#164) 10.619 (21)|zeros, lambda 1e-2 10.627 (21)|stored, lambda 1e-2 11.144 (21)|stored, lambda 1e-2, CholQR 11.183 (21)
c64|noise N=4096 M=60|I|fresh 164.437 (61)|zeros, pivot 1e-2 (#164) 37.557 (61)|zeros, lambda 1e-2 37.087 (61)|stored, lambda 1e-2 41.273 (61)|stored, lambda 1e-2, CholQR 41.317 (61)
c64|noise N=4096 M=60|II|fresh 201.575 (61)|zeros, pivot 1e-2 (#164) 76.981 (61)|zeros, lambda 1e-2 76.839 (61)|stored, lambda 1e-2 81.338 (61)|stored, lambda 1e-2, CholQR 80.712 (61)
c64|noise N=16384 M=60|I|fresh 650.904 (61)|zeros, pivot 1e-2 (#164) 119.856 (61)|zeros, lambda 1e-2 119.218 (61)|stored, lambda 1e-2 134.953 (61)|stored, lambda 1e-2, CholQR 136.748 (61)
c64|noise N=16384 M=60|II|fresh 818.457 (61)|zeros, pivot 1e-2 (#164) 293.024 (61)|zeros, lambda 1e-2 294.774 (61)|stored, lambda 1e-2 311.807 (61)|stored, lambda 1e-2, CholQR 313.489 (61)
```
