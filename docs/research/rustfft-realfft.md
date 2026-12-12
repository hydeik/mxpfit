# rustfft and realfft as the replacement for the FFTW shared plans

Research for issue #6. Question: how do `rustfft` (C2C) and `realfft`
(R2C / C2R) replace what `include/fftw3/shared_plan.hpp` provides to
`include/mxpfit/hankel_matrix.hpp`?

- Date of research: 2026-12-13
- Versions examined (current releases on crates.io on that date):
  - `rustfft` **6.4.1** (released 2025-09-18, MSRV 1.61)
  - `realfft` **3.5.1** (released 2026-10-26, MSRV 1.61, depends on `rustfft ^6.4.0`)
- Sources: the published crate sources and rustdoc of exactly those versions
  (docs.rs is generated from them), the FFTW 3 manual, and a small local check
  program (section 10). Each claim carries its source. Claims marked
  **[measured]** come from the local check, claims marked **[inferred]** are
  read out of the source code rather than stated in documentation.

## 1. Answer in brief

Everything `hankel_matrix.hpp` takes from FFTW has a direct counterpart, with
the same normalization and the same sign convention, so the Hankel product
algorithm carries over without any change to its arithmetic:

| C++ / FFTW usage | Rust replacement |
| --- | --- |
| `fftw_plan_many_dft_r2c` (real scalar, forward) | `RealFftPlanner::<T>::plan_fft_forward(n)` -> `Arc<dyn RealToComplex<T>>` |
| `fftw_plan_many_dft_c2r` (real scalar, backward) | `RealFftPlanner::<T>::plan_fft_inverse(n)` -> `Arc<dyn ComplexToReal<T>>` |
| `fftw_plan_many_dft(..., FFTW_FORWARD)` (complex scalar) | `FftPlanner::<T>::plan_fft_forward(n)` -> `Arc<dyn Fft<T>>` |
| `fftw_plan_many_dft(..., FFTW_BACKWARD)` (complex scalar) | `FftPlanner::<T>::plan_fft_inverse(n)` -> `Arc<dyn Fft<T>>` |
| `std::shared_ptr<plan>` with locked deleter | `Arc<dyn ...>`; no lock, no global state |
| `fftw_plan_mutex` around planning and destruction | not needed |
| `FFTW_MEASURE` | no equivalent; planning is a deterministic heuristic |
| `fftw_execute_dft*` (new-array execute) | `process_with_scratch` / `process_outofplace_with_scratch` |
| `m_caux *= 1 / N` | unchanged: both libraries are unnormalized in both directions |

Where `T` is the real type (`f32` or `f64`); the complex scalars are
`Complex<f32>` / `Complex<f64>` from `num-complex` 0.4.

What does not carry over, or needs a decision:

- FFTW's planner measures; rustfft's does not. The plan for a given length is
  fixed by the crate version and the CPU features, not by timing runs.
- Neither crate documents an accuracy bound. See section 9.
- On AArch64 (Neon) power-of-two lengths are clearly the fastest; the
  `2^n * 3^m` advice in the rustfft docs is stated for AVX only. See section 7.
- The caller owns scratch buffers; their required length must be queried from
  the plan and may change between rustfft versions. See section 6.

## 2. What the C++ code needs from FFTW

Read from `include/fftw3/shared_plan.hpp` and `include/mxpfit/hankel_matrix.hpp`.

**Transforms.** `HankelMatrix<T>` holds exactly two plans, `m_fft_plan` and
`m_ifft_plan`, selected by overload on the scalar type:

- `T` real: forward R2C (`n` reals -> `n/2 + 1` complex) and backward C2R.
- `T` complex: forward C2C and backward C2C, both out-of-place.

`howmany` is always 1. The `long double` specialisation and the r2r wrappers
(`DHT`, `DCT1`-`DCT4`, `DST1`-`DST4`) in `shared_plan.hpp` are not used by
`hankel_matrix.hpp`; nothing in the port scope needs them.

**FFT length.** `get_fft_length(nrows, ncols, prescribed)` returns
`max(prescribed, 2 * ((nrows + ncols) / 2))`: the smallest even integer that is
at least `nrows + ncols - 1`, unless the caller prescribes a larger one. The
length is not tuned to be a product of small primes. No caller in the tree
passes `prescribed_fft_size` (`fast_esprit.hpp` uses the default).

**Buffers.** With `N` the FFT length:

- `m_work`: `N` scalars of type `T` (time domain; input of the forward
  transform and output of the backward transform).
- `m_caux`: `N` complex (complex `T`) or `N/2 + 1` complex (real `T`); the
  spectrum of the circulant's first column, already divided by `N`.
- `m_xaux`: same size as `m_caux`; spectrum of the padded right-hand side,
  overwritten by the pointwise product.

**Planning and sharing.** Plans are created with `FFTW_MEASURE` on
`m_work.data()` / `m_xaux.data()` whenever the FFT length changes
(`set_fft_plans`). Planning and plan destruction take a per-precision static
mutex (`fftw_plan_mutex<T>`). The copy constructor shares both plans through
`std::shared_ptr`. Execution uses the new-array execute functions
(`fftw_execute_dft`, `fftw_execute_dft_r2c`, `fftw_execute_dft_c2r`) without a
lock.

**Normalization.** Applied once, in `compute_aux_vector`:
`m_caux *= 1 / N` after the forward transform of the coefficient vector. The
forward transform of `x` and the backward transform of the product are left
unscaled.

**Sequence per product** (`apply_impl`, `apply_transpose_impl`): fill `m_work`
with the reversed (optionally conjugated) right-hand side and zeros; forward
`m_work -> m_xaux`; `m_xaux *= m_caux` elementwise; backward
`m_xaux -> m_work`; read the head (`apply`) or tail (`applyTranspose`) of
`m_work`. Both `m_work` and `m_xaux` are disposable after each step, which
matters for section 5.

FFTW facts this relies on (FFTW 3 manual):

- "an `FFTW_FORWARD` transform corresponds to a sign of -1 in the exponent of
  the DFT", and "FFTW computes an unnormalized transform ... computing the
  forward followed by the backward transform will multiply the input by n"
  ([The 1d Discrete Fourier Transform](https://www.fftw.org/fftw3_doc/The-1d-Discrete-Fourier-Transform-_0028DFT_0029.html)).
- The r2c output has `n/2 + 1` elements (division rounded down), and "the c2r
  transform destroys its input array even for out-of-place transforms"
  ([One-Dimensional DFTs of Real Data](https://www.fftw.org/fftw3_doc/One_002dDimensional-DFTs-of-Real-Data.html)).
- "the only thread-safe routine in FFTW is `fftw_execute` (and the new-array
  variants thereof). All other routines (e.g. the planner) should only be
  called from one thread at a time"
  ([Thread safety](https://www.fftw.org/fftw3_doc/Thread-safety.html)). This is
  the reason for the mutex in `shared_plan.hpp`.

## 3. Plan creation and reuse

**rustfft.** `FftPlanner::<T>::new()` detects CPU features and picks the AVX,
SSE4.1, Neon, WASM-SIMD or scalar planner. `plan_fft_forward(len)`,
`plan_fft_inverse(len)` and `plan_fft(len, FftDirection)` take `&mut self` and
return `Arc<dyn Fft<T>>`
([`FftPlanner`](https://docs.rs/rustfft/6.4.1/rustfft/struct.FftPlanner.html)).
The rustdoc states:

- "it is recommended to reuse the same planner ... the planner re-uses
  internal data across FFT instances wherever possible, saving memory and
  reducing setup time. (FFT instances created with one planner will never
  re-use data and buffers with FFT instances created by a different planner)".
- "Each FFT instance owns `Arc`s to its internal data, rather than borrowing it
  from the planner, so it's perfectly safe to drop the planner after creating
  Fft instances."
- The returned `Arc` is "cheap to clone".

**realfft.** `RealFftPlanner::<T>::new()` wraps an `FftPlanner<T>` and two
`HashMap<usize, Arc<...>>` caches. `plan_fft_forward(len)` returns
`Arc<dyn RealToComplex<T>>`, `plan_fft_inverse(len)` returns
`Arc<dyn ComplexToReal<T>>`; "If requesting a second forward FFT of the same
length, the planner will return a new reference to the already existing one"
([`RealFftPlanner`](https://docs.rs/realfft/3.5.1/realfft/struct.RealFftPlanner.html)).
The inner `FftPlanner` is private, so a `RealFftPlanner` and a separate
`FftPlanner` do not share data **[inferred]** from `realfft-3.5.1/src/lib.rs`;
the concrete types `RealToComplexEven::new(len, &mut FftPlanner<T>)` etc. are
public and accept a caller-owned `FftPlanner`, which is the way to share one.

**Differences from the C++ code.**

- There is no `FFTW_MEASURE` / `FFTW_ESTIMATE` choice and no wisdom. Planning
  runs no transforms on the user's buffers, needs no buffer at planning time,
  and is deterministic for a given crate version, length and CPU feature set
  **[inferred]** from `rustfft-6.4.1/src/plan.rs` and
  `src/neon/neon_planner.rs` (the planners factor the length and build a
  `Recipe` from fixed rules).
- A plan is not bound to buffers. One plan serves any buffers of the right
  length, so the C++ pattern "re-plan in `resize` only if the length changed"
  becomes "ask the planner again"; a repeated length is a cache hit.
- The C++ copy constructor's plan sharing is `Arc::clone`.
- Forward and inverse are separate plan objects in both libraries, as in the
  C++ code.

## 4. Thread safety

- `pub trait Fft<T: FftNum>: Length + Direction + Sync + Send`
  ([`Fft`](https://docs.rs/rustfft/6.4.1/rustfft/trait.Fft.html)), and
  `pub trait RealToComplex<T>: Sync + Send`,
  `pub trait ComplexToReal<T>: Sync + Send`
  ([`RealToComplex`](https://docs.rs/realfft/3.5.1/realfft/trait.RealToComplex.html),
  [`ComplexToReal`](https://docs.rs/realfft/3.5.1/realfft/trait.ComplexToReal.html)).
  All processing methods take `&self`, so one plan can be executed
  concurrently from several threads, each with its own data and scratch
  buffers. Both crates ship an `examples/concurrency.rs` doing exactly that.
- Planning takes `&mut self` on a planner value the caller owns. There is no
  process-global planner state, so the `fftw_plan_mutex` has no counterpart
  and independent planners may be used on different threads without a lock.
- `FftPlanner<T>` and `RealFftPlanner<T>` are `Send` and `Sync` (auto traits
  listed on their docs.rs pages for these versions). The rustfft changelog
  records "Fixed `FftPlanner` not being `Sync`" in 6.3, so 6.3 is the lower
  bound if a planner is to be shared behind a lock.
- Dropping a plan is an ordinary `Arc` drop; no lock (FFTW needs one for
  `fftw_destroy_plan`).

## 5. Transform semantics: in-place, out-of-place, what is destroyed

### rustfft `Fft<T>` (complex scalar path)

From the [`Fft`](https://docs.rs/rustfft/6.4.1/rustfft/trait.Fft.html) rustdoc:

| Method | Buffers | Scratch length |
| --- | --- | --- |
| `process(&self, buffer)` | in-place; allocates scratch on every call | - |
| `process_with_scratch(&self, buffer, scratch)` | in-place | `get_inplace_scratch_len()` |
| `process_outofplace_with_scratch(&self, input, output, scratch)` | out-of-place; **`input` is used as scratch and left as garbage** | `get_outofplace_scratch_len()` |
| `process_immutable_with_scratch(&self, input, output, scratch)` | out-of-place, `input: &[..]` untouched (added in 6.4) | `get_immutable_scratch_len()` |

Buffers whose length is a multiple of `len()` are processed chunk by chunk
(the counterpart of FFTW's `howmany`; not needed here). The methods panic on a
wrong buffer or scratch length.

`process_outofplace_with_scratch` is the closest match to the C++ code, which
transforms `m_work -> m_xaux` and `m_xaux -> m_work` and treats both source
buffers as disposable. It also has the smallest scratch requirement (section
6). The in-place form would remove the need for a second length-`N` buffer in
the complex case, at the cost of a length-`N` scratch, so memory is the same.

### realfft (real scalar path)

From the trait rustdoc and `realfft-3.5.1/src/lib.rs`:

- `RealToComplex::process_with_scratch(&self, input: &mut [T], output: &mut [Complex<T>], scratch: &mut [Complex<T>]) -> Result<(), FftError>`.
  `input.len()` must equal `len()`, `output.len()` must equal
  `complex_len() == len() / 2 + 1`. "The input buffer is used as scratch
  space, so the contents of input should be considered garbage after calling."
- `ComplexToReal::process_with_scratch(&self, input: &mut [Complex<T>], output: &mut [T], scratch: &mut [Complex<T>]) -> Result<(), FftError>`.
  Input length `len() / 2 + 1`, output length `len()`; the input is likewise
  destroyed. This matches FFTW, whose c2r also destroys its input.
- There is no in-place variant and no input-preserving variant.
- `process(..)` without scratch allocates a scratch vector on every call.
- Errors are returned, not panicked: `FftError::InputBuffer`,
  `OutputBuffer`, `ScratchBuffer` (wrong lengths; the transform is not
  performed) and `InputValues(first, last)`.

**`FftError::InputValues`.** A C2R transform requires the imaginary part of
bin 0 (and of bin `N/2` for even `N`) to be zero. If it is not, realfft sets
it to zero, **still performs the transform**, and returns
`Err(FftError::InputValues(..))` "to tell that the result may not be correct".
In the Hankel product the C2R input is the elementwise product of two R2C
outputs. realfft writes exact zeros into those imaginary parts on the forward
side (code: `im: T::zero()`; changelog 3.3.0 "clean up numerical noise in the
zero imaginary components"), and the product of two complex numbers with zero
imaginary part has zero imaginary part for finite values, so the error does
not occur for finite input **[inferred]**, and did not occur in the local
check **[measured]**. With non-finite data (`0 * inf = NaN`) it can occur, so
the port should decide deliberately what to do with this variant rather than
`unwrap()` it.

**Output layout.** R2C output is bins `0 ..= N/2` in ascending frequency, the
same layout as FFTW r2c (realfft README, "Real-to-complex"; rustfft docs,
"Output Order"). **[measured]**: the R2C output equals the first `N/2 + 1`
bins of the rustfft C2C transform of the same data to within 2.3e-16 for
`N = 10` and `N = 11`.

**Even and odd lengths.** Both are supported. For even `N` realfft packs the
real signal into an `N/2`-long complex buffer and runs a C2C FFT of length
`N/2` plus an O(N) twiddle pass; for odd `N` it converts to complex and runs a
full length-`N` C2C FFT (README and source). The C++ code already forces an
even `N`, which is the fast case; the port should keep that.

## 6. Scratch buffers

FFTW hides its work arrays inside the plan. Here the caller provides them.

- rustfft: "`get_inplace_scratch_len()` ... For most FFT sizes, this method
  will return `self.len()`. For a few small sizes it will return 0, and for
  some special FFT sizes (Sizes that require the use of Bluestein's
  Algorithm), this may return a scratch size larger than `self.len()`. The
  returned value may change from one version of RustFFT to the next."
  `get_outofplace_scratch_len()`: "For most FFT sizes, this method will return
  0." `get_immutable_scratch_len()`: "something between self.len() and
  self.len() * 2" for most sizes.
- realfft: `get_scratch_len()` gives the minimum; a longer scratch is accepted
  (changelog 3.2.0 "Allow scratch buffer to be larger than needed"). In the
  source, the even case needs the inner FFT's out-of-place scratch (0 for most
  sizes) and the odd case needs `N + inner.get_inplace_scratch_len()`.
- The scratch element type is always `Complex<T>`, also for the real
  transforms.

**[measured]** on aarch64 with rustfft 6.4.1 (Neon planner), C2C `f64`:

| `N` | factorization | in-place | out-of-place | immutable |
| --- | --- | --- | --- | --- |
| 4096 | 2^12 | 4096 | 0 | 0 |
| 5184 | 2^6 3^4 | 5184 | 0 | 5248 |
| 4106 | 2 * 2053 | 4106 | 0 | 6158 |
| 4099 | prime | 24576 | 24576 | 24576 |
| 65537 | prime | 65536 | 0 | 131072 |

So the rule for the port: after planning, size one scratch `Vec<Complex<T>>`
to the maximum of the scratch lengths of the plans it will be used with, keep
it next to `m_work` / `m_xaux`, re-size it whenever the plans change, and never
hard-code a length. Use the `*_with_scratch` methods only; the plain
`process` methods allocate on every call, which would put an allocation inside
every Lanczos step.

Because `apply` is `const` in C++ and mutates `mutable` work vectors, the Rust
type has to choose between `&mut self`, interior mutability, or work buffers
passed in by the caller. That is an API decision outside this ticket; the FFT
crates only require `&self` on the plan and `&mut` on the buffers.

## 7. Supported lengths and performance versus length

**Supported lengths.** Any `usize`. The rustfft README: "It can compute FFTs
of any size, including prime-number sizes, in O(nlogn) time." Length 0 and 1
are accepted (the planners special-case `len < 1`; changelog 6.2 "Fixed
computation of size-1 FFTs"), which covers the empty `HankelMatrix` of the
C++ default constructor.

**Documented performance guidance** (rustfft crate docs, section "AVX
Performance Tips"):

- "the time required to compute a FFT of size N relies heavily on the prime
  factorization of N".
- "In most FFT libraries (Including RustFFT when using non-AVX code),
  power-of-two FFT sizes are the fastest, and users see a steep falloff in
  performance when using non-power-of-two sizes."
- With AVX: sizes `2^n * 3^m` "can be considered the 'fastest'"; sizes whose
  prime factors are all 11 or smaller are "also very fast"; other sizes are
  "noticeably slower", e.g. size 5183 (71 * 73) "takes about 5x longer" than
  5184 (2^6 * 3^4).
- Advice: start with the most convenient size; if too slow, move to a nearby
  size with prime factors <= 11 ("2x-5x speedup"), then to `2^n * 3^m`
  ("1.1x-1.5x speedup").

The changelog for 6.3 adds "Miscellaneous improvements to performance for
non-power-of-two FFT lengths, especially on NEON".

**Algorithm selection [inferred]** from `src/plan.rs` and
`src/neon/neon_planner.rs`: hard-coded butterflies for small lengths, radix
algorithms for lengths made of small primes, mixed-radix / Good-Thomas for
composite lengths, and for a prime length either Rader's algorithm (inner
length `p - 1`) or, when `p - 1` has a prime factor above 23, Bluestein's
algorithm with an inner FFT of at least `2p - 1` points.

**[measured]** single run on one aarch64 machine, rustc 1.100.1, release
build, C2C `f64` in-place, Neon planner. Indicative only:

| `N` | factorization | time per FFT | ns per point |
| --- | --- | --- | --- |
| 4096 | 2^12 | 13.1 us | 3.2 |
| 5184 | 2^6 3^4 | 23.8 us | 4.6 |
| 4374 | 2 3^7 | 29.4 us | 6.7 |
| 4802 | 2 7^4 | 30.0 us | 6.3 |
| 4500 | 2^2 3^2 5^3 | 31.9 us | 7.1 |
| 4106 | 2 * 2053 | 60.3 us | 14.7 |
| 4099 | prime (Bluestein) | 89.5 us | 21.8 |
| 5183 | 71 * 73 | 92.0 us | 17.7 |
| 65536 | 2^16 | 300 us | 4.6 |
| 62208 | 2^8 3^5 | 452 us | 7.3 |
| 65537 | prime (Rader) | 974 us | 14.9 |
| 65538 | 2 * 3^2 * 11 * 331 | 1083 us | 16.5 |

On this Neon machine a power of two was the fastest per point by a clear
margin, and `2^n * 3^m` was not equivalent to it, consistent with the docs
restricting that statement to AVX.

**Consequence for the Hankel product.** The circulant embedding is valid for
any `N >= nrows + ncols - 1` (the C++ code already pads with zeros and accepts
a larger `prescribed_fft_size`), so the port is free to round `N` up. The C++
choice (smallest even `N`) can land on `2 * (large prime)`, the slow case:

- Real scalars: realfft runs a C2C FFT of length `N/2`, so it is the
  factorization of `N/2` that matters.
- Complex scalars: the factorization of `N` matters.

A size-selection rule (next power of two, next 5-smooth or 11-smooth number,
or the C++ rule kept for oracle parity) is a design decision this research
does not settle. Two things bear on it: rounding up changes the rounding
errors of the product, so it interacts with "agree with the C++ oracle to
rounding level"; and FFTW with `FFTW_MEASURE` is itself well optimised for
awkward sizes, so "at least on par with the C++ version" is most at risk at
exactly the lengths the C++ rule produces.

## 8. Normalization, sign convention, genericity

**Normalization.** rustfft: "RustFFT does not normalize outputs. Callers must
manually normalize the results by scaling each element by `1/len().sqrt()`
... when doing a forward FFT followed by an inverse callers can normalize once
by scaling each element by `1/len()`" (crate docs, "Normalization"). realfft:
"RealFFT matches the behaviour of RustFFT and does not normalize the output of
either forward or inverse FFT ... `length` is the length of the real-valued
signal" (README, "Scaling"). This is FFTW's convention, so the single
`m_caux *= 1 / N` in `compute_aux_vector` ports unchanged, with `N` the full
real length (not `N/2 + 1`, and not the inner `N/2`).
**[measured]**: forward then inverse returns `N * x` to within 6.3e-16 (C2C,
`N = 8`) and 8.9e-16 (R2C/C2R, `N = 10` and `N = 11`).

**Sign convention.** The rustfft documentation does not state the sign of the
exponent in prose. The source does: `twiddles::compute_twiddle` builds
`exp(-2 pi i k / n)` for `FftDirection::Forward` and its conjugate for
`Inverse` (`rustfft-6.4.1/src/twiddles.rs`), and the naive `Dft` reference
algorithm is built from those twiddles. So forward is the `-1` sign, identical
to `FFTW_FORWARD`. **[measured]**: the forward transform of a unit impulse at
index 1 gives `exp(-2 pi i / n)` in bin 1 to within 1.2e-16. (The Hankel
product only needs forward and inverse to be mutually consistent, but the
matching sign means intermediate spectra can be compared against the C++
ones when debugging.)

**Genericity.** `FftNum` is a blanket trait:
`Copy + FromPrimitive + Signed + Sync + Send + Debug + 'static`, "implemented
for f32 and f64" ([`FftNum`](https://docs.rs/rustfft/6.4.1/rustfft/trait.FftNum.html)).
The planners and plans are generic over the **real** type `T: FftNum`; data is
`Complex<T>` (C2C) or `T` and `Complex<T>` (R2C / C2R). SIMD code paths exist
only for `f32` and `f64`, selected at run time by `TypeId`; any other `T`
gets the scalar algorithms **[inferred]** from the planner sources. For the
four required scalars this means: `f32` and `f64` use realfft with
`T = f32 / f64`; `Complex<f32>` and `Complex<f64>` use rustfft with
`T = f32 / f64`. The dispatch is on "is the scalar real or complex", exactly
the `IsComplex` switch of the C++ class, so the scalar abstraction of the port
needs an associated real type and a way to pick the R2C or C2C path.

`Complex` is `num_complex::Complex` from `num-complex` 0.4, re-exported as
`rustfft::num_complex` and `realfft::num_complex`. rustfft's README notes that
a new major `num-complex` release would force a major rustfft release.

**Cargo features.** `avx`, `sse`, `neon` are on by default, `wasm_simd` is
off; realfft forwards the same feature names to rustfft (since 3.5.0).
`FftPlannerScalar` opts out of SIMD at run time for C2C. realfft has no such
switch: `RealFftPlanner::new` and the public constructors
(`RealToComplexEven::new(len, &mut FftPlanner<T>)` etc.) all take the
auto-detecting `FftPlanner`, so a SIMD-free R2C / C2R transform is only
available by disabling the cargo features **[inferred]** from the source.

## 9. Accuracy: what is and is not documented

**Nothing quantitative is documented by either crate.** There is no stated
error bound, no accuracy benchmark, and no comparison with FFTW in the
rustfft or realfft documentation, README or changelog.

What the sources show:

- Twiddle factors are computed directly, each as `cos` / `sin` of
  `-2 pi k / n` evaluated in `f64` and then converted to `T`; no
  trigonometric recurrence is used anywhere in the crate (the only `cos` /
  `sin` calls are in `twiddles.rs`). realfft's own twiddles are computed the
  same way. For `f32` this means twiddles are correctly rounded from `f64`
  values. This matters because the FFTW accuracy notes name inaccurate
  twiddle factors as "the most likely reason for the inaccuracy of an FFT
  routine" and give O(log N) worst-case / O(sqrt(log N)) average error growth
  for Cooley-Tukey FFTs
  ([FFTW accuracy comments](https://www.fftw.org/accuracy/comments.html)).
- rustfft's `tests/accuracy.rs` compares every planned FFT of length 1 to 1000
  against the naive O(n^2) `Dft`, for `f32` and `f64`, forward and inverse,
  and for the in-place, out-of-place and immutable code paths. The acceptance
  threshold is a **mean absolute difference below 0.1**. That is a
  correctness test, not an accuracy test, and gives no assurance at the
  rounding level.
- realfft's tests compare R2C / C2R against rustfft's C2C for lengths 1 to
  999 with a maximum absolute difference below `1e-9` (`f64`) and `5e-4`
  (`f32`) on inputs in `[0, 1)`.
- For prime lengths rustfft uses Rader's or Bluestein's algorithm, which
  compute the DFT through a convolution with longer inner FFTs. No accuracy
  statement is made for them.

**[measured]**, one case only: a real 37 x 30 Hankel product computed with
realfft following the C++ recipe (`N = 66`) agrees with the dense product to
4.4e-16 in absolute terms for entries of magnitude below 1.

**Compared with FFTW.** FFTW publishes accuracy benchmarks; rustfft does not,
and this research found no first-party comparison of the two. The results
will not be bit-identical to the C++ oracle in any case: the algorithms, the
operation order and the use of FMA differ, and FFTW's own output under
`FFTW_MEASURE` is not reproducible either: "the algorithm FFTW employs is not
deterministic: it depends on runtime performance measurements", with
differences "on the order of the floating-point precision"
([FFTW FAQ 3.8](https://www.fftw.org/faq/section3.html)). The
oracle-parity criterion for anything downstream of the Hankel product
therefore has to be a tolerance, and the size of the FFT rounding error in
`f32` and `f64` at realistic lengths, including the prime and
`2 * prime` lengths the C++ size rule produces, has to be measured in the
port; it cannot be taken from documentation.

## 10. Local check

A throwaway program (not committed) built against `rustfft =6.4.1` and
`realfft =3.5.1` with rustc 1.100.1 on aarch64, release profile. It checked:
the forward sign on a unit impulse; C2C and R2C/C2R round trips against
`N * x`; R2C output against the leading bins of C2C; a real Hankel product
against the dense product; scratch lengths and timings for the lengths in
sections 6 and 7. Results are quoted where used. The timings are a single run
on one machine and include one scaling pass per transform; treat ratios as
indicative, not as a benchmark.

## 11. Gaps and risks

1. **No documented accuracy guarantee** in rustfft or realfft, and no
   published comparison with FFTW. Must be measured in the port (section 9).
2. **Rader / Bluestein accuracy** at prime inner lengths is undocumented and
   was not measured here.
3. **Performance at awkward lengths.** The C++ length rule gives lengths with
   large prime factors; rustfft is several times slower per point there, and
   on Neon even `2^n * 3^m` is slower than `2^n`. Whether "on par with C++" is
   met was not measured: no FFTW timing was taken, and no x86_64 (AVX/SSE)
   timing was taken.
4. **Changing the FFT length changes the rounding**, so a faster size rule
   interacts with oracle parity. Not settled here.
5. **Scratch lengths may change between rustfft versions** (documented). Query
   them; do not hard-code.
6. **`FftError::InputValues`** from C2R is non-fatal by design; it can appear
   with non-finite data. Needs an explicit policy.
7. **Sign convention is not stated in the rustfft prose docs**; it is taken
   from the source and confirmed by measurement for 6.4.1.
8. **Thread safety of concurrent execution** rests on the `Sync + Send`
   bounds and the crates' concurrency examples; the docs contain no prose
   guarantee beyond that.
9. **Compatibility with `faer`'s complex type** (whether it is
   `num_complex::Complex` 0.4, so buffers pass without conversion) was not
   checked; it belongs to the scalar-abstraction work.
10. **Stability.** rustfft's README says the 5.0 API was to stay unbroken
    "until 2024" and still describes 6.2 as the latest; no newer stability
    statement was found. realfft pins `rustfft ^6.4.0`.
