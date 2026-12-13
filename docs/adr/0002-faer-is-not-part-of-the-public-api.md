# faer is not part of the public API

mxpfit is built on faer, but no faer type or trait appears in its public API: samples, exponents and weights cross the boundary as slices and `Vec`s, and the public `Scalar` trait is sealed, with faer's `ComplexField` attached through a supertrait that downstream crates cannot name. faer is still below 1.0 and breaks its API between minor versions; had it been visible, each such release would force a breaking release of mxpfit, and the planned Python bindings and C API would have to convert from faer types anyway.

## Considered options

- **A faer-native API** (`ColRef` in, `Col` out, `Par` and `MemStack` supplied by the caller). Rejected: it couples the version of mxpfit to that of faer, and it makes the caller manage scratch memory for a call whose cost is dominated by the fit itself.
- **Publishing the internal scalar trait as it is** (`Scalar: ComplexField<Real: RealField + Float> + Copy`). Rejected for the same coupling: a public supertrait is public API.

## Consequences

- Public signatures name the real type as `Real<T>`, not `T::Real`: inside the crate `T::Real` would be ambiguous between the public trait and faer's.
- Parallelism and scratch memory, which faer exposes as `Par` and `MemStack`, are held by the solver structs; if they are ever offered to callers, it is through types of mxpfit.
- `num_complex::Complex` is public API; mxpfit re-exports it.
