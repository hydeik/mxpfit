# mxpfit

Approximation of functions and sampled data by sums of exponentials, following Ikeno (2018). This glossary covers the language used while the library is rewritten from C++ to Rust.

## Language

### Verification of the Rust port

**Oracle**:
The existing C++ implementation of mxpfit, taken as the source of correct results for the Rust port.
_Avoid_: Reference implementation, baseline, golden implementation

**Fixture**:
A committed file holding the inputs of one case together with the outputs the oracle produced for them.
_Avoid_: Golden file, snapshot, reference data file

**Kernel-level case**:
A case that exercises a single numerical kernel in isolation, on inputs stored in its fixture.
_Avoid_: Unit case, intermediate case

**End-to-end case**:
A case that runs a complete fit or truncation from sampled input to the resulting exponential sum.
_Avoid_: Integration case, example case
