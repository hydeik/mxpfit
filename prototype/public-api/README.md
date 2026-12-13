# PROTOTYPE: public API of FastESPRIT, BalancedTruncation and ExponentialSum

Throwaway prototype for issue #13. Never merged. Signatures only: every
numerical body is `todo!()`, so the examples are checked, not run.

Question: what does the public API look like?

## Run

```sh
cargo check --examples     # all three usage examples type-check
cargo doc --no-deps --open # the three variants side by side
```

## Shape

| | A `variant_a` | B `variant_b` | C `variant_c` |
|---|---|---|---|
| Entry points | `FastEsprit::new(n, l, m)?.fit(..)`, `BalancedTruncation::new().truncate(..)` | `fast_esprit(samples, &options)`, `balanced_truncation(sum, eps)` | `FastEsprit::new(..).fit(.., par, stack)`, `balanced_truncation(.., par, stack)` |
| Reuse across calls | plans and workspace kept in the struct | none, replanned on every call | plans in the struct, scratch from the caller |
| Input | `&[T]` | `&[T]` | `ColRef<'_, T>` |
| Exponential sum | owned, private fields, accessors | owned with public fields, plus a borrowed `ExponentialSumRef` | owned, `Col<T>` fields |
| faer in the API | no | no | yes (`ColRef`, `Col`, `Par`, `MemStack`, `ComplexField`) |
| Result | `Result<ExponentialSum, Error>` | `Result<Fit, Error>`, `Fit` reports rank, capping and the weights path | bare sum |
| Invalid input | `Err` | `Err` | panic |
| Lanczos starting vector | fixed-seed default, `set_start_vector` to override | `seed` in the options | always supplied by the caller |

`src/scalar.rs` checks one more thing: the public `Scalar` trait can be sealed
so that faer's `ComplexField` is reachable inside the crate but is not a
visible supertrait. It compiles; the price is `Real<T>` instead of `T::Real`
in signatures.

## Verdict

`src/chosen.rs` and `examples/chosen.rs` hold the shape that was chosen:
variant A as the API, one-shot free functions as wrappers of a few lines with
fixed defaults, an owned sum plus a borrowed view, `Result<ExponentialSum,
Error>` with the diagnostics behind `FastEsprit::last_fit`, a fixed-seed
default starting vector that the caller can replace, and faer kept out of the
public API. Variant C is rejected.
