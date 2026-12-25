# PROTOTYPE results (issue #63), not for merging

Candidates for keeping the negative real Prony roots of real samples in
`FastEsprit`. The rule is chosen with `MXPFIT_PROTO_RULE`
(`baseline`, `weight`, `weight-resolve`, `miss`); see
`src/proto_negative_roots.rs` and `proto_fit` in `src/fast_esprit.rs`.

- `all.jsonl`: one line per fit of the test suite that has a negative real
  root in the unit disk, with what every rule does to it
  (`MXPFIT_PROTO_LOG=<file> cargo test`). `summarize_rules.py all.jsonl`.
- `sinc.jsonl`: the same for `cargo run --release --example fast_esprit 16`.
- `scenarios.txt`: `cargo run --release --example proto_negative_real_roots`.
- `bench-*.txt`: `MXPFIT_PROTO_RULE=<rule> cargo bench --bench fit`.
