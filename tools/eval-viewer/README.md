# Evaluation UI

The React and TypeScript source is in `src/`; the checked-in `dist/` files are embedded
in Tati when `eval-ui` is enabled. Rebuild after changing source:

```sh
npm ci
npm run build
```

Use `cargo run --features eval-ui --example eval_ui -- ./snapshots` and open
`http://127.0.0.1:8090/`. The read-only service lists, inspects and compares snapshots
from an injected `EvalSnapshotStore`. `serve_with_suites` can additionally launch and cancel registered suites; see `examples/eval_ui_run.rs`. Local users can
access the supplied store's potentially sensitive data while the server is running.
