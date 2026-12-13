# Ready-made tools (feature `tools`)

`tati::vended_tools`, each a `FunctionTool` over a [sandbox](sandbox.md) you pass in.

```rust
use std::sync::Arc;
use tati::sandbox::LocalSandbox;
use tati::tool::Approval;
use tati::vended_tools::{Limits, bash, edit, python_repl, read, shell, write};

let sandbox = Arc::new(LocalSandbox::new(dir)); // shared by the tools below

read(sandbox.clone(), Limits::new());   // numbered lines, directory listing, images, documents
write(sandbox.clone());                 // create or replace
edit(sandbox.clone(), Limits::new());   // replace one unique exact string
shell(sandbox.clone(), Limits::new());  // sh -c, stateless, streams progress
python_repl(sandbox, Limits::new());    // fresh python3 per call
bash(LocalSandbox::new(dir), Limits::new()); // persistent host shell, Unix, one per tool
```

- Add `.with_approval(Approval::Always)` (chainable, on the tool) to tools that change things.
- `Limits`: `.lines` (400), `.output_bytes` (16 KiB), `.media` (true; false without vision),
  `.timeouts(default, max)` (120 s, 600 s).
- Failures are error results, never `Err`.
