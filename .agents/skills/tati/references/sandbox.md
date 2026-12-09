# Sandbox (feature `tools`)

Where shell and file tools work. No default: pass one in.

```rust
use tati::sandbox::{ExecRequest, LocalSandbox, Sandbox};

let sandbox = LocalSandbox::new("/path/to/project");
let result = sandbox.execute(ExecRequest::shell("ls"), None).await?; // exit, stdout, stderr
```

- `Sandbox`: `execute`, `read_file(path, max_bytes)`, `write_file`, `list_files(path, max_entries)`.
- `ExecRequest`: `new(program, args)` or `shell(command)`, `.stdin`, `.timeout` (120 s),
  `.max_output` (64 KiB per stream, start and end kept), `.cancellation`.
- Failure, timeout and cancel are an `ExecResult` (`Exit`), not an error.
- `LocalSandbox` is the host and isolates nothing: paths can leave its directory. It passes only
  a short list of environment variables unless `.inherit_env()`, and kills the process group.
