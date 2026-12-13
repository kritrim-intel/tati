# Offloading large tool results

Runnable: [`examples/offload.rs`](../../../examples/offload.rs). No feature flag.

A tool that returns a big file, web page or query result puts all of it into the history, and
every later request carries it. `Offload` keeps such a result out: the history gets a short
preview and an id, and the model reads more with a tool when it needs it.

```rust
let store = Arc::new(FileOffloadStore::new("offloaded"));
let agent = Agent::builder("helper", model)
    .instructions("...")
    .tool(read_file_tool())
    .plugin(Offload::new(store))
    .build()?;
```

`Offload` is a [plugin](../4-agents/08-extension-points.md) made of tool middleware, a
`read_offloaded` tool and one line of instructions.

## What happens

1. A tool returns a result. If it succeeded and its text is over the threshold (8000
   characters by default), the text is written to the store.
2. The history gets a note (how long the result was, and the id) and then the first 1000
   characters. The note comes first so that a request that shortens a long result keeps the id.
3. The model calls `read_offloaded {id, start, length}` to read a range. Positions count
   characters. Each call returns at most 4000 characters, with a note saying where to continue.

Change the sizes with `with_sizes(threshold, preview, max_read)`; the preview must be smaller
than the threshold and none may be zero. On a 32k window, a threshold of 4000 and a preview of
500 keeps a few big results from filling it.

The history is written once, with the preview. It is not rewritten later, so a session saves
the preview, not the full text, and stays small.

## What is left alone

- **Errors.** The model always sees an error in full.
- **`read_offloaded` itself.** A read is bounded by `max_read`, and offloading it would loop.
- **A failed write.** If the store cannot take the text, the full result goes into the history
  as it would without `Offload`. Offloading never loses a result.
- **Blocks** (images, JSON parts): only the text is offloaded.

Because it is tool middleware, hooks that run after a tool call and the tool-result events see
the preview, not the full text. If you need the full text for logging or auditing, do it inside
the tool, or in middleware registered after `Offload`: the first registered is the outermost, so
a later one sits closer to the tool and sees the full result.

Two things to know about the order. The text is stored before the after-call hooks run, so a
hook that redacts a result changes only the preview: redact inside the tool, or the stored text
keeps what the hook removed. And when the store is full, storing one result can evict an older
one the model has not read yet, so size the store for a run's results, or use the file store.

## Stores

| Store | Use |
| --- | --- |
| `InMemoryOffloadStore` | Tests and short runs. Bounded (64 results, 4 million characters by default); the oldest go first. Lost when the process ends. |
| `FileOffloadStore` | One file per result, in a directory the store owns (`off-<hex>-<hex>.txt`; other files and links are never read). Ids stay valid across restarts, so a saved session can read what it offloaded. Results over 16 MiB are refused. |
| Your own | Implement `OffloadStore`: `put(text) -> id` and `read(id, start, max_chars) -> Option<Slice>`. |

A saved session with an in-memory store points at ids that no longer exist after a restart.
The model gets "no stored result; it may have expired", which it can handle, but use the file
store when sessions are saved.

Two limits to know. Results stored for an attempt that a retry hook then discards stay in the
store until they age out. And the file store checks that an entry is not a link when it reads,
but does not defend against someone changing its directory at the same moment: keep it writable
only by the application.

Ids are not secrets, and a store is not per conversation. If results of one user must not be
readable by another, give each its own store (and for the file store, its own directory).

## Not here

Summarising a stored result, expiry by time, encryption, a database store, offloading images.
