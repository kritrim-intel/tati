# Offloading

`tati::offload::{Offload, OffloadStore, InMemoryOffloadStore, FileOffloadStore, Slice,
OffloadError, READ_OFFLOADED}`. No feature. `Offload` is a `Plugin` (tool middleware + tool).

- `Offload::new(Arc<dyn OffloadStore>)`; defaults threshold 8000, preview 1000, read 4000
  characters; `with_sizes(threshold, preview, max_read)?` (preview < threshold, none zero).
- A successful result over the threshold is stored; the history gets the preview and a note with
  the length and `id "..."`. Errors, `read_offloaded` and failed writes are left whole; blocks
  stay. After-call hooks see the preview.
- `read_offloaded {id, start?, length?}` reads characters (the preview note comes first, then the preview text); capped at `max_read`; unknown id or
  expired is an error result; start past the end is an error giving the length.
- `OffloadStore`: `put(text) -> id`, `read(id, start, max_chars) -> Option<Slice{text,start,total}>`.
  In-memory: bounded (64 entries, 4M chars), oldest evicted, lost on exit. File: one file per id,
  ids `[a-z0-9-]` only, survives restarts (use it with saved sessions).
- Ids are not secrets; use a store per user or conversation to keep results apart.
- Example `examples/offload.rs`; guide `docs/guide/3-context/05-offloading.md`.
