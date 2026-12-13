# Memory: Memory, InMemoryStore, RecallPolicy

Read this to give an agent stored facts to recall into a request, bounded and opt-in.

## Contents

- Use it
- What the request looks like
- Bounds
- Rules

## Use it

```rust
let store = Arc::new(InMemoryStore::new());
store.write(&MemoryScope::new("alice"), "The deploy key rotates Monday.").await?;
Agent::builder("a", model).instructions("..")
    .recall(store, RecallPolicy::new("alice").with_max_entries(3).with_max_tokens(200))
    .build()?;
```

`Memory` is an async object-safe trait (`write`, `recall`); `InMemoryStore` is the scoped
in-process implementation (term-overlap ranking, ties to the newer entry, no model calls).
Inject your own `Memory` for a real store. `FileStore::open(path).await?` is the same store kept in a
JSONL file (`{"scope","id","text"}` per line): writes are synced before `write` returns, ids continue
after a restart, a damaged line is skipped and counted (`skipped_lines()`), one store per path per process (a second open is `MemoryError::Backend`), no guard across processes.
Exported from `tati::memory`.

## What the request looks like

Once per run the task is the query. The entries are appended to the system prompt of every
model request as `<recalled_memory> ... </recalled_memory>` (constants `RECALL_OPEN`,
`RECALL_CLOSE`), labelled as reference data, entry text neutralized so it cannot close the
block. Never stored in `Context.messages`; visible in `HookKind::BeforeModelCall`.

## Bounds

- `max_entries` (default 5) and `max_tokens` (default 1,024, block and delimiters).
- With a `ContextPolicy` recall only gets what is left after protected content and the history that fits; if none, it is dropped. The wire view is re-checked, and recall is dropped if it overflows.
- `InMemoryStore::with_limits(max_entry_chars, max_entries_per_scope)`: oversize writes are rejected, oldest evicted.
- Recall races cancellation.
- A failing `recall` emits `AgentEvent::MemoryFailed` and the run continues without recall.
- With feature `tracing`, one `recall` span per run shows the outcome, entries retrieved and inserted, and duration; never text.
- Zero limits fail `build()` with `AgentBuildError::ZeroRecallLimit`.

## Rules

- Writes are explicit; there is no automatic extraction.
- Do not put instructions in memory text expecting them to be obeyed: it is data.
- Test with `MockModel` and `mock.requests()`; use `ContextBudget::below_floor` for tight budgets.
