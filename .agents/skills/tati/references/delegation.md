# Bounded delegation: DelegateTool, DelegateBudget

Read this to let a lead agent split work across a few named specialist agents with hard
limits. Built on `Agent::as_tool` (see [agent-as-tool.md](agent-as-tool.md)).

## Contents

- Build the tool
- What a call does
- The shared budget
- Rules

## Build the tool

```rust
let budget = DelegateBudget::new(2, 8);   // limits for one run tree: max depth, max model turns
let tool = DelegateTool::builder(budget.clone())
    .specialist("researcher", "Looks up facts.", &researcher)
    .specialist("writer", "Writes the wording.", &writer)
    .max_result_chars(500)                // optional; default 4000
    .build()?;                            // DelegateBuildError on a bad roster or zero limit
let lead = Agent::builder("lead", model).instructions("..").tool(tool).build()?;
```

Exported from `tati::agent`: `DelegateBudget`, `DelegateTool`, `DelegateToolBuilder`,
`DelegateBuildError`. Tool name defaults to `delegate`; arguments are `role` (schema enum of
the roster) and `task`.

## What a call does

Unknown role, blank task, bad shape, depth reached, or no free turns each give an error
`ToolOutput` paired with the call (all capped at `max_result_chars`). Otherwise the specialist
runs on a fresh context (`specialist_with_history` adds some of the lead's) with its own model and tools, its iteration limit lowered to the grant;
its capped final text is the result and unused turns come back. The lead writes the final answer.

## The shared budget

- `DelegateBudget` is a template. Each root run gets its own pool, so a second `run` starts
  fresh. The root run binds the limits at start (a delegation-aware tool reports them through
  the hidden `Tool::delegation_limits`; forward it from a wrapper tool). The tree state is private
  run state (not `Context::metadata`), so callers and models cannot set it.
- Depth: every child run is a level, plain `as_tool` hops included. `max_depth = 1` means the
  lead delegates, nothing below it does.
- Turns: one pool counting the lead's own turns (repair too) and every specialist's. The
  executor claims each model turn atomically; the last turn a run can claim is tool-free (its
  answer), and repair turns need a tool-capable turn after them. A child's grant comes from its
  parent's unspent turns (a manager can lend to its worker, `as_tool` hops are charged too),
  reserved atomically before it starts. The child run owns the grant and settles it once when
  its task really ends, so a caller that times out does not free it early.
- To let a specialist delegate, build its own `DelegateTool` from a clone of the same budget.
- Cancelling the lead cancels every level.
- `Tool::result_cap` lets a tool bound the validation errors a `ToolSet` raises for it.
- Malformed batch: with `ToolRepairPolicy` the whole batch (bad role or blank task included, via
  `Tool::check_args`) is rejected before anything runs; without it each bad call gets its own
  error and good calls run.

## Rules

- Build every delegate tool of one tree from clones of one `DelegateBudget`.
- Do not add dynamic roles at run time; the roster is fixed at `build()`.
- Do not tell the model to delegate without writing a full task: by default the specialist sees only it.
