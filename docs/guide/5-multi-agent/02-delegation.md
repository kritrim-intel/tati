# Bounded delegation

A lead agent can divide work among a short, named list of specialists through **one** tool,
`delegate`, while the whole run tree stays under a depth limit and a model-turn limit. The lead
keeps the final answer. Companion program: `cargo run --example delegation`
([`examples/delegation.rs`](../../../examples/delegation.rs)); it uses scripted `MockModel`s unless
`TATI_MODEL` names a local model.

It is built on [agent as a tool](01-agent-as-a-tool.md): each specialist is an `AgentTool`, so a
call runs on a fresh context, returns a capped final text, turns failure into an error result,
and reports usage once. Read that guide first.

## Public API

```rust
let budget = DelegateBudget::new(2, 8);          // max depth, max model turns for the tree
let delegate = DelegateTool::builder(budget.clone())
    .specialist("researcher", "Looks up facts.", &researcher)
    .specialist("writer", "Writes the final wording.", &writer)
    .max_result_chars(500)                        // optional; default 4,000
    .build()?;                                    // Result<_, DelegateBuildError>
let lead = Agent::builder("lead", model).instructions("..").tool(delegate).build()?;
```

- `DelegateBudget::new(max_depth, max_turns)`: the limits for **one run tree**, a template and
  not a counter. `max_depth()` and `max_turns()` read it.
- `DelegateTool::builder(budget)`: `specialist(role, description, &agent)` (roster order is
  kept), `name(..)` (default `delegate`), `max_result_chars(..)`, `build()`.
- `build()` refuses an empty roster, an empty or duplicate role, an empty tool name, and a
  budget with a zero depth or zero turns.

The tool's arguments are `role` and `task`. `role` is a JSON-schema `enum` made from the
roster, so a model that follows the schema can only name a real specialist; the tool
description lists each role with its description. Use your own role enum by passing
`MyRole::Researcher.to_string()` as the role name.

## What one call does

1. Arguments are checked. A bad shape, an unknown role or a blank task is an error result.
   The same check runs in the agent loop's whole-batch preflight (see below).
2. The depth is checked: a run that is already `max_depth` levels deep gets an error.
3. Turns are **reserved** out of the calling run's unspent turns: the specialist's
   `max_iterations`, or what is free if that is smaller. Nothing free gives an error result.
4. The specialist runs on a fresh `Context` (add `specialist_with_history` to give it
   [some of the lead's conversation](01-agent-as-a-tool.md#what-the-child-inherits)) with its own model, instructions and tools, with
   its iteration limit lowered to the grant. Its final text, capped, is the result.
5. When the call ends, turns the specialist did not use are free again.

Every refusal is an error `ToolOutput` paired with the call, so the model reads it and can do
the work itself or change course.

## The run tree and its budget

Limits belong to the **root run**, not to the tool. Each `Agent::run` gets a fresh pool made
from the `DelegateBudget` of the delegate tool in its tool set, so a second run on the same
agent starts over and concurrent runs never share turns. The root run binds the limits when it
starts: any tool that is delegation-aware (a `DelegateTool`, or an `AgentTool` whose agent has
one) reports them through the hidden `Tool::delegation_limits`, so everything below the root is
charged from its first turn. A custom tool that wraps a delegate should forward it; a wrapper
that does not still works when nothing else in the tree is running, and is otherwise refused
with the turn-budget error rather than allowed to run unbacked. The tree's private state travels
with every child run (through the tool call context, not `Context::metadata`), so neither a
caller nor a model can set or reset it.

- **Depth.** Every child run is a level, including a plain `Agent::as_tool` hop, so a delegate
  hidden behind an `as_tool` bridge cannot start over. `max_depth = 1` lets the lead delegate
  but nothing below it.
- **Turns, one pool, lead included.** The pool counts model turns taken by every run in the
  tree: the lead's own turns (repair turns too) and each specialist's. The executor **claims
  each model turn atomically** against the run's live balance (its grant, less turns taken,
  less what its running children hold, less what finished ones used). The last turn a run can
  claim is a **tool-free answer**, so a run that has delegated can always write its answer, and
  a repair turn is only allowed while the turn after it can still offer tools. With 3 turns in
  total the lead's second turn is its last and cannot call tools; a manager whose workers spent
  part of its grant answers without tools on the turn after.
- **Grants.** A child's grant comes out of its parent's unspent turns, keeping one for the
  parent's answer, so a manager can lend turns to its worker. An `as_tool` hop is charged the
  same way, so a ten-turn bridge under a three-turn root gets only what the root can spare.
- **No overshoot under concurrency.** Granting is one atomic step under a lock, before the
  specialist starts. Calls running at once split what is free; the total never exceeds it.
  Which of two simultaneous calls is refused when only one fits depends on arrival order; the
  counts do not.
- **Exact refunds.** The specialist's run **owns** its grant. It settles once, when the child's
  task has really ended (finished, failed, a hook fault, a panic, cancelled): unused turns
  return and used ones stay spent. A caller that gives up on a call (a tool timeout, say) does
  not free the grant while the child is still running, and a run that has ended cannot start
  children.
- **Nesting.** To let a specialist delegate, give its agent a delegate tool built with the same
  `DelegateBudget` (a clone). Give each run a `max_iterations` it should use: a run's grant is
  held while it works.

## Cancellation and results

The specialist's run gets a child of the call's cancellation token, so cancelling the lead
stops every level (with `CancelPolicy::Immediate`, the default; `AfterToolBatch` lets started
calls finish, as for any tool). The result text is capped like `as_tool`, error text included.

## Malformed batches

A model can send several `delegate` calls at once with some malformed.

- With `ToolRepairPolicy` on the lead, the whole batch is rejected before anything runs when
  any call has a bad shape, an unknown role or a blank task (`Tool::check_args` is how a tool
  joins the preflight). No specialist starts, no turn is reserved, and the model gets a
  corrective turn, which is one of the lead's own turns in the pool.
- With repair off (the default), each call is judged alone: good calls run, and each bad call
  gets its own paired error result.
- Every result the tool produces, early errors included, is cut to `max_result_chars`. That
  includes the validation errors a `ToolSet` answers with itself when repair is off: a tool
  states its bound through `Tool::result_cap`.

## Constraints

- No dynamic agent creation: the roster is fixed when you build the tool.
- The result is text only; the lead owns synthesis.
- Small local models handle a roster of a few roles best; keep descriptions short.
