# Agent layer gap plan

Status: proposed. G1, G2 and G3 are done (GitLab issues #48, #49 and #50, closed). G6a (#52) and G4 (#53) are done. G5 (#55) and G6b (#56) are done. G7 (#57) is done. G8 (#58) is done. G9 is specified in issue #59. Where an issue differs from this plan, the issue is right. The plan comes from comparing tati's agent layer with agentbyte and the
Strands Rust SDK. It does not replace the open Milestone 4 work (config, M4.2, open-source
readiness).

## Rules for every step

- The agent stays stateless: everything a run carries over lives in `Context`.
- Canonical history is never rewritten. Compaction changes only the request view.
- A history never holds a tool call without its result.
- Every new behaviour is opt-in; the default build and default agent behave as today.
- Strands and agentbyte are references only. Code is written by hand.
- Each step ships with tests, a guide, an example, `docs/design.md` and the repo skill.

## Order

| Step | Work | Size | Needs |
| --- | --- | --- | --- |
| G1 | Run token limits | S | none |
| G2 | Checked structured output | S | none |
| G3 | Parent history for agent tools | M | none |
| G4 | Extension points: plugins and tool middleware | M | none |
| G5 | Skills | M | G4 |
| G6 | Context management: summaries and offloading | L | G1 (usage counting) |
| G7 | Sessions | M | G6 (so summaries are saved once) |
| G8 | Model routing and fallback | M | none |
| G9 | Background tasks | L | G4, G1 |

Sizes are relative: S is a few days or less, L is the largest and may split into several tickets.

## G1. Run token limits

- `RunLimits { output_tokens, total_tokens }`, each optional, set with `AgentBuilder::limits`.
- Checked before each model call. A run over a limit ends with a new `FinishReason::TokenLimit`.
  It may overshoot by the calls in flight, because usage is only known after a reply.
- Child runs already forward usage to their ancestors, so a parent limit covers children. A
  child may have a tighter limit of its own, never a looser one.
- `Session` commits only `EndTurn` and `Interrupt`, so a run stopped by a limit is not saved, the
  same as the iteration limit.
- Done when: tests cover a single run, a delegating run, a resumed run and a server that reports
  no usage (the limit cannot apply; document it).

## G2. Checked structured output

- Today the schema goes to the server and the caller decodes afterwards.
- `AgentBuilder::output_checked(constraint, retries)`: decode the final reply inside the loop with
  `OutputConstraint::decode`. On failure, add the problem as a corrective turn and ask again, as
  tool-call repair does.
- A corrective turn uses an iteration. With none left, the run ends with an error that names the
  decode failure.
- Done when: tests cover first-try success, repair, exhausted retries and a fenced reply.

## G3. Parent history for agent tools

The child starts with a fresh `Context` today. Let the application choose what it inherits.

```rust
pub enum HistoryInheritance {
    None,            // default, today's behaviour
    LastUserTask,
    Recent(usize),   // at least n messages, never splitting a tool group
    Full,
    Custom(Arc<dyn HistorySelector>),
}
```

- Set with `AgentTool::history(..)`, and per specialist on `DelegateTool`; the same on
  `SubagentTool`.
- User preference: `HistorySelector` receives the parent history and the run metadata
  (`Context::metadata`), so an application can pick a policy per user or per request without
  building a new agent. The model does not choose.
- `ToolContext` has no history today. Give delegation tools a read-only snapshot taken **before**
  the assistant message that made the call, because that message is pushed to history before its
  tools run.
- Never inherit the parent system prompt or reasoning. Inherited messages are not copied back
  into the parent.
- The child's `ContextPolicy` trims what it received. The task message is always kept.
- Security: history can hold secrets and untrusted tool output. Say so in the guide.
- Done when: tests cover each variant, parallel calls in one batch, pause and resume (the saved
  child context must not inherit twice) and selection by metadata.

## G4. Extension points

What tati has: hooks (observe, deny, replace or retry a tool call, replace its result, add text to
a request) and `ChatModel` wrappers (`Retry`, `ConcurrencyLimit`, `Logged`), which already act as
model middleware.

What is missing: a way to wrap a tool execution (timing, caching, rate limits) without wrapping
each tool, and a way to ship hooks, tools and instructions as one unit.

| Strands concept | Tati answer |
| --- | --- |
| Hooks | Keep `Hook` |
| Model middleware | Keep `ChatModel` wrappers; document the pattern |
| Tool middleware | New `ToolMiddleware` with `wrap(call, ctx, next)` |
| Interventions | No new trait. Hooks already deny, change and interrupt; add a policy example |
| Plugins | New `Plugin` trait |

```rust
pub trait Plugin: Send + Sync {
    fn name(&self) -> &str;
    fn tools(&self) -> Vec<Arc<dyn Tool>> { Vec::new() }
    fn hooks(&self) -> Vec<Arc<dyn Hook>> { Vec::new() }
    fn tool_middleware(&self) -> Vec<Arc<dyn ToolMiddleware>> { Vec::new() }
    fn instructions(&self) -> Option<String> { None }
}
```

- `Plugin` is static. It does not mutate the agent at start-up as the Strands one does.
- Order is registration order. Before-call hooks run first, then approval, then middleware around
  the call, then after-call hooks. Approval and denial cannot be bypassed by middleware.
- `docs/design.md` lists a middleware chain as out of scope for the first version. Update that
  decision in this step.
- Hooks cannot replace the messages of a model request. Leave that out unless a real case needs
  it: it would bypass the context budget.
- Done when: tests cover ordering, short-circuit, cancellation inside middleware, duplicate tool
  names from plugins and the build errors.

## G5. Skills

- A skill is a directory with `SKILL.md`: a name, a description and instructions.
- `Skills` is a `Plugin`. The system prompt lists names and descriptions only; a `skill` tool
  loads one body on demand. This keeps small context windows small.
- Activated skill names live in `Context::state`, so sessions and pauses keep them.
- Behind a `skills` feature. No YAML crate is approved, so read only `name` and `description` from
  the front matter and reject anything more complex.
- The loader reads files only. Running a skill's scripts is left to the sandbox tools.
- Done when: tests cover discovery, duplicate names, a missing file, path escapes and an oversized
  body.

## G6. Context management

What tati has: sliding window, tool-result shortening, overflow retry, deferred tool loading and
memory recall.

- **G6a Summaries.** `ContextPolicy::with_summarizer(model, threshold)`. When the history passes
  the threshold, summarise the groups that would be dropped. Store the summary and the position it
  covers with the context, so it is written once and extended, not redone on every request. Send
  it as labelled data, not as a system instruction. If summarising fails, fall back to trimming.
  Its tokens count in usage and in G1 limits.
- **G6b Offloading.** An `OffloadStore` trait: a large tool result goes to the store, the request
  view keeps a short preview and an id, and a `read_offloaded` tool fetches ranges.
- Decide first where the summary lives: a new `Context` field (serde default, check the snapshot
  version) or `Context::state` (no format change, but tools can write it). Prefer the new field.
- Done when: tests show history unchanged, tool groups unsplit, one summary call per extension,
  and a fact from a dropped turn still answerable on a live 32k model.

## G7. Sessions

What tati has: `SessionStore` (load and save with a revision check), `FileSessionStore` and
`Session`, which saves a run that ends with `EndTurn` or pauses.

What Strands adds that is worth taking:

- `list` and `delete` on the store.
- `Session::run_stream`. Today only non-streaming runs go through a session.
- History of snapshots, with restore to an earlier one.
- A save strategy: after the run (default) or after each tool batch, so a crash loses less. A
  mid-run save must still satisfy the tool-call/result rule.

Keep the revision check; it is stricter than a plain overwrite. New store methods need defaults
so existing stores still compile.

Done when: tests cover stale revisions with each new method, a dropped stream, restore and a
crash between two tool batches.

## G8. Model routing and fallback

- `Router` is itself a `ChatModel`, so the loop does not change. Candidates are named models; a
  `RoutingStrategy` trait picks one.
- Ship `Fallback` first (next candidate on failure), then a classifier strategy.
- Hard parts, to settle in the design:
  - `wire_request` and `sends_reasoning` drive the token budget before the model is picked. For
    fallback, budget for the most expensive candidate.
  - Candidates can differ in tool calling (native or prompt JSON) and constrained output.
  - Never fall back after the first stream event reached the caller.
- Done when: tests cover fallback order, mixed capabilities, cancellation and overflow.

## G9. Background tasks

- A slow tool returns an acknowledgement at once; the result arrives before a later model call.
- The application marks which tools run in the background. Strands also lets the model choose per
  call; skip that, since small local models choose badly and it grows every schema.
- Delivery must keep the history valid: add the result as a new tool call and result pair.
- A run waits for its tasks before ending. Dropping the stream aborts them. A run does not pause
  while tasks are running: it waits for them first.
- Bound concurrency. Background child agents take turns from the same delegation budget.
- Tasks that outlive a run, and surviving a process restart, are out of scope.
- Done when: tests cover completion order, failure, cancellation, pause, limits and a model that
  tries to end while a task is running.

## Not in this plan

Orchestrators (round-robin, selector, plan, handoff), graph workflows with checkpoints, context
providers, agent-to-agent protocol, evaluation and a web UI.

## Open decisions

1. Is the order right, or should extension points and skills come before G1 to G3?
2. G4: is tool middleware needed now, or are plugins and hooks enough for the first cut?
3. G6: new `Context` field or `Context::state`?
4. G6b and G7 add storage traits. One shared trait, or two small ones?
