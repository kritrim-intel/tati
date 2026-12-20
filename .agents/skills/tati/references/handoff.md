# Handoffs

Enable `orchestration` for `HandoffTeam`, `HistoryTransfer` and `FinalResponder`.
Register agents by name, set an entry key and cap transfers, then call
`HandoffTeam::build(Workflow::builder(name).version(version))`. The resulting
workflow takes the task as a JSON string and returns an answer as a JSON string.
The scoped `transfer_to_agent` tool accepts a registry key and a reason.

Use `HistoryTransfer::Drop` for text only (default), `AsNotes` for structured text
results, or `Keep` for complete exchanges supported by the receiver. `Keep`
downgrades incompatible exchanges to notes with a content-free workflow event.
Explicitly opt existing delegation in with `AgentTool::history_transfer` or
`DelegateToolBuilder::specialist_with_transfer`.

`LastAgent` and `Forward { from }` return text unchanged with zero relay calls.
`Synthesize` makes one tool-free model request. For restart recovery between hops
use `run_resumable`. Treat tools in interrupted hops as at-least-once and bump the
workflow version when registry bindings or orchestration policies change.
