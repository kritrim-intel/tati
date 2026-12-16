# Evaluating an agent

Enable the `eval` feature to run named cases against an agent. Each case starts with a
fresh context. `Check` can compare the final answer, check the exact ordered sequence of model-requested tool calls, and reject tool errors. Incomplete runs fail even if their checks pass. If the agent repairs a malformed call, tool-order checks fail because the malformed request may be unavailable. Synthetic background results do not count as model requests.
`Report` contains failure messages and a pass rate. An empty suite has no pass rate.

Each case may include a rubric. Supply a `ChatModel` as the suite's judge to evaluate
its recorded messages. The judge must return a JSON object with boolean `pass` and string
`reason`. Invalid responses, model errors, and missing judges fail the case. A model judge
can be inconsistent or manipulated by task data, so use deterministic checks where possible.
The complete trajectory, including tool inputs and outputs, is sent to the judge. Only use
a judge trusted with that data.

Run the offline example with `cargo run --features eval --example eval`. Replace its
`MockModel` with an `OpenAiCompatClient` to evaluate a local model. The same agent and judge
instances are reused across cases. Stateful models and tools may retain state even though
contexts are fresh. This feature does not store reports or enforce test isolation for tools.
