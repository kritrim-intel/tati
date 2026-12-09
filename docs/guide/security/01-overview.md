# Security: what protects what

Tati gives a model tools, and a tool can do real things. This page pulls together what protects
you, and what does not. Each point links to the guide with the details.

## What a model can do

A model can only call the tools you gave it. It cannot run a command, read a file or reach the
network unless a tool does that. So the first control is **which tools you add**.

## The controls, in the order a call meets them

1. **Argument checks.** Arguments are validated against the tool's schema before it runs.
   Enable `jsonschema` for every keyword. [Tools](../1-tools/01-tools.md)
2. **Hooks.** Your code can deny, change or retry a call before it runs and see the result
   after. [Hooks](../4-agents/03-hooks.md)
3. **Approval.** A tool with `Approval::Always`, or one that asks a question, pauses the run for
   a human. The pause can be saved and resumed after a restart.
   [Interrupts](../4-agents/04-interrupts.md)
4. **The tool itself.** What a tool can reach is up to its code: a sandbox for shell and files,
   an MCP server for another program's tools. [Sandbox](../1-tools/02-sandbox.md),
   [MCP](../1-tools/04-mcp.md)

Direct calls go through steps 1 to 3 as well, so your own code cannot skip a check by calling a
tool itself. [Direct calls](../4-agents/05-direct-tool-calls.md)

## What is not a boundary

- **Tool annotations** (`read_only`, `destructive`) are claims a tool makes about itself. They
  help your UI; they do not stop anything. An MCP server's hints are claims of a program you do
  not control.
- **`LocalSandbox` is the host machine.** It does not isolate. It withholds most environment
  variables from commands and nothing else: a command can read any file your user can, and on
  Linux your process's own environment. For isolation, implement `Sandbox` over a container or
  a virtual machine, and keep secrets out of reach there.
- **A started MCP program** gets a short environment, but it can read the files your user can.
- **The model's output is untrusted input.** A tool should check what it is given, as it
  would from a user.

## Secrets

- Never write a key in code or in a tracked file. Settings classes and the OpenAI-compatible
  client read keys from the environment.
- `mcp.json` values use `${NAME}`, filled in from the environment when you connect. A literal
  value under a name like `Authorization` or `API_KEY` is refused, and printing a configuration
  shows names, not values.
- A program tati starts does not inherit your other environment variables.

## Side effects when a run is interrupted

A tool that was waiting for approval runs again from the start when answered, and a run that
dies mid-call may or may not have run it. Ask before side effects, and see
[Interrupts](../4-agents/04-interrupts.md#side-effects-and-crashes). Saved sessions are locked
across processes, so a paused call is answered once.
[Sessions](../3-context/02-sessions.md)

## A checklist

- Add only the tools the task needs; give each the narrowest sandbox you can.
- Use `Approval::Always` or a hook for anything that deletes, sends or spends.
- Keep credentials in the environment; give a tool only the variables it needs.
- Treat MCP servers like any program you run: install only ones you trust.
