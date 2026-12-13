# Security: what protects what

Read this before giving a model a shell, file, web or MCP tool, or when deciding what an agent
may do.

## Contents

- The controls, in order
- What is not a boundary
- Secrets
- Interrupted runs

## The controls, in order

A model can only call the tools you give it, so the first control is which tools you add. A call
then meets, in order:

1. Argument validation against the tool's schema (feature `jsonschema` checks every keyword).
2. Hooks: your code can deny a call (`HookOutcome::DenyTool`) before it runs; see [hooks.md](hooks.md).
3. Approval: `Approval::Always` or an interrupt pauses the run for a human; see
   [interrupts.md](interrupts.md).
4. The tool itself: a sandbox for shell and files, an MCP server for another program's tools.

`Agent::call_tool` (your code running a tool) goes through steps 1 to 3 as well; see
[direct-calls.md](direct-calls.md).

## What is not a boundary

- Tool annotations (`read_only`, `destructive`) are claims a tool makes about itself; they help a
  UI and stop nothing. An MCP server's hints come from a program you do not control.
- `LocalSandbox` is the host. It withholds most environment variables from commands and nothing
  else: a command reads any file your user can. For isolation, implement `Sandbox` over a
  container or virtual machine; see [sandbox.md](sandbox.md).
- A started MCP program gets a short environment but can read the files your user can.
- Model output is untrusted input: validate what a tool receives as you would from a user.

## Secrets

- Read keys from the environment (`api_key_env`); keep them out of code and tracked files.
- `mcp.json` values use `${NAME}`; a literal value under a name like `Authorization` or
  `API_KEY` is refused, and printing a configuration shows names, not values.
- Give a tool only the environment variables it needs.

## Interrupted runs

A tool waiting for approval runs again from the start when answered, and a run that dies
mid-call may or may not have run it. Ask before side effects (delete, send, spend). Saved
sessions are locked across processes, so a paused call is answered once.

## Checklist

- Add only the tools the task needs, each with the narrowest sandbox.
- Put `Approval::Always` or a hook on anything that deletes, sends or spends.
- Treat each MCP server like any program you run.
