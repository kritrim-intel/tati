# Recorded Ollama replies

Recorded from Ollama 0.40.26, `/api/chat` and `/api/show`, model `qwen3.5:4b` (Q4_K_M),
`num_ctx` 4096, temperature 0, seed 7. All prompts are invented. `show.json` keeps only the
fields the client reads; the others are the server's bytes.

| File | Request |
| --- | --- |
| `text.ndjson` | streamed answer |
| `think.ndjson` | streamed, `think: true` |
| `tool.ndjson` | streamed, two tool calls |
| `tool.json` | one tool call, not streamed |
| `length.ndjson` | cut by `num_predict` |
| `format.json` | `format` with a schema |
| `overflow.json` | HTTP 400, prompt longer than the window, `truncate: false` |
| `missing.json` | HTTP 404, unknown model |
