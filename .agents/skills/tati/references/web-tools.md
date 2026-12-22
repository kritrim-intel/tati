# Web tools (feature `web`)

`tati::vended_tools`: `web_fetch` and `http_request`. `web` implies `tools` and `tls`.

```rust
use tati::vended_tools::{WebLimits, http_request, web_client, web_fetch};

let client = web_client();                       // no auto-redirects; the tools follow and check
let limits = WebLimits::new();
Agent::builder("researcher", model)
    .instructions("..")
    .tool(web_fetch(client.clone(), limits.clone()))   // url, offset -> markdown window
    .tool(http_request(client, limits))                // method, url, headers, body
    .build()?;
```

- The `WebClient` is injected (`web_client()`, or `WebClient::from_builder(reqwest::Client::builder()..)`, which turns redirects off). Put secrets in its `default_headers`, not in model arguments.
- `WebLimits`: `response_bytes` (2 MiB), `output_chars` (16,000), `redirects` (5), `timeout` (30 s),
  `allow_private(bool)` (off), `allow_hosts([..])`.
- Only http and https. Loopback, private, link-local (cloud metadata), CGNAT and `.local`,
  `.internal`, `.lan` names are refused unless `allow_private(true)`; the check is on the address,
  not the DNS answer. Use `allow_hosts` to pin sites.
- Every redirect hop is rechecked. A redirect to another site is not followed (the result names the address) unless `cross_origin_redirects(true)`: the client's `default_headers` would go along.
- `web_fetch`: HTML becomes markdown (scripts and styles dropped), other text as is; a long page
  ends with `use offset N to read on`; 4xx/5xx and non-text are error results; read-only.
- `http_request`: any method; 404 is a normal result; destructive and open-world, so put
  `Approval::Always` on it when a person must see each call. `host` and `content-length` cannot
  be set.
- No JavaScript is run: script-built pages come back nearly empty.
