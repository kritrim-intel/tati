# Web tools: `web_fetch` and `http_request`

Two tools let a model use the web. `web_fetch` reads a page as markdown, so a small model sees
headings, lists and links instead of tags. `http_request` sends one HTTP request and returns the
status, a few headers and the body as text, which suits APIs. Both are behind the `web` cargo
feature, which also turns on `tools` and
`tls`.

```bash
cargo add tati --features web
```

```rust
use tati::vended_tools::{WebLimits, http_request, web_client, web_fetch};

let client = web_client();
let limits = WebLimits::new();

Agent::builder("researcher", model)
    .instructions("Read pages to answer.")
    .tool(web_fetch(client.clone(), limits.clone()))
    .tool(http_request(client, limits))
    .build()?;
```

Run `cargo run --example web_tools --features web` to see both against a server on this machine.

## The client is yours

Both tools take a `WebClient`. `web_client()` is a ready one. For proxies, TLS roots, default
headers or a user agent, build your own with `WebClient::from_builder(reqwest::Client::builder()...)`.
Whatever redirect policy the builder had is replaced by "none": the tools follow redirects one
hop at a time and check each hop, so a client that followed them itself could reach an address
the limits never saw.

Your client's `default_headers` go with every request, to every site the tools reach. A
redirect to another site (another scheme, host or port; `http` to `https` on the same host
counts as the same site) is therefore **not followed**: the result says where it points and
the model asks for that address itself. `WebLimits::cross_origin_redirects(true)` follows them;
do that only when the client carries no secrets, or `allow_hosts` lists only sites that may see
them. A `307` or `308` that would resend a request body to another site is never followed.

## What is bounded

| Limit | Default | `WebLimits` |
| --- | --- | --- |
| Bytes of body read | 2 MiB | `response_bytes` |
| Characters in one result, address and notes included | 16,000 (at least 256) | `output_chars` |
| Redirects followed | 5 | `redirects` |
| Time for one request, body included | 30 s | `timeout` |

A longer body is cut and the result says so. `web_fetch` shows a long page in windows: the
result ends with `use offset N to read on`, and the model passes `offset` for the next part.
A cancelled run stops the request at once. A response that is not text (an image, a zip) is
named, not shown.

## Where it may go

- Only `http` and `https` addresses. A redirect to `file://` or anything else is refused.
- Addresses on this machine or a private network are refused: `localhost`, `127.0.0.0/8`,
  `10/8`, `172.16/12`, `192.168/16`, `169.254/16` (cloud metadata), `100.64/10`, IPv6 loopback,
  unique-local and link-local, and names ending in `.local`, `.internal`, `.lan`. This keeps a
  model from reaching services next to your program. `allow_private(true)` turns it off, for a
  local server of your own.
- `allow_hosts(["example.com"])` allows only those hosts and their subdomains. Use it when the
  model should read a known set of sites.
- Every redirect hop goes through the same checks. A hop to another origin drops the headers
  the model set, so a token meant for one server does not reach another.

`web_client()` (and `WebClient::from_builder`) also check the DNS answer when the connection
is made, so a public name that resolves to a private address, including one that changes its
answer between the check and the connection (DNS rebinding), is refused. To reach a local
server by name, pair `allow_private(true)` with `web_client_allowing_private()` (or
`WebClient::from_builder_allowing_private`). Behind a proxy the proxy resolves the name, so use
`allow_hosts` there.

## `http_request`

Arguments: `url`, `method` (GET by default; HEAD, POST, PUT, PATCH, DELETE), `headers` and
`body`. The `host`, `content-length`, `transfer-encoding` and `connection` headers are the
client's and cannot be set. A status such as 404 is a normal result the model reads; a failed
connection or a timeout is an error result. The tool is annotated as destructive and
open-world; put `Approval::Always` on it when a person should see each call.

Secrets belong in the client (`default_headers`), not in the model's arguments.

## `web_fetch`

Arguments: `url` and `offset`. HTML becomes markdown with `script`, `style`, `noscript`,
`svg`, `iframe` and `template` left out; other text (plain, JSON, XML) comes back as it is.
A status of 400 or more, or a body that is not text, is an error result. Links stay as the page
wrote them, so a relative link is relative to the address shown at the top of the result.
The tool is read-only.

## Troubleshooting

- *"is a local or private address"*: call `allow_private(true)` for a local server, or fix the
  address.
- *"more than 5 redirects"*: the server loops, or raise `redirects`.
- *A page comes back nearly empty*: it builds itself with JavaScript. `web_fetch` does not run
  scripts; use the site's API with `http_request`.
- *Everything times out*: raise `timeout`, or check the proxy on your client.
