//! `http_request` and `web_fetch`: the web through a `reqwest::Client` you inject.
//!
//! Redirects are followed here, one hop at a time, so each hop is checked against the same
//! rules as the first request and the count is bounded. Use a client that does not follow
//! redirects itself ([`web_client`] is one).

use std::collections::BTreeMap;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::time::Duration;

use reqwest::header::{CONTENT_TYPE, HeaderMap, HeaderName, HeaderValue, LOCATION};
use reqwest::{Client, Method, StatusCode, Url};
use schemars::JsonSchema;
use serde::Deserialize;

use crate::tool::{FunctionTool, ToolAnnotations, ToolContext, ToolError, ToolOutput, cap_chars};

/// What the web tools may do. The defaults suit a small local model with a 32k window.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct WebLimits {
    /// The most bytes of a response body read; the rest is dropped.
    pub response_bytes: usize,
    /// The most characters of text in one result.
    pub output_chars: usize,
    /// The most redirects followed for one request.
    pub redirects: usize,
    /// The longest one request may take, redirects and body included.
    pub timeout: Duration,
    /// Whether addresses on the local machine or a private network may be fetched.
    pub allow_private: bool,
    /// When set, only these hosts (and their subdomains) may be fetched.
    pub allow_hosts: Option<Vec<String>>,
}

impl Default for WebLimits {
    fn default() -> Self {
        Self {
            response_bytes: 2 * 1024 * 1024,
            output_chars: 16_000,
            redirects: 5,
            timeout: Duration::from_secs(30),
            allow_private: false,
            allow_hosts: None,
        }
    }
}

impl WebLimits {
    /// The defaults.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the most bytes of a body read.
    #[must_use]
    pub fn response_bytes(mut self, bytes: usize) -> Self {
        self.response_bytes = bytes;
        self
    }

    /// Set the most characters in one result.
    #[must_use]
    pub fn output_chars(mut self, chars: usize) -> Self {
        self.output_chars = chars;
        self
    }

    /// Set the most redirects followed (0 follows none).
    #[must_use]
    pub fn redirects(mut self, redirects: usize) -> Self {
        self.redirects = redirects;
        self
    }

    /// Set the longest one request may take.
    #[must_use]
    pub fn timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Allow `localhost` and private network addresses. Off by default, so a model cannot
    /// reach services next to the program. Only literal addresses and well-known local names
    /// are checked: a public name that resolves to a private address is not caught, so use
    /// [`allow_hosts`](Self::allow_hosts) when that matters.
    #[must_use]
    pub fn allow_private(mut self, allow: bool) -> Self {
        self.allow_private = allow;
        self
    }

    /// Fetch only these hosts and their subdomains.
    #[must_use]
    pub fn allow_hosts<I, S>(mut self, hosts: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.allow_hosts = Some(
            hosts
                .into_iter()
                .map(|h| h.into().trim().to_ascii_lowercase())
                .collect(),
        );
        self
    }

    fn check(&self, url: &Url) -> Result<(), ToolError> {
        if !matches!(url.scheme(), "http" | "https") {
            return Err(ToolError::msg(format!(
                "only http and https addresses are allowed, not `{}`",
                url.scheme()
            )));
        }
        let host = url
            .host_str()
            .ok_or_else(|| ToolError::msg("the address has no host"))?
            .trim_matches(['[', ']'])
            // `localhost.` is `localhost`: a trailing dot must not get past the checks.
            .trim_end_matches('.')
            .to_ascii_lowercase();
        if let Some(allowed) = &self.allow_hosts
            && !allowed
                .iter()
                .any(|a| host == *a || host.ends_with(&format!(".{a}")))
        {
            return Err(ToolError::msg(format!("`{host}` is not an allowed host")));
        }
        if !self.allow_private && is_private(&host) {
            return Err(ToolError::msg(format!(
                "`{host}` is a local or private address, which is not allowed"
            )));
        }
        Ok(())
    }
}

fn is_private(host: &str) -> bool {
    if let Ok(ip) = host.parse::<IpAddr>() {
        return match ip {
            IpAddr::V4(v4) => private_v4(v4),
            IpAddr::V6(v6) => private_v6(v6),
        };
    }
    host == "localhost"
        || [".localhost", ".local", ".internal", ".lan"]
            .iter()
            .any(|suffix| host.ends_with(suffix))
}

fn private_v4(ip: Ipv4Addr) -> bool {
    let [a, b, ..] = ip.octets();
    a == 0
        || ip.is_private()
        || ip.is_loopback()
        || ip.is_link_local()
        || ip.is_unspecified()
        || ip.is_broadcast()
        || (a == 100 && (64..128).contains(&b))
}

fn private_v6(ip: Ipv6Addr) -> bool {
    if let Some(v4) = ip.to_ipv4_mapped() {
        return private_v4(v4);
    }
    let s = ip.segments();
    // NAT64 (64:ff9b::/96) carries an IPv4 address in its last 32 bits.
    if s[..6] == [0x64, 0xff9b, 0, 0, 0, 0] {
        let [a, b] = s[6].to_be_bytes();
        let [c, d] = s[7].to_be_bytes();
        return private_v4(Ipv4Addr::new(a, b, c, d));
    }
    let first = s[0];
    ip.is_loopback() || ip.is_unspecified() || first & 0xfe00 == 0xfc00 || first & 0xffc0 == 0xfe80
}

/// A client for the web tools: no automatic redirects (the tools follow them and check each
/// hop), a user agent, and a connect timeout.
pub fn web_client() -> Client {
    Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .user_agent(concat!("tati/", env!("CARGO_PKG_VERSION")))
        .connect_timeout(Duration::from_secs(10))
        .build()
        .unwrap_or_default()
}

/// A response, read up to the limit.
struct Fetched {
    status: StatusCode,
    headers: HeaderMap,
    body: Vec<u8>,
    /// More body was there than was read.
    cut: bool,
    url: Url,
}

impl Fetched {
    fn content_type(&self) -> String {
        self.headers
            .get(CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_ascii_lowercase()
    }

    fn is_text(&self) -> bool {
        let kind = self.content_type();
        let kind = kind.split(';').next().unwrap_or("").trim();
        kind.is_empty()
            || kind.starts_with("text/")
            || kind.ends_with("+json")
            || kind.ends_with("+xml")
            || matches!(
                kind,
                "application/json"
                    | "application/xml"
                    | "application/javascript"
                    | "application/x-www-form-urlencoded"
                    | "application/yaml"
                    | "application/x-yaml"
            )
    }

    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }
}

struct Request {
    method: Method,
    url: Url,
    headers: Vec<(HeaderName, HeaderValue)>,
    body: Option<String>,
}

/// Send `request`, following redirects by hand, and read the body up to the limit.
async fn fetch(
    client: &Client,
    limits: &WebLimits,
    mut request: Request,
    ctx: &ToolContext,
) -> Result<Fetched, ToolError> {
    let work = async {
        let mut hops = 0;
        loop {
            limits.check(&request.url)?;
            let mut builder = client.request(request.method.clone(), request.url.clone());
            for (name, value) in &request.headers {
                builder = builder.header(name, value);
            }
            if let Some(body) = &request.body {
                builder = builder.body(body.clone());
            }
            let mut response = builder
                .send()
                .await
                .map_err(|e| ToolError::msg(format!("request failed: {}", describe(&e))))?;
            let status = response.status();
            if status.is_redirection()
                && let Some(next) = response.headers().get(LOCATION)
            {
                if hops >= limits.redirects {
                    return Err(ToolError::msg(format!(
                        "more than {} redirects",
                        limits.redirects
                    )));
                }
                hops += 1;
                let next = next
                    .to_str()
                    .ok()
                    .and_then(|l| request.url.join(l).ok())
                    .ok_or_else(|| ToolError::msg("the redirect has no usable address"))?;
                if next.origin() != request.url.origin() {
                    // Headers the model set are for the server it named.
                    request.headers.clear();
                }
                if status == StatusCode::SEE_OTHER
                    || (matches!(status.as_u16(), 301 | 302) && request.method == Method::POST)
                {
                    request.method = Method::GET;
                    request.body = None;
                }
                request.url = next;
                continue;
            }
            let headers = response.headers().clone();
            let mut body = Vec::new();
            let mut cut = false;
            while let Some(chunk) = response.chunk().await.map_err(|e| {
                ToolError::msg(format!("reading the response failed: {}", describe(&e)))
            })? {
                let room = limits.response_bytes.saturating_sub(body.len());
                if chunk.len() > room {
                    body.extend_from_slice(&chunk[..room]);
                    cut = true;
                    break;
                }
                body.extend_from_slice(&chunk);
            }
            return Ok(Fetched {
                status,
                headers,
                body,
                cut,
                url: request.url.clone(),
            });
        }
    };
    tokio::select! {
        () = ctx.cancellation.cancelled() => Err(ToolError::msg("cancelled")),
        result = tokio::time::timeout(limits.timeout, work) => result.unwrap_or_else(|_| {
            Err(ToolError::msg(format!(
                "no complete answer within {} seconds",
                limits.timeout.as_secs()
            )))
        }),
    }
}

/// An error without the address, which can hold a token in its query.
fn describe(error: &reqwest::Error) -> String {
    let kind = if error.is_timeout() {
        "timed out"
    } else if error.is_connect() {
        "could not connect"
    } else if error.is_redirect() {
        "redirect problem"
    } else if error.is_body() || error.is_decode() {
        "bad response body"
    } else {
        "transport error"
    };
    kind.to_owned()
}

fn parse_url(text: &str) -> Result<Url, ToolError> {
    Url::parse(text.trim()).map_err(|e| ToolError::msg(format!("not a valid address: {e}")))
}

#[derive(JsonSchema, Deserialize, Clone, Copy)]
#[serde(rename_all = "UPPERCASE")]
enum HttpMethod {
    Get,
    Head,
    Post,
    Put,
    Patch,
    Delete,
}

impl HttpMethod {
    fn method(self) -> Method {
        match self {
            Self::Get => Method::GET,
            Self::Head => Method::HEAD,
            Self::Post => Method::POST,
            Self::Put => Method::PUT,
            Self::Patch => Method::PATCH,
            Self::Delete => Method::DELETE,
        }
    }
}

#[derive(JsonSchema, Deserialize)]
struct HttpArgs {
    /// The method. GET when left out.
    method: Option<HttpMethod>,
    /// The full address, starting with http:// or https://.
    url: String,
    /// Request headers.
    headers: Option<BTreeMap<String, String>>,
    /// The request body, as text.
    body: Option<String>,
}

/// Headers the model may not set: the client owns them.
const FORBIDDEN: [&str; 4] = ["host", "content-length", "transfer-encoding", "connection"];

fn headers_of(
    given: Option<BTreeMap<String, String>>,
) -> Result<Vec<(HeaderName, HeaderValue)>, ToolError> {
    given
        .unwrap_or_default()
        .into_iter()
        .map(|(name, value)| {
            let header = HeaderName::try_from(name.as_str())
                .map_err(|_| ToolError::msg(format!("`{name}` is not a header name")))?;
            if FORBIDDEN.contains(&header.as_str()) {
                return Err(ToolError::msg(format!("the `{name}` header cannot be set")));
            }
            let value = HeaderValue::try_from(value.as_str())
                .map_err(|_| ToolError::msg(format!("the value of `{name}` is not allowed")))?;
            Ok((header, value))
        })
        .collect()
}

const SHOWN_HEADERS: [&str; 6] = [
    "content-type",
    "content-length",
    "location",
    "etag",
    "last-modified",
    "retry-after",
];

/// `http_request`: one HTTP request, with the status, a few headers and the body as text.
///
/// A request that changes something (anything but GET or HEAD) is the model's to ask for:
/// put [`Approval::Always`](crate::tool::Approval) on the tool when that must be checked.
pub fn http_request(client: Client, limits: WebLimits) -> FunctionTool {
    FunctionTool::new(
        "http_request",
        "Send an HTTP request and get the status, a few headers and the body as text. Use it \
         for APIs. Use web_fetch to read a web page.",
        move |args: HttpArgs, ctx: ToolContext| {
            let client = client.clone();
            let limits = limits.clone();
            async move {
                let request = Request {
                    method: args.method.unwrap_or(HttpMethod::Get).method(),
                    url: parse_url(&args.url)?,
                    headers: headers_of(args.headers)?,
                    body: args.body,
                };
                let head = request.method == Method::HEAD;
                let got = fetch(&client, &limits, request, &ctx).await?;
                Ok(ToolOutput::new(render(&got, head, &limits)))
            }
        },
    )
    .with_annotations(ToolAnnotations::new().destructive(true).open_world(true))
}

fn render(got: &Fetched, head: bool, limits: &WebLimits) -> String {
    let reason = got.status.canonical_reason().unwrap_or("");
    let mut out = format!("HTTP {} {reason}\n", got.status.as_u16());
    for name in SHOWN_HEADERS {
        if let Some(value) = got.headers.get(name).and_then(|v| v.to_str().ok()) {
            out.push_str(&format!("{name}: {value}\n"));
        }
    }
    if head || got.body.is_empty() {
        return out;
    }
    out.push('\n');
    if got.is_text() {
        let body = cap_chars(&got.text(), limits.output_chars.saturating_sub(out.len()));
        out.push_str(&body);
        if got.cut {
            out.push_str(&format!(
                "\n[the response is larger than {} bytes; the rest was not read]",
                limits.response_bytes
            ));
        }
    } else {
        out.push_str(&format!(
            "[{} body, {}{} bytes, not shown as text]",
            got.content_type(),
            if got.cut { "more than " } else { "" },
            got.body.len()
        ));
    }
    out
}

#[derive(JsonSchema, Deserialize)]
struct FetchArgs {
    /// The page address, starting with http:// or https://.
    url: String,
    /// The first character to show, to read on in a long page. 0 when left out.
    offset: Option<usize>,
}

/// `web_fetch`: a page as markdown (links, headings, lists and code kept; scripts and styles
/// left out). Other text comes back as it is. Long pages are read in windows with `offset`.
pub fn web_fetch(client: Client, limits: WebLimits) -> FunctionTool {
    FunctionTool::new(
        "web_fetch",
        "Read a web page as markdown. A long page is shown in parts: say offset to read on.",
        move |args: FetchArgs, ctx: ToolContext| {
            let client = client.clone();
            let limits = limits.clone();
            async move {
                let request = Request {
                    method: Method::GET,
                    url: parse_url(&args.url)?,
                    headers: Vec::new(),
                    body: None,
                };
                let got = fetch(&client, &limits, request, &ctx).await?;
                if !got.status.is_success() {
                    return Ok(ToolOutput::error(format!(
                        "Error: the server answered HTTP {}",
                        got.status.as_u16()
                    )));
                }
                if !got.is_text() {
                    return Ok(ToolOutput::error(format!(
                        "Error: the page is `{}`, not text",
                        got.content_type()
                    )));
                }
                let text = got.text();
                let kind = got.content_type();
                let page = if kind.contains("html") || looks_like_html(&text) {
                    to_markdown(text).await?
                } else {
                    text
                };
                let mut out = window(&page, args.offset.unwrap_or(0), limits.output_chars);
                if got.cut {
                    out.push_str(&format!(
                        "\n[the page is larger than {} bytes; the rest was not read]",
                        limits.response_bytes
                    ));
                }
                Ok(ToolOutput::new(format!("{}\n\n{out}", got.url)))
            }
        },
    )
    .with_annotations(ToolAnnotations::new().read_only(true).open_world(true))
}

fn looks_like_html(text: &str) -> bool {
    let start = text.trim_start();
    start.get(..15).is_some_and(|s| {
        s.eq_ignore_ascii_case("<!doctype html>") || s.to_ascii_lowercase().starts_with("<html")
    })
}

/// HTML to markdown, off the async threads: parsing a large page takes a while.
async fn to_markdown(html: String) -> Result<String, ToolError> {
    tokio::task::spawn_blocking(move || {
        htmd::HtmlToMarkdown::builder()
            .skip_tags(vec![
                "script", "style", "noscript", "svg", "iframe", "template",
            ])
            .build()
            .convert(html.as_str())
    })
    .await
    .map_err(|_| ToolError::msg("the page could not be converted"))?
    .map_err(|e| ToolError::msg(format!("the page could not be converted: {e}")))
}

/// `max` characters of `text` from character `offset`, with a note of where to go on.
fn window(text: &str, offset: usize, max: usize) -> String {
    let total = text.chars().count();
    if offset >= total && total > 0 {
        return format!("[the page has {total} characters; offset {offset} is past the end]");
    }
    let shown: String = text.chars().skip(offset).take(max).collect();
    let end = offset + shown.chars().count();
    if end < total {
        format!(
            "{shown}\n[showing characters {offset} to {end} of {total}; use offset {end} to read on]"
        )
    } else {
        shown
    }
}
