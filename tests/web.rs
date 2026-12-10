//! Seam: `http_request` and `web_fetch` against a local stub server, called through a
//! `ToolSet` the way an agent calls them.
#![cfg(feature = "web")]

use std::time::Duration;

use serde_json::{Value, json};
use tati::message::ToolCall;
use tati::tool::{Tool, ToolContext, ToolSet};
use tati::vended_tools::{
    WebLimits, http_request, web_client, web_client_allowing_private, web_fetch,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

const PAGE: &str = "<!DOCTYPE html><html><head><title>T</title><style>p{color:red}</style>\
    <script>alert('no')</script></head><body><h1>Heading</h1><p>Some <a href=\"/x\">link</a> \
    text.</p><ul><li>one</li><li>two</li></ul></body></html>";

/// A server that answers by path. Returns its port.
async fn stub() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    tokio::spawn(async move {
        loop {
            let Ok((mut socket, _)) = listener.accept().await else {
                return;
            };
            tokio::spawn(async move {
                let mut data = Vec::new();
                let mut chunk = [0u8; 4096];
                let (head, mut body) = loop {
                    let n = socket.read(&mut chunk).await.unwrap_or(0);
                    if n == 0 {
                        return;
                    }
                    data.extend_from_slice(&chunk[..n]);
                    if let Some(at) = data.windows(4).position(|w| w == b"\r\n\r\n") {
                        break (
                            String::from_utf8_lossy(&data[..at]).into_owned(),
                            data[at + 4..].to_vec(),
                        );
                    }
                };
                let length = head
                    .lines()
                    .find_map(|l| {
                        l.to_ascii_lowercase()
                            .strip_prefix("content-length:")
                            .map(|v| v.trim().parse::<usize>().unwrap_or(0))
                    })
                    .unwrap_or(0);
                while body.len() < length {
                    let n = socket.read(&mut chunk).await.unwrap_or(0);
                    if n == 0 {
                        break;
                    }
                    body.extend_from_slice(&chunk[..n]);
                }
                let request = head.lines().next().unwrap_or("").to_owned();
                let mut parts = request.split(' ');
                let method = parts.next().unwrap_or("");
                let path = parts.next().unwrap_or("");
                let marker = head
                    .lines()
                    .find_map(|l| l.strip_prefix("x-test: ").map(str::to_owned))
                    .unwrap_or_else(|| "none".into());
                let (status, kind, extra, payload): (&str, &str, String, Vec<u8>) =
                    match path.split('?').next().unwrap_or("") {
                        "/text" => ("200 OK", "text/plain", String::new(), b"hello".to_vec()),
                        "/echo" => (
                            "200 OK",
                            "text/plain",
                            String::new(),
                            format!(
                                "{method} body={} x-test={marker}",
                                String::from_utf8_lossy(&body)
                            )
                            .into_bytes(),
                        ),
                        "/page" => (
                            "200 OK",
                            "text/html; charset=utf-8",
                            String::new(),
                            PAGE.as_bytes().to_vec(),
                        ),
                        "/json" => (
                            "200 OK",
                            "application/json",
                            String::new(),
                            b"{\"a\":1}".to_vec(),
                        ),
                        "/bin" => (
                            "200 OK",
                            "image/png",
                            String::new(),
                            vec![0x89, b'P', b'N', b'G', 0, 1],
                        ),
                        "/big" => (
                            "200 OK",
                            "text/plain",
                            String::new(),
                            "a".repeat(5000).into_bytes(),
                        ),
                        "/teapot" => (
                            "418 I'm a teapot",
                            "text/plain",
                            String::new(),
                            b"no".to_vec(),
                        ),
                        "/hop1" => (
                            "302 Found",
                            "text/plain",
                            "Location: /hop2\r\n".into(),
                            vec![],
                        ),
                        "/hop2" => (
                            "302 Found",
                            "text/plain",
                            "Location: /text\r\n".into(),
                            vec![],
                        ),
                        "/loop" => (
                            "302 Found",
                            "text/plain",
                            "Location: /loop\r\n".into(),
                            vec![],
                        ),
                        "/file" => (
                            "302 Found",
                            "text/plain",
                            "Location: file:///etc/passwd\r\n".into(),
                            vec![],
                        ),
                        "/see-other" => (
                            "303 See Other",
                            "text/plain",
                            "Location: /echo\r\n".into(),
                            vec![],
                        ),
                        "/accents" => (
                            "200 OK",
                            "text/plain",
                            String::new(),
                            "ééééé".as_bytes().to_vec(),
                        ),
                        "/cross" => (
                            "302 Found",
                            "text/plain",
                            format!(
                                "Location: http://localhost:{}/echo\r\n",
                                socket.local_addr().unwrap().port()
                            ),
                            vec![],
                        ),
                        "/slow" => {
                            tokio::time::sleep(Duration::from_secs(5)).await;
                            ("200 OK", "text/plain", String::new(), b"late".to_vec())
                        }
                        _ => (
                            "404 Not Found",
                            "text/plain",
                            String::new(),
                            b"nope".to_vec(),
                        ),
                    };
                let reply = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: {kind}\r\nContent-Length: {}\r\n{extra}Connection: close\r\n\r\n",
                    payload.len()
                );
                let _ = socket.write_all(reply.as_bytes()).await;
                let _ = socket.write_all(&payload).await;
                let _ = socket.shutdown().await;
            });
        }
    });
    port
}

fn local() -> WebLimits {
    WebLimits::new().allow_private(true)
}

async fn run(tool: impl Tool + 'static, args: Value) -> (String, bool) {
    let mut tools = ToolSet::new();
    tools.add(tool).unwrap();
    let name = tools.names().next().unwrap().to_owned();
    let out = tools
        .execute(&ToolCall::new("c", name, args), &ToolContext::default())
        .await;
    (out.content, out.is_error)
}

fn url(port: u16, path: &str) -> String {
    format!("http://127.0.0.1:{port}{path}")
}

#[tokio::test]
async fn http_request_gives_status_headers_and_body() {
    let port = stub().await;
    let (text, error) = run(
        http_request(web_client(), local()),
        json!({"url": url(port, "/json")}),
    )
    .await;
    assert!(!error, "{text}");
    assert!(text.starts_with("HTTP 200 OK\n"), "{text}");
    assert!(text.contains("content-type: application/json"), "{text}");
    assert!(text.ends_with("{\"a\":1}"), "{text}");

    // A status that is not a success is still a result the model reads.
    let (text, error) = run(
        http_request(web_client(), local()),
        json!({"url": url(port, "/teapot")}),
    )
    .await;
    assert!(!error && text.starts_with("HTTP 418"), "{text}");
}

#[tokio::test]
async fn http_request_sends_method_headers_and_body() {
    let port = stub().await;
    let (text, error) = run(
        http_request(web_client(), local()),
        json!({"method": "POST", "url": url(port, "/echo"), "headers": {"X-Test": "yes"}, "body": "payload"}),
    )
    .await;
    assert!(!error, "{text}");
    assert!(text.ends_with("POST body=payload x-test=yes"), "{text}");

    let (text, _) = run(
        http_request(web_client(), local()),
        json!({"method": "HEAD", "url": url(port, "/text")}),
    )
    .await;
    assert!(
        text.starts_with("HTTP 200") && !text.contains("hello"),
        "{text}"
    );
}

#[tokio::test]
async fn headers_the_client_owns_cannot_be_set() {
    let port = stub().await;
    let (text, error) = run(
        http_request(web_client(), local()),
        json!({"url": url(port, "/text"), "headers": {"Host": "evil"}}),
    )
    .await;
    assert!(error && text.contains("cannot be set"), "{text}");
}

#[tokio::test]
async fn web_fetch_gives_markdown_without_scripts_and_styles() {
    let port = stub().await;
    let (text, error) = run(
        web_fetch(web_client(), local()),
        json!({"url": url(port, "/page")}),
    )
    .await;
    assert!(!error, "{text}");
    assert!(text.contains("# Heading"), "{text}");
    assert!(text.contains("[link](/x)"), "{text}");
    assert!(text.contains("one") && text.contains("two"), "{text}");
    assert!(
        !text.contains("alert") && !text.contains("color:red"),
        "{text}"
    );

    let (text, _) = run(
        web_fetch(web_client(), local()),
        json!({"url": url(port, "/text")}),
    )
    .await;
    assert!(text.ends_with("hello"), "{text}");
}

#[tokio::test]
async fn web_fetch_refuses_errors_and_non_text() {
    let port = stub().await;
    for (path, want) in [
        ("/teapot", "HTTP 418"),
        ("/bin", "not text"),
        ("/missing", "HTTP 404"),
    ] {
        let (text, error) = run(
            web_fetch(web_client(), local()),
            json!({"url": url(port, path)}),
        )
        .await;
        assert!(error && text.contains(want), "{path}: {text}");
    }
}

#[tokio::test]
async fn a_long_page_is_read_in_windows() {
    let port = stub().await;
    let limits = local().output_chars(1000);
    let (first, _) = run(
        web_fetch(web_client(), limits.clone()),
        json!({"url": url(port, "/big")}),
    )
    .await;
    // The address and the notes share the 1000 characters with the text.
    let end = 1000 - (url(port, "/big").len() + 200);
    assert!(
        first.contains(&format!("use offset {end} to read on")),
        "{first}"
    );
    assert!(first.chars().count() <= 1000, "{}", first.chars().count());
    let (last, _) = run(
        web_fetch(web_client(), limits.clone()),
        json!({"url": url(port, "/big"), "offset": 4500}),
    )
    .await;
    assert!(
        !last.contains("to read on") && last.ends_with(&"a".repeat(500)),
        "{last}"
    );
    let (past, _) = run(
        web_fetch(web_client(), limits),
        json!({"url": url(port, "/big"), "offset": 9000}),
    )
    .await;
    assert!(past.contains("past the end"), "{past}");
}

#[tokio::test]
async fn the_response_is_read_only_up_to_the_limit() {
    let port = stub().await;
    let (text, error) = run(
        http_request(web_client(), local().response_bytes(100)),
        json!({"url": url(port, "/big")}),
    )
    .await;
    assert!(!error, "{text}");
    assert!(
        text.contains(&"a".repeat(100)) && !text.contains(&"a".repeat(101)),
        "{text}"
    );
    assert!(text.contains("the rest was not read"), "{text}");

    let (text, _) = run(
        http_request(web_client(), local()),
        json!({"url": url(port, "/bin")}),
    )
    .await;
    assert!(
        text.contains("image/png body, 6 bytes, not shown as text"),
        "{text}"
    );
}

#[tokio::test]
async fn redirects_are_followed_and_bounded() {
    let port = stub().await;
    let (text, _) = run(
        http_request(web_client(), local()),
        json!({"url": url(port, "/hop1")}),
    )
    .await;
    assert!(
        text.starts_with("HTTP 200") && text.ends_with("hello"),
        "{text}"
    );

    let (text, error) = run(
        http_request(web_client(), local()),
        json!({"url": url(port, "/loop")}),
    )
    .await;
    assert!(error && text.contains("more than 5 redirects"), "{text}");

    let (text, error) = run(
        http_request(web_client(), local().redirects(1)),
        json!({"url": url(port, "/hop1")}),
    )
    .await;
    assert!(error && text.contains("more than 1 redirects"), "{text}");
}

#[tokio::test]
async fn a_redirect_is_checked_like_the_first_request() {
    let port = stub().await;
    let (text, error) = run(
        http_request(web_client(), local()),
        json!({"url": url(port, "/file")}),
    )
    .await;
    assert!(error && text.contains("only http and https"), "{text}");

    // The hop to another host drops the model's headers.
    let (text, _) = run(
        http_request(
            web_client_allowing_private(),
            local().cross_origin_redirects(true),
        ),
        json!({"url": url(port, "/cross"), "headers": {"X-Test": "secret"}}),
    )
    .await;
    assert!(text.ends_with("x-test=none"), "{text}");

    // And the hop is held to the allowed hosts.
    let (text, error) = run(
        http_request(
            web_client(),
            local()
                .allow_hosts(["127.0.0.1"])
                .cross_origin_redirects(true),
        ),
        json!({"url": url(port, "/cross")}),
    )
    .await;
    assert!(error && text.contains("not an allowed host"), "{text}");
}

#[tokio::test]
async fn local_and_private_addresses_are_refused_unless_allowed() {
    let port = stub().await;
    for address in [
        url(port, "/text"),
        format!("http://localhost:{port}/text"),
        "http://10.0.0.1/".into(),
        "http://192.168.1.1/".into(),
        "http://169.254.169.254/latest".into(),
        "http://[::1]/".into(),
        "http://[::ffff:127.0.0.1]/".into(),
        "http://printer.local/".into(),
        "http://localhost./".into(),
        "http://2130706433/".into(),
        "http://0x7f.1/".into(),
        "http://0.1.2.3/".into(),
        "http://[64:ff9b::7f00:1]/".into(),
    ] {
        let (text, error) = run(
            web_fetch(web_client(), WebLimits::new()),
            json!({"url": address}),
        )
        .await;
        assert!(error && text.contains("not allowed"), "{address}: {text}");
    }
    let (text, error) = run(
        web_fetch(web_client(), WebLimits::new()),
        json!({"url": "ftp://example.com/x"}),
    )
    .await;
    assert!(error && text.contains("only http and https"), "{text}");
}

#[tokio::test]
async fn a_slow_server_times_out_and_cancelling_stops_the_request() {
    let port = stub().await;
    let (text, error) = run(
        http_request(web_client(), local().timeout(Duration::from_millis(300))),
        json!({"url": url(port, "/slow")}),
    )
    .await;
    assert!(error && text.contains("no complete answer"), "{text}");

    let token = tokio_util::sync::CancellationToken::new();
    let ctx = ToolContext::new("c", token.clone());
    let tool = web_fetch(web_client(), local());
    let started = std::time::Instant::now();
    let waiting = tool.call(json!({"url": url(port, "/slow")}), &ctx);
    tokio::pin!(waiting);
    tokio::select! {
        _ = &mut waiting => panic!("finished before cancel"),
        () = tokio::time::sleep(Duration::from_millis(100)) => token.cancel(),
    }
    assert!(waiting.await.is_err());
    assert!(started.elapsed() < Duration::from_secs(2));
}

#[tokio::test]
async fn a_redirect_to_another_site_is_not_followed_unless_asked() {
    let port = stub().await;
    // The stub's `/cross` goes from 127.0.0.1 to localhost: another origin.
    let (text, error) = run(
        http_request(web_client(), local()),
        json!({"url": url(port, "/cross")}),
    )
    .await;
    assert!(!error && text.contains("was not followed"), "{text}");
    assert!(text.contains("HTTP 302"), "{text}");
    let (text, error) = run(
        web_fetch(web_client(), local()),
        json!({"url": url(port, "/cross")}),
    )
    .await;
    assert!(error && text.contains("not followed"), "{text}");
}

#[tokio::test]
async fn a_builder_cannot_turn_redirects_back_on() {
    let port = stub().await;
    let builder = reqwest::Client::builder().redirect(reqwest::redirect::Policy::limited(10));
    let client = tati::vended_tools::WebClient::from_builder(builder).unwrap();
    // With no hops allowed, a client that followed by itself would still answer 200.
    let (text, error) = run(
        http_request(client, local().redirects(0)),
        json!({"url": url(port, "/hop1")}),
    )
    .await;
    assert!(error && text.contains("more than 0 redirects"), "{text}");
}

#[tokio::test]
async fn a_head_stays_a_head_through_a_303_and_a_post_becomes_a_get() {
    let port = stub().await;
    let (text, _) = run(
        http_request(web_client(), local()),
        json!({"url": url(port, "/see-other"), "method": "HEAD"}),
    )
    .await;
    assert!(
        text.contains("HTTP 200") && text.contains("content-length: 22"),
        "{text}"
    );
    let (text, _) = run(
        http_request(web_client(), local()),
        json!({"url": url(port, "/see-other"), "method": "POST", "body": "x"}),
    )
    .await;
    assert!(text.contains("GET body= "), "{text}");
}

#[tokio::test]
async fn a_cut_character_is_dropped_not_replaced() {
    let port = stub().await;
    // `/accents` is "é" repeated; an odd byte limit splits one.
    let (text, _) = run(
        http_request(web_client(), local().response_bytes(5)),
        json!({"url": url(port, "/accents")}),
    )
    .await;
    assert!(!text.contains('\u{fffd}'), "{text}");
}

#[tokio::test]
async fn the_whole_result_stays_inside_the_budget() {
    let port = stub().await;
    let long = format!("/text?pad={}", "a".repeat(2000));
    let (text, _) = run(
        web_fetch(web_client(), local().output_chars(256)),
        json!({"url": url(port, &long)}),
    )
    .await;
    assert!(text.chars().count() <= 256, "{}", text.chars().count());
    let (text, _) = run(
        http_request(web_client(), local().output_chars(256)),
        json!({"url": url(port, &format!("/cross?pad={}", "a".repeat(2000)))}),
    )
    .await;
    assert!(text.chars().count() <= 256, "{}", text.chars().count());
}

#[tokio::test]
async fn a_name_that_resolves_to_a_private_address_is_refused_by_the_default_client() {
    // `localhost` passes the URL check (`allow_private`), so only the resolver can stop it.
    // It may resolve to 127.0.0.1 or ::1 (or both), so listen on both when the host has IPv6.
    let v4 = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = v4.local_addr().unwrap().port();
    let mut listeners = vec![v4];
    if let Ok(v6) = TcpListener::bind(format!("[::1]:{port}")).await {
        listeners.push(v6);
    }
    for listener in listeners {
        tokio::spawn(async move {
            while let Ok((mut socket, _)) = listener.accept().await {
                let mut buf = [0u8; 1024];
                let _ = socket.read(&mut buf).await;
                let _ = socket
                    .write_all(
                        b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok",
                    )
                    .await;
                let _ = socket.shutdown().await;
            }
        });
    }
    let target = format!("http://localhost:{port}/");

    let (text, error) = run(http_request(web_client(), local()), json!({"url": target})).await;
    assert!(error && text.contains("request failed"), "{text}");

    let (text, error) = run(
        http_request(web_client_allowing_private(), local()),
        json!({"url": target}),
    )
    .await;
    assert!(!error && text.starts_with("HTTP 200"), "{text}");
}
