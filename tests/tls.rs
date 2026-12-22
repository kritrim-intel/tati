//! `https://` needs the `tls` feature. Without it the client fails and opens no connection.

use std::time::Duration;

use tati::message::Message;
use tati::model::{ChatModel, ChatRequest, OpenAiCompatClient};
use tokio::io::AsyncReadExt;
use tokio::net::TcpListener;

#[tokio::test]
async fn https_is_spoken_only_with_the_tls_feature() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("https://{}/v1", listener.local_addr().unwrap());
    let client = OpenAiCompatClient::builder(&url, "m")
        .timeout(Duration::from_secs(5))
        .build()
        .unwrap();
    let request = ChatRequest::new(vec![Message::user("hi")]);
    let call = tokio::spawn(async move { client.chat(request).await });

    let first_byte = tokio::time::timeout(Duration::from_secs(2), async {
        let (mut socket, _) = listener.accept().await.unwrap();
        socket.read_u8().await.unwrap()
    })
    .await;

    if cfg!(feature = "tls") {
        // 0x16 is the TLS handshake record type.
        assert_eq!(first_byte.expect("a connection"), 0x16);
    } else {
        assert!(first_byte.is_err(), "no connection without TLS");
    }
    // The stub never completes a handshake, so the call fails in both builds.
    assert!(call.await.unwrap().is_err());
}
