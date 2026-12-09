//! Run a command and keep a file in a sandbox, here the host itself in a temporary directory.
//!
//! Run with `cargo run --example sandbox --features tools`.

use std::time::Duration;

#[cfg(unix)]
use tati::sandbox::{ExecRequest, LocalSandbox, Sandbox};

#[cfg(not(unix))]
fn main() {
    println!("this example needs a Unix host");
}

#[cfg(unix)]
#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::temp_dir().join(format!("tati-sandbox-example-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    // The host: no isolation, only a starting directory.
    let sandbox = LocalSandbox::new(&dir);

    sandbox.write_file("notes/hello.txt", b"hello\n").await?;
    let result = sandbox
        .execute(
            ExecRequest::shell("cat notes/hello.txt; echo done >&2"),
            None,
        )
        .await?;
    println!(
        "{:?}\nstdout: {}stderr: {}",
        result.exit, result.stdout, result.stderr
    );

    let slow = ExecRequest::shell("sleep 10").timeout(Duration::from_millis(200));
    println!("{:?}", sandbox.execute(slow, None).await?.exit);

    std::fs::remove_dir_all(&dir)?;
    Ok(())
}
