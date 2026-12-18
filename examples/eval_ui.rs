//! Browse a snapshot directory: cargo run --features eval-ui --example eval_ui -- ./snapshots
use std::sync::Arc;
use tati::eval::{SnapshotStore, ui};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let directory = std::env::args_os()
        .nth(1)
        .ok_or("provide a snapshot directory")?;
    let port = 8090;
    println!("Open http://127.0.0.1:{port}/");
    ui::serve(Arc::new(SnapshotStore::new(directory)), port).await?;
    Ok(())
}
