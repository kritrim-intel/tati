//! A memory that survives a restart: facts written to a file are recalled after reopening it.
//!
//! Run with `cargo run --example file_memory`. It writes to a file in the system temp
//! directory (or the path in `TATI_MEMORY_FILE`), "restarts" by dropping the store and opening
//! the file again, and prints what recall finds. No model is called.

use tati::memory::{FileStore, Memory, MemoryScope};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::var("TATI_MEMORY_FILE").map_or_else(
        |_| std::env::temp_dir().join("tati-example-memory.jsonl"),
        Into::into,
    );
    let alice = MemoryScope::new("alice");

    let store = FileStore::open(&path).await?;
    store
        .write(&alice, "The deploy key rotates every Monday.")
        .await?;
    store.write(&alice, "Alice prefers short answers.").await?;
    println!("wrote to {}", path.display());
    drop(store); // the process "restarts"

    let store = FileStore::open(&path).await?;
    if store.skipped_lines() > 0 {
        eprintln!("{} unreadable lines were skipped", store.skipped_lines());
    }
    for entry in store
        .recall(&alice, "When does the deploy key rotate?", 3)
        .await?
    {
        println!("recalled [{}] {}", entry.id, entry.text);
    }
    // Pass this store to `AgentBuilder::recall` exactly like an `InMemoryStore`.
    Ok(())
}
