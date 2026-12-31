//! Call timing, the run summary and (with the `tracing` feature) spans, all through
//! `Agent::run` against the stub HTTP server.

mod common;

use std::sync::Arc;
use std::time::Duration;

use serde_json::{Value, json};
use tati::agent::{Agent, Context};
use tati::message::Message;
use tati::model::{ChatModel, ChatRequest, OpenAiCompatClient};
use tati::tool::{FunctionTool, ToolError, ToolOutput};

use common::{StubReply, StubServer, chunk, completion};

const PAUSE: Duration = Duration::from_millis(30);

fn client(stub: &StubServer) -> Arc<dyn ChatModel> {
    Arc::new(
        OpenAiCompatClient::builder(tati::model::LLAMA_SERVER_URL, "m")
            .dialect(tati::model::LlamaServerDialect)
            .base_url(stub.base_url())
            .build()
            .unwrap(),
    )
}

fn timings() -> Value {
    json!({"prompt_ms": 40.0, "predicted_ms": 500.0,
           "prompt_per_second": 250.0, "predicted_per_second": 20.0})
}

fn answer() -> StubReply {
    StubReply::sse(vec![
        chunk("m", json!({"content": "SECRET-ANSWER"}), Some("stop")),
        json!({"model": "m", "choices": [], "timings": timings(),
               "usage": {"prompt_tokens": 10, "completion_tokens": 2}}),
    ])
}

fn tool_calls() -> StubReply {
    let call = |i: u32, name: &str| {
        json!({"index": i, "id": format!("c{i}"), "type": "function",
               "function": {"name": name, "arguments": "{\"text\":\"SECRET-ARGUMENT\"}"}})
    };
    StubReply::sse(vec![chunk(
        "m",
        json!({"tool_calls": [call(0, "echo"), call(1, "fail"), call(2, "echo"), call(3, "nope")]}),
        Some("tool_calls"),
    )])
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct Text {
    text: String,
}

fn agent(model: Arc<dyn ChatModel>) -> Agent {
    Agent::builder("watcher", model)
        .instructions("SECRET-INSTRUCTIONS")
        .tool(FunctionTool::new(
            "echo",
            "Echo.",
            |args: Text, _| async move {
                tokio::time::sleep(PAUSE).await;
                Ok::<_, ToolError>(ToolOutput::new(format!("SECRET-RESULT {}", args.text)))
            },
        ))
        .tool(FunctionTool::new(
            "fail",
            "Fail.",
            |_: Text, _| async move {
                Err::<ToolOutput, _>(ToolError::from(std::io::Error::other("SECRET-FAILURE")))
            },
        ))
        .build()
        .unwrap()
}

#[tokio::test]
async fn a_streamed_reply_has_client_and_server_timing() {
    let stub = StubServer::start(vec![answer().delayed(PAUSE)]).await;
    let mut stream = client(&stub)
        .chat_stream(ChatRequest::new(vec![Message::user("hi")]))
        .await
        .unwrap();
    let mut acc = tati::model::StreamAccumulator::new();
    while let Some(event) = std::future::poll_fn(|cx| stream.as_mut().poll_next(cx)).await {
        acc.push(&event.unwrap());
    }
    let timing = acc.finish().unwrap().timing.unwrap();

    let first = timing.time_to_first_token.unwrap();
    assert!(first >= PAUSE && first <= timing.duration, "{timing:?}");
    let server = timing.server.unwrap();
    assert_eq!(server.prompt, Some(Duration::from_millis(40)));
    assert_eq!(server.generation, Some(Duration::from_millis(500)));
    assert_eq!(server.output_tokens_per_second, Some(20.0));
}

#[tokio::test]
async fn a_whole_reply_has_a_duration_and_no_first_token() {
    let mut body = completion("m", "ok", "stop", (1, 1));
    body["timings"] = timings();
    let stub = StubServer::start(vec![
        StubReply::json(body).delayed(PAUSE),
        StubReply::json(completion("m", "ok", "stop", (1, 1))),
    ])
    .await;
    let model = client(&stub);
    let ask = || ChatRequest::new(vec![Message::user("hi")]);

    let first = model.chat(ask()).await.unwrap();
    let second = model.chat(ask()).await.unwrap();

    let timing = first.timing.unwrap();
    assert!(timing.duration >= PAUSE);
    assert_eq!(timing.time_to_first_token, None);
    assert!(timing.server.is_some());
    assert_eq!(second.timing.unwrap().server, None);
    // Timing is not part of what makes two replies equal.
    assert_eq!(first, second);
}

#[tokio::test]
async fn the_run_summary_counts_model_and_tool_calls() {
    let stub = StubServer::start(vec![tool_calls(), answer().delayed(PAUSE)]).await;

    let run = agent(client(&stub))
        .run("go", Context::new())
        .await
        .unwrap();

    let summary = run.summary;
    assert_eq!(summary.model_calls, 2);
    assert!(summary.model_time >= PAUSE);
    // The unknown tool never ran.
    assert_eq!(summary.tools.keys().collect::<Vec<_>>(), ["echo", "fail"]);
    let echo = summary.tools["echo"];
    assert_eq!((echo.calls, echo.errors), (2, 0));
    assert!(echo.time >= PAUSE * 2);
    let fail = summary.tools["fail"];
    assert_eq!((fail.calls, fail.errors), (1, 1));
}

#[tokio::test]
async fn a_failed_run_still_has_its_summary() {
    let stub = StubServer::start(vec![]).await;

    let run = agent(client(&stub))
        .run("go", Context::new())
        .await
        .unwrap();

    assert!(run.error.is_some());
    assert_eq!(run.summary.model_calls, 1);
}

/// A subscriber written here so that the tests need no other crate. It records every span
/// with its parent and fields, and every event.
#[cfg(feature = "tracing")]
mod spans {
    use std::fmt::Debug;
    use std::sync::Mutex;

    use tati::model::{EmbeddingModel, Logged, OpenAiCompatEmbedder, Retry, RetryPolicy};
    use tracing::field::{Field, Visit};
    use tracing::span::{Attributes, Id, Record};
    use tracing::{Event, Metadata, Subscriber};

    use super::*;

    #[derive(Debug, Clone, Default)]
    struct Seen {
        name: String,
        parent: Option<u64>,
        fields: std::collections::BTreeMap<String, String>,
    }

    impl Visit for Seen {
        fn record_debug(&mut self, field: &Field, value: &dyn Debug) {
            self.fields
                .insert(field.name().to_owned(), format!("{value:?}"));
        }

        fn record_str(&mut self, field: &Field, value: &str) {
            self.fields
                .insert(field.name().to_owned(), value.to_owned());
        }
    }

    #[derive(Default)]
    struct State {
        spans: Vec<Seen>,
        events: Vec<Seen>,
        entered: std::collections::HashMap<std::thread::ThreadId, Vec<u64>>,
    }

    #[derive(Clone, Default)]
    struct Recorder(Arc<Mutex<State>>);

    impl Recorder {
        fn current(state: &mut State) -> Option<u64> {
            let thread = std::thread::current().id();
            state.entered.get(&thread).and_then(|s| s.last().copied())
        }

        fn spans(&self) -> Vec<Seen> {
            self.0.lock().unwrap().spans.clone()
        }

        fn named(&self, name: &str) -> Vec<Seen> {
            self.spans()
                .into_iter()
                .filter(|s| s.name == name)
                .collect()
        }

        fn messages(&self) -> Vec<String> {
            let state = self.0.lock().unwrap();
            let message = |e: &Seen| e.fields.get("message").cloned().unwrap_or_default();
            state.events.iter().map(message).collect()
        }

        fn everything(&self) -> String {
            let state = self.0.lock().unwrap();
            let all = state.spans.iter().chain(&state.events);
            all.map(|s| format!("{s:?}")).collect()
        }
    }

    impl Subscriber for Recorder {
        fn enabled(&self, metadata: &Metadata<'_>) -> bool {
            metadata.target() == "tati"
        }

        fn new_span(&self, attributes: &Attributes<'_>) -> Id {
            let mut state = self.0.lock().unwrap();
            let mut seen = Seen {
                name: attributes.metadata().name().to_owned(),
                parent: attributes
                    .parent()
                    .map(Id::into_u64)
                    .or_else(|| Self::current(&mut state)),
                ..Seen::default()
            };
            attributes.record(&mut seen);
            state.spans.push(seen);
            Id::from_u64(state.spans.len() as u64)
        }

        fn record(&self, id: &Id, values: &Record<'_>) {
            let mut state = self.0.lock().unwrap();
            values.record(&mut state.spans[id.into_u64() as usize - 1]);
        }

        fn record_follows_from(&self, _: &Id, _: &Id) {}

        fn event(&self, event: &Event<'_>) {
            let mut seen = Seen::default();
            event.record(&mut seen);
            self.0.lock().unwrap().events.push(seen);
        }

        fn enter(&self, id: &Id) {
            let mut state = self.0.lock().unwrap();
            let thread = std::thread::current().id();
            state.entered.entry(thread).or_default().push(id.into_u64());
        }

        fn exit(&self, _: &Id) {
            let mut state = self.0.lock().unwrap();
            let thread = std::thread::current().id();
            state.entered.entry(thread).or_default().pop();
        }
    }

    // `#[tokio::test]` runs on one thread, so the thread's subscriber sees spawned tasks.

    #[tokio::test]
    async fn a_run_is_a_tree_of_spans_without_content() {
        let stub = StubServer::start(vec![tool_calls(), answer()]).await;
        let recorder = Recorder::default();
        let _guard = tracing::subscriber::set_default(recorder.clone());
        // Wrapped, to show that the loop's span is the only one.
        let model = Arc::new(Logged::new(client(&stub)));

        agent(model)
            .run("SECRET-TASK", Context::new())
            .await
            .unwrap();

        let spans = recorder.spans();
        assert_eq!(spans[0].name, "invoke_agent");
        assert_eq!(spans[0].fields["gen_ai.agent.name"], "watcher");
        assert_eq!(spans[0].fields["tati.model_calls"], "2");
        assert_eq!(spans[0].fields["gen_ai.usage.input_tokens"], "10");

        let chats = recorder.named("chat");
        assert_eq!(chats.len(), 2);
        assert!(chats.iter().all(|s| s.parent == Some(1)));
        assert_eq!(chats[1].fields["gen_ai.response.model"], "m");
        assert_eq!(chats[1].fields["gen_ai.usage.output_tokens"], "2");
        assert_eq!(chats[1].fields["tati.output_tokens_per_second"], "20.0");
        assert!(chats[1].fields.contains_key("tati.duration_ms"));
        assert!(
            chats[1]
                .fields
                .contains_key("gen_ai.server.time_to_first_token")
        );

        let tools = recorder.named("execute_tool");
        assert_eq!(tools.len(), 4);
        assert!(tools.iter().all(|s| s.parent == Some(1)));
        let failed = tools
            .iter()
            .find(|s| s.fields["gen_ai.tool.name"] == "fail");
        assert_eq!(failed.unwrap().fields["tati.tool.is_error"], "true");

        let all = recorder.everything();
        assert!(!all.contains("SECRET"), "{all}");
    }

    #[tokio::test]
    async fn a_delegated_run_is_a_child_of_its_tool_call() {
        let call = json!({"index": 0, "id": "d", "type": "function",
                          "function": {"name": "helper", "arguments": "{\"task\":\"t\"}"}});
        let stub = StubServer::start(vec![
            StubReply::sse(vec![chunk(
                "m",
                json!({"tool_calls": [call]}),
                Some("tool_calls"),
            )]),
            answer(),
            answer(),
        ])
        .await;
        let recorder = Recorder::default();
        let _guard = tracing::subscriber::set_default(recorder.clone());
        let helper = Agent::builder("helper", client(&stub))
            .instructions("Help.")
            .build()
            .unwrap();
        let lead = Agent::builder("lead", client(&stub))
            .instructions("Lead.")
            .tool(helper.as_tool("helper", "Helps."))
            .build()
            .unwrap();

        lead.run("go", Context::new()).await.unwrap();

        let spans = recorder.spans();
        let tool = spans.iter().position(|s| s.name == "execute_tool").unwrap();
        let child = &recorder.named("invoke_agent")[1];
        assert_eq!(child.parent, Some(tool as u64 + 1));
    }

    #[tokio::test]
    async fn a_direct_call_gets_one_span_and_a_retry_is_logged() {
        let stub = StubServer::start(vec![
            StubReply::text(503, "SECRET-BODY"),
            StubReply::json(completion("m", "ok", "stop", (3, 1))),
        ])
        .await;
        let recorder = Recorder::default();
        let _guard = tracing::subscriber::set_default(recorder.clone());
        let policy = RetryPolicy {
            initial_delay: Duration::from_millis(1),
            ..Default::default()
        };
        let retry = Retry::builder(client(&stub))
            .policy(policy)
            .build()
            .unwrap();
        let model = Logged::new(Arc::new(Logged::new(Arc::new(retry))));

        model
            .chat(ChatRequest::new(vec![Message::user("SECRET-TASK")]))
            .await
            .unwrap();

        let chats = recorder.named("chat");
        assert_eq!(chats.len(), 1);
        assert_eq!(chats[0].fields["gen_ai.usage.input_tokens"], "3");
        assert_eq!(recorder.messages(), ["retrying the model call"]);
        assert!(!recorder.everything().contains("SECRET"));
    }

    mod recall {
        use async_trait::async_trait;
        use tati::memory::{
            InMemoryStore, Memory, MemoryEntry, MemoryError, MemoryScope, RecallPolicy,
        };
        use tati::testing::MockModel;
        use tokio_util::sync::CancellationToken;

        use super::*;

        struct Down;

        #[async_trait]
        impl Memory for Down {
            async fn write(&self, _: &MemoryScope, _: &str) -> Result<MemoryEntry, MemoryError> {
                Err(MemoryError::Backend("SECRET-DB".into()))
            }
            async fn recall(
                &self,
                _: &MemoryScope,
                _: &str,
                _: usize,
            ) -> Result<Vec<MemoryEntry>, MemoryError> {
                Err(MemoryError::Backend("SECRET-DB".into()))
            }
        }

        struct Stuck(Arc<tokio::sync::Notify>);

        #[async_trait]
        impl Memory for Stuck {
            async fn write(&self, _: &MemoryScope, _: &str) -> Result<MemoryEntry, MemoryError> {
                unreachable!()
            }
            async fn recall(
                &self,
                _: &MemoryScope,
                _: &str,
                _: usize,
            ) -> Result<Vec<MemoryEntry>, MemoryError> {
                self.0.notify_one();
                std::future::pending().await
            }
        }

        async fn store(facts: &[&str]) -> Arc<InMemoryStore> {
            let store = Arc::new(InMemoryStore::new());
            for fact in facts {
                store.write(&MemoryScope::new("s"), fact).await.unwrap();
            }
            store
        }

        fn run_with(memory: Arc<dyn Memory>, policy: RecallPolicy) -> Agent {
            let model = Arc::new(MockModel::from_texts(["ok"]));
            Agent::builder("a", model)
                .instructions("Be brief.")
                .recall(memory, policy)
                .build()
                .unwrap()
        }

        #[tokio::test]
        async fn found_entries_show_retrieved_inserted_and_duration() {
            let recorder = Recorder::default();
            let _guard = tracing::subscriber::set_default(recorder.clone());
            let memory = store(&["deploy key SECRET-FACT", "deploy window SECRET-TWO"]).await;

            run_with(memory, RecallPolicy::new("s"))
                .run("deploy SECRET-TASK", Context::new())
                .await
                .unwrap();

            let spans = recorder.named("recall");
            assert_eq!(spans.len(), 1);
            let span = &spans[0];
            assert_eq!(span.parent, Some(1));
            assert_eq!(span.fields["tati.recall.outcome"], "found");
            assert_eq!(span.fields["tati.recall.retrieved"], "2");
            assert_eq!(span.fields["tati.recall.inserted"], "2");
            assert!(span.fields.contains_key("tati.duration_ms"));
            assert!(!span.fields.contains_key("error.type"));
            assert!(!recorder.everything().contains("SECRET"));
        }

        #[tokio::test]
        async fn a_cap_that_cuts_entries_shows_fewer_inserted() {
            let recorder = Recorder::default();
            let _guard = tracing::subscriber::set_default(recorder.clone());
            let long = format!("deploy {}", "x".repeat(2_000));
            let memory = store(&["deploy short", &long]).await;

            run_with(memory, RecallPolicy::new("s").with_max_tokens(120))
                .run("deploy", Context::new())
                .await
                .unwrap();

            let span = &recorder.named("recall")[0];
            assert_eq!(span.fields["tati.recall.retrieved"], "2");
            assert_eq!(span.fields["tati.recall.inserted"], "1");
        }

        #[tokio::test]
        async fn a_budget_with_no_room_inserts_none() {
            use tati::runtime::{ContextBudget, ContextPolicy};
            let recorder = Recorder::default();
            let _guard = tracing::subscriber::set_default(recorder.clone());
            let memory = store(&[&format!("budget {}", "detail ".repeat(40))]).await;
            let model = Arc::new(MockModel::from_texts(["ok"]));

            Agent::builder("a", model)
                .instructions("Be brief.")
                .context_policy(ContextPolicy::new(ContextBudget::below_floor(60, 0)))
                .recall(memory, RecallPolicy::new("s"))
                .build()
                .unwrap()
                .run("budget", Context::new())
                .await
                .unwrap();

            let span = &recorder.named("recall")[0];
            assert_eq!(span.fields["tati.recall.outcome"], "found");
            assert_eq!(span.fields["tati.recall.retrieved"], "1");
            assert_eq!(span.fields["tati.recall.inserted"], "0");
        }

        #[tokio::test]
        async fn a_run_cancelled_before_recall_ends_the_span_as_cancelled() {
            let recorder = Recorder::default();
            let _guard = tracing::subscriber::set_default(recorder.clone());
            let memory = store(&["deploy note"]).await;
            let cancel = CancellationToken::new();
            let agent = run_with(memory, RecallPolicy::new("s"));
            // Cancelled before the run starts: it recalls nothing and sends nothing.
            cancel.cancel();
            let mut run = agent.run_stream_with_cancel("deploy", Context::new(), cancel);
            while run.next().await.is_some() {}

            let spans = recorder.named("recall");
            assert_eq!(spans.len(), 1);
            assert_eq!(spans[0].fields["tati.recall.outcome"], "cancelled");
        }

        #[tokio::test]
        async fn nothing_found_is_empty() {
            let recorder = Recorder::default();
            let _guard = tracing::subscriber::set_default(recorder.clone());

            run_with(store(&[]).await, RecallPolicy::new("s"))
                .run("anything", Context::new())
                .await
                .unwrap();

            let span = &recorder.named("recall")[0];
            assert_eq!(span.fields["tati.recall.outcome"], "empty");
            assert_eq!(span.fields["tati.recall.retrieved"], "0");
            assert_eq!(span.fields["tati.recall.inserted"], "0");
        }

        #[tokio::test]
        async fn a_failing_store_gives_the_error_kind_and_never_its_message() {
            let recorder = Recorder::default();
            let _guard = tracing::subscriber::set_default(recorder.clone());

            run_with(Arc::new(Down), RecallPolicy::new("s"))
                .run("SECRET-TASK", Context::new())
                .await
                .unwrap();

            let span = &recorder.named("recall")[0];
            assert_eq!(span.fields["tati.recall.outcome"], "failed");
            assert_eq!(span.fields["error.type"], "backend");
            assert!(!recorder.everything().contains("SECRET"));
        }

        #[tokio::test]
        async fn a_run_cancelled_during_recall_ends_the_span_as_cancelled() {
            let recorder = Recorder::default();
            let _guard = tracing::subscriber::set_default(recorder.clone());
            let cancel = CancellationToken::new();
            let polled = Arc::new(tokio::sync::Notify::new());
            let agent = run_with(Arc::new(Stuck(polled.clone())), RecallPolicy::new("s"));
            let mut run = agent.run_stream_with_cancel("go", Context::new(), cancel.clone());
            // Cancel only once the store is really being waited on.
            polled.notified().await;
            cancel.cancel();
            while run.next().await.is_some() {}

            let span = &recorder.named("recall")[0];
            assert_eq!(span.fields["tati.recall.outcome"], "cancelled");
        }

        #[tokio::test]
        async fn a_stream_dropped_during_recall_ends_the_span_as_cancelled() {
            let recorder = Recorder::default();
            let _guard = tracing::subscriber::set_default(recorder.clone());
            let polled = Arc::new(tokio::sync::Notify::new());
            let agent = run_with(Arc::new(Stuck(polled.clone())), RecallPolicy::new("s"));
            let run = agent.run_stream("go", Context::new());
            polled.notified().await;
            drop(run);
            // The run's task is aborted; give it the turn it needs to unwind.
            for _ in 0..20 {
                tokio::task::yield_now().await;
            }

            let span = &recorder.named("recall")[0];
            assert_eq!(span.fields["tati.recall.outcome"], "cancelled");
        }

        /// A model whose wire view is larger when the request carries recall, so that recall is
        /// dropped after the request was first built with it.
        struct Padded(MockModel);

        #[async_trait]
        impl tati::model::ChatModel for Padded {
            async fn count_tokens(
                &self,
                _request: &tati::model::ChatRequest,
            ) -> Result<tati::model::TokenCount, tati::error::ModelError> {
                Ok(tati::model::TokenCount::Estimated(0))
            }

            async fn model_info(&self) -> Result<tati::model::ModelInfo, tati::error::ModelError> {
                Ok(tati::model::ModelInfo::default())
            }

            async fn chat(
                &self,
                request: tati::model::ChatRequest,
            ) -> Result<tati::model::ChatResponse, tati::error::ModelError> {
                self.0.chat(request).await
            }

            fn wire_request(
                &self,
                request: &tati::model::ChatRequest,
            ) -> Result<tati::model::ChatRequest, tati::error::ModelError> {
                let recalled = request.messages[0]
                    .content()
                    .contains(tati::memory::RECALL_OPEN);
                let mut wire = request.clone();
                wire.messages
                    .push(Message::user("p".repeat(if recalled { 48 } else { 192 })));
                Ok(wire)
            }
        }

        #[tokio::test]
        async fn recall_dropped_after_the_wire_check_shows_none_inserted() {
            use tati::runtime::{ContextBudget, ContextPolicy};
            let recorder = Recorder::default();
            let _guard = tracing::subscriber::set_default(recorder.clone());
            let memory = store(&["budget note"]).await;
            let model = Arc::new(Padded(MockModel::from_texts(["ok"])));

            Agent::builder("a", model)
                .instructions("Be brief.")
                .context_policy(ContextPolicy::new(ContextBudget::below_floor(62, 0)))
                .recall(memory, RecallPolicy::new("s"))
                .build()
                .unwrap()
                .run("budget", Context::new())
                .await
                .unwrap();

            let span = &recorder.named("recall")[0];
            assert_eq!(span.fields["tati.recall.retrieved"], "1");
            assert_eq!(span.fields["tati.recall.inserted"], "0");
        }

        #[tokio::test]
        async fn an_agent_without_recall_has_no_recall_span() {
            let recorder = Recorder::default();
            let _guard = tracing::subscriber::set_default(recorder.clone());
            let model = Arc::new(MockModel::from_texts(["ok"]));

            Agent::builder("a", model)
                .instructions("Be brief.")
                .build()
                .unwrap()
                .run("go", Context::new())
                .await
                .unwrap();

            assert!(recorder.named("recall").is_empty());
        }
    }

    #[tokio::test]
    async fn an_embedding_call_has_a_span_without_content() {
        let stub = StubServer::start(vec![
            StubReply::json(json!({"model": "e", "usage": {"prompt_tokens": 5},
                "data": [{"index": 0, "embedding": [0.125]}]})),
            StubReply::text(401, "SECRET-BODY"),
        ])
        .await;
        let recorder = Recorder::default();
        let _guard = tracing::subscriber::set_default(recorder.clone());
        let model = OpenAiCompatEmbedder::ollama("e")
            .base_url(stub.base_url())
            .build()
            .unwrap();

        model.embed(vec!["SECRET-TEXT".into()]).await.unwrap();
        model.embed(vec!["SECRET-TEXT".into()]).await.unwrap_err();

        let spans = recorder.named("embeddings");
        assert_eq!(spans.len(), 2);
        assert_eq!(spans[0].fields["gen_ai.operation.name"], "embeddings");
        assert_eq!(spans[0].fields["gen_ai.response.model"], "e");
        assert_eq!(spans[0].fields["gen_ai.usage.input_tokens"], "5");
        assert!(spans[0].fields.contains_key("tati.duration_ms"));
        assert_eq!(spans[1].fields["error.type"], "auth");
        let all = recorder.everything();
        assert!(!all.contains("SECRET") && !all.contains("0.125"), "{all}");
    }
}
