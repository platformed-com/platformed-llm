//! JSON-via-tool-coercion polyfill.
//!
//! Many providers don't natively support `response_format`
//! (Anthropic, older Gemini paths) but every provider that supports
//! function-calling tools can be coerced into producing JSON by:
//!
//! 1. defining a tool whose `parameters` is the requested schema,
//! 2. forcing `tool_choice` to that tool, and
//! 3. unwrapping the resulting tool-call back into a text part on the
//!    response side.
//!
//! This module implements that polyfill as a [`Middleware`] so it
//! works above any provider transparently.

use std::borrow::Cow;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};

use futures_util::stream::StreamExt;

use crate::types::{
    FinishReason, Function, InputItem, PartKind, RawConfig, ResponseFormat, Tool, ToolChoice,
};
use crate::{Capabilities, Error, Prompt, Response, StreamEvent};

use super::tool_turn::reindex;
use super::{Middleware, ResponseTransform};

/// When the caller set `response_format` but the model has no native
/// support for it (per `config.capabilities`), this middleware:
/// 1. Synthesizes a `Function` tool whose `parameters` is the
///    requested schema (or an open-object schema for
///    [`ResponseFormat::JsonObject`]).
/// 2. Appends it to `config.tools` with a name that doesn't collide
///    with any caller-supplied tool.
/// 3. Sets `tool_choice`:
///    - to `Function { name: synth }` when there are no other
///      function tools (no real choice to give the model);
///    - to `Required` when the caller has their own function tools,
///      so the model can pick *either* a real tool (to gather info)
///      *or* the synth tool (to emit the final structured answer).
///      Multi-turn conversations work naturally: each follow-up turn
///      the middleware re-adds the synth tool until the model picks it.
/// 4. Clears `config.response_format` (the provider would reject /
///    drop it).
/// 5. Wraps the response stream so the synthetic tool-call events are
///    rewritten as a text part — the caller sees the JSON arguments
///    as the assistant's text output, never knows a tool was involved.
///    A synthetic call that follows a real call in its turn is dropped,
///    since it was written before the real call's result existed. Other
///    tool calls pass through unchanged.
/// 6. When the caller has function tools, tells the model in the system
///    prompt to give its final answer by calling the synth tool: a
///    caller's prompt typically asks for a final answer with no tool
///    call, which `tool_choice=Required` forbids.
///
/// No-ops when `response_format` is `None` / `Text`, or when caps say
/// the model already supports the requested format natively.
///
/// Returns `Err(Error::Config)` when the polyfill cannot be applied
/// because the caller pinned `tool_choice` to a specific function
/// other than the synth tool — that forcing is fundamentally
/// incompatible with also guaranteeing a structured response. Drop
/// one of the constraints or use a model with native
/// `response_schema_with_tools` support.
#[derive(Debug, Default)]
pub struct JsonCoercionMiddleware;

impl Middleware for JsonCoercionMiddleware {
    fn name(&self) -> &str {
        "json_coercion"
    }

    fn apply<'a>(
        &self,
        prompt: &mut Cow<'a, Prompt>,
        config: &mut Cow<'a, RawConfig>,
        caps: &Capabilities,
    ) -> Result<Option<ResponseTransform>, Error> {
        let Some(rf) = config.response_format.clone() else {
            return Ok(None);
        };
        let has_caller_function_tools = config
            .tools
            .as_ref()
            .is_some_and(|ts| ts.iter().any(|t| matches!(t, Tool::Function(_))));

        // Pick the schema we'll use as the synthetic tool's parameters.
        // Match `rf` *by value* so the `JsonSchema` arm can move the
        // caller's already-owned `Cow<'static, RawValue>` straight into
        // `Function.parameters` — same type, no string round-trip.
        let parameters: Cow<'static, serde_json::value::RawValue> = match rf {
            ResponseFormat::Text => return Ok(None),
            ResponseFormat::JsonObject => {
                // Native JSON mode alone is enough *unless* the caller
                // also has function tools: Vertex rejects controlled
                // generation (responseMimeType included) combined with
                // function calling on the restricted families, so fall
                // back to tool-coercion in that case too.
                let supported = if has_caller_function_tools {
                    caps.response_schema_with_tools
                } else {
                    caps.native_json_mode
                };
                if supported {
                    return Ok(None);
                }
                Cow::Owned(
                    serde_json::value::RawValue::from_string(
                        r#"{"type":"object","additionalProperties":true}"#.to_string(),
                    )
                    .map_err(|e| Error::config(format!("synth schema: {e}")))?,
                )
            }
            ResponseFormat::JsonSchema { schema, .. } => {
                let supported = if has_caller_function_tools {
                    caps.response_schema_with_tools
                } else {
                    caps.response_schema
                };
                if supported {
                    return Ok(None);
                }
                schema
            }
        };

        // If the caller pinned `tool_choice` to a specific function, we
        // can't reconcile: forcing exactly *their* tool conflicts with
        // also guaranteeing the structured response gets emitted via
        // the synth tool. Fail fast with an actionable message rather
        // than silently breaking one of the constraints.
        if let Some(ToolChoice::Function { name }) = &config.tool_choice {
            return Err(Error::config(format!(
                "JsonCoercionMiddleware cannot reconcile response_format with \
                 tool_choice=Function {{ name: \"{name}\" }} — the forced tool would \
                 displace the structured-response tool. Drop one of these constraints \
                 or use a model with native response_schema_with_tools support."
            )));
        }

        let synth_tool_name = unique_tool_name("respond_with_json", config.tools.as_deref());
        let synth_tool = Tool::Function(Function {
            name: synth_tool_name.clone(),
            description: Some(
                if has_caller_function_tools {
                    SYNTH_TOOL_DESCRIPTION_WITH_TOOLS
                } else {
                    SYNTH_TOOL_DESCRIPTION_FORCED
                }
                .to_string(),
            ),
            parameters,
        });
        if has_caller_function_tools {
            add_final_answer_note(prompt, &synth_tool_name);
        }

        // First mutation — clones config exactly once if it was borrowed.
        let cfg = config.to_mut();
        cfg.response_format = None;
        let mut tools = cfg.tools.take().unwrap_or_default();
        tools.push(synth_tool);
        cfg.tools = Some(tools);
        // When the caller has their own function tools the model needs
        // the freedom to call them first and emit the structured
        // answer only when ready — set `Required` so it must call
        // *some* tool, but let it pick which. Otherwise force the
        // synth tool directly.
        cfg.tool_choice = if has_caller_function_tools {
            Some(ToolChoice::Required)
        } else {
            Some(ToolChoice::Function {
                name: synth_tool_name.clone(),
            })
        };

        let model = cfg.model.clone();
        let mut rewriter = SynthRewriter::new(synth_tool_name, model);
        let transform: ResponseTransform = Box::new(move |response| {
            Response::from_stream(
                response
                    .stream()
                    .map(move |event| event.and_then(|event| rewriter.on_event(event)))
                    .filter_map(|event| async move { event.transpose() }),
            )
        });
        Ok(Some(transform))
    }
}

/// Used when the synth tool is forced: the model has no other tool to call.
const SYNTH_TOOL_DESCRIPTION_FORCED: &str = "Respond to the user's request by invoking this \
     tool. The arguments object IS the answer — there is no further reasoning step. Do not \
     emit any other output.";

/// Used when the caller has function tools and the model picks one under
/// `tool_choice=Required`.
const SYNTH_TOOL_DESCRIPTION_WITH_TOOLS: &str = "Give your final answer by calling this tool: its \
     arguments are the answer. Call it on its own, once you have finished with the other \
     tools. An instruction not to call tools alongside your final answer refers to those \
     other tools, not to this one.";

fn final_answer_note(synth_tool_name: &str) -> String {
    format!(
        "Give your structured final answer by calling the `{synth_tool_name}` tool, on its \
         own, once you have finished with the other tools. Its arguments are your answer."
    )
}

/// Appends the note to the caller's last `System` item, adding one only when
/// there is none: Gemini and Anthropic keep only the last, so a second item
/// would replace the caller's.
fn add_final_answer_note(prompt: &mut Cow<'_, Prompt>, synth_tool_name: &str) {
    let note = final_answer_note(synth_tool_name);
    let last_system = prompt
        .items()
        .iter()
        .rposition(|item| matches!(item, InputItem::System(_)));
    let prompt = prompt.to_mut();
    let mut items = std::mem::take(prompt).into_items();
    match last_system {
        Some(index) => {
            if let InputItem::System(text) = &mut items[index] {
                text.push_str("\n\n");
                text.push_str(&note);
            }
        }
        None => items.insert(0, InputItem::System(note)),
    }
    *prompt = Prompt::new().with_items(items);
}

/// Find a tool name that doesn't collide with any caller-supplied
/// function tool. Avoids depending on UUID / RNG for a property that
/// only needs to hold within a single request.
fn unique_tool_name(base: &str, existing: Option<&[Tool]>) -> String {
    let taken = |candidate: &str| -> bool {
        existing.is_some_and(|tools| {
            tools
                .iter()
                .any(|t| matches!(t, Tool::Function(f) if f.name == candidate))
        })
    };
    if !taken(base) {
        return base.to_string();
    }
    let mut n = 2u32;
    loop {
        let candidate = format!("{base}_{n}");
        if !taken(&candidate) {
            return candidate;
        }
        n += 1;
    }
}

/// Turns the coerced provider stream back into what a caller who asked
/// for structured output expects to see.
///
/// - The synthetic tool call's events are relabeled from `ToolCall` to
///   `Text`, so its JSON arguments surface as the assistant's text. A
///   synthetic call after a real one in the turn is dropped, as
///   `drop_text_after_tool_calls` drops text.
/// - **Genuine** visible `Text` parts are suppressed entirely. The
///   provider can emit free text before / around the forced tool call
///   (`tool_choice: Required` is Gemini ANY mode, which doesn't gag
///   text; even a forced Anthropic tool call can be preceded by text
///   when thinking is on). Without this, [`crate::CompleteResponse::text`]
///   — which concatenates *all* text parts — would return
///   `preamble + json`, silently unparseable. Dropping them guarantees
///   `text()` is exactly the synth JSON.
/// - Other (real) tool calls pass through unchanged. When the synthetic
///   call carried a Gemini batch's only `thoughtSignature`, the
///   signature is lost with the relabel; coercion only runs on Gemini
///   models before 3, which accept an unsigned call.
///
/// Suppressing a part would leave a hole in the contiguous `PartStart`
/// index sequence the accumulator requires, so the kept parts are
/// renumbered 0,1,2,…
struct SynthRewriter {
    synth_tool_name: String,
    model: String,
    slots: HashMap<u32, Slot>,
    next_index: u32,
    /// The synthetic call's arguments, once it has streamed as text.
    answer: Option<String>,
    called: bool,
}

enum Slot {
    Kept(u32),
    Answer(u32),
    LateAnswer { bytes: usize },
    Suppressed,
}

impl SynthRewriter {
    fn new(synth_tool_name: String, model: String) -> Self {
        Self {
            synth_tool_name,
            model,
            slots: HashMap::new(),
            next_index: 0,
            answer: None,
            called: false,
        }
    }

    fn on_event(&mut self, event: StreamEvent) -> Result<Option<StreamEvent>, Error> {
        match event {
            StreamEvent::PartStart { index, kind } => Ok(self.on_part_start(index, kind)),
            StreamEvent::Done {
                finish_reason,
                usage,
            } => Ok(Some(StreamEvent::Done {
                finish_reason: self.on_done(finish_reason)?,
                usage,
            })),
            event @ (StreamEvent::Delta { index, .. }
            | StreamEvent::PartUpdate { index, .. }
            | StreamEvent::PartEnd { index }) => Ok(self.on_part_event(index, event)),
        }
    }

    fn on_part_start(&mut self, index: u32, kind: PartKind) -> Option<StreamEvent> {
        let (slot, kind) = match kind {
            PartKind::ToolCall { name, .. } if name == self.synth_tool_name => {
                if self.called {
                    self.slots.insert(index, Slot::LateAnswer { bytes: 0 });
                    return None;
                }
                self.answer = Some(String::new());
                (Slot::Answer(self.next_index), PartKind::Text)
            }
            PartKind::Text => {
                self.slots.insert(index, Slot::Suppressed);
                return None;
            }
            kind => {
                if matches!(kind, PartKind::ToolCall { .. }) && !self.called {
                    self.called = true;
                    self.warn_if_answered();
                }
                (Slot::Kept(self.next_index), kind)
            }
        };
        let out = self.next_index;
        self.next_index += 1;
        self.slots.insert(index, slot);
        Some(StreamEvent::PartStart { index: out, kind })
    }

    /// An answer that streamed before a real call in its turn has reached
    /// the caller and can't be taken back.
    fn warn_if_answered(&self) {
        let Some(answer) = &self.answer else {
            return;
        };
        let mut hasher = std::hash::DefaultHasher::new();
        answer.hash(&mut hasher);
        tracing::warn!(
            model = %self.model,
            answer_bytes = answer.len(),
            answer_hash = format_args!("{:016x}", hasher.finish()),
            "json_coercion: a final answer streamed before a tool call in its turn",
        );
    }

    fn on_part_event(&mut self, index: u32, event: StreamEvent) -> Option<StreamEvent> {
        match self.slots.get_mut(&index) {
            Some(Slot::Kept(out)) => Some(reindex(event, *out)),
            Some(Slot::Answer(out)) => {
                if let (StreamEvent::Delta { delta, .. }, Some(answer)) = (&event, &mut self.answer)
                {
                    answer.push_str(delta);
                }
                Some(reindex(event, *out))
            }
            Some(Slot::LateAnswer { bytes }) => {
                match &event {
                    StreamEvent::Delta { delta, .. } => *bytes += delta.len(),
                    StreamEvent::PartEnd { .. } => tracing::debug!(
                        model = %self.model,
                        bytes = *bytes,
                        "json_coercion: dropping a final answer given after a tool call",
                    ),
                    _ => {}
                }
                None
            }
            Some(Slot::Suppressed) => None,
            None => Some(event),
        }
    }

    /// The finish reason to report, or an error when the model answered
    /// in free text alone.
    fn on_done(&self, finish_reason: FinishReason) -> Result<FinishReason, Error> {
        let answered = self.answer.is_some();
        match (answered, self.called, finish_reason) {
            (true, false, FinishReason::ToolCalls) => Ok(FinishReason::Stop),
            (false, false, FinishReason::Stop) => Err(Error::provider_retryable(
                "Library",
                "json_coercion: model did not invoke the structured-response \
                 tool and made no other tool call — the request asked for \
                 structured output but the model returned free-form text",
            )),
            // `Length`, `ContentFilter` and the like explain an empty
            // turn themselves.
            (_, _, finish_reason) => Ok(finish_reason),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::middleware::generate;
    use crate::types::{FunctionCall, PartKind, Usage};
    use crate::{AssistantPart, Capabilities, Config, ConfigBuilder};
    use async_trait::async_trait;
    use std::sync::{Arc, Mutex};

    #[derive(Debug)]
    struct MockProvider {
        last_raw: Arc<Mutex<Option<RawConfig>>>,
        events: Mutex<Option<Vec<Result<StreamEvent, Error>>>>,
    }

    impl MockProvider {
        fn new(events: Vec<Result<StreamEvent, Error>>) -> Self {
            Self {
                last_raw: Arc::new(Mutex::new(None)),
                events: Mutex::new(Some(events)),
            }
        }
        fn last_raw(&self) -> RawConfig {
            self.last_raw.lock().unwrap().clone().expect("called")
        }
    }

    #[async_trait]
    impl crate::Provider for MockProvider {
        async fn generate(&self, _prompt: &Prompt, config: &RawConfig) -> Result<Response, Error> {
            *self.last_raw.lock().unwrap() = Some(config.clone());
            let events = self.events.lock().unwrap().take().unwrap_or_default();
            Ok(Response::from_stream(futures_util::stream::iter(events)))
        }
    }

    fn json_schema_rf(name: &str, schema_json: &str) -> ResponseFormat {
        let schema = serde_json::value::RawValue::from_string(schema_json.to_string()).unwrap();
        ResponseFormat::JsonSchema {
            name: name.to_string(),
            schema: std::borrow::Cow::Owned(schema),
            strict: true,
        }
    }

    #[test]
    fn unique_tool_name_appends_counter_on_collision() {
        let f = |n: &str| {
            Tool::Function(Function {
                name: n.to_string(),
                description: None,
                parameters: std::borrow::Cow::Owned(
                    serde_json::value::RawValue::from_string("{}".to_string()).unwrap(),
                ),
            })
        };
        assert_eq!(
            unique_tool_name("respond_with_json", None),
            "respond_with_json"
        );
        assert_eq!(
            unique_tool_name("respond_with_json", Some(&[f("other")])),
            "respond_with_json"
        );
        assert_eq!(
            unique_tool_name("respond_with_json", Some(&[f("respond_with_json")])),
            "respond_with_json_2"
        );
        assert_eq!(
            unique_tool_name(
                "respond_with_json",
                Some(&[f("respond_with_json"), f("respond_with_json_2")])
            ),
            "respond_with_json_3"
        );
    }

    #[test]
    fn noops_when_response_format_unset() {
        let prompt = Prompt::user("hi");
        let cfg = Config::builder("claude-sonnet-4-5").build();
        let mut prompt_cow: Cow<'_, Prompt> = Cow::Borrowed(&prompt);
        let mut raw_cow: Cow<'_, RawConfig> = Cow::Borrowed(cfg.raw());
        let transform = JsonCoercionMiddleware
            .apply(
                &mut prompt_cow,
                &mut raw_cow,
                &Capabilities::for_model(&cfg.raw().model),
            )
            .unwrap();
        assert!(transform.is_none());
        assert!(matches!(prompt_cow, Cow::Borrowed(_)));
        assert!(matches!(raw_cow, Cow::Borrowed(_)));
    }

    #[test]
    fn noops_when_caps_natively_support_schema() {
        let prompt = Prompt::user("hi");
        let cfg = Config::builder("gpt-5")
            .response_format(json_schema_rf("Point", r#"{"type":"object"}"#))
            .build();
        let mut prompt_cow: Cow<'_, Prompt> = Cow::Borrowed(&prompt);
        let mut raw_cow: Cow<'_, RawConfig> = Cow::Borrowed(cfg.raw());
        let transform = JsonCoercionMiddleware
            .apply(
                &mut prompt_cow,
                &mut raw_cow,
                &Capabilities::for_model(&cfg.raw().model),
            )
            .unwrap();
        assert!(transform.is_none());
        assert!(matches!(raw_cow, Cow::Borrowed(_)));
    }

    #[test]
    fn rewrites_request_on_anthropic() {
        let prompt = Prompt::user("hi");
        let cfg = Config::builder("claude-sonnet-4-5")
            .response_format(json_schema_rf("Point", r#"{"type":"object"}"#))
            .build();
        let mut prompt_cow: Cow<'_, Prompt> = Cow::Borrowed(&prompt);
        let mut raw_cow: Cow<'_, RawConfig> = Cow::Borrowed(cfg.raw());
        let transform = JsonCoercionMiddleware
            .apply(
                &mut prompt_cow,
                &mut raw_cow,
                &Capabilities::for_model(&cfg.raw().model),
            )
            .unwrap();
        assert!(matches!(raw_cow, Cow::Owned(_)));

        let raw = &*raw_cow;
        assert!(raw.response_format.is_none());
        let tools = raw.tools.as_ref().expect("synth tool added");
        assert_eq!(tools.len(), 1);
        let Tool::Function(synth) = &tools[0] else {
            panic!("synth tool should be a function");
        };
        assert!(synth.name.starts_with("respond_with_json"));
        match &raw.tool_choice {
            Some(ToolChoice::Function { name }) => assert_eq!(name, &synth.name),
            other => panic!("expected forced tool_choice, got {other:?}"),
        }
        assert!(transform.is_some());
    }

    #[tokio::test]
    async fn stream_rewrites_tool_call_to_text() {
        let synth_name = "respond_with_json".to_string();
        let events: Vec<Result<StreamEvent, Error>> = vec![
            Ok(StreamEvent::PartStart {
                index: 0,
                kind: PartKind::ToolCall {
                    call_id: "c1".to_string(),
                    name: synth_name.clone(),
                },
            }),
            Ok(StreamEvent::Delta {
                index: 0,
                delta: r#"{"answer":"#.to_string(),
            }),
            Ok(StreamEvent::Delta {
                index: 0,
                delta: r#" 42}"#.to_string(),
            }),
            Ok(StreamEvent::PartEnd { index: 0 }),
            Ok(StreamEvent::Done {
                finish_reason: FinishReason::ToolCalls,
                usage: Usage::default(),
            }),
        ];
        let provider = MockProvider::new(events);
        let prompt = Prompt::user("what is the meaning of life?");
        let config = Config::builder("claude-sonnet-4-5")
            .response_format(json_schema_rf("Answer", r#"{"type":"object"}"#))
            .build();

        let response = generate(&provider, &prompt, &config).await.unwrap();
        let complete = response.buffer().await.unwrap();

        assert_eq!(complete.text(), r#"{"answer": 42}"#);
        assert!(matches!(complete.finish_reason, FinishReason::Stop));
        assert!(complete.function_calls().is_empty());

        let recv = provider.last_raw();
        assert!(recv.response_format.is_none());
        let tools = recv.tools.expect("tools forwarded");
        assert!(tools
            .iter()
            .any(|t| matches!(t, Tool::Function(f) if f.name.starts_with("respond_with_json"))));
        assert!(matches!(
            recv.tool_choice,
            Some(ToolChoice::Function { .. })
        ));
    }

    fn synth_and_real_calls(order: &[&str]) -> Vec<Result<StreamEvent, Error>> {
        let mut events = Vec::new();
        for (index, name) in order.iter().enumerate() {
            let index = index as u32;
            let arguments = if *name == "respond_with_json" {
                r#"{"x":"canary"}"#
            } else {
                r#"{"city":"NY"}"#
            };
            events.extend([
                Ok(StreamEvent::PartStart {
                    index,
                    kind: PartKind::ToolCall {
                        call_id: format!("c{index}"),
                        name: name.to_string(),
                    },
                }),
                Ok(StreamEvent::Delta {
                    index,
                    delta: arguments.to_string(),
                }),
                Ok(StreamEvent::PartEnd { index }),
            ]);
        }
        events.push(Ok(StreamEvent::Done {
            finish_reason: FinishReason::ToolCalls,
            usage: Usage::default(),
        }));
        events
    }

    fn weather_config(model: &str) -> crate::Config {
        ConfigBuilder::new(model)
            .response_format(json_schema_rf("Answer", r#"{"type":"object"}"#))
            .tools(vec![Tool::Function(Function {
                name: "get_weather".to_string(),
                description: None,
                parameters: std::borrow::Cow::Owned(
                    serde_json::value::RawValue::from_string("{}".to_string()).unwrap(),
                ),
            })])
            .build()
    }

    /// Everything logged at `warn` or above while the guard lives.
    fn capture_warnings() -> (tracing::subscriber::DefaultGuard, Arc<Mutex<Vec<u8>>>) {
        #[derive(Clone)]
        struct Sink(Arc<Mutex<Vec<u8>>>);
        impl std::io::Write for Sink {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(buf);
                Ok(buf.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let logged = Arc::new(Mutex::new(Vec::new()));
        let sink = Sink(logged.clone());
        let subscriber = tracing_subscriber::fmt()
            .with_max_level(tracing::Level::WARN)
            .with_ansi(false)
            .with_writer(move || sink.clone())
            .finish();
        (tracing::subscriber::set_default(subscriber), logged)
    }

    /// A synth call after a real one in its turn was written before the
    /// real call's result: the turn reaches the caller as the real call
    /// alone.
    #[tokio::test]
    async fn an_answer_after_a_real_call_is_dropped() {
        let provider =
            MockProvider::new(synth_and_real_calls(&["get_weather", "respond_with_json"]));
        let complete = generate(
            &provider,
            &Prompt::user("hi"),
            &weather_config("claude-sonnet-4-5"),
        )
        .await
        .unwrap()
        .buffer()
        .await
        .unwrap();

        let [AssistantPart::ToolCall(FunctionCall { name, .. })] = complete.content.as_slice()
        else {
            panic!("expected only the real call: {:?}", complete.content);
        };
        assert_eq!(name, "get_weather");
        assert!(matches!(complete.finish_reason, FinishReason::ToolCalls));
    }

    /// A synth call before a real one has streamed by the time the real
    /// call arrives; it stays, and the leak is logged without its content.
    #[tokio::test]
    async fn an_answer_before_a_real_call_is_kept_and_logged() {
        let (_guard, logged) = capture_warnings();
        let provider =
            MockProvider::new(synth_and_real_calls(&["respond_with_json", "get_weather"]));
        let complete = generate(
            &provider,
            &Prompt::user("hi"),
            &weather_config("claude-sonnet-4-5"),
        )
        .await
        .unwrap()
        .buffer()
        .await
        .unwrap();

        let [AssistantPart::Text { content, .. }, AssistantPart::ToolCall(FunctionCall { name, .. })] =
            complete.content.as_slice()
        else {
            panic!("expected the answer then the call: {:?}", complete.content);
        };
        assert_eq!(
            (content.as_str(), name.as_str()),
            (r#"{"x":"canary"}"#, "get_weather")
        );
        assert_eq!(complete.finish_reason, FinishReason::ToolCalls);
        let logged = String::from_utf8(logged.lock().unwrap().clone()).unwrap();
        assert!(logged.contains("answer_bytes=14 "), "{logged}");
        assert!(!logged.contains("canary"), "{logged}");
    }

    /// A builtin call's result exists before the model writes on, so an
    /// answer after one is final.
    #[tokio::test]
    async fn an_answer_after_a_builtin_call_is_kept() {
        let mut events = vec![
            Ok(StreamEvent::PartStart {
                index: 0,
                kind: PartKind::BuiltinToolCall {
                    kind: crate::types::ProviderBuiltin::CodeExecution,
                },
            }),
            Ok(StreamEvent::PartEnd { index: 0 }),
        ];
        events.extend(
            synth_and_real_calls(&["respond_with_json"])
                .into_iter()
                .map(|event| event.map(|event| reindex(event, 1))),
        );
        let provider = MockProvider::new(events);
        let complete = generate(
            &provider,
            &Prompt::user("hi"),
            &weather_config("claude-sonnet-4-5"),
        )
        .await
        .unwrap()
        .buffer()
        .await
        .unwrap();

        assert_eq!(complete.text(), r#"{"x":"canary"}"#);
        assert_eq!(complete.finish_reason, FinishReason::Stop);
    }

    #[test]
    fn included_in_default_middleware_when_caps_deficient() {
        use crate::middleware::default_middleware;
        let caps_full = Capabilities {
            native_json_mode: true,
            response_schema: true,
            response_schema_with_tools: true,
            ..Capabilities::default()
        };
        let names = |caps: &Capabilities| -> Vec<String> {
            default_middleware(caps)
                .iter()
                .map(|m| m.name().to_string())
                .collect()
        };
        assert_eq!(names(&caps_full), ["text_after_tool_calls"]);

        let caps_anthropic = Capabilities::anthropic("claude-sonnet-4-5");
        assert_eq!(
            names(&caps_anthropic),
            ["json_coercion", "text_after_tool_calls"]
        );
    }

    /// On a model that supports schema natively but not schema+tools
    /// (Gemini 2.5), the polyfill adds the synth tool alongside the
    /// caller's tools and switches `tool_choice` to `Required` — the
    /// model can call either a real tool or the synth tool when ready
    /// to emit the structured answer.
    #[test]
    fn schema_plus_tools_uses_tool_choice_required() {
        let prompt = Prompt::user("hi");
        let cfg = ConfigBuilder::new("gemini-2.5-flash")
            .response_format(json_schema_rf("X", r#"{"type":"object"}"#))
            .tools(vec![Tool::Function(Function {
                name: "get_weather".to_string(),
                description: None,
                parameters: std::borrow::Cow::Owned(
                    serde_json::value::RawValue::from_string("{}".to_string()).unwrap(),
                ),
            })])
            .build();
        let mut prompt_cow: Cow<'_, Prompt> = Cow::Borrowed(&prompt);
        let mut raw_cow: Cow<'_, RawConfig> = Cow::Borrowed(cfg.raw());
        let transform = JsonCoercionMiddleware
            .apply(
                &mut prompt_cow,
                &mut raw_cow,
                &Capabilities::for_model(&cfg.raw().model),
            )
            .unwrap();
        assert!(transform.is_some());
        let raw = &*raw_cow;
        assert!(raw.response_format.is_none());
        assert!(matches!(raw.tool_choice, Some(ToolChoice::Required)));
        let tools = raw.tools.as_ref().unwrap();
        assert_eq!(tools.len(), 2);
        assert!(tools
            .iter()
            .any(|t| matches!(t, Tool::Function(f) if f.name == "get_weather")));
        assert!(tools
            .iter()
            .any(|t| matches!(t, Tool::Function(f) if f.name.starts_with("respond_with_json"))));
    }

    /// `JsonObject` alone on a model with native JSON mode (Gemini 2.5)
    /// is handled natively — the polyfill no-ops.
    #[test]
    fn json_object_without_tools_noops_on_native_json_model() {
        let prompt = Prompt::user("hi");
        let cfg = ConfigBuilder::new("gemini-2.5-flash")
            .response_format(ResponseFormat::JsonObject)
            .build();
        let mut prompt_cow: Cow<'_, Prompt> = Cow::Borrowed(&prompt);
        let mut raw_cow: Cow<'_, RawConfig> = Cow::Borrowed(cfg.raw());
        let transform = JsonCoercionMiddleware
            .apply(
                &mut prompt_cow,
                &mut raw_cow,
                &Capabilities::for_model(&cfg.raw().model),
            )
            .unwrap();
        assert!(transform.is_none());
        assert!(matches!(raw_cow, Cow::Borrowed(_)));
    }

    /// `JsonObject` + tools on Gemini 2.5: native JSON mode exists, but
    /// Vertex rejects controlled generation combined with function
    /// calling (`responseMimeType` included), so the polyfill must NOT
    /// no-op — it synthesizes an open-object tool and clears
    /// `response_format`, exactly as the `JsonSchema` + tools path does.
    #[test]
    fn json_object_plus_tools_polyfills_on_pre_3_gemini() {
        let prompt = Prompt::user("hi");
        let cfg = ConfigBuilder::new("gemini-2.5-flash")
            .response_format(ResponseFormat::JsonObject)
            .tools(vec![Tool::Function(Function {
                name: "get_weather".to_string(),
                description: None,
                parameters: std::borrow::Cow::Owned(
                    serde_json::value::RawValue::from_string("{}".to_string()).unwrap(),
                ),
            })])
            .build();
        let mut prompt_cow: Cow<'_, Prompt> = Cow::Borrowed(&prompt);
        let mut raw_cow: Cow<'_, RawConfig> = Cow::Borrowed(cfg.raw());
        let transform = JsonCoercionMiddleware
            .apply(
                &mut prompt_cow,
                &mut raw_cow,
                &Capabilities::for_model(&cfg.raw().model),
            )
            .unwrap();
        assert!(transform.is_some());
        let raw = &*raw_cow;
        assert!(raw.response_format.is_none());
        assert!(matches!(raw.tool_choice, Some(ToolChoice::Required)));
        let tools = raw.tools.as_ref().unwrap();
        assert_eq!(tools.len(), 2);
        assert!(tools
            .iter()
            .any(|t| matches!(t, Tool::Function(f) if f.name.starts_with("respond_with_json"))));
        // The synth tool's schema is the open-object schema.
        let synth = tools
            .iter()
            .find_map(|t| match t {
                Tool::Function(f) if f.name.starts_with("respond_with_json") => Some(f),
                _ => None,
            })
            .unwrap();
        assert!(synth.parameters.get().contains("additionalProperties"));
    }

    /// When no caller function tools are present, the polyfill still
    /// forces `tool_choice` to the synth tool (the existing
    /// no-other-tools behavior). This guards against regressing the
    /// single-tool path while introducing the multi-tool one.
    #[test]
    fn schema_without_caller_tools_forces_synth_tool() {
        let prompt = Prompt::user("hi");
        let cfg = ConfigBuilder::new("claude-sonnet-4-5")
            .response_format(json_schema_rf("X", r#"{"type":"object"}"#))
            .build();
        let mut prompt_cow: Cow<'_, Prompt> = Cow::Borrowed(&prompt);
        let mut raw_cow: Cow<'_, RawConfig> = Cow::Borrowed(cfg.raw());
        let _ = JsonCoercionMiddleware
            .apply(
                &mut prompt_cow,
                &mut raw_cow,
                &Capabilities::for_model(&cfg.raw().model),
            )
            .unwrap();
        let raw = &*raw_cow;
        let synth_name = match &raw.tool_choice {
            Some(ToolChoice::Function { name }) => name.clone(),
            other => panic!("expected forced synth tool, got {other:?}"),
        };
        assert!(synth_name.starts_with("respond_with_json"));
    }

    /// `tool_choice: Function { name }` pins a specific caller tool —
    /// the polyfill cannot reconcile that with structured output and
    /// must fail loudly rather than silently breaking one constraint.
    #[test]
    fn forced_specific_tool_choice_errors() {
        let prompt = Prompt::user("hi");
        let cfg = ConfigBuilder::new("claude-sonnet-4-5")
            .response_format(json_schema_rf("X", r#"{"type":"object"}"#))
            .tools(vec![Tool::Function(Function {
                name: "get_weather".to_string(),
                description: None,
                parameters: std::borrow::Cow::Owned(
                    serde_json::value::RawValue::from_string("{}".to_string()).unwrap(),
                ),
            })])
            .tool_choice(ToolChoice::Function {
                name: "get_weather".to_string(),
            })
            .build();
        let mut prompt_cow: Cow<'_, Prompt> = Cow::Borrowed(&prompt);
        let mut raw_cow: Cow<'_, RawConfig> = Cow::Borrowed(cfg.raw());
        let caps = Capabilities::for_model(&cfg.raw().model);
        let err = match JsonCoercionMiddleware.apply(&mut prompt_cow, &mut raw_cow, &caps) {
            Ok(_) => panic!("forced tool conflicts with structured response"),
            Err(e) => e,
        };
        let msg = err.to_string();
        assert!(msg.contains("tool_choice=Function"), "got: {msg}");
        assert!(msg.contains("get_weather"), "got: {msg}");
    }

    /// End-to-end: caller has both a real tool and a schema. Turn 1
    /// the model picks the real tool to gather info; the caller
    /// returns a `ToolResult` and re-invokes `generate()` with the
    /// same config. Turn 2 the model picks the synth tool, the
    /// polyfill unwraps it to text, and the caller sees the
    /// structured answer.
    ///
    /// This is the load-bearing test for the schema+tools polyfill
    /// claim — "multi-turn works naturally because the middleware
    /// re-adds the synth tool every turn."
    #[tokio::test]
    async fn multi_turn_schema_plus_tools_real_then_synth() {
        use crate::types::UserPart;

        let config = ConfigBuilder::new("claude-sonnet-4-5")
            .response_format(json_schema_rf(
                "Answer",
                r#"{"type":"object","properties":{"answer":{"type":"string"}}}"#,
            ))
            .tools(vec![Tool::Function(Function {
                name: "get_weather".to_string(),
                description: None,
                parameters: std::borrow::Cow::Owned(
                    serde_json::value::RawValue::from_string(
                        r#"{"type":"object","properties":{"city":{"type":"string"}}}"#.to_string(),
                    )
                    .unwrap(),
                ),
            })])
            .build();

        // Turn 1: model decides to call the real tool to gather info.
        let turn1_provider = MockProvider::new(vec![
            Ok(StreamEvent::PartStart {
                index: 0,
                kind: PartKind::ToolCall {
                    call_id: "c1".to_string(),
                    name: "get_weather".to_string(),
                },
            }),
            Ok(StreamEvent::Delta {
                index: 0,
                delta: r#"{"city":"Paris"}"#.to_string(),
            }),
            Ok(StreamEvent::PartEnd { index: 0 }),
            Ok(StreamEvent::Done {
                finish_reason: FinishReason::ToolCalls,
                usage: Usage::default(),
            }),
        ]);
        let prompt = Prompt::user("What's the weather in Paris? Answer in JSON.");
        let turn1_complete = generate(&turn1_provider, &prompt, &config)
            .await
            .unwrap()
            .buffer()
            .await
            .unwrap();

        // The real tool call passes through; the synth tool was offered
        // but not picked by the model.
        let calls = turn1_complete.function_calls();
        assert_eq!(calls.len(), 1, "expected 1 tool call, got {calls:?}");
        assert_eq!(calls[0].name, "get_weather");
        assert!(matches!(
            turn1_complete.finish_reason,
            FinishReason::ToolCalls
        ));

        // Verify the synth tool was offered to the model on turn 1 and
        // tool_choice was set to Required (the multi-tool path).
        let turn1_raw = turn1_provider.last_raw();
        let turn1_tools = turn1_raw.tools.as_ref().unwrap();
        assert!(turn1_tools
            .iter()
            .any(|t| matches!(t, Tool::Function(f) if f.name == "get_weather")));
        assert!(turn1_tools
            .iter()
            .any(|t| matches!(t, Tool::Function(f) if f.name == "respond_with_json")));
        assert!(matches!(turn1_raw.tool_choice, Some(ToolChoice::Required)));

        // Caller appends turn 1's assistant message + a tool result.
        let turn2_prompt = prompt.clone().with_response(&turn1_complete).with_item(
            crate::types::InputItem::User {
                content: vec![UserPart::ToolResult {
                    call_id: "c1".to_string(),
                    content: vec![UserPart::Text(
                        r#"{"temp":22,"condition":"sunny"}"#.to_string(),
                    )],
                }],
            },
        );

        // Turn 2: model is done gathering info and picks the synth
        // tool. Polyfill unwraps it to text.
        let turn2_provider = MockProvider::new(vec![
            Ok(StreamEvent::PartStart {
                index: 0,
                kind: PartKind::ToolCall {
                    call_id: "c2".to_string(),
                    name: "respond_with_json".to_string(),
                },
            }),
            Ok(StreamEvent::Delta {
                index: 0,
                delta: r#"{"answer":"sunny, 22C"}"#.to_string(),
            }),
            Ok(StreamEvent::PartEnd { index: 0 }),
            Ok(StreamEvent::Done {
                finish_reason: FinishReason::ToolCalls,
                usage: Usage::default(),
            }),
        ]);
        let turn2_complete = generate(&turn2_provider, &turn2_prompt, &config)
            .await
            .unwrap()
            .buffer()
            .await
            .unwrap();

        // Caller sees a text reply with the structured answer; no tool
        // call surfaced; finish_reason rewritten to Stop.
        assert_eq!(turn2_complete.text(), r#"{"answer":"sunny, 22C"}"#);
        assert!(turn2_complete.function_calls().is_empty());
        assert!(matches!(turn2_complete.finish_reason, FinishReason::Stop));

        // Turn 2 also had the synth tool offered (middleware idempotent
        // across turns) and Required tool_choice.
        let turn2_raw = turn2_provider.last_raw();
        let turn2_tools = turn2_raw.tools.as_ref().unwrap();
        assert!(turn2_tools
            .iter()
            .any(|t| matches!(t, Tool::Function(f) if f.name == "respond_with_json")));
        assert!(matches!(turn2_raw.tool_choice, Some(ToolChoice::Required)));
    }

    /// `tool_choice: Required` is compatible with the polyfill — the
    /// caller already said "must call a tool" and we keep that, just
    /// adding the synth as another option in the pool.
    #[test]
    fn tool_choice_required_is_preserved() {
        let prompt = Prompt::user("hi");
        let cfg = ConfigBuilder::new("gemini-2.5-flash")
            .response_format(json_schema_rf("X", r#"{"type":"object"}"#))
            .tools(vec![Tool::Function(Function {
                name: "get_weather".to_string(),
                description: None,
                parameters: std::borrow::Cow::Owned(
                    serde_json::value::RawValue::from_string("{}".to_string()).unwrap(),
                ),
            })])
            .tool_choice(ToolChoice::Required)
            .build();
        let mut prompt_cow: Cow<'_, Prompt> = Cow::Borrowed(&prompt);
        let mut raw_cow: Cow<'_, RawConfig> = Cow::Borrowed(cfg.raw());
        let _ = JsonCoercionMiddleware
            .apply(
                &mut prompt_cow,
                &mut raw_cow,
                &Capabilities::for_model(&cfg.raw().model),
            )
            .unwrap();
        assert!(matches!(raw_cow.tool_choice, Some(ToolChoice::Required)));
    }

    /// Regression: the provider emits free text *before* the synth tool
    /// call in the same turn (`tool_choice: Required` / ANY mode doesn't
    /// gag text, and forced Anthropic tool use can be preceded by text
    /// with thinking on). `CompleteResponse::text()` concatenates all
    /// text parts, so without suppression the caller would get
    /// `preamble + json` — unparseable. The genuine text part must be
    /// dropped so `text()` is exactly the synth JSON.
    #[tokio::test]
    async fn text_before_synth_call_is_suppressed() {
        let synth_name = "respond_with_json".to_string();
        let events: Vec<Result<StreamEvent, Error>> = vec![
            // Genuine visible text the model emitted first.
            Ok(StreamEvent::PartStart {
                index: 0,
                kind: PartKind::Text,
            }),
            Ok(StreamEvent::Delta {
                index: 0,
                delta: "Here you go: ".to_string(),
            }),
            Ok(StreamEvent::PartEnd { index: 0 }),
            // Then the synth tool call carrying the structured answer.
            Ok(StreamEvent::PartStart {
                index: 1,
                kind: PartKind::ToolCall {
                    call_id: "c1".to_string(),
                    name: synth_name.clone(),
                },
            }),
            Ok(StreamEvent::Delta {
                index: 1,
                delta: r#"{"answer":42}"#.to_string(),
            }),
            Ok(StreamEvent::PartEnd { index: 1 }),
            Ok(StreamEvent::Done {
                finish_reason: FinishReason::ToolCalls,
                usage: Usage::default(),
            }),
        ];
        let provider = MockProvider::new(events);
        let prompt = Prompt::user("what is the meaning of life?");
        let config = Config::builder("claude-sonnet-4-5")
            .response_format(json_schema_rf("Answer", r#"{"type":"object"}"#))
            .build();

        let complete = generate(&provider, &prompt, &config)
            .await
            .unwrap()
            .buffer()
            .await
            .unwrap();

        // The preamble is gone; text() is exactly the synth JSON.
        assert_eq!(complete.text(), r#"{"answer":42}"#);
        assert!(matches!(complete.finish_reason, FinishReason::Stop));
        assert!(complete.function_calls().is_empty());
    }

    /// When the model never invokes the synth tool and makes no other
    /// tool call on an otherwise clean `Stop`, the suppressed text must
    /// not surface as a silent empty response. The coerced stream
    /// errors instead, retryably.
    #[tokio::test]
    async fn free_text_without_synth_tool_errors() {
        let events: Vec<Result<StreamEvent, Error>> = vec![
            Ok(StreamEvent::PartStart {
                index: 0,
                kind: PartKind::Text,
            }),
            Ok(StreamEvent::Delta {
                index: 0,
                delta: "I'd rather just chat.".to_string(),
            }),
            Ok(StreamEvent::PartEnd { index: 0 }),
            Ok(StreamEvent::Done {
                finish_reason: FinishReason::Stop,
                usage: Usage::default(),
            }),
        ];
        let provider = MockProvider::new(events);
        let prompt = Prompt::user("hi");
        let config = Config::builder("claude-sonnet-4-5")
            .response_format(json_schema_rf("Answer", r#"{"type":"object"}"#))
            .build();

        let err = generate(&provider, &prompt, &config)
            .await
            .unwrap()
            .buffer()
            .await
            .expect_err("free-text-only response should error");
        assert!(matches!(
            err,
            Error::Provider {
                provider: "Library",
                retryable: true,
                ..
            }
        ));
        assert!(err.to_string().contains("structured output"), "got: {err}");
    }

    /// Any other finish reason reaching the same no-tool-call path
    /// already says why nothing structured arrived, so it propagates to
    /// the caller instead of being masked by a middleware error.
    #[tokio::test]
    async fn non_stop_miss_propagates_finish_reason() {
        for reason in [FinishReason::ContentFilter, FinishReason::Length] {
            let events: Vec<Result<StreamEvent, Error>> = vec![Ok(StreamEvent::Done {
                finish_reason: reason.clone(),
                usage: Usage::default(),
            })];
            let provider = MockProvider::new(events);
            let prompt = Prompt::user("hi");
            let config = Config::builder("claude-sonnet-4-5")
                .response_format(json_schema_rf("Answer", r#"{"type":"object"}"#))
                .build();

            let response = generate(&provider, &prompt, &config)
                .await
                .unwrap()
                .buffer()
                .await
                .expect("non-Stop miss should propagate, not error");
            assert_eq!(response.finish_reason, reason);
            assert!(response.content.is_empty());
        }
    }

    fn gemini_config_with_tool(tool_name: &str) -> Config {
        ConfigBuilder::new("gemini-2.5-flash")
            .response_format(json_schema_rf("X", r#"{"type":"object"}"#))
            .tools(vec![Tool::Function(Function {
                name: tool_name.to_string(),
                description: None,
                parameters: std::borrow::Cow::Owned(
                    serde_json::value::RawValue::from_string("{}".to_string()).unwrap(),
                ),
            })])
            .build()
    }

    fn apply_to(prompt: &Prompt, cfg: &Config) -> (Prompt, RawConfig) {
        let mut prompt_cow: Cow<'_, Prompt> = Cow::Borrowed(prompt);
        let mut raw_cow: Cow<'_, RawConfig> = Cow::Borrowed(cfg.raw());
        JsonCoercionMiddleware
            .apply(
                &mut prompt_cow,
                &mut raw_cow,
                &Capabilities::for_model(&cfg.raw().model),
            )
            .unwrap();
        (prompt_cow.into_owned(), raw_cow.into_owned())
    }

    fn system_texts(prompt: &Prompt) -> Vec<&str> {
        prompt
            .items()
            .iter()
            .filter_map(|item| match item {
                InputItem::System(text) => Some(text.as_str()),
                _ => None,
            })
            .collect()
    }

    fn synth_description(raw: &RawConfig) -> Option<&str> {
        raw.tools
            .as_ref()
            .unwrap()
            .iter()
            .find_map(|t| match t {
                Tool::Function(f) if f.name == "respond_with_json" => Some(f),
                _ => None,
            })
            .expect("synth tool added")
            .description
            .as_deref()
    }

    #[test]
    fn synth_tool_mentions_other_tools_only_when_there_are_some() {
        let (_, with_tools) =
            apply_to(&Prompt::user("hi"), &gemini_config_with_tool("get_weather"));
        assert_eq!(
            synth_description(&with_tools),
            Some(SYNTH_TOOL_DESCRIPTION_WITH_TOOLS)
        );

        let forced = Config::builder("claude-sonnet-4-5")
            .response_format(json_schema_rf("X", r#"{"type":"object"}"#))
            .build();
        let (_, forced) = apply_to(&Prompt::user("hi"), &forced);
        assert!(matches!(
            forced.tool_choice,
            Some(ToolChoice::Function { .. })
        ));
        assert_eq!(
            synth_description(&forced),
            Some(SYNTH_TOOL_DESCRIPTION_FORCED)
        );
    }

    #[test]
    fn final_answer_note_is_added_only_with_caller_tools() {
        let prompt = Prompt::system("Be terse.").with_user("hi");
        let not_noted = [
            Config::builder("gemini-2.5-flash").build(),
            Config::builder("gpt-5")
                .response_format(json_schema_rf("X", r#"{"type":"object"}"#))
                .build(),
            // Coerced, but the synth tool is forced: there are no other
            // tools for the note to talk about.
            Config::builder("claude-sonnet-4-5")
                .response_format(json_schema_rf("X", r#"{"type":"object"}"#))
                .build(),
        ];
        for cfg in &not_noted {
            let mut prompt_cow: Cow<'_, Prompt> = Cow::Borrowed(&prompt);
            let mut raw_cow: Cow<'_, RawConfig> = Cow::Borrowed(cfg.raw());
            JsonCoercionMiddleware
                .apply(
                    &mut prompt_cow,
                    &mut raw_cow,
                    &Capabilities::for_model(&cfg.raw().model),
                )
                .unwrap();
            assert!(matches!(prompt_cow, Cow::Borrowed(_)));
        }

        let (coerced, _) = apply_to(&prompt, &gemini_config_with_tool("get_weather"));
        assert_eq!(
            system_texts(&coerced),
            [format!(
                "Be terse.\n\n{}",
                final_answer_note("respond_with_json")
            )]
        );
    }

    #[test]
    fn final_answer_note_names_the_unique_synth_tool() {
        let (prompt, raw) = apply_to(
            &Prompt::system("Be terse.").with_user("hi"),
            &gemini_config_with_tool("respond_with_json"),
        );
        assert!(raw
            .tools
            .as_ref()
            .unwrap()
            .iter()
            .any(|t| matches!(t, Tool::Function(f) if f.name == "respond_with_json_2")));
        assert_eq!(
            system_texts(&prompt),
            [format!(
                "Be terse.\n\n{}",
                final_answer_note("respond_with_json_2")
            )]
        );
        assert!(system_texts(&prompt)[0].contains("`respond_with_json_2`"));
    }

    #[test]
    fn final_answer_note_is_appended_to_the_last_system_item() {
        let prompt = Prompt::system("First.")
            .with_user("hi")
            .with_system("Second.");
        let (coerced, _) = apply_to(&prompt, &gemini_config_with_tool("get_weather"));
        assert_eq!(coerced.items().len(), 3);
        assert_eq!(
            system_texts(&coerced),
            [
                "First.".to_string(),
                format!("Second.\n\n{}", final_answer_note("respond_with_json")),
            ]
        );
    }

    #[test]
    fn final_answer_note_is_inserted_when_the_prompt_has_no_system_item() {
        let (coerced, _) = apply_to(&Prompt::user("hi"), &gemini_config_with_tool("get_weather"));
        let items = coerced.items();
        assert_eq!(items.len(), 2);
        assert!(
            matches!(&items[0], InputItem::System(text) if *text == final_answer_note("respond_with_json"))
        );
        assert!(matches!(&items[1], InputItem::User { .. }));
    }
}
