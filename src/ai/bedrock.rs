// Copyright 2026 The Sashiko Authors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

use crate::ai::{
    AiErrorClass, AiMessage, AiProvider, AiRequest, AiResponse, AiRole, AiTool, AiUsage,
    ClassifyAiError, DEFAULT_RETRY_AFTER, ProviderCapabilities, ToolCall, classify_status_code,
};
use anyhow::{Context, Result};
use async_trait::async_trait;
use aws_sdk_bedrockruntime::Client;
use aws_sdk_bedrockruntime::error::SdkError;
use aws_sdk_bedrockruntime::operation::converse::{ConverseError, ConverseOutput};
use aws_sdk_bedrockruntime::types::{
    CachePointBlock, CachePointType, ContentBlock, ConversationRole, InferenceConfiguration,
    Message, StopReason, SystemContentBlock, Tool, ToolConfiguration, ToolInputSchema,
    ToolResultBlock, ToolResultContentBlock, ToolSpecification, ToolUseBlock,
};
use aws_smithy_types::{Document, Number};
use std::collections::{BTreeSet, HashMap};
use std::sync::atomic::{AtomicBool, Ordering};
use tracing::{debug, warn};

// --- serde_json::Value <-> aws_smithy_types::Document conversion ---

fn json_to_document(value: &serde_json::Value) -> Document {
    match value {
        serde_json::Value::Null => Document::Null,
        serde_json::Value::Bool(b) => Document::Bool(*b),
        serde_json::Value::Number(n) => {
            if let Some(u) = n.as_u64() {
                Document::Number(Number::PosInt(u))
            } else if let Some(i) = n.as_i64() {
                Document::Number(Number::NegInt(i))
            } else {
                Document::Number(Number::Float(n.as_f64().unwrap_or(0.0)))
            }
        }
        serde_json::Value::String(s) => Document::String(s.clone()),
        serde_json::Value::Array(arr) => {
            Document::Array(arr.iter().map(json_to_document).collect())
        }
        serde_json::Value::Object(obj) => {
            let map: HashMap<String, Document> = obj
                .iter()
                .map(|(k, v)| (k.clone(), json_to_document(v)))
                .collect();
            Document::Object(map)
        }
    }
}

fn document_to_json(doc: &Document) -> serde_json::Value {
    match doc {
        Document::Null => serde_json::Value::Null,
        Document::Bool(b) => serde_json::Value::Bool(*b),
        Document::Number(n) => match n {
            Number::PosInt(u) => serde_json::json!(*u),
            Number::NegInt(i) => serde_json::json!(*i),
            Number::Float(f) => serde_json::json!(*f),
        },
        Document::String(s) => serde_json::Value::String(s.clone()),
        Document::Array(arr) => {
            serde_json::Value::Array(arr.iter().map(document_to_json).collect())
        }
        Document::Object(obj) => {
            let map: serde_json::Map<String, serde_json::Value> = obj
                .iter()
                .map(|(k, v)| (k.clone(), document_to_json(v)))
                .collect();
            serde_json::Value::Object(map)
        }
    }
}

/// The AWS default chain, narrowed to a region and a named profile where set.
/// Credentials in the environment still take precedence over the profile.
pub(crate) fn aws_config_loader(
    region: Option<&str>,
    profile: Option<&str>,
) -> aws_config::ConfigLoader {
    let mut loader = aws_config::from_env();
    if let Some(region) = region {
        loader = loader.region(aws_config::Region::new(region.to_string()));
    }
    if let Some(profile) = profile {
        loader = loader.profile_name(profile);
    }
    loader
}

// --- Bedrock client ---

pub struct BedrockClient {
    client: tokio::sync::OnceCell<Client>,
    region: Option<String>,
    profile: Option<String>,
    model_id: String,
    context_window_size: usize,
    enable_caching: bool,
    max_tokens: u32,
    thinking: Option<String>,
    effort: Option<String>,
    /// Learned from a rejected request; some models (e.g. OpenAI reasoning
    /// models) refuse inferenceConfig.temperature.
    temperature_unsupported: AtomicBool,
    /// Learned from a rejected request; some models (e.g. Kimi) refuse
    /// cachePoint blocks, so caching is dropped for them.
    cache_point_unsupported: AtomicBool,
    openai_style: bool,
    /// Bound on each Converse attempt; None leaves the SDK default (no bound).
    api_timeout: Option<std::time::Duration>,
}

impl BedrockClient {
    pub fn new(
        model_id: String,
        region: Option<String>,
        enable_caching: bool,
        max_tokens: u32,
        thinking: Option<String>,
        effort: Option<String>,
    ) -> Self {
        let context_window_size = if model_id.contains("claude") {
            200_000
        } else {
            128_000
        };
        let openai_style = is_openai_model(&model_id);
        if openai_style && thinking.is_some() {
            warn!("[ai.bedrock] thinking is Anthropic-only; ignoring it for {model_id}");
        }

        Self {
            client: tokio::sync::OnceCell::new(),
            region,
            profile: None,
            model_id,
            context_window_size,
            enable_caching,
            max_tokens,
            thinking,
            effort,
            temperature_unsupported: AtomicBool::new(false),
            cache_point_unsupported: AtomicBool::new(false),
            openai_style,
            api_timeout: None,
        }
    }

    /// Selects a named AWS profile; None leaves the choice to the default chain.
    pub fn with_profile(mut self, profile: Option<String>) -> Self {
        self.profile = profile;
        self
    }

    /// Bounds each Converse attempt, matching api_timeout_secs on the other
    /// providers. The SDK retries a timed-out attempt, and each attempt is
    /// billed.
    pub fn with_api_timeout(mut self, timeout: std::time::Duration) -> Self {
        self.api_timeout = Some(timeout);
        self
    }

    /// Only the attempt timeout is set; aws-config fills in its defaults for
    /// the rest, such as the connect timeout.
    fn timeout_config(&self) -> Option<aws_config::timeout::TimeoutConfig> {
        self.api_timeout.map(|t| {
            aws_config::timeout::TimeoutConfig::builder()
                .operation_attempt_timeout(t)
                .build()
        })
    }

    fn caching_enabled(&self) -> bool {
        self.enable_caching && !self.cache_point_unsupported.load(Ordering::Relaxed)
    }

    async fn get_client(&self) -> &Client {
        self.client
            .get_or_init(|| async {
                let mut config_loader =
                    aws_config_loader(self.region.as_deref(), self.profile.as_deref());
                if let Some(timeouts) = self.timeout_config() {
                    config_loader = config_loader.timeout_config(timeouts);
                }
                let sdk_config = config_loader.load().await;
                Client::new(&sdk_config)
            })
            .await
    }

    fn converse_params(&self, request: &AiRequest) -> Result<ConverseParams> {
        if self.openai_style {
            let mut params =
                translate_request(request, self.caching_enabled(), self.max_tokens, None, None)?;
            params.additional_model_request_fields =
                build_openai_additional_fields(self.effort.as_deref());
            return Ok(params);
        }
        translate_request(
            request,
            self.caching_enabled(),
            self.max_tokens,
            self.thinking.as_deref(),
            self.effort.as_deref(),
        )
    }

    async fn converse(
        &self,
        params: ConverseParams,
    ) -> std::result::Result<ConverseOutput, SdkError<ConverseError>> {
        self.get_client()
            .await
            .converse()
            .model_id(&self.model_id)
            .set_messages(Some(params.messages))
            .set_system(params.system)
            .set_tool_config(params.tool_config)
            .set_inference_config(params.inference_config)
            .set_additional_model_request_fields(params.additional_model_request_fields)
            .send()
            .await
    }

    fn converse_error(&self, e: SdkError<ConverseError>) -> anyhow::Error {
        BedrockError {
            message: format!(
                "Bedrock Converse API error (model_id={}): {}",
                self.model_id,
                aws_smithy_types::error::display::DisplayErrorContext(&e)
            ),
            class: classify_converse_error(&e),
        }
        .into()
    }
}

/// A failed Converse call, carrying the retry class the session loop acts on.
#[derive(Debug, thiserror::Error)]
#[error("{message}")]
pub struct BedrockError {
    message: String,
    class: AiErrorClass,
}

impl ClassifyAiError for BedrockError {
    fn ai_error_class(&self) -> AiErrorClass {
        self.class
    }
}

/// Throttling is a rate limit, and the server-side failures Bedrock models as
/// exceptions are transient, as are timeouts and connections that fail before
/// a response arrives. An unmodeled error falls back to its HTTP status;
/// anything else, such as a ValidationException or a dispatch failure caused
/// by the client's own configuration, fails the request for good.
fn classify_converse_error(e: &SdkError<ConverseError>) -> AiErrorClass {
    let transient = AiErrorClass::Transient {
        retry_after: DEFAULT_RETRY_AFTER,
    };
    match e {
        SdkError::TimeoutError(_) => return transient,
        SdkError::DispatchFailure(f) if f.is_io() || f.is_timeout() => return transient,
        _ => {}
    }
    if let Some(service_error) = e.as_service_error() {
        match service_error {
            ConverseError::ThrottlingException(_) => {
                return AiErrorClass::RateLimit {
                    retry_after: DEFAULT_RETRY_AFTER,
                };
            }
            ConverseError::InternalServerException(_)
            | ConverseError::ServiceUnavailableException(_)
            | ConverseError::ModelNotReadyException(_)
            | ConverseError::ModelTimeoutException(_) => return transient,
            _ => {}
        }
    }
    e.raw_response()
        .and_then(|r| reqwest::StatusCode::from_u16(r.status().as_u16()).ok())
        .and_then(classify_status_code)
        .unwrap_or(AiErrorClass::Fatal)
}

fn rejects_temperature_parameter(error: &ConverseError) -> bool {
    rejects_request_field(error, "temperature")
}

fn rejects_cache_point(error: &ConverseError) -> bool {
    rejects_request_field(error, "cachepoint")
}

/// Bedrock reports a request field the model does not accept as a
/// ValidationException; only one that names the field (lowercase) as
/// unsupported counts.
fn rejects_request_field(error: &ConverseError, field: &str) -> bool {
    let ConverseError::ValidationException(e) = error else {
        return false;
    };
    let message = e.message().unwrap_or_default().to_ascii_lowercase();
    message.contains(field)
        && [
            "unsupported",
            "not supported",
            "doesn't support",
            "does not support",
            "not permitted",
            "not allowed",
        ]
        .iter()
        .any(|phrase| message.contains(phrase))
}

// --- Request translation ---

struct ConverseParams {
    messages: Vec<Message>,
    system: Option<Vec<SystemContentBlock>>,
    tool_config: Option<ToolConfiguration>,
    inference_config: Option<InferenceConfiguration>,
    additional_model_request_fields: Option<Document>,
}

/// Application inference profile ARNs carry no model name and fall back to Anthropic fields.
pub(crate) fn is_openai_model(model_id: &str) -> bool {
    model_id.contains("openai.")
}

/// OpenAI models on Bedrock take Responses-style `reasoning.effort`; top-level `reasoning_effort` is rejected.
fn build_openai_additional_fields(effort: Option<&str>) -> Option<Document> {
    let e = effort?;
    let mut reasoning: HashMap<String, Document> = HashMap::new();
    reasoning.insert("effort".to_string(), Document::String(e.to_string()));
    let mut map: HashMap<String, Document> = HashMap::new();
    map.insert("reasoning".to_string(), Document::Object(reasoning));
    Some(Document::Object(map))
}

fn build_additional_fields(thinking: Option<&str>, effort: Option<&str>) -> Option<Document> {
    let mut map: HashMap<String, Document> = HashMap::new();

    if let Some(t) = thinking {
        let mut thinking_obj: HashMap<String, Document> = HashMap::new();
        thinking_obj.insert("type".to_string(), Document::String(t.to_string()));
        map.insert("thinking".to_string(), Document::Object(thinking_obj));
    }

    if let Some(e) = effort {
        let mut output_cfg: HashMap<String, Document> = HashMap::new();
        output_cfg.insert("effort".to_string(), Document::String(e.to_string()));
        map.insert("output_config".to_string(), Document::Object(output_cfg));
    }

    if map.is_empty() {
        None
    } else {
        Some(Document::Object(map))
    }
}

/// Converse rejects a request whose history holds tool calls but whose
/// toolConfig is absent, which is what a session sends on its final turn.
/// Declares each tool the history names; None when it names none.
fn placeholder_tools(messages: &[AiMessage]) -> Option<Vec<AiTool>> {
    let names: BTreeSet<&str> = messages
        .iter()
        .filter_map(|m| m.tool_calls.as_ref())
        .flatten()
        .map(|call| call.function_name.as_str())
        .collect();
    (!names.is_empty()).then(|| {
        names
            .into_iter()
            .map(|name| AiTool {
                name: name.to_string(),
                description: "No longer available. Do not call this tool.".to_string(),
                parameters: serde_json::json!({ "type": "object" }),
            })
            .collect()
    })
}

/// Translate Sashiko's generic AiRequest into Bedrock Converse API parameters.
fn translate_request(
    request: &AiRequest,
    enable_caching: bool,
    max_tokens: u32,
    thinking: Option<&str>,
    effort: Option<&str>,
) -> Result<ConverseParams> {
    let mut system_blocks = Vec::new();

    if let Some(s) = &request.system {
        system_blocks.push(SystemContentBlock::Text(s.clone()));
    }

    // Collect any system messages from the messages array
    for msg in &request.messages {
        if let (AiRole::System, Some(content)) = (&msg.role, &msg.content) {
            system_blocks.push(SystemContentBlock::Text(content.clone()));
        }
    }

    // Handle response format by appending instructions to the system prompt
    // since Bedrock doesn't support it natively for all models.
    if let Some(format) = &request.response_format {
        match format {
            crate::ai::AiResponseFormat::Json { schema } => {
                let instruction = if let Some(schema) = schema {
                    format!(
                        "\n\nYou MUST respond with ONLY a JSON object matching this schema: {}\nNo other text before or after the JSON.",
                        serde_json::to_string(schema).unwrap_or_default()
                    )
                } else {
                    "\n\nYou MUST respond with ONLY a JSON object.\nNo other text before or after the JSON.".to_string()
                };

                if let Some(SystemContentBlock::Text(text)) = system_blocks.last_mut() {
                    text.push_str(&instruction);
                } else {
                    system_blocks.push(SystemContentBlock::Text(instruction.trim().to_string()));
                }
            }
            crate::ai::AiResponseFormat::Text => {}
        }
    }

    if enable_caching && !system_blocks.is_empty() {
        system_blocks.push(SystemContentBlock::CachePoint(
            CachePointBlock::builder()
                .r#type(CachePointType::Default)
                .build()
                .expect("CachePointBlock build"),
        ));
    }

    let system = if system_blocks.is_empty() {
        None
    } else {
        Some(system_blocks)
    };

    let mut messages: Vec<Message> = Vec::new();

    // We need to merge consecutive Tool messages into a single User message
    // because Bedrock requires alternating user/assistant turns.
    let mut pending_tool_results: Vec<ContentBlock> = Vec::new();

    let flush_tool_results =
        |pending: &mut Vec<ContentBlock>, messages: &mut Vec<Message>| -> Result<()> {
            if pending.is_empty() {
                return Ok(());
            }
            let mut builder = Message::builder().role(ConversationRole::User);
            for block in pending.drain(..) {
                builder = builder.content(block);
            }
            messages.push(
                builder
                    .build()
                    .context("Failed to build tool result message")?,
            );
            Ok(())
        };

    for msg in &request.messages {
        match msg.role {
            AiRole::System => {} // handled above
            AiRole::User => {
                flush_tool_results(&mut pending_tool_results, &mut messages)?;
                let text = msg.content.clone().unwrap_or_default();
                messages.push(
                    Message::builder()
                        .role(ConversationRole::User)
                        .content(ContentBlock::Text(text))
                        .build()
                        .context("Failed to build user message")?,
                );
            }
            AiRole::Assistant => {
                flush_tool_results(&mut pending_tool_results, &mut messages)?;
                let mut builder = Message::builder().role(ConversationRole::Assistant);
                if let Some(text) = &msg.content {
                    builder = builder.content(ContentBlock::Text(text.clone()));
                }
                if let Some(tool_calls) = &msg.tool_calls {
                    for call in tool_calls {
                        let input_doc = json_to_document(&call.arguments);
                        builder = builder.content(ContentBlock::ToolUse(
                            ToolUseBlock::builder()
                                .tool_use_id(&call.id)
                                .name(&call.function_name)
                                .input(input_doc)
                                .build()
                                .context("Failed to build tool use block")?,
                        ));
                    }
                }
                messages.push(
                    builder
                        .build()
                        .context("Failed to build assistant message")?,
                );
            }
            AiRole::Tool => {
                let tool_call_id = msg
                    .tool_call_id
                    .as_ref()
                    .context("Tool message missing tool_call_id")?;
                let result_text = msg.content.clone().unwrap_or_else(|| "{}".to_string());
                pending_tool_results.push(ContentBlock::ToolResult(
                    ToolResultBlock::builder()
                        .tool_use_id(tool_call_id)
                        .content(ToolResultContentBlock::Text(result_text))
                        .build()
                        .context("Failed to build tool result block")?,
                ));
            }
        }
    }
    flush_tool_results(&mut pending_tool_results, &mut messages)?;

    if enable_caching && let Some(last) = messages.last_mut() {
        let role = last.role().clone();
        let mut builder = Message::builder().role(role);
        for block in last.content().iter().cloned() {
            builder = builder.content(block);
        }
        builder = builder.content(ContentBlock::CachePoint(
            CachePointBlock::builder()
                .r#type(CachePointType::Default)
                .build()
                .expect("CachePointBlock build"),
        ));
        *last = builder
            .build()
            .context("Failed to rebuild last message with cachePoint")?;
    }

    let tools = request
        .tools
        .clone()
        .filter(|tools| !tools.is_empty())
        .or_else(|| placeholder_tools(&request.messages));
    let tool_config = tools.and_then(|tools| {
        let mut bedrock_tools: Vec<Tool> = tools
            .iter()
            .filter_map(|t| {
                let schema_doc = json_to_document(&t.parameters);
                Some(Tool::ToolSpec(
                    ToolSpecification::builder()
                        .name(&t.name)
                        .description(&t.description)
                        .input_schema(ToolInputSchema::Json(schema_doc))
                        .build()
                        .ok()?,
                ))
            })
            .collect();
        if enable_caching && !bedrock_tools.is_empty() {
            bedrock_tools.push(Tool::CachePoint(
                CachePointBlock::builder()
                    .r#type(CachePointType::Default)
                    .build()
                    .expect("CachePointBlock build"),
            ));
        }
        ToolConfiguration::builder()
            .set_tools(Some(bedrock_tools))
            .build()
            .ok()
    });

    let inference_config = {
        let mut builder = InferenceConfiguration::builder().max_tokens(max_tokens as i32);
        #[allow(clippy::collapsible_if)]
        if thinking.is_none() {
            if let Some(temp) = request.temperature {
                builder = builder.temperature(temp);
            }
        }
        Some(builder.build())
    };

    let additional_model_request_fields = build_additional_fields(thinking, effort);

    Ok(ConverseParams {
        messages,
        system,
        tool_config,
        inference_config,
        additional_model_request_fields,
    })
}

/// Translate Bedrock Converse API response into Sashiko's generic AiResponse.
fn translate_response(
    output: &aws_sdk_bedrockruntime::operation::converse::ConverseOutput,
) -> Result<AiResponse> {
    // A blocked response can still carry partial text or a canned message,
    // neither of which is the model's finished output.
    if matches!(
        output.stop_reason,
        StopReason::ContentFiltered | StopReason::GuardrailIntervened
    ) {
        return Err(BedrockError {
            message: format!(
                "Bedrock blocked the response (stop reason {})",
                output.stop_reason.as_str()
            ),
            class: AiErrorClass::Fatal,
        }
        .into());
    }

    let mut text_parts = Vec::new();
    let mut tool_calls = Vec::new();

    if let Some(aws_sdk_bedrockruntime::types::ConverseOutput::Message(ref msg)) = output.output {
        for block in msg.content() {
            match block {
                ContentBlock::Text(t) => text_parts.push(t.clone()),
                ContentBlock::ToolUse(tu) => {
                    let args = document_to_json(tu.input());
                    tool_calls.push(ToolCall {
                        id: tu.tool_use_id().to_string(),
                        function_name: tu.name().to_string(),
                        arguments: args,
                        thought_signature: None,
                    });
                }
                _ => {}
            }
        }
    }

    // Bedrock splits input into uncached + cache_read + cache_write; sum all
    // three for the true total.  cache_write isn't in AiUsage because Gemini
    // has no equivalent — the Bedrock log line still prints it for cost analysis.
    let usage = output.usage.as_ref().map(|u| {
        let cache_read = u.cache_read_input_tokens().unwrap_or(0);
        let cache_write = u.cache_write_input_tokens().unwrap_or(0);
        let total_input = u.input_tokens() + cache_read + cache_write;
        AiUsage {
            prompt_tokens: total_input as usize,
            completion_tokens: u.output_tokens() as usize,
            total_tokens: (total_input + u.output_tokens()) as usize,
            cached_tokens: if cache_read > 0 {
                Some(cache_read as usize)
            } else {
                None
            },
        }
    });

    Ok(AiResponse {
        content: if text_parts.is_empty() {
            None
        } else {
            Some(text_parts.join(""))
        },
        thought: None,
        thought_signature: None,
        tool_calls: if tool_calls.is_empty() {
            None
        } else {
            Some(tool_calls)
        },
        usage,
        truncated: false,
    })
}

#[async_trait]
impl AiProvider for BedrockClient {
    async fn generate_content(&self, mut request: AiRequest) -> Result<AiResponse> {
        if self.temperature_unsupported.load(Ordering::Relaxed) {
            request.temperature = None;
        }
        // Each retry turns off one optional field the model rejected, and a
        // field is retried only while it is still being sent, so the loop
        // sends at most three requests.
        let resp = loop {
            let params = self.converse_params(&request)?;
            let sent_temperature = params
                .inference_config
                .as_ref()
                .and_then(|c| c.temperature())
                .is_some();
            let sent_cache_point = self.caching_enabled();

            let e = match self.converse(params).await {
                Ok(r) => break r,
                Err(e) => e,
            };
            let service_error = e.as_service_error();
            let dropped =
                if sent_temperature && service_error.is_some_and(rejects_temperature_parameter) {
                    self.temperature_unsupported.store(true, Ordering::Relaxed);
                    request.temperature = None;
                    "temperature"
                } else if sent_cache_point && service_error.is_some_and(rejects_cache_point) {
                    self.cache_point_unsupported.store(true, Ordering::Relaxed);
                    "cachePoint"
                } else {
                    return Err(self.converse_error(e));
                };
            warn!(
                "{}Bedrock model {} rejected {}; retrying without it",
                crate::ai::get_log_prefix(),
                self.model_id,
                dropped
            );
        };

        let usage_str = resp
            .usage
            .as_ref()
            .map(|u| {
                format!(
                    "in={}, out={}, cache_read={}, cache_write={}",
                    u.input_tokens(),
                    u.output_tokens(),
                    u.cache_read_input_tokens().unwrap_or(0),
                    u.cache_write_input_tokens().unwrap_or(0),
                )
            })
            .unwrap_or_else(|| "unknown".to_string());
        debug!("Bedrock response received. Tokens: {}", usage_str);

        translate_response(&resp)
    }

    fn get_capabilities(&self) -> ProviderCapabilities {
        ProviderCapabilities {
            model_name: self.model_id.clone(),
            context_window_size: self.context_window_size,
        }
    }

    fn cache_identity(&self) -> String {
        // max_tokens is what truncates a response, so a raised limit has to
        // miss the entry recorded under the lower one rather than replay it.
        let max_tokens = self.max_tokens.to_string();
        crate::ai::cache_identity_with(
            &self.model_id,
            &[
                ("region", self.region.as_deref()),
                ("thinking", self.thinking.as_deref()),
                ("effort", self.effort.as_deref()),
                ("max_tokens", Some(max_tokens.as_str())),
            ],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ai::test_http;
    use crate::ai::{AiRequest, AiRole, ToolCall};
    use serde_json::json;

    fn make_request(messages: Vec<AiMessage>) -> AiRequest {
        AiRequest {
            system: None,
            messages,
            tools: None,
            temperature: None,
            response_format: None,
            context_tag: None,
            reasoning_effort: None,
            conversation_id: None,
            workspace: None,
        }
    }

    #[test]
    fn test_json_document_roundtrip() {
        let pi_value = std::f64::consts::PI;
        let original = json!({
            "name": "test",
            "count": 42,
            "negative": -7,
            "ratio": pi_value,
            "active": true,
            "nothing": null,
            "tags": ["a", "b"],
            "nested": {"x": 1}
        });
        let doc = json_to_document(&original);
        let back = document_to_json(&doc);
        assert_eq!(original, back);
    }

    #[test]
    fn test_translate_system_and_user() -> Result<()> {
        let mut req = make_request(vec![
            AiMessage {
                role: AiRole::System,
                content: Some("System 2.".to_string()),
                thought: None,
                thought_signature: None,
                tool_calls: None,
                tool_call_id: None,
            },
            AiMessage {
                role: AiRole::User,
                content: Some("Hello!".to_string()),
                thought: None,
                thought_signature: None,
                tool_calls: None,
                tool_call_id: None,
            },
        ]);
        req.system = Some("System 1.".to_string());
        req.temperature = Some(0.5);

        let params = translate_request(&req, false, 4096, None, None)?;

        let sys = params.system.unwrap();
        assert_eq!(sys.len(), 2);
        if let SystemContentBlock::Text(t) = &sys[0] {
            assert_eq!(t, "System 1.");
        }
        if let SystemContentBlock::Text(t) = &sys[1] {
            assert_eq!(t, "System 2.");
        }

        assert_eq!(params.messages.len(), 1);
        assert_eq!(params.messages[0].role(), &ConversationRole::User);

        Ok(())
    }

    #[test]
    fn test_translate_request_json_format() -> Result<()> {
        let mut req = make_request(vec![AiMessage {
            role: AiRole::User,
            content: Some("hi".to_string()),
            thought: None,
            thought_signature: None,
            tool_calls: None,
            tool_call_id: None,
        }]);
        req.response_format = Some(crate::ai::AiResponseFormat::Json { schema: None });

        let params = translate_request(&req, false, 4096, None, None)?;
        let sys = params.system.unwrap();
        if let SystemContentBlock::Text(t) = &sys[0] {
            assert!(t.contains("MUST respond with ONLY a JSON object"));
        } else {
            panic!("Expected Text system block");
        }

        Ok(())
    }

    #[test]
    fn test_translate_assistant_with_tool_calls() -> Result<()> {
        let req = make_request(vec![AiMessage {
            role: AiRole::Assistant,
            content: Some("Let me check.".to_string()),
            thought: None,
            thought_signature: None,
            tool_calls: Some(vec![ToolCall {
                id: "call_1".to_string(),
                function_name: "git_log".to_string(),
                arguments: json!({"n": 5}),
                thought_signature: None,
            }]),
            tool_call_id: None,
        }]);

        let params = translate_request(&req, false, 4096, None, None)?;
        let content = params.messages[0].content();
        assert_eq!(content.len(), 2);

        if let ContentBlock::Text(t) = &content[0] {
            assert_eq!(t, "Let me check.");
        } else {
            panic!("Expected Text block");
        }

        if let ContentBlock::ToolUse(tu) = &content[1] {
            assert_eq!(tu.tool_use_id(), "call_1");
            assert_eq!(tu.name(), "git_log");
            assert_eq!(document_to_json(tu.input()), json!({"n": 5}));
        } else {
            panic!("Expected ToolUse block");
        }

        Ok(())
    }

    #[test]
    fn test_translate_tool_result() -> Result<()> {
        let req = make_request(vec![AiMessage {
            role: AiRole::Tool,
            content: Some("commit abc123".to_string()),
            thought: None,
            thought_signature: None,
            tool_calls: None,
            tool_call_id: Some("call_1".to_string()),
        }]);

        let params = translate_request(&req, false, 4096, None, None)?;
        assert_eq!(params.messages.len(), 1);
        assert_eq!(params.messages[0].role(), &ConversationRole::User);

        if let ContentBlock::ToolResult(tr) = &params.messages[0].content()[0] {
            assert_eq!(tr.tool_use_id(), "call_1");
        } else {
            panic!("Expected ToolResult block");
        }

        Ok(())
    }

    #[test]
    fn test_translate_tools() -> Result<()> {
        let mut req = make_request(vec![AiMessage {
            role: AiRole::User,
            content: Some("hi".to_string()),
            thought: None,
            thought_signature: None,
            tool_calls: None,
            tool_call_id: None,
        }]);
        req.tools = Some(vec![AiTool {
            name: "read_file".to_string(),
            description: "Read a file".to_string(),
            parameters: json!({
                "type": "object",
                "properties": {"path": {"type": "string"}}
            }),
        }]);

        let params = translate_request(&req, false, 4096, None, None)?;
        let tools = params.tool_config.unwrap().tools().to_vec();
        assert_eq!(tools.len(), 1);

        if let Tool::ToolSpec(spec) = &tools[0] {
            assert_eq!(spec.name(), "read_file");
            assert_eq!(spec.description(), Some("Read a file"));
        } else {
            panic!("Expected ToolSpec");
        }

        Ok(())
    }

    #[test]
    fn test_translate_empty_tools_omitted() -> Result<()> {
        let mut req = make_request(vec![AiMessage {
            role: AiRole::User,
            content: Some("hi".to_string()),
            thought: None,
            thought_signature: None,
            tool_calls: None,
            tool_call_id: None,
        }]);
        req.tools = Some(vec![]);

        let params = translate_request(&req, false, 4096, None, None)?;
        assert!(params.tool_config.is_none());

        Ok(())
    }

    #[test]
    fn tool_history_without_tools_declares_placeholders() -> Result<()> {
        let message = |role, tool_calls, tool_call_id: Option<&str>| AiMessage {
            role,
            content: Some("text".to_string()),
            thought: None,
            thought_signature: None,
            tool_calls,
            tool_call_id: tool_call_id.map(str::to_string),
        };
        let call = |id: &str| ToolCall {
            id: id.to_string(),
            function_name: "read_file".to_string(),
            arguments: json!({"path": "a.c"}),
            thought_signature: None,
        };
        let req = make_request(vec![
            message(AiRole::User, None, None),
            message(AiRole::Assistant, Some(vec![call("c1"), call("c2")]), None),
            message(AiRole::Tool, None, Some("c1")),
            message(AiRole::Tool, None, Some("c2")),
        ]);

        let params = translate_request(&req, false, 4096, None, None)?;
        let config = params.tool_config.expect("toolConfig");
        let names: Vec<&str> = config
            .tools()
            .iter()
            .map(|t| t.as_tool_spec().expect("ToolSpec").name())
            .collect();
        assert_eq!(names, ["read_file"]);
        Ok(())
    }

    #[test]
    fn test_openai_model_detection() {
        assert!(is_openai_model("global.openai.gpt-6-astra"));
        assert!(is_openai_model("openai.gpt-oss-120b-1:0"));
        assert!(!is_openai_model("global.anthropic.claude-opus-5-5"));
    }

    #[test]
    fn test_openai_additional_fields_use_reasoning_effort() {
        assert!(build_openai_additional_fields(None).is_none());
        let json = document_to_json(&build_openai_additional_fields(Some("high")).unwrap());
        assert_eq!(json, serde_json::json!({"reasoning": {"effort": "high"}}));
    }

    #[test]
    fn test_converse_params_shape_effort_per_model_family() -> Result<()> {
        let cases = [
            (
                "global.openai.gpt-6-astra",
                json!({"reasoning": {"effort": "high"}}),
            ),
            (
                "global.anthropic.claude-opus-5-5",
                json!({"thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}}),
            ),
        ];
        for (model_id, expected) in cases {
            let bedrock = BedrockClient::new(
                model_id.to_string(),
                None,
                false,
                4096,
                Some("adaptive".to_string()),
                Some("high".to_string()),
            );
            let params = bedrock.converse_params(&make_request(vec![]))?;
            let fields = params.additional_model_request_fields.unwrap();
            assert_eq!(document_to_json(&fields), expected, "{model_id}");
        }
        Ok(())
    }

    #[test]
    fn test_additional_fields_none_when_unset() {
        assert!(build_additional_fields(None, None).is_none());
    }

    #[test]
    fn test_additional_fields_thinking_and_effort() {
        let doc = build_additional_fields(Some("adaptive"), Some("xhigh")).unwrap();
        let json = document_to_json(&doc);
        assert_eq!(
            json,
            serde_json::json!({
                "thinking": {"type": "adaptive"},
                "output_config": {"effort": "xhigh"}
            })
        );
    }

    #[test]
    fn test_max_tokens_propagates_to_inference_config() -> Result<()> {
        let req = make_request(vec![AiMessage {
            role: AiRole::User,
            content: Some("hi".to_string()),
            thought: None,
            thought_signature: None,
            tool_calls: None,
            tool_call_id: None,
        }]);

        let params = translate_request(&req, false, 8192, None, None)?;
        assert_eq!(params.inference_config.unwrap().max_tokens(), Some(8192));
        Ok(())
    }

    #[test]
    fn test_translate_request_wires_additional_fields() -> Result<()> {
        let req = make_request(vec![AiMessage {
            role: AiRole::User,
            content: Some("hi".to_string()),
            thought: None,
            thought_signature: None,
            tool_calls: None,
            tool_call_id: None,
        }]);

        let params = translate_request(&req, false, 8192, Some("adaptive"), Some("high"))?;
        let extra = params.additional_model_request_fields.unwrap();
        let json = document_to_json(&extra);
        assert_eq!(json["thinking"]["type"], "adaptive");
        assert_eq!(json["output_config"]["effort"], "high");
        Ok(())
    }

    #[test]
    fn test_cache_point_inserted_when_enabled() -> Result<()> {
        let mut req = make_request(vec![AiMessage {
            role: AiRole::User,
            content: Some("Hello!".to_string()),
            thought: None,
            thought_signature: None,
            tool_calls: None,
            tool_call_id: None,
        }]);
        req.system = Some("System prompt.".to_string());

        let params = translate_request(&req, true, 4096, None, None)?;
        let sys = params.system.unwrap();
        assert_eq!(sys.len(), 2);
        assert!(matches!(&sys[0], SystemContentBlock::Text(_)));
        assert!(sys[1].is_cache_point());

        Ok(())
    }

    #[test]
    fn test_rolling_cache_point_on_last_message_when_enabled() -> Result<()> {
        let req = make_request(vec![
            AiMessage {
                role: AiRole::User,
                content: Some("first".to_string()),
                thought: None,
                thought_signature: None,
                tool_calls: None,
                tool_call_id: None,
            },
            AiMessage {
                role: AiRole::Assistant,
                content: Some("second".to_string()),
                thought: None,
                thought_signature: None,
                tool_calls: None,
                tool_call_id: None,
            },
        ]);

        let params = translate_request(&req, true, 4096, None, None)?;
        assert_eq!(params.messages.len(), 2);

        let first_content = params.messages[0].content();
        assert_eq!(first_content.len(), 1);
        assert!(!first_content[0].is_cache_point());

        let last_content = params.messages[1].content();
        assert_eq!(last_content.len(), 2);
        assert!(!last_content[0].is_cache_point());
        assert!(last_content[1].is_cache_point());

        Ok(())
    }

    #[test]
    fn test_rolling_cache_point_preserves_tool_result_blocks() -> Result<()> {
        let req = make_request(vec![
            AiMessage {
                role: AiRole::Tool,
                content: Some("result A".to_string()),
                thought: None,
                thought_signature: None,
                tool_calls: None,
                tool_call_id: Some("call_a".to_string()),
            },
            AiMessage {
                role: AiRole::Tool,
                content: Some("result B".to_string()),
                thought: None,
                thought_signature: None,
                tool_calls: None,
                tool_call_id: Some("call_b".to_string()),
            },
        ]);

        let params = translate_request(&req, true, 4096, None, None)?;
        assert_eq!(params.messages.len(), 1);
        let content = params.messages[0].content();
        assert_eq!(content.len(), 3);
        assert!(matches!(&content[0], ContentBlock::ToolResult(_)));
        assert!(matches!(&content[1], ContentBlock::ToolResult(_)));
        assert!(content[2].is_cache_point());
        Ok(())
    }

    #[test]
    fn test_no_rolling_cache_point_when_disabled() -> Result<()> {
        let req = make_request(vec![AiMessage {
            role: AiRole::User,
            content: Some("hi".to_string()),
            thought: None,
            thought_signature: None,
            tool_calls: None,
            tool_call_id: None,
        }]);

        let params = translate_request(&req, false, 4096, None, None)?;
        let content = params.messages[0].content();
        assert_eq!(content.len(), 1);
        assert!(!content[0].is_cache_point());
        Ok(())
    }

    #[test]
    fn test_tool_cache_point_appended_when_enabled() -> Result<()> {
        let mut req = make_request(vec![AiMessage {
            role: AiRole::User,
            content: Some("hi".to_string()),
            thought: None,
            thought_signature: None,
            tool_calls: None,
            tool_call_id: None,
        }]);
        req.tools = Some(vec![AiTool {
            name: "read_file".to_string(),
            description: "Read a file".to_string(),
            parameters: json!({
                "type": "object",
                "properties": {"path": {"type": "string"}}
            }),
        }]);

        let params = translate_request(&req, true, 4096, None, None)?;
        let tools = params.tool_config.unwrap().tools().to_vec();
        assert_eq!(tools.len(), 2);
        assert!(matches!(&tools[0], Tool::ToolSpec(_)));
        assert!(tools[1].is_cache_point());
        Ok(())
    }

    #[test]
    fn test_tool_cache_point_absent_when_disabled() -> Result<()> {
        let mut req = make_request(vec![AiMessage {
            role: AiRole::User,
            content: Some("hi".to_string()),
            thought: None,
            thought_signature: None,
            tool_calls: None,
            tool_call_id: None,
        }]);
        req.tools = Some(vec![AiTool {
            name: "read_file".to_string(),
            description: "Read a file".to_string(),
            parameters: json!({"type": "object"}),
        }]);

        let params = translate_request(&req, false, 4096, None, None)?;
        let tools = params.tool_config.unwrap().tools().to_vec();
        assert_eq!(tools.len(), 1);
        assert!(matches!(&tools[0], Tool::ToolSpec(_)));
        Ok(())
    }

    // The replacements for the deprecated ProfileFile aliases live in
    // aws-runtime, which is not a direct dependency.
    #[allow(deprecated)]
    #[tokio::test]
    async fn config_loader_selects_named_profile() {
        use aws_credential_types::provider::ProvideCredentials;

        for (profile, key, region) in [
            (None, "AKIDDEFAULT", "us-east-1"),
            (Some("bedrock"), "AKIDBEDROCK", "us-west-2"),
        ] {
            let files = aws_config::profile::profile_file::ProfileFiles::builder()
                .with_contents(
                    aws_config::profile::profile_file::ProfileFileKind::Config,
                    "[default]\nregion = us-east-1\n\
                     aws_access_key_id = AKIDDEFAULT\naws_secret_access_key = a\n\
                     [profile bedrock]\nregion = us-west-2\n\
                     aws_access_key_id = AKIDBEDROCK\naws_secret_access_key = b\n",
                )
                .build();
            let config = aws_config_loader(None, profile)
                .empty_test_environment()
                .profile_files(files)
                .load()
                .await;
            let creds = config
                .credentials_provider()
                .expect("credentials provider")
                .provide_credentials()
                .await
                .expect("profile credentials");
            assert_eq!(creds.access_key_id(), key);
            assert_eq!(config.region().map(|r| r.as_ref()), Some(region));
        }
    }

    #[test]
    fn cache_identity_tracks_region_and_knobs() {
        let base = BedrockClient::new(
            "anthropic.claude-sonnet-4".to_string(),
            None,
            false,
            4096,
            None,
            None,
        );
        let us_east = BedrockClient::new(
            "anthropic.claude-sonnet-4".to_string(),
            Some("us-east-1".to_string()),
            false,
            4096,
            None,
            None,
        );
        let us_west = BedrockClient::new(
            "anthropic.claude-sonnet-4".to_string(),
            Some("us-west-2".to_string()),
            false,
            4096,
            None,
            None,
        );
        let thinking = BedrockClient::new(
            "anthropic.claude-sonnet-4".to_string(),
            Some("us-east-1".to_string()),
            false,
            4096,
            Some("adaptive".to_string()),
            Some("high".to_string()),
        );
        let more_tokens = BedrockClient::new(
            "anthropic.claude-sonnet-4".to_string(),
            Some("us-east-1".to_string()),
            false,
            8192,
            None,
            None,
        );

        assert_ne!(base.cache_identity(), us_east.cache_identity());
        assert_ne!(us_east.cache_identity(), us_west.cache_identity());
        assert_ne!(us_east.cache_identity(), thinking.cache_identity());
        assert_ne!(us_east.cache_identity(), more_tokens.cache_identity());
    }

    const CONVERSE_OK: &str = r#"{"output":{"message":{"role":"assistant","content":[{"text":"ok"}]}},"stopReason":"end_turn","usage":{"inputTokens":1,"outputTokens":1,"totalTokens":2},"metrics":{"latencyMs":1}}"#;
    const TEMPERATURE_REJECTED: &str =
        "Unsupported parameter: 'temperature' is not supported with this model.";

    fn converse_ok() -> Vec<u8> {
        test_http::complete("200 OK", "", CONVERSE_OK)
    }

    fn validation_error(message: &str) -> Vec<u8> {
        test_http::complete(
            "400 Bad Request",
            "x-amzn-ErrorType: ValidationException\r\n",
            &json!({ "message": message }).to_string(),
        )
    }

    fn local_bedrock(url: &str) -> BedrockClient {
        let bedrock = BedrockClient::new(
            "openai.gpt-test".to_string(),
            Some("us-east-1".to_string()),
            false,
            1024,
            None,
            None,
        );
        connect_local(url, bedrock)
    }

    /// Points the client at a local server, applying the same timeout
    /// configuration get_client() would.
    fn connect_local(url: &str, bedrock: BedrockClient) -> BedrockClient {
        let mut builder = aws_sdk_bedrockruntime::Config::builder()
            .behavior_version_latest()
            .region(aws_sdk_bedrockruntime::config::Region::new("us-east-1"))
            .credentials_provider(aws_sdk_bedrockruntime::config::Credentials::new(
                "test", "test", None, None, "test",
            ))
            .endpoint_url(url)
            .retry_config(aws_sdk_bedrockruntime::config::retry::RetryConfig::disabled());
        if let Some(timeouts) = bedrock.timeout_config() {
            builder = builder.timeout_config(timeouts);
        }
        let config = builder.build();
        bedrock
            .client
            .set(Client::from_conf(config))
            .unwrap_or_else(|_| panic!("client already set"));
        bedrock
    }

    fn sampled_request(temperature: Option<f32>) -> AiRequest {
        let mut req = make_request(vec![AiMessage {
            role: AiRole::User,
            content: Some("Hi".to_string()),
            thought: None,
            thought_signature: None,
            tool_calls: None,
            tool_call_id: None,
        }]);
        req.temperature = temperature;
        req
    }

    #[tokio::test]
    async fn blocked_response_is_fatal() -> Result<()> {
        for reason in ["content_filtered", "guardrail_intervened"] {
            let body = CONVERSE_OK.replace("end_turn", reason);
            let (server, _bodies) =
                test_http::serve_sequence(vec![test_http::complete("200 OK", "", &body)]).await;

            let err = local_bedrock(&server.url)
                .generate_content(sampled_request(None))
                .await
                .expect_err("a blocked response must fail");

            assert!(err.to_string().contains(reason), "{err:#}");
            assert_eq!(crate::ai::classify_ai_error(&err), AiErrorClass::Fatal);
        }
        Ok(())
    }

    fn sent_temperatures(bodies: &std::sync::Mutex<Vec<String>>) -> Vec<Option<f64>> {
        bodies
            .lock()
            .unwrap()
            .iter()
            .map(|body| {
                let body: serde_json::Value = serde_json::from_str(body).unwrap();
                body["inferenceConfig"]["temperature"].as_f64()
            })
            .collect()
    }

    #[test]
    fn temperature_fallback_matches_only_explicit_unsupported_errors() {
        use aws_sdk_bedrockruntime::types::error::{ThrottlingException, ValidationException};

        let validation = |message: &str| {
            ConverseError::ValidationException(
                ValidationException::builder().message(message).build(),
            )
        };
        let cases = [
            (validation(TEMPERATURE_REJECTED), true),
            (
                validation(
                    "The model returned the following errors: temperature: Extra inputs are not permitted",
                ),
                true,
            ),
            (
                validation(
                    "This model doesn't support the temperature field. Remove temperature and try again.",
                ),
                true,
            ),
            (validation("temperature must be between 0 and 1"), false),
            (
                validation("max_tokens is not supported for this model"),
                false,
            ),
            (
                ConverseError::ThrottlingException(
                    ThrottlingException::builder()
                        .message("temperature is not supported")
                        .build(),
                ),
                false,
            ),
        ];
        for (error, expected) in cases {
            assert_eq!(rejects_temperature_parameter(&error), expected, "{error:?}");
        }
    }

    #[tokio::test]
    async fn temperature_rejection_retries_once_and_is_remembered() -> Result<()> {
        let (server, bodies) = test_http::serve_sequence(vec![
            validation_error(TEMPERATURE_REJECTED),
            converse_ok(),
            converse_ok(),
        ])
        .await;
        let bedrock = local_bedrock(&server.url);

        let first = bedrock.generate_content(sampled_request(Some(0.5))).await?;
        let second = bedrock.generate_content(sampled_request(Some(0.5))).await?;
        server.finish().await;

        assert_eq!(first.content.as_deref(), Some("ok"));
        assert_eq!(second.content.as_deref(), Some("ok"));
        assert_eq!(sent_temperatures(&bodies), vec![Some(0.5), None, None]);
        Ok(())
    }

    #[tokio::test]
    async fn cache_point_rejection_drops_caching_and_is_remembered() -> Result<()> {
        // Kimi on Bedrock rejects temperature first, then cachePoint.
        let (server, bodies) = test_http::serve_sequence(vec![
            validation_error(TEMPERATURE_REJECTED),
            validation_error(
                "This model doesn't support the cachePoint field. Remove cachePoint and try again.",
            ),
            converse_ok(),
            converse_ok(),
        ])
        .await;
        let mut bedrock = local_bedrock(&server.url);
        bedrock.enable_caching = true;

        let first = bedrock.generate_content(sampled_request(Some(0.5))).await?;
        let second = bedrock.generate_content(sampled_request(Some(0.5))).await?;
        server.finish().await;

        assert_eq!(first.content.as_deref(), Some("ok"));
        assert_eq!(second.content.as_deref(), Some("ok"));
        assert_eq!(
            sent_temperatures(&bodies),
            vec![Some(0.5), None, None, None]
        );
        let sent_cache_points: Vec<bool> = bodies
            .lock()
            .unwrap()
            .iter()
            .map(|body| body.contains("cachePoint"))
            .collect();
        assert_eq!(sent_cache_points, vec![true, true, false, false]);
        Ok(())
    }

    #[tokio::test]
    async fn temperature_fallback_ignores_unrelated_or_unsampled_failures() {
        let cases = [
            ("max_tokens is not supported for this model", Some(0.5)),
            (TEMPERATURE_REJECTED, None),
        ];
        for (message, temperature) in cases {
            let (server, bodies) = test_http::serve_sequence(vec![validation_error(message)]).await;
            let bedrock = local_bedrock(&server.url);

            let err = bedrock
                .generate_content(sampled_request(temperature))
                .await
                .expect_err("validation error must propagate");
            server.finish().await;

            assert!(err.to_string().contains("ValidationException"), "{err:#}");
            assert_eq!(bodies.lock().unwrap().len(), 1, "{message}");
            assert!(!bedrock.temperature_unsupported.load(Ordering::Relaxed));
        }
    }

    #[tokio::test]
    async fn converse_errors_carry_retry_class() {
        let cases = [
            (
                "503 Service Unavailable",
                "ServiceUnavailableException",
                "transient",
            ),
            (
                "500 Internal Server Error",
                "InternalServerException",
                "transient",
            ),
            ("429 Too Many Requests", "ThrottlingException", "rate_limit"),
            ("424 Failed Dependency", "ModelErrorException", "fatal"),
            ("400 Bad Request", "ValidationException", "fatal"),
            ("502 Bad Gateway", "UnmodeledException", "transient"),
        ];
        for (status, error_type, expected) in cases {
            let response = test_http::complete(
                status,
                &format!("x-amzn-ErrorType: {error_type}\r\n"),
                r#"{"message":"failed"}"#,
            );
            let (server, _bodies) = test_http::serve_sequence(vec![response]).await;
            let bedrock = local_bedrock(&server.url);

            let err = bedrock
                .generate_content(sampled_request(None))
                .await
                .expect_err("service error must propagate");
            server.finish().await;

            let class = match crate::ai::classify_ai_error(&err) {
                AiErrorClass::Transient { .. } => "transient",
                AiErrorClass::RateLimit { .. } => "rate_limit",
                AiErrorClass::Fatal => "fatal",
            };
            assert_eq!(class, expected, "{error_type}: {err:#}");
        }
    }

    #[tokio::test]
    async fn api_timeout_bounds_a_stalled_attempt() -> Result<()> {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let url = format!("http://{}", listener.local_addr()?);
        // Accepts connections and never answers them.
        let stall = tokio::spawn(async move {
            let mut held = Vec::new();
            while let Ok((stream, _)) = listener.accept().await {
                held.push(stream);
            }
        });
        let bedrock = connect_local(
            &url,
            BedrockClient::new(
                "moonshotai.kimi-test".to_string(),
                Some("us-east-1".to_string()),
                false,
                1024,
                None,
                None,
            )
            .with_api_timeout(std::time::Duration::from_millis(200)),
        );

        let err = tokio::time::timeout(
            std::time::Duration::from_secs(10),
            bedrock.generate_content(sampled_request(None)),
        )
        .await
        .expect("api_timeout must end the stalled call")
        .expect_err("stalled call must fail");
        stall.abort();

        assert!(
            matches!(
                crate::ai::classify_ai_error(&err),
                AiErrorClass::Transient { .. }
            ),
            "{err:#}"
        );
        Ok(())
    }

    #[tokio::test]
    async fn refused_connection_is_transient() -> Result<()> {
        // A port that was just released refuses the connection.
        let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
        let url = format!("http://{}", listener.local_addr()?);
        drop(listener);
        let bedrock = local_bedrock(&url);

        let err = bedrock
            .generate_content(sampled_request(None))
            .await
            .expect_err("refused connection must fail");

        assert!(
            matches!(
                crate::ai::classify_ai_error(&err),
                AiErrorClass::Transient { .. }
            ),
            "{err:#}"
        );
        Ok(())
    }
}
