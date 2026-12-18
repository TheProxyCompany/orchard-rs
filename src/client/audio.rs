use super::{
    build_modal_artifact_prompt_payload, collect_modal_artifacts, modal_options_json,
    modal_options_object, modal_sampling_params, Client, Error, ModalArtifact, PromptPayload,
    RequestType, Result, Value, BASE64,
};
use base64::Engine;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;
use tokio::sync::mpsc;

impl Client {
    pub async fn agenerate_audio_streaming_cancellable(
        &self,
        model_id: &str,
        text: &str,
        options: Option<Value>,
        canceled: impl std::future::Future<Output = ()>,
        artifacts: mpsc::Sender<ModalArtifact>,
    ) -> Result<()> {
        if artifacts.max_capacity() > 8 {
            return Err(Error::Other(
                "Audio stream queue must hold at most eight artifacts".into(),
            ));
        }
        if artifacts.is_closed() {
            return Err(Error::ChannelClosed);
        }
        tokio::pin!(canceled);
        let (_work, info) = tokio::select! {
            biased;
            _ = &mut canceled => return Err(Error::Cancelled),
            _ = artifacts.closed() => return Err(Error::ChannelClosed),
            info = self.prepare_request(model_id) => info?,
        };
        if !info.supports_audio_streaming() {
            return Err(Error::Other(
                "The loaded engine does not support incremental audio".into(),
            ));
        }
        let request_id = self.ipc.next_request_id();
        let prompt_payload = build_audio_prompt_payload(&info, text, options, true)?;
        let (_, mut rx) = self.ipc.send_batch_request_with_type(
            request_id,
            info.model_id.as_str(),
            &info.model_path,
            RequestType::Audio,
            &[prompt_payload],
        )?;
        let terminal = AtomicBool::new(false);
        let forward = async {
            let mut total_bytes = 0usize;
            while let Some(delta) = rx.recv().await {
                if delta.is_final_delta {
                    terminal.store(true, Ordering::Release);
                }
                if let Some(error) = delta.error {
                    return Err(Error::Other(error));
                }
                if let Some(encoded) = delta.modal_bytes_b64.as_deref() {
                    if encoded.len() > 1_400_000 {
                        return Err(Error::Other("Audio stream artifact exceeds one MiB".into()));
                    }
                    let data = BASE64
                        .decode(encoded)
                        .map_err(|error| Error::Other(error.to_string()))?;
                    total_bytes = total_bytes.saturating_add(data.len());
                    if data.len() > 1024 * 1024 || total_bytes > 32 * 1024 * 1024 {
                        return Err(Error::Other(
                            "Audio stream exceeds its bounded payload budget".into(),
                        ));
                    }
                    let metadata = match delta.modal_metadata_json.as_deref() {
                        Some(raw) if !raw.is_empty() => Some(
                            serde_json::from_str(raw)
                                .map_err(|error| Error::Other(error.to_string()))?,
                        ),
                        _ => None,
                    };
                    artifacts
                        .send(ModalArtifact {
                            modal_type: delta.modal_type.unwrap_or_default(),
                            event: delta.modal_event.unwrap_or_default(),
                            mime_type: delta.modal_mime_type.unwrap_or_default(),
                            decoder_id: delta.modal_decoder_id.unwrap_or_default(),
                            metadata,
                            data,
                        })
                        .await
                        .map_err(|_| Error::ChannelClosed)?;
                }
                if delta.is_final_delta {
                    return Ok(());
                }
            }
            Err(Error::Other(
                "Audio stream ended without a terminal response".into(),
            ))
        };
        let outcome = {
            tokio::pin!(forward);
            tokio::select! {
                biased;
                _ = &mut canceled => Err(Error::Cancelled),
                _ = artifacts.closed() => Err(Error::ChannelClosed),
                result = &mut forward => result,
            }
        };
        if terminal.load(Ordering::Acquire) {
            return outcome;
        }
        let _cancel_ack =
            tokio::time::timeout(Duration::from_secs(2), self.cancel_request(request_id)).await;
        let retired = tokio::time::timeout(Duration::from_secs(5), async {
            while let Some(delta) = rx.recv().await {
                if delta.is_final_delta {
                    return true;
                }
            }
            false
        })
        .await;
        if retired == Ok(true) {
            outcome
        } else {
            Err(Error::CancellationUnconfirmed)
        }
    }

    /// Generate audio artifacts with a native PIE audio-generation model.
    pub async fn agenerate_audio(
        &self,
        model_id: &str,
        text: &str,
        options: Option<Value>,
    ) -> Result<Vec<ModalArtifact>> {
        let (_work, info) = self.prepare_request(model_id).await?;
        let request_id = self.ipc.next_request_id();
        let prompt_payload = build_audio_prompt_payload(&info, text, options, false)?;
        let (_batch_size, rx) = self.ipc.send_batch_request_with_type(
            request_id,
            info.model_id.as_str(),
            &info.model_path,
            RequestType::Audio,
            &[prompt_payload],
        )?;
        collect_modal_artifacts(rx).await
    }
}

fn build_audio_prompt_payload(
    info: &crate::ModelInfo,
    text: &str,
    mut options: Option<Value>,
    streaming: bool,
) -> Result<PromptPayload> {
    let max_output_tokens = match options.as_mut() {
        Some(Value::Object(object)) => match object.remove("max_output_tokens") {
            Some(value) => {
                let valid = if streaming {
                    value.as_i64().filter(|value| (0..=8192).contains(value))
                } else {
                    value.as_i64().filter(|value| *value >= 0)
                };
                valid.ok_or_else(|| {
                    Error::Other(if streaming {
                        "Audio stream token limit must be between zero and 8192".into()
                    } else {
                        "max_output_tokens must be a non-negative integer".into()
                    })
                })? as i32
            }
            None => 8192,
        },
        Some(_) => return Err(Error::Other("Modal options must be a JSON object".into())),
        None => 8192,
    };
    let mut modal_options = modal_options_object([("language", Value::from("auto"))], options)?;
    if let (Some(formatter), Some(speaker)) = (
        &info.formatter,
        modal_options.get("speaker").and_then(Value::as_str),
    ) {
        if let Some(canonical) = formatter.operation_profile()["audio_generation"]["voice_aliases"]
            .get(speaker)
            .and_then(Value::as_str)
        {
            modal_options.insert("speaker".into(), Value::from(canonical));
        }
    }
    if streaming {
        modal_options.insert("streaming".into(), true.into());
    }
    let sampling_params = modal_sampling_params(&modal_options)?;
    Ok(build_modal_artifact_prompt_payload(
        text,
        Vec::new(),
        Vec::new(),
        max_output_tokens,
        "text_to_speech",
        modal_options_json(&modal_options)?,
        sampling_params,
    ))
}
