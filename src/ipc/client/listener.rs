use super::*;

pub(super) fn run_response_listener(
    socket: Socket,
    active_requests: Arc<Mutex<HashMap<u64, ActiveRequest>>>,
    should_stop: Arc<AtomicBool>,
    engine_dead: Arc<AtomicBool>,
    response_channel_id: u64,
    engine_pid_file: PathBuf,
    event_callback: Option<EventCallback>,
) {
    let response_topic = format!("resp:{:x}:", response_channel_id);
    let response_topic_bytes = response_topic.as_bytes();

    let mut last_engine_check = Instant::now();
    let mut death_reason: Option<String> = None;

    while !should_stop.load(Ordering::SeqCst) {
        match socket.receive() {
            Ok(msg) => {
                let data = msg.as_slice();

                // Check if it's a response for us
                if data.starts_with(response_topic_bytes) {
                    let json_data = &data[response_topic_bytes.len()..];

                    if let Ok(delta) = serde_json::from_slice::<ResponseDelta>(json_data) {
                        let request_id = delta.request_id;
                        let is_final = delta.is_final_delta;

                        let mut requests =
                            active_requests.lock().unwrap_or_else(|e| e.into_inner());
                        if let Some(entry) = requests.get_mut(&request_id) {
                            let _ = entry.sender.send(delta);
                            if is_final {
                                entry.remaining_finals -= 1;
                                if entry.remaining_finals == 0 {
                                    requests.remove(&request_id);
                                }
                            }
                        }
                    } else {
                        tracing::error!(
                            response_channel_id,
                            payload_bytes = json_data.len(),
                            "Failed to deserialize IPC response payload"
                        );
                        death_reason = Some("Invalid IPC response".into());
                        should_stop.store(true, Ordering::Release);
                        break;
                    }
                }
                // Check if it's an engine event
                else if data.starts_with(EVENT_TOPIC_PREFIX) {
                    handle_engine_event(data, &event_callback);
                }
            }
            Err(SocketError::TIMED_OUT) => {
                if last_engine_check.elapsed() >= ENGINE_LIVENESS_POLL_INTERVAL {
                    last_engine_check = Instant::now();
                    if !engine_process_is_alive(&engine_pid_file) {
                        tracing::error!(
                            pid_file = %engine_pid_file.display(),
                            "PIE is no longer alive; shutting down IPC listener"
                        );
                        death_reason = Some("Engine process died".to_string());
                        should_stop.store(true, Ordering::SeqCst);
                        break;
                    }
                }
                continue;
            }
            Err(error) => {
                if should_stop.load(Ordering::SeqCst) {
                    break;
                }
                if !engine_process_is_alive(&engine_pid_file) {
                    tracing::error!(
                        pid_file = %engine_pid_file.display(),
                        error = %error,
                        "PIE is no longer alive; shutting down IPC listener"
                    );
                    death_reason = Some(format!("Engine process died ({})", error));
                    should_stop.store(true, Ordering::SeqCst);
                    break;
                }
            }
        }
    }

    // Shutdown: fail every pending request so no caller waits on a reply that
    // will never come, and close the door on new registrations.
    tracing::info!("IPC listener shutting down");
    let reason = death_reason.unwrap_or_else(|| "Engine process disconnected.".to_string());
    {
        let mut requests = active_requests.lock().unwrap_or_else(|e| e.into_inner());
        // Under the same lock send_batch_request checks, so no request can
        // slip in after this drain.
        if engine_dead.swap(true, Ordering::SeqCst) {
            return;
        }

        if !requests.is_empty() {
            tracing::warn!(
                "IPC listener exiting with {} active requests; failing them.",
                requests.len()
            );

            for (request_id, entry) in requests.iter() {
                let error_delta = ResponseDelta {
                    request_id: *request_id,
                    is_final_delta: true,
                    finish_reason: Some("error".to_string()),
                    content: Some(reason.clone()),
                    error: Some(reason.clone()),
                    ..Default::default()
                };
                let _ = entry.sender.send(error_delta);
            }
            requests.clear();
        }
    }

    // Engine-side model activations can never complete now; let the registry
    // fail its waiters instead of leaving them parked forever.
    if let Some(callback) = &event_callback {
        callback("engine_died", &serde_json::json!({ "error": reason }));
    }
}

/// Handle an engine event (telemetry, model_loaded, etc.)
fn handle_engine_event(data: &[u8], event_callback: &Option<EventCallback>) {
    // Event format: __PIE_EVENT__:<event_name>\x00<json_body>
    let parts: Vec<&[u8]> = data.splitn(2, |&b| b == 0).collect();
    if parts.len() != 2 {
        tracing::warn!("Received malformed event message");
        return;
    }

    let (topic_part, json_body) = (parts[0], parts[1]);

    // Extract event name from topic: "__PIE_EVENT__:<event_name>"
    let event_name = if topic_part.len() > EVENT_TOPIC_PREFIX.len() {
        String::from_utf8_lossy(&topic_part[EVENT_TOPIC_PREFIX.len()..]).to_string()
    } else {
        tracing::warn!("Event message has empty event name");
        return;
    };

    // Parse JSON payload
    let payload: Value = match serde_json::from_slice(json_body) {
        Ok(v) => v,
        Err(e) => {
            tracing::error!("Failed to parse engine event payload: {}", e);
            return;
        }
    };

    if event_name != "telemetry" {
        tracing::debug!("Received engine event: {}", event_name);
    }

    // Dispatch to callback if registered
    if let Some(callback) = event_callback {
        callback(&event_name, &payload);
    }
}
