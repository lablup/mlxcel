// Copyright 2025-2026 Lablup Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Decision worker admission, timeout and load-failure behavior.

use std::sync::{Arc, Mutex, mpsc};
use std::time::Duration;

use serde_json::{Value, json};

use super::*;
use crate::decision::stub::stub_loaded_decision_model;
use crate::decision::{
    Answer, DecisionError, DecisionKind, DecisionModel, DecisionUsage, MediaPresence,
    validate_questions,
};
use crate::server::routes::decisions::decision_error_response;
use crate::test_support::log_capture::LogCapture;

/// A model whose `predict` blocks until the test releases it.
struct GatedModel {
    gate: Arc<Mutex<mpsc::Receiver<()>>>,
}

impl DecisionModel for GatedModel {
    fn decision_types(&self) -> &[QuestionKind] {
        &[QuestionKind::Bool]
    }

    fn decision_media(&self) -> &[MediaKind] {
        &[]
    }

    fn predict(
        &mut self,
        _state: Option<&Value>,
        questions: &[(String, Question)],
        _media: DecisionMedia,
    ) -> Result<DecisionResult, DecisionError> {
        let _ = self
            .gate
            .lock()
            .expect("gate lock")
            .recv_timeout(Duration::from_secs(10));
        Ok(DecisionResult {
            answers: questions
                .iter()
                .map(|(name, _)| (name.clone(), Answer::bool(0.5, Default::default())))
                .collect(),
            usage: DecisionUsage::default(),
        })
    }
}

fn gated_provider(
    queue_depth: usize,
    timeout: Duration,
) -> (DecisionWorkerProvider, mpsc::Sender<()>) {
    let (release, gate) = mpsc::channel();
    let gate = Arc::new(Mutex::new(gate));
    let provider =
        DecisionWorkerProvider::from_loader("gated".into(), queue_depth, timeout, move || {
            Ok(LoadedDecisionModel {
                model: Box::new(GatedModel { gate }),
                kind: DecisionKind::Stub,
                model_type: "gated".into(),
            })
        })
        .expect("worker spawns");
    (provider, release)
}

fn bool_question() -> Vec<(String, Question)> {
    validate_questions(
        &[QuestionKind::Bool],
        &[],
        Some(&json!("x")),
        &json!({"q": {"type": "bool"}}),
        MediaPresence::default(),
    )
    .expect("valid")
}

#[test]
fn the_stub_worker_reports_its_declarations_and_answers() {
    let provider =
        DecisionWorkerProvider::from_loader("stub".into(), 4, Duration::from_secs(30), || {
            Ok(stub_loaded_decision_model())
        })
        .expect("worker spawns");
    assert_eq!(provider.decision_media(), [MediaKind::Image]);
    assert!(provider.decision_types().contains(&QuestionKind::Score));
    let result = provider
        .predict(
            Some(json!("yes please")),
            bool_question(),
            DecisionMedia::default(),
            Vec::new(),
        )
        .expect("predicts");
    assert_eq!(result.answers[0].1.to_json()["value"], true);
    provider
        .shutdown_and_wait(Duration::from_secs(5))
        .expect("worker exits");
}

#[test]
fn a_slow_prediction_times_out() {
    let (provider, release) = gated_provider(4, Duration::from_millis(50));
    let err = provider
        .predict(
            Some(json!("x")),
            bool_question(),
            DecisionMedia::default(),
            Vec::new(),
        )
        .expect_err("times out");
    assert!(matches!(err, DecisionProviderError::Timeout), "{err:?}");
    release.send(()).ok();
}

#[test]
fn a_full_queue_is_rejected() {
    let (provider, release) = gated_provider(1, Duration::from_secs(10));
    let provider = Arc::new(provider);
    // The first request occupies the worker; the second fills the queue.
    let mut pending = Vec::new();
    for _ in 0..2 {
        let provider = Arc::clone(&provider);
        pending.push(std::thread::spawn(move || {
            provider.predict(
                Some(json!("x")),
                bool_question(),
                DecisionMedia::default(),
                Vec::new(),
            )
        }));
        std::thread::sleep(Duration::from_millis(100));
    }
    let err = provider
        .predict(
            Some(json!("x")),
            bool_question(),
            DecisionMedia::default(),
            Vec::new(),
        )
        .expect_err("queue full");
    assert!(matches!(err, DecisionProviderError::QueueFull), "{err:?}");
    for _ in 0..2 {
        release.send(()).ok();
    }
    for handle in pending {
        handle
            .join()
            .expect("joins")
            .expect("queued request completes");
    }
}

#[test]
fn a_non_decision_checkpoint_fails_to_load() {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(dir.path().join("config.json"), r#"{"model_type": "qwen3"}"#).expect("write");
    let Err(err) = resolve_decision_provider(Some(dir.path()), "x".into(), 4, 30) else {
        panic!("explicit load failure is fatal");
    };
    let message = format!("{err:#}");
    assert!(
        message.contains("failed to load --decision-model"),
        "{message}"
    );
    assert!(
        message.contains("is not a decision checkpoint"),
        "{message}"
    );
    assert!(
        resolve_decision_provider(None, String::new(), 4, 30)
            .is_ok_and(|provider| provider.is_none())
    );
}

/// A [`GatedModel`] that also counts the predictions it ran.
struct CountingGatedModel {
    inner: GatedModel,
    calls: Arc<std::sync::atomic::AtomicUsize>,
}

impl DecisionModel for CountingGatedModel {
    fn decision_types(&self) -> &[QuestionKind] {
        self.inner.decision_types()
    }

    fn decision_media(&self) -> &[MediaKind] {
        self.inner.decision_media()
    }

    fn predict(
        &mut self,
        state: Option<&Value>,
        questions: &[(String, Question)],
        media: DecisionMedia,
    ) -> Result<DecisionResult, DecisionError> {
        self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        self.inner.predict(state, questions, media)
    }
}

#[test]
fn a_timed_out_request_is_skipped_and_temp_files_outlive_the_prediction() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let (release, gate) = mpsc::channel();
    let gate = Arc::new(Mutex::new(gate));
    let calls = Arc::new(AtomicUsize::new(0));
    let counted = Arc::clone(&calls);
    let provider = DecisionWorkerProvider::from_loader(
        "gated".into(),
        4,
        Duration::from_millis(100),
        move || {
            Ok(LoadedDecisionModel {
                model: Box::new(CountingGatedModel {
                    inner: GatedModel { gate },
                    calls: counted,
                }),
                kind: DecisionKind::Stub,
                model_type: "gated".into(),
            })
        },
    )
    .expect("worker spawns");

    // The first request blocks the worker past its caller's timeout.
    let temp =
        crate::multimodal::video::PrivateTempDir::create("mlxcel-decision-test").expect("temp dir");
    let temp_path = temp.path().to_path_buf();
    let first = provider.predict(
        Some(json!("x")),
        bool_question(),
        DecisionMedia::default(),
        vec![temp],
    );
    assert!(
        matches!(first, Err(DecisionProviderError::Timeout)),
        "{first:?}"
    );
    assert!(
        temp_path.exists(),
        "the temp dir must outlive a prediction that is still running"
    );
    // The second request waits in the queue behind it and times out too.
    let second = provider.predict(
        Some(json!("x")),
        bool_question(),
        DecisionMedia::default(),
        Vec::new(),
    );
    assert!(
        matches!(second, Err(DecisionProviderError::Timeout)),
        "{second:?}"
    );

    // Let the first prediction and a third request run. The worker reaches
    // the third only after it has dequeued (and skipped) the second.
    release.send(()).expect("release first");
    release.send(()).expect("release third");
    let mut third = Err(DecisionProviderError::Timeout);
    for _ in 0..50 {
        third = provider.predict(
            Some(json!("x")),
            bool_question(),
            DecisionMedia::default(),
            Vec::new(),
        );
        if third.is_ok() {
            break;
        }
    }
    third.expect("the third request is answered");
    assert_eq!(
        calls.load(Ordering::SeqCst),
        2,
        "the timed-out queued request must not reach the model"
    );
    assert!(
        !temp_path.exists(),
        "the worker removes the temp dir after the prediction"
    );
}

static CACHE_CLEARS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn count_cache_clear() {
    CACHE_CLEARS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
}

/// The worker releases the MLX buffer cache once per answered request, as the
/// embedding and rerank workers do (#3209).
#[test]
fn the_worker_clears_the_buffer_cache_after_every_answered_request() {
    use std::sync::atomic::Ordering;
    let provider = DecisionWorkerProvider::from_loader_with_after_command(
        "stub".into(),
        4,
        Duration::from_secs(30),
        || Ok(stub_loaded_decision_model()),
        count_cache_clear,
    )
    .expect("worker spawns");
    assert_eq!(CACHE_CLEARS.load(Ordering::SeqCst), 0);
    for expected in 1..=3 {
        provider
            .predict(
                Some(json!("yes please")),
                bool_question(),
                DecisionMedia::default(),
                Vec::new(),
            )
            .expect("predicts");
        // The hook runs after the reply is sent; shutdown joins the thread.
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while CACHE_CLEARS.load(Ordering::SeqCst) < expected && std::time::Instant::now() < deadline
        {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(CACHE_CLEARS.load(Ordering::SeqCst), expected);
    }
    provider
        .shutdown_and_wait(Duration::from_secs(5))
        .expect("worker exits");
}

/// A model that polls the cancellation flag like a many-forward scorer.
struct PollingModel {
    saw_cancel: Arc<std::sync::atomic::AtomicBool>,
}

impl DecisionModel for PollingModel {
    fn decision_types(&self) -> &[QuestionKind] {
        &[QuestionKind::Bool]
    }

    fn decision_media(&self) -> &[MediaKind] {
        &[]
    }

    fn predict(
        &mut self,
        _state: Option<&Value>,
        _questions: &[(String, Question)],
        _media: DecisionMedia,
    ) -> Result<DecisionResult, DecisionError> {
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        while std::time::Instant::now() < deadline {
            if crate::decision::cancellation_requested() {
                self.saw_cancel
                    .store(true, std::sync::atomic::Ordering::SeqCst);
                return Err(DecisionError::Internal("cancelled".into()));
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        Err(DecisionError::Internal("never cancelled".into()))
    }
}

/// A caller that timed out stops the in-flight prediction at its next poll.
#[test]
fn a_timed_out_request_cancels_the_running_prediction() {
    use std::sync::atomic::{AtomicBool, Ordering};
    let saw_cancel = Arc::new(AtomicBool::new(false));
    let observed = Arc::clone(&saw_cancel);
    let provider = DecisionWorkerProvider::from_loader(
        "polling".into(),
        4,
        Duration::from_millis(100),
        move || {
            Ok(LoadedDecisionModel {
                model: Box::new(PollingModel {
                    saw_cancel: observed,
                }),
                kind: DecisionKind::Stub,
                model_type: "polling".into(),
            })
        },
    )
    .expect("worker spawns");
    let result = provider.predict(
        Some(json!("x")),
        bool_question(),
        DecisionMedia::default(),
        Vec::new(),
    );
    assert!(
        matches!(result, Err(DecisionProviderError::Timeout)),
        "{result:?}"
    );
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while !saw_cancel.load(Ordering::SeqCst) && std::time::Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(
        saw_cancel.load(Ordering::SeqCst),
        "the running prediction must observe the caller's timeout"
    );
    provider
        .shutdown_and_wait(Duration::from_secs(5))
        .expect("worker exits");
}

/// What [`PanicOnceModel`] panics with.
const PANIC_MARKER: &str = "synthetic decision panic";

/// A model whose first prediction panics, at once or after its caller timed
/// out, and whose later ones answer.
struct PanicOnceModel {
    after_timeout: bool,
    panicked: bool,
}

impl DecisionModel for PanicOnceModel {
    fn decision_types(&self) -> &[QuestionKind] {
        &[QuestionKind::Bool]
    }

    fn decision_media(&self) -> &[MediaKind] {
        &[]
    }

    fn predict(
        &mut self,
        _state: Option<&Value>,
        questions: &[(String, Question)],
        _media: DecisionMedia,
    ) -> Result<DecisionResult, DecisionError> {
        if !self.panicked {
            self.panicked = true;
            let deadline = std::time::Instant::now() + Duration::from_secs(10);
            while self.after_timeout
                && !crate::decision::cancellation_requested()
                && std::time::Instant::now() < deadline
            {
                std::thread::sleep(Duration::from_millis(5));
            }
            panic!("{PANIC_MARKER}");
        }
        Ok(DecisionResult {
            answers: questions
                .iter()
                .map(|(name, _)| (name.clone(), Answer::bool(0.5, Default::default())))
                .collect(),
            usage: DecisionUsage::default(),
        })
    }
}

/// A worker around [`PanicOnceModel`] whose thread logs into `capture`.
fn panic_once_provider(
    capture: &LogCapture,
    after_timeout: bool,
    timeout: Duration,
) -> DecisionWorkerProvider {
    let capture = capture.clone();
    DecisionWorkerProvider::from_loader("panicky".into(), 4, timeout, move || {
        capture.attach_current_thread();
        Ok(LoadedDecisionModel {
            model: Box::new(PanicOnceModel {
                after_timeout,
                panicked: false,
            }),
            kind: DecisionKind::Stub,
            model_type: "panicky".into(),
        })
    })
    .expect("worker spawns")
}

fn predict_bool(
    provider: &DecisionWorkerProvider,
) -> Result<DecisionResult, DecisionProviderError> {
    provider.predict(
        Some(json!("x")),
        bool_question(),
        DecisionMedia::default(),
        Vec::new(),
    )
}

/// Nobody is left to receive the error of a panic after the timeout, so the
/// worker logs it (issue #4404).
#[test]
fn a_panic_after_the_request_timed_out_is_logged_by_the_worker() {
    let capture = LogCapture::new();
    let provider = panic_once_provider(&capture, true, Duration::from_millis(100));
    // Captured here as well: a reply that arrives while `predict` gives up is
    // dropped, and logged, on this thread.
    let first = capture.run(|| predict_bool(&provider));
    assert!(
        matches!(first, Err(DecisionProviderError::Timeout)),
        "{first:?}"
    );
    // The worker may still be unwinding, and a full queue answers at once.
    let answered = (0..50).any(|_| {
        std::thread::sleep(Duration::from_millis(100));
        predict_bool(&provider).is_ok()
    });
    assert!(answered, "the worker serves the next request");
    provider
        .shutdown_and_wait(Duration::from_secs(5))
        .expect("worker exits");
    capture.assert_one_error_line(PANIC_MARKER);
}

/// The route logs a panic its request is still waiting for; the worker does
/// not log it a second time.
#[test]
fn a_panic_while_the_request_waits_is_logged_once() {
    let capture = LogCapture::new();
    let provider = panic_once_provider(&capture, false, Duration::from_secs(30));
    let err = predict_bool(&provider).expect_err("the first prediction panics");
    let response = capture.run(|| decision_error_response(err));
    assert_eq!(response.error.message, "Decision prediction failed");
    predict_bool(&provider).expect("the worker serves the next request");
    provider
        .shutdown_and_wait(Duration::from_secs(5))
        .expect("worker exits");
    capture.assert_one_error_line(PANIC_MARKER);
}

/// The reply can also be lost between a successful send and the receiver's
/// drop. That panic is logged as well, and one that is received is not.
#[test]
fn a_recovered_panic_is_logged_only_when_nobody_receives_it() {
    let capture = LogCapture::new();
    capture.run(|| {
        let (respond, reply) = mpsc::channel::<Outcome>();
        respond
            .send(Err(RecoveredPanic::new("received".into())))
            .expect("the receiver is alive");
        let Ok(Err(panic)) = reply.recv() else {
            panic!("the panic was sent");
        };
        let error = panic.into_error();
        assert!(
            matches!(&error, DecisionProviderError::Internal(text) if text == "received"),
            "{error:?}"
        );
        assert_eq!(capture.text(), "");

        respond
            .send(Err(RecoveredPanic::new(PANIC_MARKER.into())))
            .expect("the receiver is alive");
        drop(reply);
    });
    capture.assert_one_error_line(PANIC_MARKER);
}
