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

use std::collections::BTreeSet;
use std::io::Cursor;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

use image::{DynamicImage, ImageFormat};
use mlxcel_core::session::{
    OwnedTensor, PreparedAdapterMode, PreparedAttentionBias, PreparedModality, PreparedPositions,
    PreparedPrefill, PreparedTensorDType,
};
use mlxcel_xla::{
    GEMMA3N_AUDIO_MODALITY_FAMILY, GEMMA3N_AUDIO_SOFT_TOKENS, Gemma3nAudioPreparedPrefill,
    Gemma3nDensePle,
};

use super::*;
use crate::FakeHostMultimodalPreprocessor;
use crate::audio::{AudioFamilyPolicy, AudioWaveformBatch};
use crate::server::batch::xla_audio_preprocess::{
    AudioFeatureProducer, AudioPreparedRequest, AudioPreprocessLimits, AudioPreprocessStage,
};
use crate::server::request_options::{RequestOptionOverrides, build_server_generate_options};
use crate::server::{GenerationResult, ServerConfig};

#[derive(Default)]
struct FakeServingEngine {
    next_id: u64,
    fail_request: Option<u64>,
    fatal_error: Option<String>,
    /// Submit after the worker drains its queue, during the first pump.
    during_pump: Option<Box<dyn FnOnce() + Send>>,
    active: BTreeSet<u64>,
    text_submissions: Vec<Vec<i32>>,
    last_text_params: Option<SampleParams>,
    /// The budget each admitted text request was submitted with, so the
    /// admission-budget clamp is observable.
    text_budgets: Vec<usize>,
    prepared_submissions: Vec<(Vec<i32>, usize)>,
    prepared_modes: Vec<PreparedAdapterMode>,
    gemma3n_submissions: Vec<(Vec<i32>, usize)>,
    deepstack_submissions: usize,
    /// The id every `pump` emits per active request. The default 0 decodes to
    /// nothing under the plain stub tokenizer; the prefill-ordering tests set
    /// a printable id so a `Token` event is actually streamed.
    emitted_token: i32,
    /// Queue depth this fake reports. A real engine queues only while every slot
    /// is busy; the admission tests set it to stand in for that state.
    pending: usize,
}

impl XlaServingEngine for FakeServingEngine {
    fn b_max(&self) -> usize {
        4
    }

    fn context_capacity(&self) -> usize {
        4_096
    }

    fn is_idle(&self) -> bool {
        self.active.is_empty()
    }

    fn pending_len(&self) -> usize {
        self.pending
    }

    fn active_len(&self) -> usize {
        self.active.len()
    }

    fn submit(
        &mut self,
        prompt: &[i32],
        max_new_tokens: usize,
        params: SampleParams,
    ) -> Result<u64, String> {
        self.last_text_params = Some(params);
        self.text_submissions.push(prompt.to_vec());
        self.text_budgets.push(max_new_tokens);
        Ok(self.activate())
    }

    fn submit_prepared(
        &mut self,
        prepared: PreparedPrefill,
        _max_new_tokens: usize,
        _params: SampleParams,
    ) -> Result<u64, String> {
        self.prepared_modes.push(prepared.adapter_mode);
        self.prepared_submissions
            .push((prepared.token_ids, prepared.sequence_len));
        Ok(self.activate())
    }

    fn submit_gemma3n_prepared(
        &mut self,
        prepared: Gemma3nPreparedPrefill,
        _max_new_tokens: usize,
        _params: SampleParams,
    ) -> Result<u64, String> {
        self.gemma3n_submissions.push((
            prepared.prepared().token_ids.clone(),
            prepared.prepared().sequence_len,
        ));
        Ok(self.activate())
    }

    fn submit_deepstack_prepared(
        &mut self,
        request: DeepStackPreparedPrefill,
        _max_new_tokens: usize,
        _params: SampleParams,
    ) -> Result<u64, String> {
        self.prepared_submissions.push((
            request.prepared().token_ids.clone(),
            request.prepared().sequence_len,
        ));
        self.deepstack_submissions += 1;
        Ok(self.activate())
    }

    fn cancel(&mut self, req_id: u64) -> bool {
        self.active.remove(&req_id)
    }

    fn pump(&mut self) -> Result<Vec<EngineEvent>, String> {
        if let Some(action) = self.during_pump.take() {
            action();
        }
        if let Some(error) = self.fatal_error.take() {
            return Err(error);
        }
        let ids: Vec<_> = self.active.iter().copied().collect();
        self.active.clear();
        let mut events = Vec::with_capacity(ids.len() * 2);
        for req_id in ids {
            if Some(req_id) == self.fail_request {
                events.push(EngineEvent::Failed {
                    req_id,
                    error: "prefill failed".into(),
                });
                continue;
            }
            events.push(EngineEvent::Token {
                req_id,
                token: self.emitted_token,
            });
            events.push(EngineEvent::Finished {
                req_id,
                reason: XlaFinishReason::Length,
            });
        }
        Ok(events)
    }
}

impl FakeServingEngine {
    fn activate(&mut self) -> u64 {
        let req_id = self.next_id;
        self.next_id += 1;
        self.active.insert(req_id);
        req_id
    }
}

fn png_bytes() -> Vec<u8> {
    let mut bytes = Vec::new();
    DynamicImage::new_rgb8(2, 2)
        .write_to(&mut Cursor::new(&mut bytes), ImageFormat::Png)
        .unwrap();
    bytes
}

fn deepstack_prepared() -> DeepStackPreparedPrefill {
    let prepared = PreparedPrefill::new(
        vec![1, -200, 2],
        OwnedTensor::new(
            vec![0; 3 * 2 * std::mem::size_of::<f32>()],
            PreparedTensorDType::Float32,
            vec![1, 3, 2],
        )
        .unwrap(),
        PreparedPositions::Sequential {
            start: 0,
            length: 3,
        },
        PreparedAttentionBias {
            tensor: OwnedTensor::new(
                vec![0; 3 * std::mem::size_of::<f32>()],
                PreparedTensorDType::Float32,
                vec![1, 1, 1, 3],
            )
            .unwrap(),
            causal: true,
        },
        vec![PreparedModality {
            family: "qwen3_vl".to_string(),
            item_count: 1,
            token_count: 1,
        }],
    )
    .unwrap();
    let features = mlxcel_xla::DeepStackFeatures::new(
        OwnedTensor::new(
            1i32.to_le_bytes().to_vec(),
            PreparedTensorDType::Int32,
            vec![1],
        )
        .unwrap(),
        OwnedTensor::new(
            vec![0; 2 * std::mem::size_of::<f32>()],
            PreparedTensorDType::Float32,
            vec![1, 1, 2],
        )
        .unwrap(),
        OwnedTensor::new(
            0i32.to_le_bytes().to_vec(),
            PreparedTensorDType::Int32,
            vec![1],
        )
        .unwrap(),
    )
    .unwrap();
    DeepStackPreparedPrefill::new(prepared, features).unwrap()
}

fn wav_bytes() -> Vec<u8> {
    let samples = [0i16; 320];
    wav_pcm16(&samples)
}

fn wav_pcm16(samples: &[i16]) -> Vec<u8> {
    let data_len = samples.len() * 2;
    let mut wav = Vec::with_capacity(44 + data_len);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36u32 + data_len as u32).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&16_000u32.to_le_bytes());
    wav.extend_from_slice(&32_000u32.to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&(data_len as u32).to_le_bytes());
    for sample in samples {
        wav.extend_from_slice(&sample.to_le_bytes());
    }
    wav
}

fn owned_tensor(shape: Vec<usize>, values: Vec<f32>) -> OwnedTensor {
    OwnedTensor::new(
        values.into_iter().flat_map(f32::to_le_bytes).collect(),
        PreparedTensorDType::Float32,
        shape,
    )
    .unwrap()
}

struct FakeGemma3nAudioProducer;

impl AudioFeatureProducer for FakeGemma3nAudioProducer {
    fn prepare(
        &mut self,
        _waveforms: AudioWaveformBatch,
        token_ids: Vec<i32>,
        _images: Vec<DynamicImage>,
        _cancelled: &AtomicBool,
    ) -> Result<AudioPreparedRequest, String> {
        const AUDIO: i32 = 262_273;
        let placeholder = token_ids
            .iter()
            .position(|&token| token == AUDIO)
            .ok_or_else(|| "test prompt has no audio placeholder".to_string())?;
        let mut expanded = token_ids;
        expanded.splice(
            placeholder..=placeholder,
            std::iter::repeat_n(AUDIO, GEMMA3N_AUDIO_SOFT_TOKENS),
        );
        let sequence_len = expanded.len();
        let prepared = PreparedPrefill::new(
            expanded,
            owned_tensor(vec![1, sequence_len, 2], vec![0.0; sequence_len * 2]),
            PreparedPositions::Sequential {
                start: 0,
                length: sequence_len,
            },
            PreparedAttentionBias {
                tensor: owned_tensor(vec![1, 1, 1, sequence_len], vec![0.0; sequence_len]),
                causal: true,
            },
            vec![PreparedModality {
                family: GEMMA3N_AUDIO_MODALITY_FAMILY.to_string(),
                item_count: 1,
                token_count: GEMMA3N_AUDIO_SOFT_TOKENS,
            }],
        )
        .map_err(|error| error.to_string())?;
        let dense_ple = Gemma3nDensePle::new(vec![0.0; sequence_len * 2], sequence_len, 1, 2)
            .map_err(|error| error.to_string())?;
        let prepared =
            Gemma3nPreparedPrefill::new(prepared, dense_ple).map_err(|error| error.to_string())?;
        Gemma3nAudioPreparedPrefill::new(prepared, AUDIO, vec![GEMMA3N_AUDIO_SOFT_TOKENS], 8)
            .map(AudioPreparedRequest::Gemma3n)
    }
}

fn audio_stage() -> AudioPreprocessStage {
    AudioPreprocessStage::spawn(
        FakeGemma3nAudioProducer,
        AudioPreprocessLimits::default(),
        Arc::new(BatchObservability::new()),
    )
    .unwrap()
}

fn options(max_tokens: usize) -> ServerGenerateOptions {
    build_server_generate_options(
        &ServerConfig::default(),
        RequestOptionOverrides {
            max_tokens: Some(max_tokens),
            ..RequestOptionOverrides::default()
        },
    )
}

fn media(images: usize, audio: usize, videos: usize) -> MediaRequestMetadata {
    MediaRequestMetadata::from_resolved(images, audio, videos)
}

fn image_stage() -> ImagePreprocessStage {
    ImagePreprocessStage::spawn_with_loader(2, || {
        Ok(Some(Box::new(FakeHostMultimodalPreprocessor {
            image_token_id: -200,
            tokens_per_image: 3,
            hidden_size: 4,
            max_sequence_len: 32,
        })))
    })
    .unwrap()
    .unwrap()
}

fn worker(image_preprocessor: Option<ImagePreprocessStage>) -> XlaServeWorker<FakeServingEngine> {
    let (_request_tx, request_rx) = mpsc::channel();
    XlaServeWorker {
        engine: FakeServingEngine::default(),
        tokenizer: MlxcelTokenizer::stub(),
        request_rx,
        states: HashMap::new(),
        batch_metrics: Arc::new(BatchMetrics::new()),
        batch_observability: Arc::new(BatchObservability::new()),
        image_preprocessor,
        pending_images: HashMap::new(),
        next_image_job_id: 0,
        audio_preprocessor: None,
        phi4mm_media_preprocessor: false,
        audio_policy: None,
        pending_audio: HashMap::new(),
        next_audio_job_id: 0,
        context_capacity: 32,
        queue_depth_limit: usize::MAX,
        shutdown: false,
    }
}

/// Rows the fake Phi4MM producer expands each image or audio placeholder
/// into, standing in for the real producer's soft-token expansion so the
/// prepared length differs from the logical prompt length.
const FAKE_PHI4MM_ROWS_PER_PLACEHOLDER: usize = 4;

struct FakePhi4MediaProducer;

impl AudioFeatureProducer for FakePhi4MediaProducer {
    fn prepare(
        &mut self,
        waveforms: AudioWaveformBatch,
        token_ids: Vec<i32>,
        images: Vec<DynamicImage>,
        _cancelled: &AtomicBool,
    ) -> Result<AudioPreparedRequest, String> {
        let token_ids: Vec<i32> = token_ids
            .into_iter()
            .flat_map(|token| {
                let placeholder = token == crate::phi4mm_prompt::PHI4MM_AUDIO_TOKEN_ID
                    || token == crate::phi4_siglip_prompt::PHI4_SIGLIP_IMAGE_TOKEN_INDEX;
                let rows = if placeholder {
                    FAKE_PHI4MM_ROWS_PER_PLACEHOLDER
                } else {
                    1
                };
                std::iter::repeat_n(token, rows)
            })
            .collect();
        let sequence = token_ids.len();
        let embeddings = OwnedTensor::new(
            vec![0; sequence * 2 * std::mem::size_of::<f32>()],
            PreparedTensorDType::Float32,
            vec![1, sequence, 2],
        )
        .map_err(|error| error.to_string())?;
        let bias = OwnedTensor::new(
            vec![0; sequence * std::mem::size_of::<f32>()],
            PreparedTensorDType::Float32,
            vec![1, 1, 1, sequence],
        )
        .map_err(|error| error.to_string())?;
        let mode = if !images.is_empty() {
            PreparedAdapterMode::Vision
        } else if !waveforms.clips.is_empty() {
            PreparedAdapterMode::Speech
        } else {
            PreparedAdapterMode::Language
        };
        PreparedPrefill::new(
            token_ids,
            embeddings,
            PreparedPositions::Sequential {
                start: 0,
                length: sequence,
            },
            PreparedAttentionBias {
                tensor: bias,
                causal: true,
            },
            Vec::new(),
        )
        .map(|prepared| prepared.with_adapter_mode(mode))
        .map(Into::into)
        .map_err(|error| error.to_string())
    }
}

fn phi4mm_worker() -> XlaServeWorker<FakeServingEngine> {
    let (_request_tx, request_rx) = mpsc::channel();
    let observability = Arc::new(BatchObservability::new());
    let stage = AudioPreprocessStage::spawn(
        FakePhi4MediaProducer,
        AudioPreprocessLimits::default(),
        observability.clone(),
    )
    .unwrap();
    XlaServeWorker {
        engine: FakeServingEngine::default(),
        tokenizer: MlxcelTokenizer::stub(),
        request_rx,
        states: HashMap::new(),
        batch_metrics: Arc::new(BatchMetrics::new()),
        batch_observability: observability,
        image_preprocessor: None,
        pending_images: HashMap::new(),
        next_image_job_id: 0,
        audio_preprocessor: Some(stage),
        phi4mm_media_preprocessor: true,
        audio_policy: Some(AudioFamilyPolicy::phi4mm()),
        pending_audio: HashMap::new(),
        next_audio_job_id: 0,
        context_capacity: 32,
        queue_depth_limit: usize::MAX,
        shutdown: false,
    }
}

fn wait_for_preprocessing(worker: &mut XlaServeWorker<FakeServingEngine>) {
    for _ in 0..500 {
        worker.drain_preprocessed();
        if worker.pending_images.is_empty() && worker.pending_audio.is_empty() {
            return;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    panic!("timed out waiting for image preprocessing");
}

#[test]
fn phi4mm_media_admission_selects_speech_or_vision_per_request() {
    let mut worker = phi4mm_worker();
    let requests = [
        (
            vec![crate::phi4mm_prompt::PHI4MM_AUDIO_TOKEN_ID],
            Vec::new(),
            vec![wav_bytes()],
            PreparedAdapterMode::Speech,
        ),
        (
            vec![crate::phi4_siglip_prompt::PHI4_SIGLIP_IMAGE_TOKEN_INDEX],
            vec![png_bytes()],
            Vec::new(),
            PreparedAdapterMode::Vision,
        ),
        (
            vec![
                crate::phi4_siglip_prompt::PHI4_SIGLIP_IMAGE_TOKEN_INDEX,
                crate::phi4mm_prompt::PHI4MM_AUDIO_TOKEN_ID,
            ],
            vec![png_bytes()],
            vec![wav_bytes()],
            PreparedAdapterMode::Vision,
        ),
    ];
    let mut receivers = Vec::new();
    for (tokens, images, audio, _mode) in &requests {
        let (tx, rx) = mpsc::channel();
        worker.admit(
            String::new(),
            Some(tokens.clone()),
            options(1),
            images.clone(),
            audio.clone(),
            Vec::new(),
            media(images.len(), audio.len(), 0),
            tx,
            Arc::new(AtomicBool::new(false)),
        );
        wait_for_preprocessing(&mut worker);
        receivers.push(rx);
    }
    assert_eq!(
        worker.engine.prepared_modes,
        requests.iter().map(|request| request.3).collect::<Vec<_>>()
    );
    assert_eq!(worker.states.len(), 3);
    let events = worker.engine.pump().unwrap();
    worker.dispatch(events);
    for receiver in receivers {
        assert_eq!(receive_done(&receiver).completion_tokens, 1);
    }
}

fn wait_for_audio_preprocessing(worker: &mut XlaServeWorker<FakeServingEngine>) {
    for _ in 0..500 {
        worker.drain_preprocessed();
        if worker.pending_audio.is_empty() {
            return;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    panic!("timed out waiting for audio preprocessing");
}

fn receive_done(rx: &mpsc::Receiver<GenerateEvent>) -> GenerationResult {
    loop {
        match rx.recv_timeout(Duration::from_secs(1)).unwrap() {
            GenerateEvent::Done(result) => return result,
            GenerateEvent::Token(_, _)
            | GenerateEvent::TokenWithLogprobs(_, _, _)
            | GenerateEvent::Prefill(_) => {}
            GenerateEvent::Error(error) => panic!("unexpected generation failure: {error}"),
            GenerateEvent::Admitted | GenerateEvent::Preview(_) => {
                panic!("unexpected Metal memory admission or preview on the XLA worker")
            }
            GenerateEvent::RequestMemoryRejected(error) => {
                panic!("unexpected Metal memory rejection on the XLA worker: {error}")
            }
        }
    }
}

/// What a request's channel carried, in order, reduced to the figures the
/// prefill-ordering tests compare.
#[derive(Debug, PartialEq, Eq)]
enum Seen {
    Prefill {
        prompt_tokens: usize,
        cached_tokens: usize,
        processed: usize,
        first_token: bool,
    },
    Token,
    Done {
        prompt_tokens: usize,
    },
}

/// Every event up to and including `Done`, in arrival order.
fn receive_until_done(rx: &mpsc::Receiver<GenerateEvent>) -> Vec<Seen> {
    let mut seen = Vec::new();
    loop {
        match rx.recv_timeout(Duration::from_secs(1)).unwrap() {
            GenerateEvent::Prefill(stats) => seen.push(Seen::Prefill {
                prompt_tokens: stats.prompt_tokens,
                cached_tokens: stats.cached_tokens,
                processed: stats.processed,
                first_token: stats.first_token,
            }),
            GenerateEvent::Token(_, _) | GenerateEvent::TokenWithLogprobs(_, _, _) => {
                seen.push(Seen::Token);
            }
            GenerateEvent::Done(result) => {
                seen.push(Seen::Done {
                    prompt_tokens: result.prompt_tokens,
                });
                return seen;
            }
            GenerateEvent::Error(error) => panic!("unexpected generation failure: {error}"),
            GenerateEvent::Admitted
            | GenerateEvent::Preview(_)
            | GenerateEvent::RequestMemoryRejected(_) => {
                panic!("unexpected Metal memory or preview event on the XLA worker")
            }
        }
    }
}

/// Make `pump` stream a visible token: id 2 is `Hello` in the byte-fallback
/// stub vocabulary, which skips the fixtures' out-of-vocabulary prompt ids.
fn stream_visible_tokens(worker: &mut XlaServeWorker<FakeServingEngine>) {
    worker.tokenizer = MlxcelTokenizer::stub_with_byte_fallback();
    worker.engine.emitted_token = 2;
}

/// The sequence one request with a one-token budget must see: a single
/// first-token prefill report carrying `prompt_tokens`, then its token, then
/// a `Done` reporting the same length.
fn prefill_then_token_then_done(prompt_tokens: usize) -> Vec<Seen> {
    vec![
        Seen::Prefill {
            prompt_tokens,
            cached_tokens: 0,
            processed: prompt_tokens,
            first_token: true,
        },
        Seen::Token,
        Seen::Done { prompt_tokens },
    ]
}

#[test]
#[should_panic(expected = "unexpected Metal memory admission on the XLA worker")]
fn receive_done_rejects_metal_memory_admission_events() {
    let (sender, receiver) = mpsc::channel();
    sender.send(GenerateEvent::Admitted).unwrap();
    receive_done(&receiver);
}

#[test]
#[should_panic(expected = "unexpected Metal memory rejection on the XLA worker")]
fn receive_done_rejects_metal_memory_rejection_events() {
    let (sender, receiver) = mpsc::channel();
    sender
        .send(GenerateEvent::RequestMemoryRejected(
            crate::execution::request_memory::RequestMemoryRejection {
                estimated_bytes: 2048,
                budget_bytes: 1024,
            },
        ))
        .unwrap();
    receive_done(&receiver);
}

#[test]
fn mixed_text_and_image_admission_reports_the_expanded_image_length() {
    let mut worker = worker(Some(image_stage()));
    let (text_tx, text_rx) = mpsc::channel();
    let (image_tx, image_rx) = mpsc::channel();

    worker.admit(
        String::new(),
        Some(vec![10, 11]),
        options(1),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        media(0, 0, 0),
        text_tx,
        Arc::new(AtomicBool::new(false)),
    );
    worker.admit(
        String::new(),
        Some(vec![20, -200, 21]),
        options(1),
        vec![png_bytes()],
        Vec::new(),
        Vec::new(),
        media(1, 0, 0),
        image_tx,
        Arc::new(AtomicBool::new(false)),
    );

    assert_eq!(worker.engine.text_submissions, vec![vec![10, 11]]);
    assert_eq!(worker.states.len(), 1);
    wait_for_preprocessing(&mut worker);
    assert_eq!(
        worker.engine.prepared_submissions,
        vec![(vec![20, -200, -200, -200, 21], 5)]
    );
    assert_eq!(worker.states.len(), 2);
    assert_eq!(
        worker
            .batch_observability
            .total_prefill_tokens
            .load(Ordering::Relaxed),
        7
    );

    let events = worker.engine.pump().unwrap();
    worker.dispatch(events);
    let text_result = receive_done(&text_rx);
    let image_result = receive_done(&image_rx);
    assert_eq!(text_result.prompt_tokens, 2);
    // The image placeholder expands to three soft tokens, so the request is
    // prefilled with five tokens and reports five, as the batch scheduler
    // and `docs/llama-server-compat.md` promise (issue #2420).
    assert_eq!(image_result.prompt_tokens, 5);
    assert_eq!(text_result.completion_tokens, 1);
    assert_eq!(image_result.completion_tokens, 1);
    assert_eq!(
        worker
            .batch_metrics
            .total_sequences_processed
            .load(Ordering::Relaxed),
        2
    );
}

#[test]
fn image_and_text_requests_report_prefill_before_their_first_token() {
    let mut worker = worker(Some(image_stage()));
    stream_visible_tokens(&mut worker);
    let (text_tx, text_rx) = mpsc::channel();
    let (image_tx, image_rx) = mpsc::channel();
    worker.admit(
        String::new(),
        Some(vec![10, 11]),
        options(1),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        media(0, 0, 0),
        text_tx,
        Arc::new(AtomicBool::new(false)),
    );
    worker.admit(
        String::new(),
        Some(vec![20, -200, 21]),
        options(1),
        vec![png_bytes()],
        Vec::new(),
        Vec::new(),
        media(1, 0, 0),
        image_tx,
        Arc::new(AtomicBool::new(false)),
    );
    wait_for_preprocessing(&mut worker);
    // Nothing is reported before the engine runs the request.
    assert!(text_rx.try_recv().is_err());
    assert!(image_rx.try_recv().is_err());

    let events = worker.engine.pump().unwrap();
    worker.dispatch(events);
    assert_eq!(
        receive_until_done(&text_rx),
        prefill_then_token_then_done(2)
    );
    assert_eq!(
        receive_until_done(&image_rx),
        prefill_then_token_then_done(5)
    );
}

#[test]
fn phi4mm_audio_and_image_requests_report_the_expanded_length_before_their_first_token() {
    let mut worker = phi4mm_worker();
    stream_visible_tokens(&mut worker);
    let audio_token = crate::phi4mm_prompt::PHI4MM_AUDIO_TOKEN_ID;
    let image_token = crate::phi4_siglip_prompt::PHI4_SIGLIP_IMAGE_TOKEN_INDEX;
    let requests = [
        (vec![7, audio_token, 8], Vec::new(), vec![wav_bytes()]),
        (vec![7, image_token, 8], vec![png_bytes()], Vec::new()),
    ];
    let mut receivers = Vec::new();
    for (tokens, images, audio) in &requests {
        let (tx, rx) = mpsc::channel();
        worker.admit(
            String::new(),
            Some(tokens.clone()),
            options(1),
            images.clone(),
            audio.clone(),
            Vec::new(),
            media(images.len(), audio.len(), 0),
            tx,
            Arc::new(AtomicBool::new(false)),
        );
        wait_for_preprocessing(&mut worker);
        receivers.push(rx);
    }
    let expanded = 2 + FAKE_PHI4MM_ROWS_PER_PLACEHOLDER;
    assert_eq!(
        worker
            .engine
            .prepared_submissions
            .iter()
            .map(|(_, len)| *len)
            .collect::<Vec<_>>(),
        vec![expanded, expanded]
    );

    let events = worker.engine.pump().unwrap();
    worker.dispatch(events);
    for receiver in &receivers {
        assert_eq!(
            receive_until_done(receiver),
            prefill_then_token_then_done(expanded)
        );
    }
}

#[test]
fn zero_budget_media_requests_report_the_expanded_length() {
    let mut zero_budget = options(1);
    zero_budget.max_tokens = 0;

    let mut image_worker = worker(Some(image_stage()));
    let (image_tx, image_rx) = mpsc::channel();
    image_worker.admit(
        String::new(),
        Some(vec![20, -200, 21]),
        zero_budget.clone(),
        vec![png_bytes()],
        Vec::new(),
        Vec::new(),
        media(1, 0, 0),
        image_tx,
        Arc::new(AtomicBool::new(false)),
    );
    wait_for_preprocessing(&mut image_worker);
    assert!(image_worker.engine.prepared_submissions.is_empty());
    assert_eq!(
        receive_until_done(&image_rx),
        vec![Seen::Done { prompt_tokens: 5 }]
    );

    let mut audio_worker = phi4mm_worker();
    let (audio_tx, audio_rx) = mpsc::channel();
    audio_worker.admit(
        String::new(),
        Some(vec![7, crate::phi4mm_prompt::PHI4MM_AUDIO_TOKEN_ID, 8]),
        zero_budget,
        Vec::new(),
        vec![wav_bytes()],
        Vec::new(),
        media(0, 1, 0),
        audio_tx,
        Arc::new(AtomicBool::new(false)),
    );
    wait_for_preprocessing(&mut audio_worker);
    assert!(audio_worker.engine.prepared_submissions.is_empty());
    assert_eq!(
        receive_until_done(&audio_rx),
        vec![Seen::Done {
            prompt_tokens: 2 + FAKE_PHI4MM_ROWS_PER_PLACEHOLDER
        }]
    );
}

#[test]
fn text_and_gemma3n_audio_batch_cancel_and_reuse_keep_request_ownership() {
    let mut worker = worker(None);
    worker.audio_preprocessor = Some(audio_stage());
    worker.audio_policy = Some(AudioFamilyPolicy::gemma3n());
    let (text_tx, text_rx) = mpsc::channel();
    let (audio_tx, audio_rx) = mpsc::channel();

    worker.admit(
        String::new(),
        Some(vec![10, 11]),
        options(1),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        media(0, 0, 0),
        text_tx,
        Arc::new(AtomicBool::new(false)),
    );
    worker.admit(
        String::new(),
        Some(vec![20, 262_273, 21]),
        options(1),
        Vec::new(),
        vec![wav_pcm16(&vec![0; 800])],
        Vec::new(),
        media(0, 1, 0),
        audio_tx,
        Arc::new(AtomicBool::new(false)),
    );

    assert_eq!(worker.engine.text_submissions, vec![vec![10, 11]]);
    wait_for_audio_preprocessing(&mut worker);
    assert_eq!(worker.engine.gemma3n_submissions.len(), 1);
    assert_eq!(
        worker.engine.gemma3n_submissions[0].1,
        2 + GEMMA3N_AUDIO_SOFT_TOKENS
    );
    assert_eq!(worker.states.len(), 2);

    let events = worker.engine.pump().unwrap();
    worker.dispatch(events);
    assert_eq!(receive_done(&text_rx).prompt_tokens, 2);
    assert_eq!(
        receive_done(&audio_rx).prompt_tokens,
        2 + GEMMA3N_AUDIO_SOFT_TOKENS
    );

    let cancelled = Arc::new(AtomicBool::new(true));
    let (cancelled_tx, cancelled_rx) = mpsc::channel();
    worker.admit(
        String::new(),
        Some(vec![30, 262_273, 31]),
        options(1),
        Vec::new(),
        vec![wav_pcm16(&vec![0; 800])],
        Vec::new(),
        media(0, 1, 0),
        cancelled_tx,
        cancelled,
    );
    worker.evict_cancelled();
    wait_for_audio_preprocessing(&mut worker);
    assert!(cancelled_rx.try_recv().is_err());
    assert!(worker.states.is_empty());

    let (reuse_tx, reuse_rx) = mpsc::channel();
    worker.admit(
        String::new(),
        Some(vec![40, 262_273, 41]),
        options(1),
        Vec::new(),
        vec![wav_pcm16(&vec![0; 800])],
        Vec::new(),
        media(0, 1, 0),
        reuse_tx,
        Arc::new(AtomicBool::new(false)),
    );
    wait_for_audio_preprocessing(&mut worker);
    assert_eq!(worker.engine.gemma3n_submissions.len(), 2);
    let events = worker.engine.pump().unwrap();
    worker.dispatch(events);
    assert_eq!(
        receive_done(&reuse_rx).prompt_tokens,
        2 + GEMMA3N_AUDIO_SOFT_TOKENS
    );
    assert_eq!(
        worker
            .batch_metrics
            .total_sequences_processed
            .load(Ordering::Relaxed),
        3
    );
}

#[test]
fn malformed_image_failure_does_not_disturb_active_text_request() {
    let mut worker = worker(Some(image_stage()));
    let (text_tx, text_rx) = mpsc::channel();
    let (image_tx, image_rx) = mpsc::channel();

    worker.admit(
        String::new(),
        Some(vec![1, 2]),
        options(1),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        media(0, 0, 0),
        text_tx,
        Arc::new(AtomicBool::new(false)),
    );
    worker.admit(
        String::new(),
        Some(vec![3, -200, 4]),
        options(1),
        vec![b"not-an-image".to_vec()],
        Vec::new(),
        Vec::new(),
        media(1, 0, 0),
        image_tx,
        Arc::new(AtomicBool::new(false)),
    );

    wait_for_preprocessing(&mut worker);
    let GenerateEvent::Error(error) = image_rx.recv_timeout(Duration::from_secs(1)).unwrap() else {
        panic!("malformed image must fail only its request");
    };
    assert!(error.contains("image preprocessing failed"));
    assert_eq!(worker.states.len(), 1);
    assert_eq!(worker.engine.active_len(), 1);

    let events = worker.engine.pump().unwrap();
    worker.dispatch(events);
    assert_eq!(receive_done(&text_rx).prompt_tokens, 2);

    let (reuse_tx, reuse_rx) = mpsc::channel();
    worker.admit(
        String::new(),
        Some(vec![5, -200, 6]),
        options(1),
        vec![png_bytes()],
        Vec::new(),
        Vec::new(),
        media(1, 0, 0),
        reuse_tx,
        Arc::new(AtomicBool::new(false)),
    );
    wait_for_preprocessing(&mut worker);
    let events = worker.engine.pump().unwrap();
    worker.dispatch(events);
    assert_eq!(receive_done(&reuse_rx).prompt_tokens, 5);
}

#[test]
fn cancelled_image_does_not_disturb_active_text_or_prevent_slot_reuse() {
    let mut worker = worker(Some(image_stage()));
    let (text_tx, text_rx) = mpsc::channel();
    let (cancelled_tx, cancelled_rx) = mpsc::channel();

    worker.admit(
        String::new(),
        Some(vec![1, 2]),
        options(1),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        media(0, 0, 0),
        text_tx,
        Arc::new(AtomicBool::new(false)),
    );
    worker.admit(
        String::new(),
        Some(vec![3, -200, 4]),
        options(1),
        vec![png_bytes()],
        Vec::new(),
        Vec::new(),
        media(1, 0, 0),
        cancelled_tx,
        Arc::new(AtomicBool::new(true)),
    );
    wait_for_preprocessing(&mut worker);
    assert!(cancelled_rx.try_recv().is_err());
    assert_eq!(worker.states.len(), 1);

    let events = worker.engine.pump().unwrap();
    worker.dispatch(events);
    assert_eq!(receive_done(&text_rx).prompt_tokens, 2);

    let (reuse_tx, reuse_rx) = mpsc::channel();
    worker.admit(
        String::new(),
        Some(vec![5, -200, 6]),
        options(1),
        vec![png_bytes()],
        Vec::new(),
        Vec::new(),
        media(1, 0, 0),
        reuse_tx,
        Arc::new(AtomicBool::new(false)),
    );
    wait_for_preprocessing(&mut worker);
    let events = worker.engine.pump().unwrap();
    worker.dispatch(events);
    assert_eq!(receive_done(&reuse_rx).prompt_tokens, 5);
}

#[test]
fn deepstack_outcomes_route_distinctly_and_cancelled_payloads_leave_no_slot_state() {
    use crate::server::batch::xla_preprocess::{
        ImagePreprocessOutcome, ImagePreprocessResult, PreparedImagePrefill,
    };

    let pending = |cancelled: Arc<AtomicBool>, response_tx| PendingImageState {
        response_tx,
        cancelled,
        prompt_tokens: vec![1, -200, 2],
        params: SampleParams::greedy(),
        stop_sequences: Vec::new(),
        max_tokens: 1,
        start: Instant::now(),
    };

    let mut routed = worker(None);
    let (routed_tx, _routed_rx) = mpsc::channel();
    routed
        .pending_images
        .insert(41, pending(Arc::new(AtomicBool::new(false)), routed_tx));
    routed.handle_preprocessed(ImagePreprocessResult {
        job_id: 41,
        outcome: ImagePreprocessOutcome::Prepared(PreparedImagePrefill::DeepStack(
            deepstack_prepared(),
        )),
    });
    assert_eq!(routed.engine.deepstack_submissions, 1);
    assert_eq!(routed.engine.prepared_submissions.len(), 1);
    assert_eq!(routed.states.len(), 1);

    let mut cancelled = worker(None);
    let (cancelled_tx, _cancelled_rx) = mpsc::channel();
    cancelled
        .pending_images
        .insert(42, pending(Arc::new(AtomicBool::new(true)), cancelled_tx));
    cancelled.handle_preprocessed(ImagePreprocessResult {
        job_id: 42,
        outcome: ImagePreprocessOutcome::Prepared(PreparedImagePrefill::DeepStack(
            deepstack_prepared(),
        )),
    });
    assert_eq!(cancelled.engine.deepstack_submissions, 0);
    assert!(cancelled.engine.prepared_submissions.is_empty());
    assert!(cancelled.states.is_empty());
    assert!(cancelled.pending_images.is_empty());
}

#[test]
fn unsupported_output_features_are_rejected_before_engine_admission() {
    assert!(
        admission::validate_xla_output_features(false, true)
            .unwrap_err()
            .contains("constrained decoding")
    );

    let mut worker = worker(Some(image_stage()));
    let (logprobs_tx, logprobs_rx) = mpsc::channel();
    let mut logprobs_options = options(1);
    logprobs_options.logprobs.enabled = true;
    worker.admit(
        String::new(),
        Some(vec![1]),
        logprobs_options,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        media(0, 0, 0),
        logprobs_tx,
        Arc::new(AtomicBool::new(false)),
    );
    let GenerateEvent::Error(error) = logprobs_rx.recv().unwrap() else {
        panic!("logprobs must stay explicitly unsupported");
    };
    assert!(error.contains("does not support logprobs"));

    let (audio_tx, audio_rx) = mpsc::channel();
    worker.admit(
        String::new(),
        Some(vec![1]),
        options(1),
        Vec::new(),
        vec![vec![1, 2, 3]],
        Vec::new(),
        media(0, 1, 0),
        audio_tx,
        Arc::new(AtomicBool::new(false)),
    );
    let GenerateEvent::Error(error) = audio_rx.recv().unwrap() else {
        panic!("audio must be explicitly unsupported");
    };
    assert!(error.contains("does not support audio"));
    assert!(worker.engine.text_submissions.is_empty());
    assert!(worker.engine.prepared_submissions.is_empty());
}

fn admit_sampled_text(
    worker: &mut XlaServeWorker<FakeServingEngine>,
    options: ServerGenerateOptions,
) -> mpsc::Receiver<GenerateEvent> {
    let (tx, rx) = mpsc::channel();
    worker.admit(
        String::new(),
        Some(vec![1]),
        options,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        media(0, 0, 0),
        tx,
        Arc::new(AtomicBool::new(false)),
    );
    rx
}

fn assert_sampler_rejected(name: &str, configure: impl FnOnce(&mut crate::SamplingConfig)) {
    let mut worker = worker(None);
    let mut opts = options(1);
    opts.sampling.temperature = 0.8;
    opts.sampling.top_k = 40;
    configure(&mut opts.sampling);

    let rx = admit_sampled_text(&mut worker, opts);
    assert!(worker.engine.text_submissions.is_empty(), "{name}");
    assert!(worker.states.is_empty(), "{name}");
    let Ok(GenerateEvent::Error(error)) = rx.try_recv() else {
        panic!("expected an admission error for {name}");
    };
    assert!(
        error.contains(&format!("does not support {name}")),
        "{error}"
    );
}

#[test]
fn sampler_admission_rejects_top_n_sigma() {
    assert_sampler_rejected("top_n_sigma", |s| s.top_n_sigma = 1.0);
}

#[test]
fn sampler_admission_rejects_typical_p() {
    assert_sampler_rejected("typical_p", |s| s.typical_p = 0.5);
}

#[test]
fn sampler_admission_rejects_p_less() {
    assert_sampler_rejected("p_less", |s| s.p_less = true);
}

#[test]
fn sampler_admission_rejects_xtc_probability() {
    assert_sampler_rejected("xtc_probability", |s| {
        s.xtc_probability = 1.0;
        s.xtc_threshold = 0.5;
    });
    assert_sampler_rejected("xtc_probability", |s| {
        s.temperature = 0.0;
        s.xtc_probability = 0.5;
    });
}

#[test]
fn sampler_admission_preserves_supported_and_inactive_filters() {
    for (temperature, top_k, probability, threshold) in [
        (0.8, 40, 0.0, 0.3),
        (0.8, 40, 1.0, 1.0),
        (0.0, 40, 0.0, 0.3),
        (0.8, 1, 0.0, 0.3),
    ] {
        let mut worker = worker(None);
        let mut opts = options(1);
        opts.sampling.temperature = temperature;
        opts.sampling.top_k = top_k;
        opts.sampling.top_p = 0.9;
        opts.sampling.min_p = 0.05;
        opts.sampling.xtc_probability = probability;
        opts.sampling.xtc_threshold = threshold;
        if temperature == 0.0 || top_k == 1 {
            opts.sampling.top_n_sigma = 1.0;
            opts.sampling.typical_p = 0.5;
            opts.sampling.p_less = true;
        }

        let rx = admit_sampled_text(&mut worker, opts);
        assert!(matches!(rx.try_recv(), Err(mpsc::TryRecvError::Empty)));
        assert_eq!(worker.engine.text_submissions, vec![vec![1]]);
        let params = worker.engine.last_text_params.unwrap();
        assert_eq!(params.top_p, 0.9);
        assert_eq!(params.min_p, 0.05);
    }
}

#[test]
fn declared_audio_video_and_unqualified_images_never_fall_back_to_text() {
    let mut worker = worker(None);

    for (media, expected) in [
        (MediaRequestMetadata::new(0, 1, 0, 0, 0, 0), "audio"),
        (MediaRequestMetadata::new(0, 0, 1, 0, 0, 0), "video"),
    ] {
        let (tx, rx) = mpsc::channel();
        worker.admit(
            String::new(),
            Some(vec![1]),
            options(1),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            media,
            tx,
            Arc::new(AtomicBool::new(false)),
        );
        let GenerateEvent::Error(error) = rx.recv().unwrap() else {
            panic!("{expected} declaration must be rejected");
        };
        assert!(error.contains(expected));
    }

    let (partial_tx, partial_rx) = mpsc::channel();
    worker.admit(
        String::new(),
        Some(vec![1]),
        options(1),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        MediaRequestMetadata::new(1, 0, 0, 0, 0, 0),
        partial_tx,
        Arc::new(AtomicBool::new(false)),
    );
    let GenerateEvent::Error(error) = partial_rx.recv().unwrap() else {
        panic!("dropped image declaration must be rejected");
    };
    assert!(error.contains("request rejected"));

    let (unsupported_tx, unsupported_rx) = mpsc::channel();
    worker.admit(
        String::new(),
        Some(vec![1, -200, 2]),
        options(1),
        vec![png_bytes()],
        Vec::new(),
        Vec::new(),
        media(1, 0, 0),
        unsupported_tx,
        Arc::new(AtomicBool::new(false)),
    );
    let GenerateEvent::Error(error) = unsupported_rx.recv().unwrap() else {
        panic!("image input without qualified preprocessor must be rejected");
    };
    assert!(error.contains("does not support image input"));
    assert!(worker.engine.text_submissions.is_empty());
    assert!(worker.engine.prepared_submissions.is_empty());
}

#[test]
fn pending_preprocess_poll_timeout_does_not_shutdown_worker() {
    let (request_tx, request_rx) = mpsc::channel();
    let mut worker = XlaServeWorker {
        engine: FakeServingEngine::default(),
        tokenizer: MlxcelTokenizer::stub(),
        request_rx,
        states: HashMap::new(),
        batch_metrics: Arc::new(BatchMetrics::new()),
        batch_observability: Arc::new(BatchObservability::new()),
        image_preprocessor: Some(image_stage()),
        pending_images: HashMap::new(),
        next_image_job_id: 0,
        audio_preprocessor: None,
        phi4mm_media_preprocessor: false,
        audio_policy: None,
        pending_audio: HashMap::new(),
        next_audio_job_id: 0,
        context_capacity: 32,
        queue_depth_limit: usize::MAX,
        shutdown: false,
    };
    let (response_tx, _response_rx) = mpsc::channel();
    worker.admit(
        String::new(),
        Some(vec![1, -200, 2]),
        options(1),
        vec![png_bytes()],
        Vec::new(),
        Vec::new(),
        media(1, 0, 0),
        response_tx,
        Arc::new(AtomicBool::new(false)),
    );
    assert_eq!(worker.pending_images.len(), 1);

    worker.drain_incoming(true);

    assert!(!worker.shutdown);
    drop(request_tx);
}

#[test]
fn stop_finish_without_a_token_event_returns_empty_content_and_no_completion_tokens() {
    // The engine withholds the terminating EOS id (issue #963), so a sequence
    // that ends immediately on EOS reaches the worker as a bare `Finished`.
    // Nothing may be streamed, `completion_tokens` must stay 0, and the finish
    // reason must still be `stop`.
    let mut worker = worker(None);
    let (response_tx, response_rx) = mpsc::channel();

    worker.admit(
        String::new(),
        Some(vec![10, 11]),
        options(8),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        media(0, 0, 0),
        response_tx,
        Arc::new(AtomicBool::new(false)),
    );
    let req_id = *worker.states.keys().next().expect("one admitted request");

    worker.dispatch(vec![EngineEvent::Finished {
        req_id,
        reason: XlaFinishReason::Stop,
    }]);

    // With no `Token` to precede, the prefill report goes out ahead of `Done`
    // (issue #2420), still exactly once.
    match response_rx.recv_timeout(Duration::from_secs(1)).unwrap() {
        GenerateEvent::Prefill(stats) => {
            assert_eq!(stats.prompt_tokens, 2);
            assert_eq!(stats.processed, 2);
            assert!(stats.first_token);
        }
        _ => panic!("a bare finish must report prefill before its result"),
    }
    let result = match response_rx.recv_timeout(Duration::from_secs(1)).unwrap() {
        GenerateEvent::Done(result) => result,
        GenerateEvent::Token(text, _) | GenerateEvent::TokenWithLogprobs(text, _, _) => {
            panic!("the withheld EOS id was streamed as content: {text:?}")
        }
        GenerateEvent::Prefill(stats) => {
            panic!("a second prefill report was sent: {stats:?}")
        }
        GenerateEvent::Error(error) => panic!("unexpected generation failure: {error}"),
        GenerateEvent::Admitted | GenerateEvent::Preview(_) => {
            panic!("unexpected Metal memory admission or preview on the XLA worker")
        }
        GenerateEvent::RequestMemoryRejected(error) => {
            panic!("unexpected Metal memory rejection on the XLA worker: {error}")
        }
    };
    assert_eq!(result.text, "");
    assert_eq!(result.completion_tokens, 0);
    assert_eq!(result.finish_reason, "stop");
    assert_eq!(result.prompt_tokens, 2);
    assert!(worker.states.is_empty());
}

#[test]
fn sampled_token_count_charges_a_withheld_eos_to_the_decode_step() {
    // Suppressing the EOS id must not shrink the decode-width metric: the
    // engine still ran that step on device.
    let one_token_then_eos = vec![
        EngineEvent::Token {
            req_id: 0,
            token: 7,
        },
        EngineEvent::Finished {
            req_id: 1,
            reason: XlaFinishReason::Stop,
        },
    ];
    assert_eq!(sampled_token_count(&one_token_then_eos), 2);

    // A length finish accompanies its own emitted token, so it is not counted
    // twice.
    let length_terminated = vec![
        EngineEvent::Token {
            req_id: 0,
            token: 7,
        },
        EngineEvent::Finished {
            req_id: 0,
            reason: XlaFinishReason::Length,
        },
    ];
    assert_eq!(sampled_token_count(&length_terminated), 1);

    assert_eq!(sampled_token_count(&[]), 0);
}

#[test]
fn text_admission_is_refused_at_the_queue_depth_limit() {
    let mut worker = worker(None);
    worker.queue_depth_limit = 2;

    // Below the bound a request is admitted normally, so a refusal below cannot
    // be what makes the next assertion pass.
    worker.engine.pending = 1;
    let (admitted_tx, _admitted_rx) = mpsc::channel();
    worker.admit(
        String::new(),
        Some(vec![10, 11]),
        options(1),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        media(0, 0, 0),
        admitted_tx,
        Arc::new(AtomicBool::new(false)),
    );
    assert_eq!(worker.engine.text_submissions, vec![vec![10, 11]]);
    assert_eq!(worker.states.len(), 1);

    // At the bound the request is answered the way the MLX scheduler answers a
    // full prefill queue, and it never reaches the engine.
    worker.engine.pending = 2;
    let (refused_tx, refused_rx) = mpsc::channel();
    worker.admit(
        String::new(),
        Some(vec![20, 21]),
        options(1),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        media(0, 0, 0),
        refused_tx,
        Arc::new(AtomicBool::new(false)),
    );
    assert_eq!(
        worker.engine.text_submissions,
        vec![vec![10, 11]],
        "a refused request must not consume engine queue space"
    );
    assert_eq!(
        worker.states.len(),
        1,
        "a refused request must not register request state"
    );
    match refused_rx.try_recv() {
        Ok(GenerateEvent::Error(message)) => {
            assert_eq!(message, "Server busy: prefill queue full");
        }
        _ => panic!("a refused request must be answered with a queue-full error"),
    }
}

#[test]
fn a_budget_wider_than_the_shape_is_clamped_instead_of_refused() {
    // `--n-predict -1` resolves an omitted `max_tokens` to the checkpoint's
    // context window, which is wider than any static OpenXLA graph. Build the
    // options at a context size that leaves the requested budget intact, so what
    // this exercises is the worker's clamp and not the server's own cap.
    let config = ServerConfig {
        context_size: 8_192,
        ..ServerConfig::default()
    };
    let budget_options = build_server_generate_options(
        &config,
        RequestOptionOverrides {
            max_tokens: Some(8_192),
            ..RequestOptionOverrides::default()
        },
    );

    let mut worker = worker(None);
    let (response_tx, _response_rx) = mpsc::channel();
    worker.admit(
        String::new(),
        Some(vec![10, 11]),
        budget_options,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        media(0, 0, 0),
        response_tx,
        Arc::new(AtomicBool::new(false)),
    );

    // FakeServingEngine::context_capacity() is 4096 and the prompt is 2 tokens.
    assert_eq!(worker.engine.text_budgets, vec![4_094]);
    assert_eq!(
        worker.states.values().next().map(|state| state.max_tokens),
        Some(4_094),
        "the request's own budget must be the clamped one"
    );
}

#[test]
fn a_prompt_that_leaves_no_generation_room_is_refused() {
    let mut worker = worker(None);
    let (response_tx, response_rx) = mpsc::channel();
    worker.admit(
        String::new(),
        Some(vec![0; 4_096]),
        options(8),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        media(0, 0, 0),
        response_tx,
        Arc::new(AtomicBool::new(false)),
    );
    assert!(worker.engine.text_submissions.is_empty());
    assert!(worker.states.is_empty());
    match response_rx.try_recv() {
        Ok(GenerateEvent::Error(message)) => assert!(
            message.contains("exceeds the OpenXLA context capacity"),
            "got: {message}"
        ),
        _ => panic!("a prompt with no generation room must be answered with the capacity error"),
    }
}

fn text_request() -> (ModelRequest, mpsc::Receiver<GenerateEvent>) {
    let (response_tx, response_rx) = mpsc::channel();
    (
        ModelRequest::Generate {
            prompt: String::new(),
            prompt_token_ids: Some(vec![1, 2]),
            options: options(1),
            runtime: None,
            images: vec![],
            audio: vec![],
            videos: vec![],
            media: media(0, 0, 0),
            queue_reservation: None,
            response_tx,
            cancelled: Arc::new(AtomicBool::new(false)),
        },
        response_rx,
    )
}

fn assert_terminal_error(rx: &mpsc::Receiver<GenerateEvent>, expected: &str) {
    assert!(matches!(rx.try_recv(), Ok(GenerateEvent::Error(message)) if message == expected));
    assert!(matches!(
        rx.try_recv(),
        Err(mpsc::TryRecvError::Disconnected)
    ));
}

#[test]
fn a_failed_request_gets_an_error_and_the_worker_keeps_serving() {
    let mut worker = worker(None);
    let (tx, rx) = mpsc::channel();
    worker.request_rx = rx;
    let (first, failed) = text_request();
    let (second, concurrent) = text_request();
    let (third, later) = text_request();
    tx.send(first).unwrap();
    tx.send(second).unwrap();
    worker.engine.fail_request = Some(0);
    worker.engine.during_pump = Some(Box::new(move || tx.send(third).unwrap()));

    worker.serve();

    assert_terminal_error(&failed, "OpenXLA request failed: prefill failed");
    receive_done(&concurrent);
    receive_done(&later);
    assert!(worker.states.is_empty());
}

#[test]
fn an_unrecoverable_pump_error_answers_active_pending_and_queued_requests() {
    let mut worker = worker(None);
    let (tx, rx) = mpsc::channel();
    worker.request_rx = rx;
    let (active, active_rx) = text_request();
    tx.send(active).unwrap();
    let (image_tx, image_rx) = mpsc::channel();
    worker.pending_images.insert(
        0,
        PendingImageState {
            response_tx: image_tx,
            cancelled: Arc::new(AtomicBool::new(false)),
            prompt_tokens: vec![1],
            params: SampleParams::greedy(),
            stop_sequences: vec![],
            max_tokens: 1,
            start: Instant::now(),
        },
    );
    let (queued, queued_rx) = text_request();
    worker.engine.during_pump = Some(Box::new(move || tx.send(queued).unwrap()));
    worker.engine.fatal_error = Some("device lost".into());

    worker.serve();

    for receiver in [active_rx, image_rx, queued_rx] {
        assert_terminal_error(&receiver, "OpenXLA engine step failed: device lost");
    }
    assert_eq!(worker.engine.text_submissions.len(), 1);
    assert!(worker.states.is_empty());
    assert!(worker.pending_images.is_empty());
}
