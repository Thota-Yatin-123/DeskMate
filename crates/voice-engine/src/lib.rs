//! Wake word, VAD, speech recognition and synthesis.

#![forbid(unsafe_code)]

pub mod playback;

pub mod tts;

use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
    mpsc::{self, Receiver, TryRecvError, TrySendError},
};

use anyhow::{Context, Result, anyhow, ensure};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use rubato::{
    Resampler, SincFixedIn, SincInterpolationParameters, SincInterpolationType, WindowFunction,
};
use sherpa_onnx::{KeywordSpotter, KeywordSpotterConfig};

/// Captured microphone audio.
///
/// Samples are mono f32 values. The sample rate is the microphone's
/// native sample rate; resampling is handled by the processing layer.
pub struct AudioCapture {
    _stream: cpal::Stream,
    receiver: Receiver<Vec<f32>>,
    sample_rate: u32,
    last_chunk_ms: Arc<AtomicU64>,
    started_at: std::time::Instant,
}

impl AudioCapture {
    /// Opens the default input device and starts capturing audio.
    pub fn start() -> Result<Self> {
        let host = cpal::default_host();

        let device = host.default_input_device().context("No default microphone is available")?;

        let device_name = format!("{device:?}");

        let supported_config = device
            .default_input_config()
            .context("Could not read the microphone's default configuration")?;

        let sample_format = supported_config.sample_format();

        ensure!(
            matches!(
                sample_format,
                cpal::SampleFormat::F32
                    | cpal::SampleFormat::F64
                    | cpal::SampleFormat::I16
                    | cpal::SampleFormat::U16
                    | cpal::SampleFormat::I32
                    | cpal::SampleFormat::U32
            ),
            "Unsupported microphone sample format: {sample_format:?}"
        );

        let mut config: cpal::StreamConfig = supported_config.into();

        // Give CoreAudio additional scheduling headroom.
        config.buffer_size = cpal::BufferSize::Fixed(1024);

        let sample_rate = config.sample_rate;
        ensure!(sample_rate > 0, "Microphone reported an invalid sample rate");
        let channels = config.channels as usize;

        if channels == 0 {
            return Err(anyhow!("Microphone reported zero audio channels"));
        }

        // A larger bounded queue absorbs short transcription delays.
        let (sender, receiver) = mpsc::sync_channel::<Vec<f32>>(64);

        // The callback never waits for the consumer.
        let last_chunk_ms = Arc::new(AtomicU64::new(0));
        let callback_last_chunk_ms = Arc::clone(&last_chunk_ms);
        let started_at = std::time::Instant::now();
        let callback_started_at = started_at;

        let stream = device
            .build_input_stream_raw(
                config,
                sample_format,
                move |data: &cpal::Data, _| {
                    let mono = match sample_format {
                        cpal::SampleFormat::F32 => data.as_slice::<f32>().map(|samples| {
                            if channels == 1 {
                                samples.to_vec()
                            } else {
                                downmix(samples, channels, |v| v)
                            }
                        }),

                        cpal::SampleFormat::F64 => data
                            .as_slice::<f64>()
                            .map(|samples| downmix(samples, channels, |v| v as f32)),

                        cpal::SampleFormat::I16 => data
                            .as_slice::<i16>()
                            .map(|samples| downmix(samples, channels, |v| v as f32 / 32768.0)),

                        cpal::SampleFormat::U16 => data.as_slice::<u16>().map(|samples| {
                            downmix(samples, channels, |v| (v as f32 - 32768.0) / 32768.0)
                        }),

                        cpal::SampleFormat::I32 => data
                            .as_slice::<i32>()
                            .map(|samples| downmix(samples, channels, |v| v as f32 / 2147483648.0)),

                        cpal::SampleFormat::U32 => data.as_slice::<u32>().map(|samples| {
                            downmix(samples, channels, |v| {
                                (v as f64 - 2147483648.0) as f32 / 2147483648.0
                            })
                        }),

                        _ => None,
                    };

                    if let Some(samples) = mono {
                        if !samples.is_empty() {
                            callback_last_chunk_ms.store(
                                callback_started_at.elapsed().as_millis() as u64,
                                Ordering::Release,
                            );

                            match sender.try_send(samples) {
                                Ok(()) | Err(TrySendError::Full(_)) => {}
                                Err(TrySendError::Disconnected(_)) => {}
                            }
                        }
                    }
                },
                move |error| {
                    // CoreAudio can report transient buffer errors while
                    // keeping the input stream alive. The watchdog below
                    // detects an actually stalled stream.
                    tracing::warn!("Recoverable microphone stream error: {error}");
                },
                None,
            )
            .context("Could not create the microphone input stream")?;

        stream.play().context("Could not start the microphone input stream")?;

        tracing::info!(
            device = %device_name,
            sample_rate,
            channels,
            ?sample_format,
            buffer_size = ?config.buffer_size,
            "Microphone capture started"
        );

        Ok(Self { _stream: stream, receiver, sample_rate, last_chunk_ms, started_at })
    }

    /// Returns the microphone's native sample rate.
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Retrieves the next available mono audio chunk without blocking.
    pub fn try_read_chunk(&self) -> Result<Option<Vec<f32>>> {
        let elapsed_ms = self.started_at.elapsed().as_millis() as u64;
        let last_chunk_ms = self.last_chunk_ms.load(Ordering::Acquire);

        if elapsed_ms > 3000
            && (last_chunk_ms == 0 || elapsed_ms.saturating_sub(last_chunk_ms) > 3000)
        {
            return Err(anyhow!(
                "Microphone stream stopped delivering audio for more than 3 seconds"
            ));
        }

        match self.receiver.try_recv() {
            Ok(samples) if !samples.is_empty() => Ok(Some(samples)),
            Ok(_) | Err(TryRecvError::Empty) => Ok(None),
            Err(TryRecvError::Disconnected) => {
                Err(anyhow!("Microphone audio channel disconnected"))
            }
        }
    }
}

/// Converts interleaved audio into mono f32 samples.
fn downmix<T>(samples: &[T], channels: usize, convert: impl Fn(T) -> f32) -> Vec<f32>
where
    T: Copy,
{
    samples
        .chunks_exact(channels)
        .map(|frame| {
            let sum: f32 = frame.iter().copied().map(&convert).sum();
            sum / channels as f32
        })
        .collect()
}

/// Streaming audio resampler for conversion to 16 kHz mono PCM.
pub struct AudioResampler {
    resampler: SincFixedIn<f32>,
    pending: Vec<f32>,
    input_sample_rate: u32,
    input_chunk_frames: usize,
    input_samples_received: usize,
    output_samples_emitted: usize,
}

impl AudioResampler {
    pub fn new(input_sample_rate: u32) -> Result<Self> {
        if input_sample_rate < 16_000 || input_sample_rate % 100 != 0 {
            return Err(anyhow!("Unsupported input sample rate: {input_sample_rate}"));
        }

        let input_chunk_frames = (input_sample_rate / 100) as usize;

        let parameters = SincInterpolationParameters {
            sinc_len: 128,
            f_cutoff: 0.95,
            oversampling_factor: 128,
            interpolation: SincInterpolationType::Cubic,
            window: WindowFunction::Blackman2,
        };

        let resampler = SincFixedIn::<f32>::new(
            16_000.0 / input_sample_rate as f64,
            2.0,
            parameters,
            input_chunk_frames,
            1,
        )
        .context("Could not initialize audio resampler")?;

        Ok(Self {
            resampler,
            pending: Vec::with_capacity(input_chunk_frames * 2),
            input_sample_rate,
            input_chunk_frames,
            input_samples_received: 0,
            output_samples_emitted: 0,
        })
    }

    pub fn input_sample_rate(&self) -> u32 {
        self.input_sample_rate
    }

    pub fn output_sample_rate(&self) -> u32 {
        16_000
    }

    pub fn push(&mut self, input: &[f32]) -> Result<Vec<f32>> {
        self.input_samples_received += input.len();
        self.pending.extend_from_slice(input);

        let mut output = Vec::new();

        while self.pending.len() >= self.input_chunk_frames {
            let block: Vec<f32> = self.pending.drain(..self.input_chunk_frames).collect();
            let processed =
                self.resampler.process(&[block], None).context("Audio resampling failed")?;

            output.extend_from_slice(&processed[0]);
        }

        self.output_samples_emitted += output.len();
        Ok(output)
    }

    pub fn finish(&mut self) -> Result<Vec<f32>> {
        let expected_total = (self.input_samples_received as f64 * 16_000.0
            / self.input_sample_rate as f64)
            .round() as usize;

        let mut output = Vec::new();

        if !self.pending.is_empty() {
            let mut final_block = std::mem::take(&mut self.pending);
            final_block.resize(self.input_chunk_frames, 0.0);

            let processed = self
                .resampler
                .process(&[final_block], None)
                .context("Final audio resampling failed")?;

            output.extend_from_slice(&processed[0]);
        }

        let remaining = expected_total.saturating_sub(self.output_samples_emitted + output.len());

        for _ in 0..3 {
            if output.len() >= remaining {
                break;
            }

            let processed = self
                .resampler
                .process_partial::<Vec<f32>>(None, None)
                .context("Flushing audio resampler failed")?;

            if processed[0].is_empty() {
                break;
            }

            output.extend_from_slice(&processed[0]);
        }

        output.truncate(remaining);
        self.output_samples_emitted += output.len();

        Ok(output)
    }
}

#[cfg(test)]
mod microphone_tests {
    use super::{AudioCapture, AudioResampler, StreamingVad};
    use std::thread;
    use std::time::{Duration, Instant};

    #[test]
    #[ignore = "Requires microphone access"]
    fn test_live_speech_detection() -> anyhow::Result<()> {
        let model_path = std::env::var("DESKMATE_VAD_MODEL")
            .expect("Set DESKMATE_VAD_MODEL to the Silero ONNX model path");

        let capture = AudioCapture::start().expect("Failed to start microphone");
        let mut resampler =
            AudioResampler::new(capture.sample_rate()).expect("Resampler initialization failed");
        let mut vad = StreamingVad::new(model_path).expect("VAD initialization failed");

        println!("Microphone: {} Hz", capture.sample_rate());
        println!("\nSpeak naturally during the next 15 seconds.");
        println!("Pause briefly between sentences.");

        let start = Instant::now();
        let mut total_samples = 0usize;
        let mut speech_segments = 0usize;

        while start.elapsed() < Duration::from_secs(15) {
            if let Some(input) = capture.try_read_chunk()? {
                total_samples += input.len();

                let output = resampler.push(&input).expect("Resampling failed");

                for segment in vad.push(&output).expect("VAD inference failed") {
                    speech_segments += 1;
                    println!(
                        "SPEECH #{speech_segments}: {:.2}s - {:.2}s ({:.2}s, mean probability {:.3})",
                        segment.start_seconds(),
                        segment.end_seconds(),
                        segment.end_seconds() - segment.start_seconds(),
                        segment.mean_probability()
                    );
                }
            } else {
                thread::sleep(Duration::from_millis(5));
            }
        }

        let remaining = resampler.finish().expect("Resampler flush failed");

        for segment in vad.push(&remaining).expect("Final VAD inference failed") {
            speech_segments += 1;
            println!(
                "SPEECH #{speech_segments}: {:.2}s - {:.2}s ({:.2}s, mean probability {:.3})",
                segment.start_seconds(),
                segment.end_seconds(),
                segment.end_seconds() - segment.start_seconds(),
                segment.mean_probability()
            );
        }

        for segment in vad.finish().expect("VAD flush failed") {
            speech_segments += 1;
            println!(
                "SPEECH #{speech_segments}: {:.2}s - {:.2}s ({:.2}s, mean probability {:.3})",
                segment.start_seconds(),
                segment.end_seconds(),
                segment.end_seconds() - segment.start_seconds(),
                segment.mean_probability()
            );
        }

        println!("\n========== RESULTS ==========");
        println!("Microphone samples: {total_samples}");
        println!("Detected segments: {speech_segments}");

        assert!(total_samples > 0, "No microphone samples captured");
        Ok(())
    }
}

#[cfg(test)]
mod resampler_tests {
    use super::AudioResampler;

    #[test]
    fn converts_48khz_to_16khz_across_irregular_chunks() {
        let mut resampler = AudioResampler::new(48_000).unwrap();

        let input: Vec<f32> = (0..4_800).map(|i| (i as f32 * 0.02).sin() * 0.5).collect();

        let mut output = Vec::new();
        let mut offset = 0;
        let chunk_sizes = [137, 512, 83, 1_003, 256, 719];
        let mut chunk_index = 0;

        while offset < input.len() {
            let end = (offset + chunk_sizes[chunk_index % chunk_sizes.len()]).min(input.len());

            output.extend(resampler.push(&input[offset..end]).unwrap());

            offset = end;
            chunk_index += 1;
        }

        output.extend(resampler.finish().unwrap());

        assert_eq!(resampler.input_sample_rate(), 48_000);
        assert_eq!(resampler.output_sample_rate(), 16_000);
        assert_eq!(output.len(), 1_600);
        assert!(output.iter().all(|sample| sample.is_finite()));
    }

    #[test]
    fn retains_incomplete_input_between_calls() {
        let mut resampler = AudioResampler::new(48_000).unwrap();

        assert!(resampler.push(&[0.25; 200]).unwrap().is_empty());

        let mut output = resampler.push(&[0.25; 280]).unwrap();
        assert_eq!(output.len(), 138);

        output.extend(resampler.finish().unwrap());
        assert_eq!(output.len(), 160);
    }

    #[test]
    fn rejects_unsupported_sample_rates() {
        assert!(AudioResampler::new(0).is_err());
        assert!(AudioResampler::new(44_101).is_err());
    }
}

/// Streaming wake-word detector.
///
/// Input must be mono f32 PCM resampled to 16 kHz.
/// The detector owns its Sherpa model and a persistent keyword stream.
pub struct KeywordDetector {
    spotter: KeywordSpotter,
    stream: sherpa_onnx::OnlineStream,
}

impl KeywordDetector {
    /// Loads the local Sherpa Zipformer keyword model.
    pub fn new(model_dir: impl AsRef<std::path::Path>) -> Result<Self> {
        let model_dir = model_dir.as_ref();

        let encoder = model_dir.join("encoder-epoch-13-avg-2-chunk-16-left-64.int8.onnx");
        let decoder = model_dir.join("decoder-epoch-13-avg-2-chunk-16-left-64.onnx");
        let joiner = model_dir.join("joiner-epoch-13-avg-2-chunk-16-left-64.int8.onnx");
        let tokens = model_dir.join("tokens.txt");
        let keywords = model_dir.join("keywords.txt");

        for path in [&encoder, &decoder, &joiner, &tokens, &keywords] {
            if !path.is_file() {
                return Err(anyhow!("Required wake-word asset not found: {}", path.display()));
            }
        }

        let mut config = KeywordSpotterConfig::default();

        config.model_config.transducer.encoder = Some(encoder.to_string_lossy().into_owned());
        config.model_config.transducer.decoder = Some(decoder.to_string_lossy().into_owned());
        config.model_config.transducer.joiner = Some(joiner.to_string_lossy().into_owned());
        config.model_config.tokens = Some(tokens.to_string_lossy().into_owned());
        config.model_config.num_threads = 1;
        config.model_config.provider = Some("cpu".into());
        config.model_config.debug = false;
        config.keywords_threshold = 0.25;
        config.keywords_score = 1.0;
        config.keywords_file = Some(keywords.to_string_lossy().into_owned());

        let spotter = KeywordSpotter::create(&config)
            .ok_or_else(|| anyhow!("Could not initialize Sherpa keyword spotter"))?;

        let stream = spotter.create_stream();

        tracing::info!("Wake-word detector initialized");

        Ok(Self { spotter, stream })
    }

    /// Feeds a chunk of 16 kHz mono audio into the detector.
    ///
    /// Returns true when the configured HEY_DOTS keyword is detected.
    pub fn push(&mut self, samples: &[f32]) -> bool {
        if samples.is_empty() {
            return false;
        }

        self.stream.accept_waveform(16_000, samples);

        while self.spotter.is_ready(&self.stream) {
            self.spotter.decode(&self.stream);

            if let Some(result) = self.spotter.get_result(&self.stream) {
                if result.keyword.trim_start_matches('@') == "HEY_DOTS" {
                    self.spotter.reset(&self.stream);
                    tracing::info!("Wake word detected");
                    return true;
                }
            }
        }

        false
    }

    /// Clears the streaming keyword state before listening resumes.
    pub fn reset(&mut self) {
        self.spotter.reset(&self.stream);
    }
}

#[cfg(test)]
mod keyword_detector_tests {
    use super::KeywordDetector;

    #[test]
    #[ignore = "requires the local Sherpa wake-word model assets"]
    fn loads_local_keyword_model() {
        let model_dir = std::env::var("DESKMATE_KWS_MODEL_DIR")
            .expect("Set DESKMATE_KWS_MODEL_DIR to the local KWS model directory");

        let detector =
            KeywordDetector::new(model_dir).expect("The local wake-word model should initialize");

        drop(detector);
    }

    #[test]
    #[ignore = "requires the local Sherpa model and /tmp/hey_dots.f32"]
    fn detects_hey_dots_from_audio() {
        let model_dir =
            std::env::var("DESKMATE_KWS_MODEL_DIR").expect("Set DESKMATE_KWS_MODEL_DIR");

        let audio_path =
            std::env::var("DESKMATE_KWS_AUDIO_F32").expect("Set DESKMATE_KWS_AUDIO_F32");

        let bytes = std::fs::read(audio_path).expect("Could not read test audio");

        let samples: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
            .collect();

        assert!(!samples.is_empty(), "Test audio is empty");

        let mut detector =
            KeywordDetector::new(model_dir).expect("Could not initialize keyword detector");

        let mut detected = false;

        // Feed the recording through the actual production push() method.
        for chunk in samples.chunks(320) {
            if detector.push(chunk) {
                detected = true;
                break;
            }
        }

        // Simulate continued microphone input after the spoken phrase.
        // This is future audio, not offline stream finalization.
        let silence = vec![0.0_f32; 320];

        for _ in 0..50 {
            if detected {
                break;
            }

            detected = detector.push(&silence);
        }

        assert!(detected, "Rust push() did not recognize HEY_DOTS");
    }
}

/// Streaming Silero voice-activity detector.
///
/// Keep one instance alive for the lifetime of a microphone stream.
/// Input must be mono f32 PCM resampled to 16 kHz.

pub struct StreamingVad {
    session: silero::Session,
    stream: silero::StreamState,
    segmenter: silero::SpeechSegmenter,
    was_active: bool,
    active_start_sample: Option<u64>,
    total_samples_received: u64,
}

impl StreamingVad {
    pub fn new(model_path: impl AsRef<std::path::Path>) -> Result<Self> {
        let session = silero::Session::from_file(model_path)
            .context("Could not load the Silero VAD ONNX model")?;

        let stream = silero::StreamState::new(silero::SampleRate::Rate16k);

        let options = silero::SpeechOptions::default()
            .with_max_run_duration(std::time::Duration::from_secs(30));

        let segmenter = silero::SpeechSegmenter::new(options);

        Ok(Self {
            session,
            stream,
            segmenter,
            was_active: false,
            active_start_sample: None,
            total_samples_received: 0,
        })
    }

    pub fn push(&mut self, samples: &[f32]) -> Result<Vec<silero::SpeechSegment>> {
        use silero::SpeechSegmenterExt;

        let chunk_start = self.total_samples_received;
        self.total_samples_received += samples.len() as u64;

        let mut segments = Vec::new();

        if let Some(segment) = self
            .segmenter
            .push_samples(&mut self.session, &mut self.stream, samples)
            .context("Silero VAD inference failed")?
        {
            segments.push(segment);
        }

        while let Some(segment) = self
            .segmenter
            .push_samples(&mut self.session, &mut self.stream, &[])
            .context("Could not drain completed speech segments")?
        {
            segments.push(segment);
        }

        let active = self.segmenter.is_active();

        if active && !self.was_active {
            let padding = self.segmenter.options().pad_samples();
            self.active_start_sample = Some(chunk_start.saturating_sub(padding));
        }

        if !active {
            self.active_start_sample = None;
        }

        self.was_active = active;

        Ok(segments)
    }

    pub fn active_range(&self) -> Option<(u64, u64)> {
        self.active_start_sample.map(|start| (start, self.total_samples_received))
    }

    pub fn is_active(&self) -> bool {
        self.segmenter.is_active()
    }

    pub fn finish(&mut self) -> Result<Vec<silero::SpeechSegment>> {
        use silero::SpeechSegmenterExt;

        let mut segments = Vec::new();

        if let Some(segment) = self
            .segmenter
            .finish_stream(&mut self.session, &mut self.stream)
            .context("Could not finish Silero VAD stream")?
        {
            segments.push(segment);
        }

        while let Some(segment) = self
            .segmenter
            .push_samples(&mut self.session, &mut self.stream, &[])
            .context("Could not drain final speech segments")?
        {
            segments.push(segment);
        }

        self.was_active = false;
        self.active_start_sample = None;

        Ok(segments)
    }

    pub fn reset(&mut self) {
        self.stream.reset();
        self.segmenter.reset();

        self.was_active = false;
        self.active_start_sample = None;
        self.total_samples_received = 0;
    }
}

pub struct WhisperRecognizer {
    _context: whisper_rs::WhisperContext,
    state: whisper_rs::WhisperState,
}

impl WhisperRecognizer {
    pub fn new(model_path: impl AsRef<std::path::Path>) -> Result<Self> {
        use whisper_rs::{WhisperContext, WhisperContextParameters};

        let context =
            WhisperContext::new_with_params(model_path, WhisperContextParameters::default())
                .context("Could not load the Whisper model")?;

        let state = context.create_state().context("Could not create Whisper inference state")?;

        Ok(Self { _context: context, state })
    }

    pub fn transcribe(&mut self, samples: &[f32]) -> Result<String> {
        use whisper_rs::{FullParams, SamplingStrategy};

        if samples.is_empty() {
            return Err(anyhow!("Cannot transcribe empty audio"));
        }

        let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });

        params.set_language(Some("en"));
        params.set_n_threads(4);
        params.set_no_context(true);
        params.set_no_timestamps(true);
        params.set_suppress_blank(true);
        params.set_print_special(false);
        params.set_print_progress(false);
        params.set_print_realtime(false);
        params.set_print_timestamps(false);

        self.state.full(params, samples).context("Whisper transcription failed")?;

        let mut transcript = String::new();

        for segment in self.state.as_iter() {
            transcript.push_str(segment.to_str().context("Invalid UTF-8 in transcription")?);
        }

        Ok(transcript.trim().to_owned())
    }
}

/// A transcription update for live speech recognition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TranscriptionUpdate {
    pub text: String,
    pub is_final: bool,
}

/// Connects streaming VAD output to persistent Whisper transcription.
///
/// Input must be mono 16 kHz floating-point PCM.
pub struct LiveTranscriber {
    vad: StreamingVad,
    recognizer: WhisperRecognizer,
    audio: std::collections::VecDeque<f32>,
    audio_start_sample: u64,
    total_samples_received: u64,
    last_partial_sample: Option<u64>,
}

impl LiveTranscriber {
    /// Loads both models and initializes the streaming transcription pipeline.
    pub fn new(
        vad_model_path: impl AsRef<std::path::Path>,
        whisper_model_path: impl AsRef<std::path::Path>,
    ) -> Result<Self> {
        Ok(Self {
            vad: StreamingVad::new(vad_model_path)?,
            recognizer: WhisperRecognizer::new(whisper_model_path)?,
            audio: std::collections::VecDeque::new(),
            audio_start_sample: 0,
            total_samples_received: 0,
            last_partial_sample: None,
        })
    }

    /// Feed audio and receive only finalized transcripts.
    ///
    /// Use push_with_updates() when provisional live text is required.
    pub fn push(&mut self, samples: &[f32]) -> Result<Vec<String>> {
        self.audio.extend(samples.iter().copied());
        self.total_samples_received += samples.len() as u64;
        self.last_partial_sample = None;

        let segments = self.vad.push(samples)?;
        self.transcribe_segments(segments)
    }

    /// Feed audio and receive provisional and finalized transcription updates.
    ///
    /// Whisper reprocesses the growing utterance approximately every 1.5 seconds.
    pub fn push_with_updates(&mut self, samples: &[f32]) -> Result<Vec<TranscriptionUpdate>> {
        const PARTIAL_INTERVAL_SAMPLES: u64 = 16_000 * 3 / 2;

        self.audio.extend(samples.iter().copied());
        self.total_samples_received += samples.len() as u64;

        let segments = self.vad.push(samples)?;
        let finalized = self.transcribe_segments(segments)?;

        let mut updates: Vec<TranscriptionUpdate> = finalized
            .into_iter()
            .map(|text| TranscriptionUpdate { text, is_final: true })
            .collect();

        if let Some((speech_start, speech_end)) = self.vad.active_range() {
            let start = speech_start.max(self.audio_start_sample);
            let end = speech_end.min(self.total_samples_received);

            let last_partial = *self.last_partial_sample.get_or_insert(speech_start);

            if end.saturating_sub(last_partial) >= PARTIAL_INTERVAL_SAMPLES && start < end {
                let start_offset = (start - self.audio_start_sample) as usize;
                let sample_count = (end - start) as usize;

                let utterance: Vec<f32> =
                    self.audio.iter().skip(start_offset).take(sample_count).copied().collect();

                if utterance.len() != sample_count {
                    return Err(anyhow!("Could not extract the complete active speech buffer"));
                }

                let transcript = self.recognizer.transcribe(&utterance)?;

                self.last_partial_sample = Some(end);

                if !transcript.is_empty() {
                    updates.push(TranscriptionUpdate { text: transcript, is_final: false });
                }
            }
        } else {
            self.last_partial_sample = None;
        }

        Ok(updates)
    }

    /// Flush the VAD stream and transcribe any remaining speech.
    pub fn finish(&mut self) -> Result<Vec<String>> {
        let segments = self.vad.finish()?;
        self.transcribe_segments(segments)
    }

    /// Returns whether Silero currently considers speech active.
    pub fn is_speech_active(&self) -> bool {
        self.vad.is_active()
    }

    /// Resets transcription state for a new utterance session.
    pub fn reset(&mut self) {
        self.vad.reset();
        self.audio.clear();
        self.audio_start_sample = 0;
        self.total_samples_received = 0;
        self.last_partial_sample = None;
    }

    fn transcribe_segments(&mut self, segments: Vec<silero::SpeechSegment>) -> Result<Vec<String>> {
        let mut transcripts = Vec::new();
        let mut discard_before = self.audio_start_sample;

        for segment in segments {
            let start = segment.start_sample();
            // VAD frame padding can extend the reported end slightly beyond
            // the actual input. Never extract samples that were not received.
            let end = segment.end_sample().min(self.total_samples_received);

            if start < self.audio_start_sample || start >= end {
                return Err(anyhow!(
                    "VAD segment range {start}..{end} is outside retained audio range {}..{}",
                    self.audio_start_sample,
                    self.total_samples_received
                ));
            }

            let start_offset = (start - self.audio_start_sample) as usize;
            let sample_count = (end - start) as usize;

            let utterance: Vec<f32> =
                self.audio.iter().skip(start_offset).take(sample_count).copied().collect();

            if utterance.len() != sample_count {
                return Err(anyhow!("Could not extract the complete VAD speech segment"));
            }

            let transcript = self.recognizer.transcribe(&utterance)?;

            if !transcript.is_empty() {
                transcripts.push(transcript);
            }

            discard_before = discard_before.max(end);
        }

        if discard_before > self.audio_start_sample {
            let discard_count = (discard_before - self.audio_start_sample) as usize;
            self.audio.drain(..discard_count);
            self.audio_start_sample = discard_before;
        }

        // Retain audio until VAD finalizes its speech segment.
        // A fixed-duration trim here can discard the beginning of a long
        // utterance while Silero is still considering it active.
        //
        // Mono 16 kHz float audio uses approximately 3.84 MB per minute.
        Ok(transcripts)
    }
}

#[cfg(test)]
mod live_transcription_tests {
    use super::{AudioCapture, AudioResampler, LiveTranscriber};
    use std::thread;
    use std::time::{Duration, Instant};

    #[test]
    #[ignore = "Requires microphone access and both local speech models"]
    fn transcribes_live_speech() -> anyhow::Result<()> {
        let vad_path = std::env::var("DESKMATE_VAD_MODEL").expect("Set DESKMATE_VAD_MODEL");
        let whisper_path =
            std::env::var("DESKMATE_WHISPER_MODEL").expect("Set DESKMATE_WHISPER_MODEL");

        println!("Loading speech models...");
        let load_start = Instant::now();

        let mut transcriber = LiveTranscriber::new(vad_path, whisper_path)
            .expect("Could not initialize live transcriber");

        println!("Models loaded in {:.2}s", load_start.elapsed().as_secs_f64());

        let capture = AudioCapture::start().expect("Could not start microphone");
        let mut resampler =
            AudioResampler::new(capture.sample_rate()).expect("Could not initialize resampler");

        println!("Speak naturally for the next 30 seconds.");
        println!("Pause briefly between sentences.");
        println!("========================================");

        let start = Instant::now();

        while start.elapsed() < Duration::from_secs(30) {
            if let Some(chunk) = capture.try_read_chunk()? {
                let samples = resampler.push(&chunk).expect("Resampling failed");

                for update in transcriber.push_with_updates(&samples).expect("Transcription failed")
                {
                    if update.is_final {
                        println!("\n[FINAL] {}", update.text);
                    } else {
                        println!("\r[INTERIM] {}", update.text);
                    }
                }
            } else {
                thread::sleep(Duration::from_millis(5));
            }
        }

        let remaining = resampler.finish().expect("Resampler flush failed");

        for update in
            transcriber.push_with_updates(&remaining).expect("Final audio processing failed")
        {
            println!("[{}] {}", if update.is_final { "FINAL" } else { "INTERIM" }, update.text);
        }

        for transcript in transcriber.finish().expect("VAD flush failed") {
            println!("[TRANSCRIPT] {transcript}");
        }

        println!("========================================");
        println!("Capture and transcription test completed.");
        Ok(())
    }
}
