//! Microphone capture through the system's default input device.

use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
    mpsc::{self, Receiver, TryRecvError, TrySendError},
};

use anyhow::{Context, Result, anyhow, ensure};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

/// Captured microphone audio.
///
/// Samples are mono f32 values. The sample rate is the microphone's
/// native sample rate; resampling is handled by the processing layer.
pub struct AudioCapture {
    _stream: cpal::Stream,
    receiver: Receiver<Vec<f32>>,
    sample_rate: u32,
    last_chunk_ms: Arc<AtomicU64>,
    dropped_chunks: Arc<AtomicU64>,
    started_at: std::time::Instant,
}

/// Queue depth between the audio callback and the consumer.
///
/// 1024-frame buffers at 48 kHz are ~21 ms each, so this absorbs about
/// eleven seconds of consumer stall (under 2.5 MB) before audio is lost.
const CAPTURE_QUEUE_CHUNKS: usize = 512;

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

        // Bounded, so a stalled consumer cannot grow memory without limit.
        let (sender, receiver) = mpsc::sync_channel::<Vec<f32>>(CAPTURE_QUEUE_CHUNKS);

        // The callback never waits for the consumer.
        let last_chunk_ms = Arc::new(AtomicU64::new(0));
        let callback_last_chunk_ms = Arc::clone(&last_chunk_ms);
        let dropped_chunks = Arc::new(AtomicU64::new(0));
        let callback_dropped = Arc::clone(&dropped_chunks);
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
                            .map(|samples| downmix(samples, channels, |v| f32::from(v) / 32768.0)),

                        cpal::SampleFormat::U16 => data.as_slice::<u16>().map(|samples| {
                            downmix(samples, channels, |v| (f32::from(v) - 32768.0) / 32768.0)
                        }),

                        cpal::SampleFormat::I32 => data
                            .as_slice::<i32>()
                            .map(|samples| downmix(samples, channels, |v| v as f32 / 2147483648.0)),

                        cpal::SampleFormat::U32 => data.as_slice::<u32>().map(|samples| {
                            downmix(samples, channels, |v| {
                                (f64::from(v) - 2147483648.0) as f32 / 2147483648.0
                            })
                        }),

                        _ => None,
                    };

                    if let Some(samples) = mono
                        && !samples.is_empty() {
                            callback_last_chunk_ms.store(
                                callback_started_at.elapsed().as_millis() as u64,
                                Ordering::Release,
                            );

                            // Never block the real-time callback. Losses are
                            // counted and reported by the consumer.
                            if let Err(TrySendError::Full(_)) = sender.try_send(samples) {
                                callback_dropped.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                },
                move |error| {
                    // CoreAudio can report transient buffer errors while
                    // keeping the input stream alive. The watchdog below
                    // detects an actually stalled stream.
                    tracing::warn!(target: "dm::audio", "Recoverable microphone stream error: {error}");
                },
                None,
            )
            .context("Could not create the microphone input stream")?;

        stream.play().context("Could not start the microphone input stream")?;

        tracing::info!(
            target: "dm::audio",
            device = %device_name,
            sample_rate,
            channels,
            ?sample_format,
            buffer_size = ?config.buffer_size,
            "Microphone capture started"
        );

        Ok(Self {
            _stream: stream,
            receiver,
            sample_rate,
            last_chunk_ms,
            dropped_chunks,
            started_at,
        })
    }

    /// Returns the microphone's native sample rate.
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Returns how many chunks were lost since the previous call.
    pub fn take_dropped_chunks(&self) -> u64 {
        self.dropped_chunks.swap(0, Ordering::Relaxed)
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

#[cfg(test)]
mod hardware_tests {
    use super::AudioCapture;
    use crate::{AudioResampler, StreamingVad, VoiceActivity};
    use std::thread;
    use std::time::{Duration, Instant};

    #[test]
    #[ignore = "Requires microphone access"]
    fn test_live_speech_detection() -> anyhow::Result<()> {
        let model_path = std::env::var("DESKMATE_VAD_MODEL")
            .expect("Set DESKMATE_VAD_MODEL to the Silero ONNX model path");

        let capture = AudioCapture::start()?;
        let mut resampler = AudioResampler::new(capture.sample_rate())?;
        let mut vad = StreamingVad::new(model_path)?;

        println!("Microphone: {} Hz", capture.sample_rate());
        println!("Speak naturally for 15 seconds, pausing between sentences.");

        let start = Instant::now();
        let mut total_samples = 0usize;
        let mut segments = Vec::new();

        while start.elapsed() < Duration::from_secs(15) {
            if let Some(input) = capture.try_read_chunk()? {
                total_samples += input.len();
                segments.extend(vad.push(&resampler.push(&input)?)?);
            } else {
                thread::sleep(Duration::from_millis(5));
            }
        }

        segments.extend(vad.push(&resampler.finish()?)?);
        segments.extend(vad.finish()?);

        for segment in &segments {
            println!("speech {}..{} samples", segment.start, segment.end);
        }

        assert!(total_samples > 0, "No microphone samples captured");
        Ok(())
    }
}
