//! Audio playback through the system's default output device.

use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc::{self, Receiver, Sender},
    },
    thread,
    time::{Duration, Instant},
};

use anyhow::{Context, Result, anyhow, ensure};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

use crate::{pipeline::AudioSink, tts::SpeechAudio};

/// One output stream that stays open for a whole reply, so consecutive chunks
/// play without gaps.
pub struct Player {
    stream: cpal::Stream,
    sender: Sender<Vec<f32>>,
    output_rate: u32,
    queued: usize,
    played: Arc<AtomicUsize>,
    failed: Arc<AtomicBool>,
}

/// How close to the end of the queue `play` returns, leaving time to queue the
/// next chunk before the device runs dry.
const LOOKAHEAD: Duration = Duration::from_millis(120);
/// Time for the device to play what the callback has already handed over.
const DEVICE_TAIL: Duration = Duration::from_millis(80);

impl Player {
    /// Opens the default output device.
    pub fn open() -> Result<Self> {
        let host = cpal::default_host();

        let device =
            host.default_output_device().context("No default audio output device is available")?;

        let supported_config = device
            .default_output_config()
            .context("Could not read the output device configuration")?;

        let sample_format = supported_config.sample_format();
        let base: cpal::StreamConfig = supported_config.into();
        let output_rate = base.sample_rate;
        let channels = base.channels as usize;

        ensure!(output_rate > 0, "Output device reported an invalid sample rate");
        ensure!(channels > 0, "Output device reported zero channels");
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
            "Unsupported audio output sample format: {sample_format:?}"
        );

        let (sender, receiver) = mpsc::channel::<Vec<f32>>();
        let played = Arc::new(AtomicUsize::new(0));
        let failed = Arc::new(AtomicBool::new(false));

        let mut config = base;
        // Give CoreAudio more time to service each output callback.
        config.buffer_size = cpal::BufferSize::Fixed(2048);

        let build =
            |config: cpal::StreamConfig, receiver: Receiver<Vec<f32>>| -> Result<cpal::Stream> {
                let mut queue = Queue { receiver, current: Vec::new(), position: 0 };
                let callback_played = Arc::clone(&played);
                let callback_failed = Arc::clone(&failed);
                let error_failed = Arc::clone(&failed);

                device
                .build_output_stream_raw(
                    config,
                    sample_format,
                    move |data: &mut cpal::Data, _| {
                        macro_rules! render {
                            ($type:ty, $convert:expr) => {
                                data.as_slice_mut::<$type>()
                                    .map(|out| fill(out, &mut queue, channels, $convert))
                            };
                        }
                        let consumed = match sample_format {
                            cpal::SampleFormat::F32 => render!(f32, |v| v),
                            cpal::SampleFormat::F64 => render!(f64, f64::from),
                            cpal::SampleFormat::I16 => {
                                render!(i16, |v| (v.clamp(-1.0, 1.0) * f32::from(i16::MAX)) as i16)
                            }
                            cpal::SampleFormat::U16 => render!(u16, |v| ((v.clamp(-1.0, 1.0) * 0.5
                                + 0.5)
                                * f32::from(u16::MAX))
                                as u16),
                            cpal::SampleFormat::I32 => {
                                render!(i32, |v| (v.clamp(-1.0, 1.0) * i32::MAX as f32) as i32)
                            }
                            cpal::SampleFormat::U32 => render!(u32, |v| ((v.clamp(-1.0, 1.0) * 0.5
                                + 0.5)
                                * u32::MAX as f32)
                                as u32),
                            _ => None,
                        };
                        match consumed {
                            Some(count) => {
                                callback_played.fetch_add(count, Ordering::Release);
                            }
                            None => callback_failed.store(true, Ordering::Release),
                        }
                    },
                    move |error| {
                        // Overloads and device rerouting leave the stream
                        // running; only other errors end the reply.
                        if matches!(
                            error.kind(),
                            cpal::ErrorKind::Xrun | cpal::ErrorKind::DeviceChanged
                        ) {
                            tracing::warn!(target: "dm::audio", "Output stream notice: {error}");
                        } else {
                            tracing::error!(target: "dm::audio", "Output stream error: {error}");
                            error_failed.store(true, Ordering::Release);
                        }
                    },
                    None,
                )
                .context("Could not create the audio output stream")
            };

        let (stream, sender) = if let Ok(stream) = build(config, receiver) {
            (stream, sender)
        } else {
            // Some devices reject a fixed buffer size.
            let (sender, receiver) = mpsc::channel();
            config.buffer_size = cpal::BufferSize::Default;
            (build(config, receiver)?, sender)
        };

        stream.play().context("Could not start audio playback")?;

        tracing::debug!(target: "dm::audio", output_rate, channels, "Output stream opened");

        Ok(Self { stream, sender, output_rate, queued: 0, played, failed })
    }

    fn enqueue(&mut self, audio: &SpeechAudio) -> Result<()> {
        ensure!(!audio.samples.is_empty(), "Cannot play empty audio");
        ensure!(audio.sample_rate > 0, "Invalid input sample rate");

        let samples = resample_linear(&audio.samples, audio.sample_rate, self.output_rate);
        self.queued += samples.len();
        self.sender.send(samples).map_err(|_| anyhow!("The audio output stream closed"))
    }

    /// Waits until no more than `remaining` samples are left to play.
    fn wait(&self, remaining: usize, cancel: &AtomicBool) -> Result<()> {
        let left = self.queued.saturating_sub(self.played.load(Ordering::Acquire));
        let timeout = Duration::from_secs_f64(left as f64 / f64::from(self.output_rate))
            + Duration::from_secs(5);
        let start = Instant::now();

        while self.queued.saturating_sub(self.played.load(Ordering::Acquire)) > remaining {
            if cancel.load(Ordering::Acquire) {
                return Ok(());
            }
            ensure!(!self.failed.load(Ordering::Acquire), "The audio output device failed");
            ensure!(start.elapsed() < timeout, "Audio playback timed out");
            thread::sleep(Duration::from_millis(10));
        }

        Ok(())
    }
}

impl AudioSink for Player {
    fn play(&mut self, audio: &SpeechAudio, cancel: &AtomicBool) -> Result<()> {
        self.enqueue(audio)?;
        let lookahead = LOOKAHEAD.as_millis() as usize * self.output_rate as usize / 1000;
        self.wait(lookahead, cancel)
    }

    fn drain(&mut self, cancel: &AtomicBool) -> Result<()> {
        self.wait(0, cancel)?;
        if !cancel.load(Ordering::Acquire) {
            thread::sleep(DEVICE_TAIL);
        }
        Ok(())
    }
}

impl Drop for Player {
    fn drop(&mut self) {
        // Silence immediately on cancellation.
        let _ = self.stream.pause();
    }
}

/// Plays synthesized mono audio through the default output device.
pub struct AudioPlayback;

impl AudioPlayback {
    /// Plays one clip and blocks until it has finished.
    pub fn play(audio: &SpeechAudio) -> Result<()> {
        let never = AtomicBool::new(false);
        let mut player = Player::open()?;
        player.enqueue(audio)?;
        player.drain(&never)
    }
}

/// Audio waiting for the device, owned by the output callback.
struct Queue {
    receiver: Receiver<Vec<f32>>,
    current: Vec<f32>,
    position: usize,
}

impl Queue {
    fn next(&mut self) -> Option<f32> {
        while self.position >= self.current.len() {
            self.current = self.receiver.try_recv().ok()?;
            self.position = 0;
        }
        let sample = self.current[self.position];
        self.position += 1;
        Some(sample)
    }
}

/// Writes queued mono audio to every channel, padding with silence, and returns
/// how many source samples were consumed.
fn fill<T: Copy>(
    output: &mut [T],
    queue: &mut Queue,
    channels: usize,
    convert: impl Fn(f32) -> T,
) -> usize {
    let mut consumed = 0;

    for frame in output.chunks_mut(channels) {
        let next = queue.next();
        consumed += usize::from(next.is_some());
        frame.fill(convert(next.unwrap_or(0.0)));
    }

    consumed
}

/// Linear interpolation for converting between device sample rates.
fn resample_linear(samples: &[f32], input_rate: u32, output_rate: u32) -> Vec<f32> {
    if input_rate == output_rate {
        return samples.to_vec();
    }

    let output_length =
        (samples.len() as u64 * u64::from(output_rate)).div_ceil(u64::from(input_rate)) as usize;

    let ratio = f64::from(input_rate) / f64::from(output_rate);

    (0..output_length)
        .map(|index| {
            let source_position = index as f64 * ratio;
            let left = (source_position.floor() as usize).min(samples.len() - 1);
            let right = (left + 1).min(samples.len() - 1);
            let fraction = (source_position - left as f64) as f32;

            samples[left] * (1.0 - fraction) + samples[right] * fraction
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_audio_when_sample_rates_match() {
        let input = vec![0.1, 0.2, 0.3];

        assert_eq!(resample_linear(&input, 22_050, 22_050), input);
    }

    #[test]
    fn converts_22050hz_to_48000hz() {
        let input = vec![0.5; 22_050];
        let output = resample_linear(&input, 22_050, 48_000);

        assert_eq!(output.len(), 48_000);
        assert!(output.iter().all(|sample| (*sample - 0.5).abs() < 0.0001));
    }

    #[test]
    fn converts_48000hz_to_22050hz() {
        let input = vec![0.25; 48_000];
        let output = resample_linear(&input, 48_000, 22_050);

        assert_eq!(output.len(), 22_050);
        assert!(output.iter().all(|sample| (*sample - 0.25).abs() < 0.0001));
    }

    #[test]
    fn duplicates_mono_audio_across_channels_and_crosses_chunks() {
        let (sender, receiver) = mpsc::channel();
        sender.send(vec![0.5]).unwrap();
        sender.send(vec![-0.5]).unwrap();
        let mut queue = Queue { receiver, current: Vec::new(), position: 0 };
        let mut output = [1.0f32; 6];

        let consumed = fill(&mut output, &mut queue, 2, |v| v);

        assert_eq!(output, [0.5, 0.5, -0.5, -0.5, 0.0, 0.0]);
        assert_eq!(consumed, 2);
    }
}

#[cfg(test)]
mod hardware_tests {
    use super::*;
    use crate::tts::SpeechSynthesizer;

    #[test]
    #[ignore = "Requires local Piper model and an available audio output device"]
    fn speaks_through_default_output_device() {
        let model_dir = std::env::var("DESKMATE_TTS_MODEL").expect("Set DESKMATE_TTS_MODEL");

        let synthesizer = SpeechSynthesizer::new(model_dir).expect("Could not load Piper model");

        let audio = synthesizer
            .synthesize("Hello! I am Dots. My voice is now working directly through your speakers.")
            .expect("Speech synthesis failed");

        println!(
            "Playing {:.2} seconds of audio at {} Hz",
            audio.samples.len() as f64 / audio.sample_rate as f64,
            audio.sample_rate
        );

        AudioPlayback::play(&audio).expect("Audio playback failed");
    }
}
