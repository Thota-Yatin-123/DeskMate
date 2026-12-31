//! Audio playback through the system's default output device.

use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

use anyhow::{Context, Result, anyhow, ensure};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

use crate::tts::SpeechAudio;

/// Plays synthesized mono audio through the default output device.
pub struct AudioPlayback;

impl AudioPlayback {
    /// Plays audio and blocks until playback completes.
    ///
    /// Call this from a worker thread, not the Tauri UI thread.
    pub fn play(audio: &SpeechAudio) -> Result<()> {
        ensure!(!audio.samples.is_empty(), "Cannot play empty audio");
        ensure!(audio.sample_rate > 0, "Invalid input sample rate");

        let host = cpal::default_host();

        let device =
            host.default_output_device().context("No default audio output device is available")?;

        let supported_config = device
            .default_output_config()
            .context("Could not read the output device configuration")?;

        let sample_format = supported_config.sample_format();
        let mut config: cpal::StreamConfig = supported_config.into();

        // Give CoreAudio more time to service each output callback.
        config.buffer_size = cpal::BufferSize::Fixed(2048);
        let buffer_size = config.buffer_size;

        let output_rate = config.sample_rate;

        ensure!(output_rate > 0, "Output device reported an invalid sample rate");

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

        let channels = config.channels as usize;

        ensure!(channels > 0, "Output device reported zero channels");

        let samples = resample_linear(&audio.samples, audio.sample_rate, output_rate);

        ensure!(!samples.is_empty(), "Resampling produced no audio");

        // Allow the expected audio duration plus five seconds for device
        // scheduling and callback delays.
        let playback_timeout = Duration::from_secs_f64(samples.len() as f64 / output_rate as f64)
            + Duration::from_secs(5);

        let cursor = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let finished = Arc::new(AtomicBool::new(false));
        let failed = Arc::new(AtomicUsize::new(0));

        let callback_cursor = Arc::clone(&cursor);
        let callback_finished = Arc::clone(&finished);
        let callback_samples = samples;

        let error_flag = Arc::clone(&failed);
        let stream_error_flag = Arc::clone(&failed);
        let stream_error_finished = Arc::clone(&finished);

        let stream = device
            .build_output_stream_raw(
                config,
                sample_format,
                move |data: &mut cpal::Data, _| {
                    let position = callback_cursor.load(Ordering::Relaxed);

                    let next = match sample_format {
                        cpal::SampleFormat::F32 => data.as_slice_mut::<f32>().map(|output| {
                            fill(output, &callback_samples, channels, position, |v| v)
                        }),

                        cpal::SampleFormat::F64 => data.as_slice_mut::<f64>().map(|output| {
                            fill(output, &callback_samples, channels, position, |v| v as f64)
                        }),

                        cpal::SampleFormat::I16 => data.as_slice_mut::<i16>().map(|output| {
                            fill(output, &callback_samples, channels, position, |v| {
                                (v.clamp(-1.0, 1.0) * i16::MAX as f32) as i16
                            })
                        }),

                        cpal::SampleFormat::U16 => data.as_slice_mut::<u16>().map(|output| {
                            fill(output, &callback_samples, channels, position, |v| {
                                ((v.clamp(-1.0, 1.0) * 0.5 + 0.5) * u16::MAX as f32) as u16
                            })
                        }),

                        cpal::SampleFormat::I32 => data.as_slice_mut::<i32>().map(|output| {
                            fill(output, &callback_samples, channels, position, |v| {
                                (v.clamp(-1.0, 1.0) * i32::MAX as f32) as i32
                            })
                        }),

                        cpal::SampleFormat::U32 => data.as_slice_mut::<u32>().map(|output| {
                            fill(output, &callback_samples, channels, position, |v| {
                                ((v.clamp(-1.0, 1.0) * 0.5 + 0.5) * u32::MAX as f32) as u32
                            })
                        }),

                        _ => None,
                    };

                    match next {
                        Some(next_position) => {
                            callback_cursor.store(next_position, Ordering::Relaxed);

                            if next_position >= callback_samples.len() {
                                callback_finished.store(true, Ordering::Release);
                            }
                        }
                        None => {
                            error_flag.store(1, Ordering::Release);
                            callback_finished.store(true, Ordering::Release);
                        }
                    }
                },
                move |error| {
                    tracing::error!("Audio playback stream error: {error}");
                    stream_error_flag.store(2, Ordering::Release);
                    stream_error_finished.store(true, Ordering::Release);
                },
                None,
            )
            .context("Could not create audio output stream")?;

        stream.play().context("Could not start audio playback")?;

        tracing::info!(
            output_rate,
            channels,
            ?sample_format,
            ?buffer_size,
            "Audio playback started"
        );

        let playback_start = Instant::now();

        while !finished.load(Ordering::Acquire) {
            let failure = failed.load(Ordering::Acquire);

            if failure != 0 {
                return Err(anyhow!("Audio playback failed (diagnostic code {failure})"));
            }

            if playback_start.elapsed() >= playback_timeout {
                return Err(anyhow!(
                    "Audio playback timed out after {:.1} seconds",
                    playback_timeout.as_secs_f64()
                ));
            }

            thread::sleep(Duration::from_millis(10));
        }

        if failed.load(Ordering::Acquire) != 0 {
            return Err(anyhow!(
                "Audio playback failed (diagnostic code {})",
                failed.load(Ordering::Acquire)
            ));
        }

        // The callback has filled the final device buffer. Keep the stream
        // alive briefly so CoreAudio can actually play that buffered audio.
        thread::sleep(Duration::from_millis(60));

        drop(stream);

        tracing::info!("Audio playback completed");

        Ok(())
    }
}

fn fill<T: Copy>(
    output: &mut [T],
    samples: &[f32],
    channels: usize,
    position: usize,
    convert: impl Fn(f32) -> T,
) -> usize {
    let mut cursor = position;

    for frame in output.chunks_mut(channels) {
        let sample = samples.get(cursor).copied().unwrap_or(0.0);
        let converted = convert(sample);

        for channel in frame {
            *channel = converted;
        }

        if cursor < samples.len() {
            cursor += 1;
        }
    }

    cursor
}

/// Linear interpolation for converting between device sample rates.
fn resample_linear(samples: &[f32], input_rate: u32, output_rate: u32) -> Vec<f32> {
    if input_rate == output_rate {
        return samples.to_vec();
    }

    let output_length =
        (samples.len() as u64 * output_rate as u64).div_ceil(input_rate as u64) as usize;

    let ratio = input_rate as f64 / output_rate as f64;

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
    fn duplicates_mono_audio_across_stereo_channels() {
        let samples = [0.5, -0.5];
        let mut output = [0.0f32; 4];

        let next = fill(&mut output, &samples, 2, 0, |v| v);

        assert_eq!(output, [0.5, 0.5, -0.5, -0.5]);
        assert_eq!(next, 2);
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
