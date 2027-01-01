//! Streaming conversion of microphone audio to 16 kHz mono PCM.

use anyhow::{Context, Result, anyhow};
use rubato::{
    Resampler, SincFixedIn, SincInterpolationParameters, SincInterpolationType, WindowFunction,
};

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
        if input_sample_rate < 16_000 || !input_sample_rate.is_multiple_of(100) {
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
            16_000.0 / f64::from(input_sample_rate),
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
            / f64::from(self.input_sample_rate))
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
