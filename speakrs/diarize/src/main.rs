//! Diarizes a 16 kHz mono PCM16 WAV with speakrs and prints RTTM (and optional embeddings) to stdout.

use std::collections::BTreeSet;
use std::error::Error;
use std::fs;
use std::path::Path;
use std::process::ExitCode;

use speakrs::{DiarizationResult, ExecutionMode, OwnedDiarizationPipeline};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    let (mode, models_dir, wav, embeddings) = match args.as_slice() {
        [_, mode, models_dir, wav] => (mode, models_dir, wav, false),
        [_, mode, models_dir, wav, flag] if flag == "--embeddings" => (mode, models_dir, wav, true),
        _ => {
            eprintln!("usage: speakrs-diarize <cpu|cuda> <models-dir> <audio.wav> [--embeddings]");
            return ExitCode::from(2);
        }
    };
    match run(mode, Path::new(models_dir), Path::new(wav), embeddings) {
        Ok(rttm) => {
            print!("{rttm}");
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("speakrs-diarize: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run(mode: &str, models_dir: &Path, wav: &Path, embeddings: bool) -> Result<String> {
    let mode = match mode {
        "cpu" => ExecutionMode::Cpu,
        "cuda" => ExecutionMode::Cuda,
        other => return Err(format!("unknown mode {other:?}").into()),
    };
    let audio = read_pcm16_mono_16k(wav)?;
    let mut pipeline = OwnedDiarizationPipeline::from_dir(models_dir, mode)?;
    let result = pipeline.run(&audio)?;
    let mut rttm = result.rttm("audio");
    if embeddings {
        rttm.push_str(&embedding_lines(&result));
    }
    // Tearing down the CUDA sessions segfaults with the sm_52 ONNX Runtime 1.20 build, and the
    // process exits right after printing, so leave cleanup to the OS.
    std::mem::forget(pipeline);
    Ok(rttm)
}

fn embedding_lines(result: &DiarizationResult) -> String {
    let mut output = String::new();
    let (chunks, local_speakers, width) = result.embeddings.dim();
    let (hc_chunks, hc_speakers) = result.hard_clusters.dim();
    let chunks = chunks.min(hc_chunks);
    let local_speakers = local_speakers.min(hc_speakers);
    if width == 0 {
        return output;
    }

    let labels: BTreeSet<&str> = result
        .segments
        .iter()
        .map(|segment| segment.speaker.as_str())
        .collect();
    for label in labels {
        let Some(cluster) = label
            .strip_prefix("SPEAKER_")
            .and_then(|id| id.parse::<i32>().ok())
        else {
            continue;
        };
        let mut sum = vec![0.0_f64; width];
        let mut count = 0_usize;
        for chunk in 0..chunks {
            for local_speaker in 0..local_speakers {
                if result.hard_clusters[[chunk, local_speaker]] != cluster {
                    continue;
                }
                let mut finite = true;
                for dim in 0..width {
                    if !result.embeddings[[chunk, local_speaker, dim]].is_finite() {
                        finite = false;
                        break;
                    }
                }
                if finite {
                    for (dim, total) in sum.iter_mut().enumerate() {
                        *total += f64::from(result.embeddings[[chunk, local_speaker, dim]]);
                    }
                    count += 1;
                }
            }
        }
        if count > 0 {
            let mut mean = Vec::with_capacity(width);
            let mut all_finite = true;
            for total in sum {
                let value = total / count as f64;
                if !value.is_finite() {
                    all_finite = false;
                    break;
                }
                mean.push(value);
            }
            if all_finite && mean.iter().any(|&value| value != 0.0) {
                output.push_str(&format!("EMBEDDING {label}"));
                for value in mean {
                    output.push_str(&format!(" {value}"));
                }
                output.push('\n');
            }
        }
    }
    output
}

fn read_pcm16_mono_16k(path: &Path) -> Result<Vec<f32>> {
    let data = fs::read(path)?;
    if data.len() < 12 || &data[0..4] != b"RIFF" || &data[8..12] != b"WAVE" {
        return Err("not a RIFF/WAVE file".into());
    }

    let mut format_ok = false;
    let mut pos = 12usize;
    while pos + 8 <= data.len() {
        let id = &data[pos..pos + 4];
        let size = u32::from_le_bytes(data[pos + 4..pos + 8].try_into()?) as usize;
        let body = data
            .get(pos + 8..pos + 8 + size)
            .ok_or("truncated WAV chunk")?;
        match id {
            b"fmt " => {
                if body.len() < 16 {
                    return Err("truncated WAV fmt chunk".into());
                }
                let format = u16::from_le_bytes(body[0..2].try_into()?);
                let channels = u16::from_le_bytes(body[2..4].try_into()?);
                let rate = u32::from_le_bytes(body[4..8].try_into()?);
                let bits = u16::from_le_bytes(body[14..16].try_into()?);
                if format != 1 || channels != 1 || rate != 16_000 || bits != 16 {
                    return Err(format!(
                        "expected 16 kHz mono PCM16, got format={format} channels={channels} rate={rate} bits={bits}"
                    )
                    .into());
                }
                format_ok = true;
            }
            b"data" if format_ok => {
                return Ok(body
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&b| i16::from_le_bytes(b) as f32 / 32768.0)
                    .collect());
            }
            _ => {}
        }
        // RIFF chunks are word-aligned.
        pos += 8 + size + (size & 1);
    }
    Err("no fmt/data chunk found in WAV".into())
}
