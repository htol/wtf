//! GigaAM v4 e2e RNN-T: the second ASR engine next to whisper (see DESIGN.md,
//! "Engines"). Russian and English, mixed freely within a phrase, CPU only,
//! via ONNX Runtime.
//!
//! `ort` sessions per engine instance:
//! - log-mel preprocessor graph, vendored from onnx-asr (MIT) and run as-is —
//!   zero parity risk with the reference Python toolchain;
//! - the acoustic model: encoder, prediction network ("decoder") and joint
//!   network, downloaded by `models::download_gigaam_model`;
//! - Silero VAD (`vad`), used to split long recordings into speech islands.
//!
//! Decoding is RNN-T greedy: per 40 ms encoder frame, take the joint's
//! argmax; a token is fed back through the prediction network and the same
//! frame is asked again, blank moves on to the next frame.

use std::path::Path;

use ort::session::Session;
use ort::value::Tensor;

/// Torchaudio-style log-mel graph: `waveforms [B, L]` f32 @16 kHz +
/// `waveforms_lens [B]` i64 -> `features [B, 64, T]` + `features_lens [B]`.
/// Extracted from the onnx-asr wheel (MIT), revision pinned by the file
/// itself; see DESIGN.md "Engines".
const MEL_GRAPH: &[u8] = include_bytes!("../assets/gigaam_mel.onnx");

/// Recordings shorter than this are transcribed whole, without VAD.
const VAD_MIN_DURATION_SECS: f32 = 30.0;

/// Longest single piece handed to the model: the fragment length GigaAM's
/// own long-form pipeline uses.
const MAX_SEGMENT_SECS: f32 = 30.0;

/// Mel bands the encoder takes.
const MEL_BANDS: usize = 64;

/// Encoder output channels per frame.
const ENCODER_SIZE: usize = 768;

/// Hidden size of the prediction network (one LSTM layer).
const DECODER_SIZE: usize = 320;

/// Tokens one encoder frame may emit before decoding moves on regardless.
const MAX_TOKENS_PER_FRAME: usize = 10;

/// The blank token: closes the vocab file.
const BLANK: &str = "<blk>";

/// Sentence-piece space marker (U+2581).
const SPACE_TOKEN: char = '▁';

pub struct GigaAm {
	/// All sessions take `&mut self` to run; the engine sits behind the
	/// pipeline's mutex anyway.
	mel: Session,
	encoder: Session,
	decoder: Session,
	joint: Session,
	vad: crate::vad::Vad,
	/// Token per id, `▁` already replaced with a space (as onnx-asr does);
	/// the last entry is blank.
	vocab: Vec<String>,
}

impl GigaAm {
	/// `model_dir`: the directory holding one catalog entry's files (see
	/// `models::GIGAAM_CHOICES`).
	pub fn new(model_dir: &Path) -> Result<Self, String> {
		let files = crate::models::gigaam_files(model_dir)
			.ok_or_else(|| format!("{} is not a GigaAM model dir", model_dir.display()))?;
		let builder = || {
			Session::builder().map_err(|e| format!("cannot create session builder: {e}"))
		};
		let load = |path: &Path| {
			builder()?
				.commit_from_file(path)
				.map_err(|e| format!("failed to load model {}: {e}", path.display()))
		};
		let mel = builder()?
			.commit_from_memory(MEL_GRAPH)
			.map_err(|e| format!("cannot load mel preprocessor: {e}"))?;
		Ok(Self {
			mel,
			encoder: load(&files.encoder)?,
			decoder: load(&files.decoder)?,
			joint: load(&files.joint)?,
			vad: crate::vad::Vad::new()?,
			vocab: load_vocab(&files.vocab)?,
		})
	}

	/// `samples`: 16 kHz mono f32. Returns the transcript and its language
	/// code (see `language_of`).
	pub fn transcribe(&mut self, samples: &[f32]) -> Result<(String, String), String> {
		let mut parts: Vec<String> = Vec::new();
		if !samples.is_empty() {
			let segments =
				self.vad.speech_segments(samples, VAD_MIN_DURATION_SECS, MAX_SEGMENT_SECS);
			for range in segments {
				let text = self.transcribe_segment(&samples[range])?;
				if !text.is_empty() {
					parts.push(text);
				}
			}
		}
		let text = parts.join(" ");
		let language = language_of(&text).to_string();
		Ok((text, language))
	}

	/// One piece through preprocessor -> encoder -> RNN-T greedy decode.
	fn transcribe_segment(&mut self, samples: &[f32]) -> Result<String, String> {
		let len = samples.len();
		let mel_out = self
			.mel
			.run(ort::inputs![
				"waveforms" => tensor(vec![1, len], samples.to_vec())?,
				"waveforms_lens" => tensor(vec![1], vec![len as i64])?
			])
			.map_err(|e| format!("preprocessor failed: {e}"))?;
		let (_, features) =
			mel_out["features"].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
		let (_, features_lens) =
			mel_out["features_lens"].try_extract_tensor::<i64>().map_err(|e| e.to_string())?;
		// Batch is always 1. The mel layout is [bands, frames], so only the
		// graph's full frame count slices it correctly.
		let t = features.len() / MEL_BANDS;
		let encoder_out = self
			.encoder
			.run(ort::inputs![
				"audio_signal" => tensor(vec![1, MEL_BANDS, t], features.to_vec())?,
				"length" => tensor(vec![1], vec![features_lens[0]])?
			])
			.map_err(|e| format!("encoder failed: {e}"))?;
		// Layout [1, channels, frames].
		let (_, encoded) =
			encoder_out["encoded"].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
		let (_, encoded_len) =
			encoder_out["encoded_len"].try_extract_tensor::<i32>().map_err(|e| e.to_string())?;
		let stride = encoded.len() / ENCODER_SIZE;
		let frames = (encoded_len[0] as usize).min(stride);

		let blank = self.vocab.len() - 1;
		let (decoder, joint) = (&mut self.decoder, &mut self.joint);
		// The prediction network starts from blank and a zero state, and runs
		// again only after an emitted token.
		let mut state = (vec![0.0f32; DECODER_SIZE], vec![0.0f32; DECODER_SIZE]);
		let mut prediction: Vec<f32> = Vec::new();
		let mut predicted_for: Option<usize> = None;
		let tokens = decode_rnnt(frames, blank, |frame, tokens| {
			if predicted_for != Some(tokens.len()) {
				let previous = tokens.last().copied().unwrap_or(blank) as i64;
				let out = decoder
					.run(ort::inputs![
						"x" => tensor(vec![1, 1], vec![previous])?,
						"h.1" => tensor(vec![1, 1, DECODER_SIZE], std::mem::take(&mut state.0))?,
						"c.1" => tensor(vec![1, 1, DECODER_SIZE], std::mem::take(&mut state.1))?
					])
					.map_err(|e| format!("decoder failed: {e}"))?;
				let read = |name: &str| {
					out[name]
						.try_extract_tensor::<f32>()
						.map(|(_, data)| data.to_vec())
						.map_err(|e| e.to_string())
				};
				prediction = read("dec")?;
				state = (read("h")?, read("c")?);
				predicted_for = Some(tokens.len());
			}
			let column = (0..ENCODER_SIZE).map(|c| encoded[c * stride + frame]).collect();
			let out = joint
				.run(ort::inputs![
					"enc" => tensor(vec![1, ENCODER_SIZE, 1], column)?,
					"dec" => tensor(vec![1, DECODER_SIZE, 1], prediction.clone())?
				])
				.map_err(|e| format!("joint failed: {e}"))?;
			let (_, logits) =
				out["joint"].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
			Ok(argmax(logits))
		})?;
		let text: String =
			tokens.iter().filter_map(|&id| self.vocab.get(id)).map(String::as_str).collect();
		Ok(text.trim().to_string())
	}
}

/// An owned input tensor.
fn tensor<T>(shape: Vec<usize>, data: Vec<T>) -> Result<Tensor<T>, String>
where
	T: ort::value::PrimitiveTensorElementType + std::fmt::Debug + Clone + 'static,
{
	Tensor::from_array((shape, data)).map_err(|e| e.to_string())
}

/// Parses the vocab file: one `token id` pair per line, ids consecutive from
/// 0, blank last. `▁` becomes a space.
fn load_vocab(path: &Path) -> Result<Vec<String>, String> {
	let text =
		std::fs::read_to_string(path).map_err(|e| format!("cannot read vocab {}: {e}", path.display()))?;
	parse_vocab(&text)
}

fn parse_vocab(text: &str) -> Result<Vec<String>, String> {
	let mut vocab: Vec<String> = Vec::new();
	for line in text.lines() {
		let (token, id) =
			line.rsplit_once(' ').ok_or_else(|| format!("bad vocab line {line:?}"))?;
		if id.parse() != Ok(vocab.len()) {
			return Err(format!("vocab line {line:?}: expected id {}", vocab.len()));
		}
		vocab.push(token.replace(SPACE_TOKEN, " "));
	}
	if vocab.last().map(String::as_str) != Some(BLANK) {
		return Err(format!("vocab does not end with {BLANK}"));
	}
	Ok(vocab)
}

/// RNN-T greedy decode. `best(frame, tokens)` is the most probable next
/// token at an encoder frame after the tokens emitted so far. Blank, or
/// `MAX_TOKENS_PER_FRAME` tokens in a row, moves on to the next frame.
fn decode_rnnt(
	frames: usize,
	blank: usize,
	mut best: impl FnMut(usize, &[usize]) -> Result<usize, String>,
) -> Result<Vec<usize>, String> {
	let mut tokens = Vec::new();
	for frame in 0..frames {
		for _ in 0..MAX_TOKENS_PER_FRAME {
			let token = best(frame, &tokens)?;
			if token == blank {
				break;
			}
			tokens.push(token);
		}
	}
	Ok(tokens)
}

fn argmax(values: &[f32]) -> usize {
	let mut best = 0;
	for (i, value) in values.iter().enumerate() {
		if *value > values[best] {
			best = i;
		}
	}
	best
}

/// The model reports no language. It knows two, so the script tells them
/// apart: any Cyrillic makes it Russian (with English terms), Latin alone
/// English; "auto" without letters.
fn language_of(text: &str) -> &'static str {
	if text.chars().any(|c| matches!(c, 'а'..='я' | 'А'..='Я' | 'ё' | 'Ё')) {
		"ru"
	} else if text.chars().any(|c| c.is_ascii_alphabetic()) {
		"en"
	} else {
		"auto"
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	/// Runs the decoder over scripted answers, one list per frame.
	fn decode(script: &[&[usize]]) -> Vec<usize> {
		let mut answers: Vec<_> = script.iter().map(|frame| frame.iter()).collect();
		decode_rnnt(script.len(), 9, |frame, _| Ok(*answers[frame].next().expect("asked too often")))
			.unwrap()
	}

	#[test]
	fn blank_moves_on_and_a_frame_may_emit_several_tokens() {
		assert_eq!(decode(&[&[9], &[1, 2, 9], &[9], &[2, 9]]), vec![1, 2, 2]);
	}

	#[test]
	fn a_frame_that_never_yields_blank_is_capped() {
		let tokens = decode_rnnt(2, 9, |_, _| Ok(1)).unwrap();
		assert_eq!(tokens.len(), 2 * MAX_TOKENS_PER_FRAME);
	}

	#[test]
	fn decoding_sees_the_tokens_emitted_so_far() {
		let mut seen = Vec::new();
		let mut answers = [1usize, 9, 2, 9].into_iter();
		decode_rnnt(2, 9, |frame, tokens| {
			seen.push((frame, tokens.to_vec()));
			Ok(answers.next().unwrap())
		})
		.unwrap();
		assert_eq!(seen, vec![(0, vec![]), (0, vec![1]), (1, vec![1]), (1, vec![1, 2])]);
	}

	#[test]
	fn vocab_maps_space_tokens_and_requires_a_final_blank() {
		assert_eq!(parse_vocab("<unk> 0\n▁t 1\n<blk> 2\n").unwrap(), vec!["<unk>", " t", BLANK]);
		assert!(parse_vocab("<unk> 0\n▁t 1\n").is_err());
		assert!(parse_vocab("<unk> 0\n<blk> 2\n").is_err());
	}

	#[test]
	fn language_follows_the_script() {
		assert_eq!(language_of("Pipeline в GitLab CI упал."), "ru");
		assert_eq!(language_of("The pipeline failed."), "en");
		assert_eq!(language_of("1-1"), "auto");
	}
}
