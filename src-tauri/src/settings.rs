//! Persistent user settings, stored as JSON in the config directory.

use serde::{Deserialize, Serialize};

use crate::app_id;

/// A named whisper initial prompt (decoder conditioning text; see
/// asr::Transcriber::transcribe).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct NamedPrompt {
	pub name: String,
	pub text: String,
}

/// A word the engines get wrong (see pipeline::apply_replacements).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Replacement {
	/// The correct spelling, pasted as is.
	pub word: String,
	/// What the engines write instead, comma-separated.
	pub heard: String,
}

/// Which ASR engine transcribes (see pipeline.rs for the routing).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Engine {
	#[default]
	Whisper,
	/// Russian and English, told apart by the model: `language` is ignored.
	Gigaam,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
	pub engine: Engine,
	/// Language code, or "auto" for detection.
	pub language: String,
	/// GPU device index passed to whisper (`gpu_device`); 0 = first GPU.
	pub gpu_device: i32,
	/// Run inference on GPU at all.
	pub use_gpu: bool,
	/// Path override for the ggml model; None = managed download in models_dir.
	pub model_path: Option<String>,
	/// Chosen model id (see models::MODEL_CHOICES); None = most recent download.
	pub model_id: Option<String>,
	/// Chosen GigaAM model id (see models::GIGAAM_CHOICES); None = most
	/// recent download in the gigaam subdir.
	pub gigaam_model_id: Option<String>,
	/// Named initial prompts; `active_prompt` names the one in use (None = off).
	pub prompts: Vec<NamedPrompt>,
	pub active_prompt: Option<String>,
	/// Corrections applied to every engine's transcript.
	pub replacements: Vec<Replacement>,
	/// Overlay position as fractions of the screen (x, y).
	pub overlay_x: f64,
	pub overlay_y: f64,
	/// Peak amplitude below which a recording counts as silence and never
	/// reaches whisper (hallucination guard); 0 disables the check.
	pub silence_peak: f32,
	/// Hide the settings window at launch; the daemon keeps running in the
	/// tray and "Open wtf" (tray menu, second-instance handler) brings the
	/// window back.
	pub start_hidden: bool,
	/// Load the selected engine's model at launch instead of on the first
	/// dictation.
	pub preload_model: bool,
	/// Input device name (see audio::list_input_devices); None = the
	/// system default.
	pub input_device: Option<String>,
	/// Global shortcut that toggles recording, e.g. "Alt+Backquote"; empty =
	/// unbound. macOS only: on Linux the desktop portal owns the bindings.
	#[cfg(target_os = "macos")]
	pub record_shortcut: String,
	/// Global shortcut for the `cycle-language` action; empty = unbound.
	#[cfg(target_os = "macos")]
	pub cycle_language_shortcut: String,
}

impl Default for Settings {
	fn default() -> Self {
		Self {
			engine: Engine::default(),
			language: "auto".into(),
			gpu_device: 0,
			use_gpu: true,
			model_path: None,
			model_id: None,
			gigaam_model_id: None,
			prompts: vec![NamedPrompt {
				name: "ru-en mix".into(),
				text: "Сегодня у нас meeting по архитектуре, я закинул PR и обновил roadmap. "
					.into(),
			}],
			active_prompt: None,
			replacements: Vec::new(),
			overlay_x: 0.5,
			// DESIGN.md: initial indicator position = 20% from bottom.
			overlay_y: 0.8,
			#[cfg(not(target_os = "macos"))]
			silence_peak: 0.1,
			// Speech through a Mac's built-in microphone peaks at 0.04-0.08.
			#[cfg(target_os = "macos")]
			silence_peak: 0.02,
			start_hidden: false,
			preload_model: false,
			input_device: None,
			#[cfg(target_os = "macos")]
			record_shortcut: "Alt+Backquote".into(),
			#[cfg(target_os = "macos")]
			cycle_language_shortcut: String::new(),
		}
	}
}

fn path() -> std::path::PathBuf {
	app_id::config_dir().join("settings.json")
}

pub fn load() -> Settings {
	let Ok(text) = std::fs::read_to_string(path()) else {
		return Settings::default();
	};
	parse(&text)
}

fn parse(text: &str) -> Settings {
	let Ok(mut value) = serde_json::from_str::<serde_json::Value>(text) else {
		return Settings::default();
	};
	// The removed Qwen3-ASR engine: whisper is the other multilingual one.
	// Left as is, the unknown name would reset every setting.
	if value.get("engine").is_some_and(|engine| engine == "qwen") {
		value["engine"] = "whisper".into();
	}
	let has_engine = value.get("engine").is_some();
	let mut settings: Settings = serde_json::from_value(value).unwrap_or_default();
	if !has_engine {
		migrate_language_rows(&mut settings);
	}
	settings
}

/// Files written before the `engine` setting encoded the engine in the
/// language: "ru" meant GigaAM and "ru-whisper" Russian on whisper.
fn migrate_language_rows(settings: &mut Settings) {
	match settings.language.as_str() {
		"ru" => settings.engine = Engine::Gigaam,
		"ru-whisper" => settings.language = "ru".into(),
		_ => {}
	}
}

pub fn save(settings: &Settings) -> Result<(), String> {
	let dir = app_id::config_dir();
	std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
	let text = serde_json::to_string_pretty(settings).map_err(|e| e.to_string())?;
	std::fs::write(path(), text).map_err(|e| e.to_string())
}

#[tauri::command]
pub fn get_settings() -> Settings {
	load()
}

#[tauri::command]
pub fn set_settings(app: tauri::AppHandle, settings: Settings) -> Result<(), String> {
	let previous = load();
	save(&settings)?;
	// The transcriber bakes these in at model load; apply them by dropping
	// it — the next dictation reloads with the new values. Without this the
	// old model would stay in VRAM until the next dictation swaps it.
	if settings.model_path != previous.model_path
		|| settings.model_id != previous.model_id
		|| settings.gpu_device != previous.gpu_device
		|| settings.use_gpu != previous.use_gpu
	{
		crate::pipeline::unload_transcriber(&app);
	} else if settings.gigaam_model_id != previous.gigaam_model_id {
		// Only the GigaAM model changed: keep whisper cached.
		crate::pipeline::unload_gigaam(&app);
	}
	Ok(())
}

/// Persisted overlay position update from the overlay window's own drag
/// events (fractions of the current monitor).
#[tauri::command]
pub fn set_overlay_position(x: f64, y: f64) -> Result<(), String> {
	let mut settings = load();
	settings.overlay_x = x;
	settings.overlay_y = y;
	save(&settings)
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn a_file_naming_the_removed_qwen_engine_keeps_its_other_settings() {
		let settings = parse(
			r#"{"engine": "qwen", "language": "ru", "qwen_model_id": "qwen3-asr-1.7b",
			"qwen_context": 8192, "silence_peak": 0.05,
			"replacements": [{"word": "push", "heard": "пуш"}]}"#,
		);
		assert_eq!(settings.engine, Engine::Whisper);
		assert_eq!(settings.language, "ru");
		assert_eq!(settings.silence_peak, 0.05);
		assert_eq!(settings.replacements.len(), 1);
	}

	#[test]
	fn language_rows_migrate_only_without_an_engine() {
		assert_eq!(parse(r#"{"language": "ru"}"#).engine, Engine::Gigaam);
		assert_eq!(parse(r#"{"language": "ru", "engine": "whisper"}"#).engine, Engine::Whisper);
	}
}
