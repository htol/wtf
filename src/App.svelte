<script lang="ts">
	import { listen } from '@tauri-apps/api/event';
	import { getCurrentWindow } from '@tauri-apps/api/window';
	import { onMount } from 'svelte';
	import Settings from './lib/Settings.svelte';
	import History from './lib/History.svelte';
	import Prompts from './lib/Prompts.svelte';
	import { saveBar } from './lib/saveState';

	type Tab = 'history' | 'prompts' | 'settings';
	let tab: Tab = $state('history');
	// Recording state is owned by the backend pipeline; the footer mirrors
	// it from `recording` events.
	let recording = $state(false);
	let processing = $state(false);
	let lastAction = $state<string | null>(null);
	let pipelineError = $state<string | null>(null);

	onMount(() => {
		const unlistenShortcut = listen<string>('shortcut', (event) => {
			const at = new Date().toLocaleTimeString();
			lastAction = `${event.payload} at ${at}`;
		});
		const unlistenRecording = listen<boolean>('recording', (event) => {
			recording = event.payload;
		});
		const unlistenNoModel = listen('no-model', () => {
			tab = 'settings';
		});
		const unlistenError = listen<string>('pipeline-error', (event) => {
			pipelineError = event.payload;
		});
		const unlistenProcessing = listen<boolean>('processing', (event) => {
			processing = event.payload;
		});
		const unlistenNoSpeech = listen('no-speech', () => {
			lastAction = `no speech detected at ${new Date().toLocaleTimeString()}`;
		});
		const unlistenGigaamSuggest = listen('gigaam-suggest', () => {
			lastAction = 'GigaAM model is not installed, using Whisper: download it in Settings';
		});
		return () => {
			unlistenShortcut.then((u) => u());
			unlistenRecording.then((u) => u());
			unlistenNoModel.then((u) => u());
			unlistenError.then((u) => u());
			unlistenProcessing.then((u) => u());
			unlistenNoSpeech.then((u) => u());
			unlistenGigaamSuggest.then((u) => u());
		};
	});
	// Custom frame: the system title bar is disabled (decorations: false);
	// closing hides the window, the daemon keeps running in the tray.
	function hideWindow() {
		getCurrentWindow().hide();
	}
	function minimizeWindow() {
		getCurrentWindow().minimize();
	}
</script>

<div class="root">
	<header class="titlebar" data-tauri-drag-region>
		<span class="title" data-tauri-drag-region>wtf</span>
		<nav data-tauri-drag-region>
			<button class:active={tab === 'history'} onclick={() => (tab = 'history')}>History</button>
			<button class:active={tab === 'prompts'} onclick={() => (tab = 'prompts')}>Prompts</button>
			<button class:active={tab === 'settings'} onclick={() => (tab = 'settings')}>Settings</button>
		</nav>
		<div class="controls">
			{#if tab === 'settings' || tab === 'prompts'}
				{#if $saveBar.savedAt}<span class="saved-at">saved at {$saveBar.savedAt}</span>{/if}
				<button
					type="button"
					class="save"
					disabled={!$saveBar.dirty || !$saveBar.save}
					onclick={() => $saveBar.save?.()}
				>
					Save
				</button>
			{/if}
			<button type="button" class="control" title="Minimize" onclick={minimizeWindow}>
				<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><line x1="5" y1="12" x2="19" y2="12" /></svg>
			</button>
			<button type="button" class="control close" title="Hide (Quit lives in the tray)" onclick={hideWindow}>
				<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><line x1="6" y1="6" x2="18" y2="18" /><line x1="18" y1="6" x2="6" y2="18" /></svg>
			</button>
		</div>
	</header>
	<main>
		{#if tab === 'history'}
			<History />
		{:else if tab === 'prompts'}
			<Prompts />
		{:else}
			<Settings />
		{/if}
	</main>
	<footer>
		{#if recording}
			<span class="accent">● recording</span> — press the hotkey again to stop
		{:else if processing}
			<span class="accent">◌ transcribing…</span>
		{:else if pipelineError}
			<span class="error">{pipelineError}</span>
		{:else if lastAction}
			{lastAction}
		{:else}
			Hotkeys armed — press a global shortcut to test
		{/if}
	</footer>
</div>

<style>
	.root {
		display: flex;
		flex-direction: column;
		height: 100%;
		border: 1px solid var(--nord1);
	}

	.titlebar {
		display: flex;
		align-items: center;
		height: 34px;
		padding: 0 6px 0 14px;
		background: var(--nord1);
		user-select: none;
		flex-shrink: 0;
	}

	.title {
		font-size: 13px;
		font-weight: 600;
		color: var(--nord8);
		letter-spacing: 0.06em;
	}

	.controls {
		margin-left: auto;
		display: flex;
		align-items: center;
		gap: 2px;
	}

	.control {
		display: inline-flex;
		align-items: center;
		justify-content: center;
		width: 30px;
		height: 26px;
		padding: 0;
		border: none;
		background: transparent;
		color: var(--nord4);
		border-radius: 4px;
	}

	.control:hover {
		background: var(--nord2);
	}

	.control.close:hover {
		background: var(--nord11);
		color: var(--nord6);
	}

	nav {
		display: flex;
		gap: 2px;
		margin-left: 14px;
	}

	nav button {
		border: none;
		border-radius: 4px;
		background: transparent;
		color: var(--nord4);
		font-size: 12px;
		padding: 4px 12px;
	}

	nav button:hover {
		background: var(--nord2);
	}

	nav button.active {
		background: var(--nord0);
		color: var(--nord8);
	}

	/* Tab-bar Save for the settings tab: subdued and inert until the form
	 * diverges from what is on disk (dirty flag from saveState). Sits in
	 * the right-hand controls cluster, next to the window buttons. */
	.save {
		margin-right: 8px;
		padding: 3px 14px;
		font-size: 12px;
		background: var(--nord10);
		border-color: var(--nord10);
		color: var(--nord6);
	}

	.save:hover:not(:disabled) {
		background: var(--nord9);
	}

	.save:disabled {
		background: transparent;
		border-color: var(--nord1);
		color: var(--nord3);
		cursor: default;
	}

	.saved-at {
		margin-right: 6px;
		font-size: 11px;
		color: var(--nord3);
		user-select: none;
	}

	main {
		flex: 1;
		overflow-y: auto;
		padding: 16px;
	}

	footer {
		padding: 6px 12px;
		background: var(--nord1);
		color: var(--nord3);
		font-size: 12px;
	}

	footer .accent {
		color: var(--nord8);
	}

	footer .error {
		color: var(--nord11);
	}
</style>
