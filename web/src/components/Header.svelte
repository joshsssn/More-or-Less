<script lang="ts">
  import { game } from '../lib/game.svelte';

  let { open }: { open: (panel: 'rules' | 'stats' | 'about') => void } = $props();
  const other = $derived(game.lang === 'fr' ? 'en' : 'fr');
</script>

<header>
  <a class="brand" href="./" aria-label="More or Less">
    <svg viewBox="0 0 28 28" width="28" height="28" aria-hidden="true">
      <rect x="0.5" y="0.5" width="27" height="27" rx="5.5" fill="none" stroke="currentColor" />
      <path d="M8 9.5h7M11.5 6v7" stroke="var(--plus)" stroke-width="2.2" stroke-linecap="round" />
      <path d="M13 19.5h7" stroke="var(--minus)" stroke-width="2.2" stroke-linecap="round" />
    </svg>
    <span class="name">More <i>or</i> Less</span>
  </a>

  <nav class="modes" aria-label={game.t.daily + ' / ' + game.t.free}>
    <button class:on={game.mode === 'daily'} onclick={() => game.setMode('daily')}>
      {game.t.daily}
    </button>
    <button class:on={game.mode !== 'daily'} onclick={() => game.setMode('free')}>
      {game.mode === 'challenge' ? game.t.challenge : game.t.free}
    </button>
  </nav>

  <div class="tools">
    {#if game.manifest[other]}
      <button class="tool lang mono" title={game.t.language} aria-label={game.t.language} onclick={() => game.setLang(other)}>
        {game.lang.toUpperCase()}
      </button>
    {/if}
    <button class="tool" title={game.t.stats} aria-label={game.t.stats} onclick={() => open('stats')}>
      <svg viewBox="0 0 20 20" width="20" height="20" aria-hidden="true">
        <path d="M4 16V10M10 16V4M16 16v-8" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" />
      </svg>
    </button>
    <button class="tool" title={game.t.rules} aria-label={game.t.rules} onclick={() => open('rules')}>
      <svg viewBox="0 0 20 20" width="20" height="20" aria-hidden="true">
        <path d="M7.4 7.6a2.7 2.7 0 1 1 3.9 2.4c-.8.5-1.3 1-1.3 2" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" />
        <circle cx="10" cy="14.8" r="1" fill="currentColor" />
      </svg>
    </button>
    <button
      class="tool"
      title={game.t.theme}
      aria-label={game.t.theme}
      onclick={() => game.setTheme(game.theme === 'dark' ? 'light' : 'dark')}
    >
      <svg viewBox="0 0 20 20" width="20" height="20" aria-hidden="true">
        <circle cx="10" cy="10" r="6" fill="none" stroke="currentColor" stroke-width="1.6" />
        <path d="M10 4a6 6 0 0 1 0 12z" fill="currentColor" />
      </svg>
    </button>
  </div>
</header>

<style>
  header {
    display: grid;
    grid-template-columns: 1fr auto 1fr;
    align-items: center;
    gap: 0.75rem;
    padding: 0.75rem clamp(0.75rem, 3vw, 1.5rem);
    border-bottom: 1px solid var(--rule);
    background: color-mix(in srgb, var(--paper) 88%, transparent);
    backdrop-filter: blur(6px);
    position: sticky;
    top: 0;
    z-index: 5;
  }
  .brand {
    display: inline-flex;
    align-items: center;
    gap: 0.6rem;
    color: inherit;
    text-decoration: none;
    justify-self: start;
  }
  .name {
    font-family: var(--serif);
    font-size: 1.5rem;
    line-height: 1;
    letter-spacing: 0.005em;
    white-space: nowrap;
  }
  .name i {
    color: var(--ink-3);
  }
  .modes {
    display: flex;
    border: 1px solid var(--rule);
    border-radius: 999px;
    padding: 3px;
    background: var(--sheet);
  }
  .modes button {
    padding: 0.35rem 0.95rem;
    border-radius: 999px;
    font-size: 0.875rem;
    font-weight: 500;
    color: var(--ink-2);
    white-space: nowrap;
    transition:
      background-color 0.2s,
      color 0.2s;
  }
  .modes button.on {
    background: var(--ink);
    color: var(--paper);
  }
  .tools {
    display: flex;
    justify-self: end;
    gap: 0.15rem;
  }
  .tool {
    display: grid;
    place-items: center;
    width: 40px;
    height: 40px;
    border-radius: var(--radius);
    color: var(--ink-2);
    transition:
      background-color 0.15s,
      color 0.15s;
  }
  .tool.lang {
    font-size: 0.8125rem;
    font-weight: 600;
    letter-spacing: 0.04em;
  }
  @media (hover: hover) {
    .tool:hover {
      background: color-mix(in srgb, var(--ink) 8%, transparent);
      color: var(--ink);
    }
  }
  @media (max-width: 640px) {
    header {
      grid-template-columns: 1fr auto;
      row-gap: 0.6rem;
    }
    .modes {
      grid-row: 2;
      grid-column: 1 / -1;
      justify-self: stretch;
    }
    .modes button {
      flex: 1;
    }
    .name {
      font-size: 1.35rem;
    }
  }
</style>
