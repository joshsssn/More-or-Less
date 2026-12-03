<script lang="ts">
  import { flip } from 'svelte/animate';
  import { game, medalFor } from '../lib/game.svelte';
  import { formatInt } from '../lib/i18n';
  import Formula from './Formula.svelte';

  // most recent first
  const rows = $derived(game.attempts.map((a, i) => ({ a, n: i + 1 })).reverse());
</script>

<section class="history">
  <header>
    <span class="eyebrow">{game.t.history}</span>
    <span class="count mono">{game.attempts.length}</span>
  </header>
  {#if rows.length}
    <ol>
      {#each rows as { a, n } (n)}
        <li animate:flip={{ duration: 250 }}>
          <button title={game.t.reuse} onclick={() => game.reuse(a)}>
            <span class="n mono">{n}</span>
            <span class="body">
              <Formula terms={a.terms} />
              <span class="gives">≈ {a.top[0]?.word}</span>
            </span>
            <span class="rank mono" data-medal={medalFor(a.rank, game.winRank)}>#{formatInt(a.rank, game.lang)}</span>
          </button>
        </li>
      {/each}
    </ol>
  {:else}
    <p class="none">{game.t.historyEmpty}</p>
  {/if}
</section>

<style>
  .history {
    background: var(--sheet);
    border: 1px solid var(--rule);
    border-radius: 10px;
    padding: 0.9rem 0.5rem 0.5rem;
  }
  header {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    padding: 0 0.5rem 0.4rem;
  }
  .count {
    font-size: 0.6875rem;
    color: var(--ink-3);
  }
  ol {
    margin: 0;
    padding: 0;
    list-style: none;
    max-height: 420px;
    overflow-y: auto;
  }
  li + li {
    border-top: 1px dashed var(--rule);
  }
  button {
    display: grid;
    grid-template-columns: 1.3rem 1fr auto;
    align-items: start;
    gap: 0.5rem;
    width: 100%;
    padding: 0.55rem 0.5rem;
    border-radius: 6px;
    text-align: left;
    transition: background-color 0.15s;
  }
  @media (hover: hover) {
    button:hover {
      background: color-mix(in srgb, var(--ink) 5%, transparent);
    }
  }
  .n {
    font-size: 0.6875rem;
    color: var(--ink-3);
    padding-top: 0.2rem;
  }
  .body {
    display: flex;
    flex-direction: column;
    gap: 0.2rem;
    min-width: 0;
  }
  .gives {
    font-size: 0.8125rem;
    color: var(--ink-2);
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .rank {
    font-size: 0.8125rem;
    font-weight: 600;
    padding: 0.1rem 0.45rem;
    border-radius: 4px;
    color: var(--ink-2);
    background: color-mix(in srgb, var(--ink) 7%, transparent);
  }
  .rank[data-medal='bronze'],
  .rank[data-medal='silver'] {
    color: var(--win);
    background: var(--win-soft);
  }
  .rank[data-medal='gold'] {
    color: var(--gold);
    background: var(--gold-soft);
  }
  .none {
    padding: 0.3rem 0.5rem 0.6rem;
    font-size: 0.875rem;
    color: var(--ink-3);
  }
</style>
