<script lang="ts">
  import type { Term } from '../lib/game.svelte';

  let { terms }: { terms: Term[] } = $props();
</script>

<span class="formula mono">
  {#each terms as term, i (term.id)}
    {#if i > 0 || term.sign === -1}
      <i class:minus={term.sign === -1}>{term.sign === 1 ? '+' : '−'}</i>
    {/if}
    <b class:minus={term.sign === -1}>{term.word}</b>
  {/each}
</span>

<style>
  .formula {
    display: inline-flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.25rem 0.35rem;
    font-size: 0.8125rem;
  }
  b {
    font-weight: 500;
    padding: 0.1rem 0.45rem;
    border-radius: 4px;
    background: var(--plus-soft);
    white-space: nowrap;
  }
  b.minus {
    background: var(--minus-soft);
  }
  i {
    font-style: normal;
    font-weight: 700;
    color: var(--plus);
  }
  i.minus {
    color: var(--minus);
  }
</style>
