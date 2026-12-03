<script lang="ts">
  import type { Snippet } from 'svelte';
  import { game } from '../lib/game.svelte';

  let { title, onclose, wide = false, children }: { title: string; onclose: () => void; wide?: boolean; children: Snippet } =
    $props();
  let dialog: HTMLDialogElement;

  $effect(() => {
    dialog.showModal();
    dialog.focus(); // keep the focus ring off the close button until the keyboard is used
  });
</script>

<!-- svelte-ignore a11y_click_events_have_key_events, a11y_no_noninteractive_element_interactions -->
<dialog bind:this={dialog} class:wide tabindex="-1" {onclose} onclick={(e) => e.target === dialog && dialog.close()}>
  <header>
    <h2>{title}</h2>
    <button aria-label={game.t.close} onclick={() => dialog.close()}>×</button>
  </header>
  <div class="content">{@render children()}</div>
</dialog>

<style>
  dialog {
    width: min(94vw, 480px);
    max-height: min(88dvh, 760px);
    padding: 0;
    border: 1.5px solid var(--ink);
    border-radius: 12px;
    background: var(--sheet);
    color: var(--ink);
    overflow: hidden;
    animation: in 0.28s var(--ease);
  }
  dialog:focus {
    outline: none;
  }
  dialog.wide {
    width: min(94vw, 680px);
  }
  dialog[open] {
    display: flex;
    flex-direction: column;
  }
  dialog::backdrop {
    background: color-mix(in srgb, var(--ink) 38%, transparent);
    backdrop-filter: blur(2px);
  }
  :global([data-theme='dark']) dialog::backdrop {
    background: rgba(0, 0, 0, 0.6);
  }
  @keyframes in {
    from {
      opacity: 0;
      transform: translateY(10px) scale(0.985);
    }
  }
  header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.9rem 0.75rem 0.8rem 1.25rem;
    border-bottom: 1px solid var(--rule);
  }
  h2 {
    font-family: var(--serif);
    font-weight: 400;
    font-size: 1.6rem;
    line-height: 1.1;
  }
  header button {
    width: 40px;
    height: 40px;
    border-radius: var(--radius);
    font-size: 1.5rem;
    line-height: 1;
    color: var(--ink-2);
  }
  .content {
    padding: 1.1rem 1.25rem 1.4rem;
    overflow-y: auto;
  }
</style>
