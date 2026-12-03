<script lang="ts">
  import { game } from '../lib/game.svelte';
  import Modal from './Modal.svelte';

  let { onclose, about }: { onclose: () => void; about: () => void } = $props();
</script>

<Modal title={game.t.rulesTitle} {onclose}>
  <ol>
    {#each game.t.rulesBody(game.winRank) as [head, body], i (head)}
      <li>
        <span class="n mono">{i + 1}</span>
        <div>
          <h3>{head}</h3>
          <p>{body}</p>
        </div>
      </li>
    {/each}
  </ol>
  <div class="medals mono">
    <span data-m="bronze">#{game.winRank}</span>
    <span data-m="silver">#3</span>
    <span data-m="gold">#1</span>
  </div>
  <button class="more" onclick={about}>{game.t.about} →</button>
</Modal>

<style>
  ol {
    margin: 0;
    padding: 0;
    list-style: none;
    display: grid;
    gap: 0.95rem;
  }
  li {
    display: grid;
    grid-template-columns: 1.6rem 1fr;
    gap: 0.5rem;
  }
  .n {
    font-size: 0.75rem;
    color: var(--ink-3);
    padding-top: 0.2rem;
  }
  h3 {
    font-size: 0.9375rem;
    font-weight: 650;
  }
  p {
    font-size: 0.9375rem;
    color: var(--ink-2);
    text-wrap: pretty;
  }
  .medals {
    display: flex;
    gap: 0.6rem;
    margin: 1.2rem 0 1rem 2.1rem;
  }
  .medals span {
    display: grid;
    place-items: center;
    width: 46px;
    height: 46px;
    border-radius: 50%;
    border: 1.5px solid currentColor;
    font-size: 0.8125rem;
    font-weight: 700;
  }
  [data-m='bronze'] {
    color: var(--bronze);
  }
  [data-m='silver'] {
    color: var(--silver);
  }
  [data-m='gold'] {
    color: var(--gold);
  }
  .more {
    margin-left: 2.1rem;
    font-weight: 600;
    font-size: 0.9375rem;
    color: var(--plus);
  }
</style>
