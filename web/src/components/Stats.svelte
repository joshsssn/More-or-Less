<script lang="ts">
  import { game } from '../lib/game.svelte';
  import Modal from './Modal.svelte';

  let { onclose }: { onclose: () => void } = $props();
  const s = $derived(game.stats);
  const rate = $derived(s.played ? Math.round((s.won / s.played) * 100) : 0);
  const medals = $derived([
    { key: 'gold', label: '#1', n: s.gold },
    { key: 'silver', label: '#3', n: s.silver },
    { key: 'bronze', label: `#${game.winRank}`, n: s.bronze },
  ]);
  const most = $derived(Math.max(1, ...medals.map((m) => m.n)));
</script>

<Modal title={game.t.stats} {onclose}>
  <dl class="grid mono">
    <div><dd>{s.played}</dd><dt>{game.t.statPlayed}</dt></div>
    <div><dd>{rate}<small>%</small></dd><dt>{game.t.statWon}</dt></div>
    <div><dd>{game.liveStreak}</dd><dt>{game.t.statStreak}</dt></div>
    <div><dd>{s.bestStreak}</dd><dt>{game.t.statBestStreak}</dt></div>
  </dl>

  <span class="eyebrow">{game.t.statMedals}</span>
  <ul class="bars mono">
    {#each medals as m (m.key)}
      <li data-m={m.key}>
        <span class="label">{m.label}</span>
        <span class="bar"><span style:width="{(m.n / most) * 100}%"></span></span>
        <span class="n">{m.n}</span>
      </li>
    {/each}
  </ul>

  <p class="free">{game.t.statFree} <strong class="mono">{s.freeSolved}</strong></p>
</Modal>

<style>
  .grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 0.5rem;
    margin: 0 0 1.4rem;
    text-align: center;
  }
  dd {
    margin: 0;
    font-size: 1.9rem;
    font-weight: 600;
    line-height: 1.1;
    letter-spacing: -0.02em;
  }
  small {
    font-size: 0.55em;
    color: var(--ink-3);
  }
  dt {
    font-family: var(--sans);
    font-size: 0.75rem;
    color: var(--ink-3);
  }
  .bars {
    margin: 0.5rem 0 1.2rem;
    padding: 0;
    list-style: none;
    display: grid;
    gap: 0.4rem;
  }
  .bars li {
    display: grid;
    grid-template-columns: 2.4rem 1fr 1.6rem;
    align-items: center;
    gap: 0.6rem;
    font-size: 0.8125rem;
  }
  .label {
    font-weight: 700;
  }
  .bar {
    height: 14px;
    border-radius: 3px;
    background: color-mix(in srgb, var(--ink) 7%, transparent);
    overflow: hidden;
  }
  .bar span {
    display: block;
    height: 100%;
    min-width: 2px;
    background: currentColor;
    border-radius: 3px;
    transition: width 0.6s var(--ease);
  }
  .n {
    text-align: right;
    color: var(--ink);
  }
  [data-m='gold'] {
    color: var(--gold);
  }
  [data-m='silver'] {
    color: var(--silver);
  }
  [data-m='bronze'] {
    color: var(--bronze);
  }
  .free {
    display: flex;
    justify-content: space-between;
    padding-top: 0.9rem;
    border-top: 1px dashed var(--rule);
    font-size: 0.9375rem;
    color: var(--ink-2);
  }
  .free strong {
    color: var(--ink);
  }
</style>
