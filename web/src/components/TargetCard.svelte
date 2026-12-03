<script lang="ts">
  import { game } from '../lib/game.svelte';
  import { formatInt } from '../lib/i18n';

  const eyebrow = $derived(
    game.mode === 'daily'
      ? game.t.eyebrowDaily(game.puzzleNumber)
      : game.mode === 'challenge'
        ? game.t.eyebrowChallenge
        : game.t.eyebrowFree,
  );
  // long names ("Le Petit Chaperon rouge") shrink so they stay on two lines at most
  const scale = $derived(Math.min(1, 11 / Math.max(game.target?.word.length ?? 1, 1)) ** 0.55);

  /** Rank on a log ruler: rank N at the far left, rank 1 at the far right. */
  const pos = (rank: number) => (1 - Math.log(Math.max(rank, 1)) / Math.log(Math.max(game.scope, 2))) * 100;
  const ticks = $derived([10000, 1000, 100, 10, 1].filter((r) => r < game.scope));
</script>

{#if game.target}
  <section class="card" data-medal={game.medal}>
    <div class="top">
      <span class="eyebrow">{eyebrow}</span>
      {#if game.mode !== 'daily'}
        <button class="again" onclick={() => game.newFreeTarget()}>{game.t.newTarget} →</button>
      {/if}
    </div>

    {#key game.target.id}
      <h1 style:--scale={scale}>{game.target.word}</h1>
    {/key}

    <dl class="facts mono">
      <div title={game.t.parHelp}>
        <dt>{game.t.par}</dt>
        <dd>{game.target.par || '–'}</dd>
      </div>
      <div>
        <dt>{game.t.best}</dt>
        <dd class:hit={game.won}>{game.best ? `#${formatInt(game.best.rank, game.lang)}` : '–'}</dd>
      </div>
      <div>
        <dt>{game.t.history}</dt>
        <dd>{game.attempts.length}</dd>
      </div>
    </dl>

    <div class="ruler" aria-hidden="true">
      <div class="track">
        <div class="winzone" style:left="{pos(game.winRank)}%"></div>
        {#each game.attempts as a, i (i)}
          <span class="dot" class:last={i === game.attempts.length - 1} style:left="{pos(a.rank)}%"></span>
        {/each}
        {#if game.best}
          <span class="flag" style:left="{pos(game.best.rank)}%"></span>
        {/if}
      </div>
      <div class="scale mono">
        {#each ticks as r (r)}
          <span style:left="{pos(r)}%">{r === 1 ? '#1' : formatInt(r, game.lang)}</span>
        {/each}
      </div>
    </div>

    <p class="scope">
      {(game.target.entity ? game.t.scopeNames : game.t.scopeWords)(formatInt(game.scope, game.lang))}
    </p>

    {#if game.taboo.length}
      <div class="taboo" title={game.t.tabooHelp}>
        <span class="eyebrow">{game.t.taboo}</span>
        <ul>
          {#each game.taboo as w (w.id)}
            <li>{w.word}</li>
          {/each}
        </ul>
      </div>
    {/if}
  </section>
{/if}

<style>
  .card {
    position: relative;
    padding: 1.1rem 1.25rem 1.15rem;
    background: var(--sheet);
    border: 1px solid var(--rule);
    border-radius: 10px;
  }
  /* registration marks, as on a printed proof */
  .card::before,
  .card::after {
    content: '';
    position: absolute;
    width: 9px;
    height: 9px;
    border: 1px solid var(--ink-3);
    opacity: 0.55;
  }
  .card::before {
    top: -1px;
    left: -1px;
    border-right: 0;
    border-bottom: 0;
    border-top-left-radius: 10px;
  }
  .card::after {
    bottom: -1px;
    right: -1px;
    border-left: 0;
    border-top: 0;
    border-bottom-right-radius: 10px;
  }
  .top {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 1rem;
  }
  .again {
    font-size: 0.8125rem;
    font-weight: 600;
    color: var(--plus);
    padding: 0.25rem 0;
  }
  h1 {
    font-family: var(--serif);
    font-weight: 400;
    font-size: calc(clamp(2.9rem, 13vw, 5.4rem) * var(--scale));
    line-height: 0.98;
    letter-spacing: -0.012em;
    margin: 0.35rem 0 0.9rem;
    text-wrap: balance;
    overflow-wrap: anywhere;
    animation: rise 0.6s var(--ease) both;
  }
  @keyframes rise {
    from {
      opacity: 0;
      transform: translateY(0.18em);
      filter: blur(4px);
    }
  }
  .facts {
    display: flex;
    gap: 1.75rem;
    margin: 0 0 1rem;
  }
  .facts div {
    display: flex;
    flex-direction: column;
    gap: 0.1rem;
  }
  dt {
    font-size: 0.6875rem;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: var(--ink-3);
  }
  dd {
    margin: 0;
    font-size: 1.125rem;
    font-weight: 600;
  }
  dd.hit {
    color: var(--win);
  }

  .ruler {
    margin: 0 0.25rem 0.2rem;
  }
  .track {
    position: relative;
    height: 14px;
    border-bottom: 1px solid var(--ink);
    /* a tick every decade is drawn by the labels below; this is the fine hatching */
    background: repeating-linear-gradient(90deg, var(--rule) 0 1px, transparent 1px 2.5%) bottom / 100% 5px no-repeat;
  }
  .winzone {
    position: absolute;
    right: 0;
    bottom: 0;
    height: 9px;
    background: var(--win-soft);
    border-left: 1px solid var(--win);
  }
  .dot,
  .flag {
    position: absolute;
    bottom: -1px;
    transform: translateX(-50%);
    transition: left 0.7s var(--ease);
  }
  .dot {
    width: 5px;
    height: 5px;
    border-radius: 50%;
    background: var(--ink-3);
    opacity: 0.45;
    bottom: 2px;
  }
  .dot.last {
    width: 9px;
    height: 9px;
    bottom: 0;
    background: var(--sheet);
    border: 2px solid var(--ink);
    opacity: 1;
  }
  .flag {
    width: 0;
    height: 0;
    border: 5px solid transparent;
    border-top: 8px solid var(--ink);
    bottom: 9px;
  }
  [data-medal='gold'] .flag {
    border-top-color: var(--gold);
  }
  [data-medal='silver'] .flag,
  [data-medal='bronze'] .flag {
    border-top-color: var(--win);
  }
  .scale {
    position: relative;
    height: 1.2rem;
    font-size: 0.625rem;
    color: var(--ink-3);
  }
  .scale span {
    position: absolute;
    top: 3px;
    transform: translateX(-50%);
  }
  .scale span:last-child {
    transform: translateX(-100%);
    color: var(--win);
    font-weight: 600;
  }

  .scope {
    margin-top: 0.15rem;
    font-size: 0.75rem;
    color: var(--ink-3);
  }
  .taboo {
    display: flex;
    flex-wrap: wrap;
    align-items: baseline;
    gap: 0.35rem 0.75rem;
    margin-top: 0.85rem;
    padding-top: 0.8rem;
    border-top: 1px dashed var(--rule);
  }
  .taboo ul {
    display: flex;
    flex-wrap: wrap;
    gap: 0.3rem 0.4rem;
    margin: 0;
    padding: 0;
    list-style: none;
  }
  .taboo li {
    font-size: 0.875rem;
    padding: 0.05rem 0.5rem;
    border-radius: 4px;
    background: var(--warm-soft);
    color: var(--warm);
    text-decoration: line-through;
    text-decoration-thickness: 1px;
  }
</style>
