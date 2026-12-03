<script lang="ts">
  import { game } from '../lib/game.svelte';

  // radius used by the engine: angle to the target, 0 = on it, 1 = orthogonal
  const ring = (cos: number) => Math.acos(cos) / (Math.PI / 2);
  const RINGS = [0.8, 0.6, 0.4, 0.2];
  const path = $derived(game.attempts.map((a) => `${a.x.toFixed(3)},${a.y.toFixed(3)}`).join(' '));
  const lastIndex = $derived(game.attempts.length - 1);
</script>

<section class="map">
  <header>
    <span class="eyebrow">{game.t.map}</span>
    <span class="legend mono">cos θ</span>
  </header>
  <svg viewBox="-1.08 -1.08 2.16 2.16" role="img" aria-label={game.t.mapHelp}>
    <title>{game.t.mapHelp}</title>
    <line class="axis" x1="-1.05" x2="1.05" y1="0" y2="0" />
    <line class="axis" x1="0" x2="0" y1="-1.05" y2="1.05" />
    {#each RINGS as c (c)}
      <circle class="ring" r={ring(c)} />
      <text class="ringlabel" x={ring(c) * 0.707 + 0.015} y={-ring(c) * 0.707 - 0.012}>{c.toFixed(1)}</text>
    {/each}

    {#each game.taboo as w (w.id)}
      <g class="taboo" transform="translate({w.x} {w.y})">
        <title>{w.word}</title>
        <path d="M-.022-.022l.044.044M.022-.022l-.044.044" />
      </g>
    {/each}

    {#if game.last}
      {#each game.last.top.slice(0, 6) as hit (hit.id)}
        {#if hit.id !== game.target?.id}
          <circle class="hit" cx={hit.x} cy={hit.y} r="0.014"><title>{hit.word}</title></circle>
        {/if}
      {/each}
    {/if}

    {#if game.attempts.length > 1}
      <polyline class="trail" points={path} />
    {/if}
    {#each game.attempts as a, i (i)}
      <g class="try" class:last={i === lastIndex} class:won={a.win} transform="translate({a.x} {a.y})">
        <title>#{a.rank}</title>
        <circle r={i === lastIndex ? 0.05 : 0.03} />
        {#if i === lastIndex}<text y="0.021">{i + 1}</text>{/if}
      </g>
    {/each}

    <g class="target">
      <circle r="0.075" class="halo" />
      <circle r="0.028" />
    </g>
  </svg>
  <p class="caption">{game.t.mapHelp}</p>
</section>

<style>
  .map {
    background: var(--sheet);
    border: 1px solid var(--rule);
    border-radius: 10px;
    padding: 0.9rem 1rem 0.8rem;
  }
  header {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
  }
  .legend {
    font-size: 0.6875rem;
    color: var(--ink-3);
  }
  svg {
    display: block;
    width: 100%;
    max-width: 300px;
    margin: 0.2rem auto 0.3rem;
    overflow: visible;
  }
  .axis {
    stroke: var(--rule);
    stroke-width: 0.004;
  }
  .ring {
    fill: none;
    stroke: var(--rule);
    stroke-width: 0.005;
    stroke-dasharray: 0.012 0.018;
  }
  .ringlabel {
    font-family: var(--mono);
    font-size: 0.055px;
    fill: var(--ink-3);
  }
  .taboo path {
    stroke: var(--warm);
    stroke-width: 0.012;
    stroke-linecap: round;
    fill: none;
  }
  .hit {
    fill: var(--ink-3);
    opacity: 0.55;
  }
  .trail {
    fill: none;
    stroke: var(--ink-2);
    stroke-width: 0.007;
    stroke-linejoin: round;
    opacity: 0.6;
  }
  .try circle {
    fill: var(--sheet);
    stroke: var(--ink-2);
    stroke-width: 0.009;
    transition: r 0.3s var(--ease);
  }
  .try.won circle {
    stroke: var(--win);
  }
  .try.last circle {
    fill: var(--ink);
    stroke: var(--ink);
  }
  .try.last.won circle {
    fill: var(--win);
    stroke: var(--win);
  }
  .try text {
    font-family: var(--mono);
    font-size: 0.058px;
    font-weight: 700;
    text-anchor: middle;
    fill: var(--sheet);
  }
  .target circle {
    fill: var(--minus);
  }
  .target .halo {
    fill: none;
    stroke: var(--minus);
    stroke-width: 0.008;
    animation: ping 2.6s ease-out infinite;
    transform-box: fill-box;
    transform-origin: center;
  }
  @keyframes ping {
    from {
      transform: scale(0.4);
      opacity: 0.9;
    }
    to {
      transform: scale(1.5);
      opacity: 0;
    }
  }
  .caption {
    font-size: 0.75rem;
    color: var(--ink-3);
    text-wrap: pretty;
  }
</style>
