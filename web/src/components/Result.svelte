<script lang="ts">
  import { cubicOut } from 'svelte/easing';
  import { Tween } from 'svelte/motion';
  import { fly } from 'svelte/transition';
  import { game } from '../lib/game.svelte';
  import { formatInt } from '../lib/i18n';
  import Formula from './Formula.svelte';

  const last = $derived(game.last);
  const delta = $derived(game.previous && last ? game.previous.rank - last.rank : 0);

  // the rank rolls from the previous try to the new one, on a log scale so that
  // 9 000 → 40 spends its time on the interesting end
  const rolled = new Tween(0, { duration: 750, easing: cubicOut });
  let shownFor = -1;
  $effect(() => {
    if (!last) return;
    const to = Math.log(last.rank);
    if (shownFor !== game.pulse) {
      shownFor = game.pulse;
      void rolled.set(Math.log(game.previous?.rank ?? game.scope), { duration: 0 });
    }
    void rolled.set(to);
  });
  const rank = $derived(Math.max(1, Math.round(Math.exp(rolled.current))));

  let copied = $state<'share' | 'link' | null>(null);
  async function copy(kind: 'share' | 'link') {
    const text = kind === 'share' ? game.shareText() : game.challengeUrl;
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      prompt('', text);
    }
    copied = kind;
    setTimeout(() => (copied = null), 1600);
  }

  // countdown to the next daily target (UTC midnight)
  let now = $state(Date.now());
  $effect(() => {
    const id = setInterval(() => (now = Date.now()), 1000);
    return () => clearInterval(id);
  });
  const countdown = $derived.by(() => {
    const left = 86_400_000 - (now % 86_400_000);
    const pad = (n: number) => String(Math.floor(n)).padStart(2, '0');
    return `${pad(left / 3_600_000)}:${pad((left / 60_000) % 60)}:${pad((left / 1000) % 60)}`;
  });

  const medalText = $derived(
    game.medal === 'gold'
      ? [game.t.winGold, game.t.winGoldSub]
      : game.medal === 'silver'
        ? [game.t.winSilver, game.t.winSilverSub]
        : [game.t.winBronze(game.winRank), game.t.winBronzeSub],
  );
  const parText = $derived.by(() => {
    const best = game.best;
    const par = game.target?.par ?? 0;
    if (!best || !par) return '';
    const d = best.terms.length - par;
    return d < 0 ? game.t.underPar(-d) : d === 0 ? game.t.atPar : game.t.overPar(d);
  });
</script>

{#if !last}
  <section class="empty">
    <span class="eyebrow">{game.t.rulesExample}</span>
    <p class="demo mono">
      {#if game.lang === 'fr'}
        <b class="p">roi</b> <i class="m">−</i> <b class="n">homme</b> <i>+</i> <b class="p">femme</b>
        <span>≈</span> <strong>reine</strong>
      {:else}
        <b class="p">king</b> <i class="m">−</i> <b class="n">man</b> <i>+</i> <b class="p">woman</b>
        <span>≈</span> <strong>queen</strong>
      {/if}
    </p>
    <p class="lede">{game.t.rulesBody(game.winRank)[0][1]}</p>
  </section>
{:else}
  {#if game.won}
    <section class="win" data-medal={game.medal} in:fly={{ y: 10, duration: 350 }}>
      <div class="medal mono" aria-hidden="true">#{game.best?.rank}</div>
      <div class="wintext">
        <h2>{medalText[0]}</h2>
        <p>
          {medalText[1]}
          {#if game.best}
            <span class="mono parline">{game.t.words(game.best.terms.length)}{parText ? ` · ${parText}` : ''}</span>
          {/if}
        </p>
      </div>
      <div class="winactions">
        <button class="btn solid" onclick={() => copy('share')}>
          {copied === 'share' ? game.t.copied : game.t.share}
        </button>
        <button class="btn quiet" onclick={() => copy('link')}>
          {copied === 'link' ? game.t.copied : game.t.challengeLink}
        </button>
        {#if game.mode === 'daily'}
          <span class="next mono">{game.t.nextIn} {countdown}</span>
        {:else}
          <button class="btn quiet" onclick={() => game.newFreeTarget()}>{game.t.newTarget}</button>
        {/if}
      </div>
    </section>
  {/if}

  {#key game.pulse}
    <section class="result" class:hit={last.win}>
      <span class="eyebrow">{game.t.resultLabel}</span>
      <h2 class="word">
        <span class="approx">≈</span>
        <span class="reveal">{last.top[0]?.word}</span>
      </h2>

      <ol class="top">
        {#each last.top.slice(0, 6) as hit, i (hit.id)}
          <li class:target={hit.id === game.target?.id} class:near={hit.zone && hit.id !== game.target?.id} style:--i={i}>
            <span class="n mono">{i + 1}</span>
            <span class="w">{hit.word}</span>
            <span class="bar"><span style:width="{Math.max(0, Math.min(1, hit.sim)) * 100}%"></span></span>
            <span class="c mono">{hit.sim.toFixed(3)}</span>
          </li>
        {/each}
      </ol>

      <div class="pull" title={game.t.pullHelp}>
        <span class="eyebrow">{game.t.pull}</span>
        <ul>
          {#each last.terms as term, i (term.id)}
            {@const v = last.pull[i] ?? 0}
            <li class:weak={v < 0.1} class:strong={v >= 0.3}>
              <span class="pw mono">{term.sign === -1 ? '− ' : ''}{term.word}</span>
              <span class="pbar"><span style:width="{Math.max(0, Math.min(1, v / 0.6)) * 100}%"></span></span>
              <span class="pv mono">{v.toFixed(2)}</span>
            </li>
          {/each}
        </ul>
      </div>

      {#if last.closest}
        <p class="closest">{game.t.closest} <strong>{last.closest.word}</strong> <span class="mono">{last.closest.sim.toFixed(3)}</span></p>
      {/if}

      <div class="targetline">
        <div>
          <span class="eyebrow">{game.t.targetLine}</span>
          <p class="rank mono">
            <strong>#{formatInt(rank, game.lang)}</strong>
            <span>{game.t.rankOf(formatInt(game.scope, game.lang))}</span>
          </p>
        </div>
        <div class="side mono">
          {#if game.previous}
            <span class="delta" class:up={delta > 0} class:down={delta < 0}>
              {delta > 0
                ? `▲ ${game.t.up(formatInt(delta, game.lang))}`
                : delta < 0
                  ? `▼ ${game.t.down(formatInt(-delta, game.lang))}`
                  : `= ${game.t.same}`}
            </span>
          {/if}
          <span>{game.t.cosine} {last.sim.toFixed(3)}</span>
        </div>
      </div>
      <p class="perf mono">{game.t.computedIn(last.ms < 10 ? last.ms.toFixed(1) : last.ms.toFixed(0), formatInt(game.size, game.lang))}</p>
    </section>
  {/key}

  {#if game.revealed && game.solution.length}
    <section class="solution">
      <span class="eyebrow">{game.t.solution}</span>
      <Formula terms={game.solution} />
      {#if !game.won}<p>{game.t.revealNote}</p>{/if}
    </section>
  {:else if !game.won && game.attempts.length >= 4 && game.solution.length}
    <button class="revealbtn" onclick={() => game.reveal()}>{game.t.reveal}</button>
  {/if}
{/if}

<style>
  section {
    background: var(--sheet);
    border: 1px solid var(--rule);
    border-radius: 10px;
    padding: 1.05rem 1.25rem;
  }

  .empty {
    border-style: dashed;
    background: none;
  }
  .demo {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.4rem;
    margin: 0.55rem 0 0.7rem;
    font-size: 0.9375rem;
  }
  .demo b {
    font-weight: 500;
    padding: 0.2rem 0.6rem;
    border-radius: var(--radius);
    background: var(--plus-soft);
  }
  .demo b.n {
    background: var(--minus-soft);
  }
  .demo i {
    font-style: normal;
    font-weight: 600;
    color: var(--plus);
  }
  .demo i.m {
    color: var(--minus);
  }
  .demo span {
    color: var(--ink-3);
  }
  .demo strong {
    font-family: var(--serif);
    font-weight: 400;
    font-size: 1.6rem;
    line-height: 1;
  }
  .lede {
    color: var(--ink-2);
    font-size: 0.9375rem;
    max-width: 46ch;
    text-wrap: pretty;
  }

  .result.hit {
    border-color: var(--win);
  }
  .word {
    display: flex;
    align-items: baseline;
    gap: 0.5rem;
    margin: 0.15rem 0 0.75rem;
    font-family: var(--serif);
    font-weight: 400;
    font-size: clamp(2rem, 8.5vw, 3.1rem);
    line-height: 1.05;
    overflow-wrap: anywhere;
  }
  .approx {
    font-family: var(--mono);
    font-size: 0.5em;
    color: var(--ink-3);
  }
  .reveal {
    animation: reveal 0.55s var(--ease) both;
  }
  @keyframes reveal {
    from {
      clip-path: inset(0 100% 0 0);
      opacity: 0.3;
    }
    to {
      clip-path: inset(0 -5% 0 0);
    }
  }

  .top {
    margin: 0;
    padding: 0;
    list-style: none;
    display: grid;
    gap: 2px;
  }
  .top li {
    display: grid;
    grid-template-columns: 1.4rem minmax(0, 11rem) 1fr auto;
    align-items: center;
    gap: 0.6rem;
    padding: 0.28rem 0.5rem;
    margin: 0 -0.5rem;
    border-radius: 5px;
    font-size: 0.9375rem;
    animation: row 0.35s var(--ease) both;
    animation-delay: calc(var(--i) * 45ms + 120ms);
  }
  @keyframes row {
    from {
      opacity: 0;
      transform: translateX(-6px);
    }
  }
  .n {
    font-size: 0.75rem;
    color: var(--ink-3);
  }
  .w {
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .bar {
    height: 4px;
    border-radius: 2px;
    background: color-mix(in srgb, var(--ink) 9%, transparent);
    overflow: hidden;
  }
  .bar span {
    display: block;
    height: 100%;
    background: var(--ink-2);
    border-radius: 2px;
  }
  .c {
    font-size: 0.75rem;
    color: var(--ink-3);
  }
  .top li.near .w::after {
    content: '';
    display: inline-block;
    width: 6px;
    height: 6px;
    margin-left: 0.4rem;
    border-radius: 50%;
    background: var(--warm);
    vertical-align: middle;
  }
  .top li.target {
    background: var(--win-soft);
    font-weight: 600;
  }
  .top li.target .bar span {
    background: var(--win);
  }
  .top li.target .n,
  .top li.target .c {
    color: var(--win);
  }

  .pull {
    margin-top: 0.9rem;
    padding-top: 0.8rem;
    border-top: 1px dashed var(--rule);
  }
  .pull ul {
    margin: 0.4rem 0 0;
    padding: 0;
    list-style: none;
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(150px, 1fr));
    gap: 0.35rem 1.1rem;
  }
  .pull li {
    display: grid;
    grid-template-columns: minmax(0, 1fr) 46px auto;
    align-items: center;
    gap: 0.5rem;
    font-size: 0.8125rem;
  }
  .pw {
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .pbar {
    height: 4px;
    border-radius: 2px;
    background: color-mix(in srgb, var(--ink) 9%, transparent);
    overflow: hidden;
  }
  .pbar span {
    display: block;
    height: 100%;
    border-radius: 2px;
    background: var(--warm);
  }
  .pull li.strong .pbar span {
    background: var(--win);
  }
  .pull li.weak .pw,
  .pull li.weak .pv {
    color: var(--ink-3);
  }
  .pv {
    font-size: 0.75rem;
    color: var(--ink-2);
  }
  .closest {
    margin-top: 0.6rem;
    font-size: 0.8125rem;
    color: var(--ink-3);
  }
  .closest strong {
    color: var(--ink-2);
    font-weight: 600;
  }
  .closest span {
    font-size: 0.75rem;
  }
  .targetline {
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    gap: 1rem;
    margin-top: 0.9rem;
    padding-top: 0.8rem;
    border-top: 1px dashed var(--rule);
  }
  .rank {
    display: flex;
    align-items: baseline;
    gap: 0.5rem;
  }
  .rank strong {
    font-size: 1.75rem;
    font-weight: 600;
    line-height: 1.1;
    letter-spacing: -0.02em;
  }
  .hit .rank strong {
    color: var(--win);
  }
  .rank span {
    font-size: 0.8125rem;
    color: var(--ink-3);
  }
  .side {
    display: flex;
    flex-direction: column;
    align-items: flex-end;
    gap: 0.1rem;
    font-size: 0.75rem;
    color: var(--ink-3);
    text-align: right;
  }
  .delta {
    font-weight: 600;
    color: var(--ink-2);
  }
  .delta.up {
    color: var(--win);
  }
  .delta.down {
    color: var(--minus);
  }
  .perf {
    margin-top: 0.6rem;
    font-size: 0.6875rem;
    color: var(--ink-3);
  }

  .win {
    display: grid;
    grid-template-columns: auto 1fr;
    gap: 0.9rem 1rem;
    align-items: center;
    border-color: var(--win);
    background: var(--win-soft);
  }
  .win[data-medal='gold'] {
    border-color: var(--gold);
    background: var(--gold-soft);
  }
  .medal {
    display: grid;
    place-items: center;
    width: 58px;
    height: 58px;
    border-radius: 50%;
    border: 1.5px solid var(--win);
    color: var(--win);
    font-weight: 700;
    font-size: 1.05rem;
    background: var(--sheet);
    animation: stamp 0.5s var(--ease) both;
  }
  [data-medal='gold'] .medal {
    border-color: var(--gold);
    color: var(--gold);
    box-shadow: 0 0 0 4px color-mix(in srgb, var(--gold) 22%, transparent);
  }
  @keyframes stamp {
    from {
      transform: scale(1.6) rotate(-14deg);
      opacity: 0;
    }
  }
  .wintext h2 {
    font-family: var(--serif);
    font-weight: 400;
    font-size: 1.7rem;
    line-height: 1.1;
  }
  .wintext p {
    font-size: 0.9375rem;
    color: var(--ink-2);
  }
  .parline {
    display: block;
    margin-top: 0.15rem;
    font-size: 0.8125rem;
    color: var(--ink);
  }
  .winactions {
    grid-column: 1 / -1;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.5rem;
  }
  .winactions .btn {
    min-height: 40px;
  }
  .next {
    margin-left: auto;
    font-size: 0.8125rem;
    color: var(--ink-2);
  }

  .solution p {
    margin-top: 0.5rem;
    font-size: 0.8125rem;
    color: var(--ink-3);
  }
  .solution :global(.formula) {
    margin-top: 0.4rem;
  }
  .revealbtn {
    align-self: center;
    font-size: 0.8125rem;
    color: var(--ink-3);
    text-decoration: underline;
    text-underline-offset: 3px;
    padding: 0.5rem;
  }
</style>
