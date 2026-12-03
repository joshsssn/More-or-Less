<script lang="ts">
  import About from './components/About.svelte';
  import Builder from './components/Builder.svelte';
  import Header from './components/Header.svelte';
  import History from './components/History.svelte';
  import Map from './components/Map.svelte';
  import Result from './components/Result.svelte';
  import Rules from './components/Rules.svelte';
  import Stats from './components/Stats.svelte';
  import TargetCard from './components/TargetCard.svelte';
  import { game } from './lib/game.svelte';

  type Panel = 'rules' | 'stats' | 'about' | null;
  let panel = $state<Panel>(null);

  void game.start().then(() => {
    // first visit: show the rules once
    try {
      if (!localStorage.getItem('mol.v1.seen')) {
        localStorage.setItem('mol.v1.seen', '1');
        panel = 'rules';
      }
    } catch {
      /* storage unavailable */
    }
  });
</script>

<Header open={(p) => (panel = p)} />

{#if game.status === 'ready'}
  <main>
    <div class="play">
      <TargetCard />
      <Builder />
      <Result />
    </div>
    <aside>
      <Map />
      <History />
    </aside>
  </main>
  <footer>
    <span>{game.t.tagline}</span>
    <button onclick={() => (panel = 'about')}>{game.t.about}</button>
    <a href="https://github.com/joshsssn/More-or-Less" rel="noopener">GitHub</a>
  </footer>
{:else if game.status === 'loading'}
  <div class="state">
    <p class="eyebrow">{game.t.loading}</p>
    <div class="progress" class:indeterminate={game.progress === null}>
      <span style:width="{(game.progress ?? 0) * 100}%"></span>
    </div>
    {#if game.progress !== null}
      <p class="pct mono">{Math.round(game.progress * 100)} %</p>
      <p class="sub">{game.t.loadingFirst}</p>
    {/if}
  </div>
{:else}
  <div class="state">
    <p>{game.t.loadError}</p>
    <button class="btn solid" onclick={() => game.retry()}>{game.t.retry}</button>
  </div>
{/if}

{#if panel === 'rules'}
  <Rules onclose={() => (panel = null)} about={() => (panel = 'about')} />
{:else if panel === 'stats'}
  <Stats onclose={() => (panel = null)} />
{:else if panel === 'about'}
  <About onclose={() => (panel = null)} />
{/if}

<style>
  main {
    display: grid;
    grid-template-columns: minmax(0, 1fr);
    gap: 1rem;
    width: min(100%, 620px);
    margin: 0 auto;
    padding: 1.25rem clamp(0.75rem, 3vw, 1.5rem) 2rem;
  }
  .play,
  aside {
    display: flex;
    flex-direction: column;
    gap: 1rem;
    min-width: 0;
  }
  @media (min-width: 1040px) {
    main {
      grid-template-columns: minmax(0, 620px) 330px;
      width: min(100%, 1030px);
      gap: 1.5rem;
      align-items: start;
    }
    aside {
      position: sticky;
      top: 5rem;
    }
  }
  footer {
    display: flex;
    justify-content: center;
    flex-wrap: wrap;
    gap: 0.4rem 1.25rem;
    padding: 0.5rem 1rem 2.5rem;
    font-size: 0.8125rem;
    color: var(--ink-3);
  }
  footer span {
    font-family: var(--serif);
    font-style: italic;
    font-size: 1rem;
    line-height: 1.2;
  }
  footer button,
  footer a {
    color: var(--ink-2);
    text-decoration: underline;
    text-underline-offset: 3px;
  }
  .state {
    display: grid;
    justify-items: center;
    gap: 0.8rem;
    padding: 22vh 1.5rem 0;
    text-align: center;
  }
  .progress {
    width: min(100%, 300px);
    height: 5px;
    border-radius: 3px;
    background: color-mix(in srgb, var(--ink) 10%, transparent);
    overflow: hidden;
  }
  .progress span {
    display: block;
    height: 100%;
    background: var(--ink);
    border-radius: 3px;
    transition: width 0.2s;
  }
  .progress.indeterminate span {
    width: 35% !important;
    animation: slide 1.1s ease-in-out infinite alternate;
  }
  @keyframes slide {
    from {
      transform: translateX(-60%);
    }
    to {
      transform: translateX(245%);
    }
  }
  .pct {
    font-size: 0.8125rem;
    color: var(--ink-2);
  }
  .sub {
    font-size: 0.8125rem;
    color: var(--ink-3);
  }
</style>
