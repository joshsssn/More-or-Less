<script lang="ts">
  import { flip } from 'svelte/animate';
  import { scale } from 'svelte/transition';
  import { game, type Sign, type Suggestion } from '../lib/game.svelte';

  let query = $state('');
  let active = $state(0);
  let focused = $state(false);
  let input: HTMLInputElement;
  let box: HTMLDivElement;

  const suggestions = $derived(game.suggest(query));
  const open = $derived(focused && query.trim().length > 0);
  const canCompute = $derived(game.terms.length >= 2);

  $effect(() => {
    void suggestions;
    active = 0;
  });

  // a refused word makes the formula flinch
  let lastNotice = 0;
  $effect(() => {
    const n = game.notice;
    if (n && n.key !== lastNotice) {
      lastNotice = n.key;
      box?.animate(
        [{ transform: 'translateX(0)' }, { transform: 'translateX(-5px)' }, { transform: 'translateX(4px)' }, { transform: 'translateX(-2px)' }, { transform: 'translateX(0)' }],
        { duration: 280, easing: 'ease-out' },
      );
    }
  });

  // new puzzle: start typing straight away on desktop (on touch, wait for a tap)
  $effect(() => {
    void game.target?.id;
    query = '';
    if (matchMedia('(pointer: fine)').matches) input?.focus();
  });

  function commit(s: Suggestion | undefined = suggestions[active]): boolean {
    if (!s) return false;
    if (!game.addTerm(s)) return false;
    query = '';
    return true;
  }

  function operator(sign: Sign) {
    if (query.trim()) {
      if (commit()) game.pendingSign = sign;
    } else {
      game.pendingSign = sign;
    }
  }

  function compute() {
    if (query.trim() && !commit()) return;
    game.submit();
    input?.focus({ preventScroll: true });
  }

  function onkeydown(e: KeyboardEvent) {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    switch (e.key) {
      case '+':
        e.preventDefault();
        operator(1);
        break;
      case '-':
      case '−':
        e.preventDefault();
        operator(-1);
        break;
      case 'Enter':
        e.preventDefault();
        if (query.trim()) commit();
        else if (canCompute) compute();
        break;
      case 'Tab':
        if (query.trim() && suggestions.length) {
          e.preventDefault();
          commit();
        }
        break;
      case 'Backspace':
        if (!query && game.terms.length) {
          e.preventDefault();
          game.removeTerm(game.terms.length - 1);
        }
        break;
      case 'ArrowDown':
        e.preventDefault();
        active = Math.min(active + 1, suggestions.length - 1);
        break;
      case 'ArrowUp':
        e.preventDefault();
        active = Math.max(active - 1, 0);
        break;
      case 'Escape':
        query = '';
        break;
    }
  }

  const tag = (ban: number) => [null, game.t.tagTaboo, game.t.tagFamily, game.t.tagTarget][ban];
</script>

<section class="builder">
  <!-- svelte-ignore a11y_click_events_have_key_events, a11y_no_static_element_interactions -->
  <div class="formula" class:focused bind:this={box} onclick={() => input?.focus()}>
    {#each game.terms as term, i (term.id)}
      <span class="term" animate:flip={{ duration: 220 }} in:scale={{ duration: 180, start: 0.85 }}>
        <button
          class="sign"
          class:minus={term.sign === -1}
          class:lead={i === 0 && term.sign === 1}
          aria-label={term.sign === 1 ? '+' : '−'}
          onclick={(e) => (e.stopPropagation(), game.toggleSign(i))}>{term.sign === 1 ? '+' : '−'}</button
        >
        <span class="word" class:minus={term.sign === -1}>
          {term.word}
          <button class="remove" aria-label="×" onclick={(e) => (e.stopPropagation(), game.removeTerm(i))}>×</button>
        </span>
      </span>
    {/each}

    <span class="entry">
      {#if game.terms.length > 0 || game.pendingSign === -1}
        <button
          class="sign pending"
          class:minus={game.pendingSign === -1}
          aria-label={game.pendingSign === 1 ? '+' : '−'}
          onclick={(e) => (e.stopPropagation(), (game.pendingSign = game.pendingSign === 1 ? -1 : 1), input?.focus())}
          >{game.pendingSign === 1 ? '+' : '−'}</button
        >
      {/if}
      <input
        bind:this={input}
        bind:value={query}
        {onkeydown}
        onfocus={() => (focused = true)}
        onblur={() => (focused = false)}
        placeholder={game.terms.length ? game.t.placeholderNext : game.t.placeholderFirst}
        autocomplete="off"
        autocapitalize="off"
        autocorrect="off"
        spellcheck="false"
        enterkeyhint="done"
        role="combobox"
        aria-expanded={open}
        aria-controls="suggestions"
        aria-autocomplete="list"
      />
    </span>

    {#if open}
      <ul class="suggestions" id="suggestions" role="listbox">
        {#each suggestions as s, i (s.id)}
          <li role="option" aria-selected={i === active}>
            <!-- pointerdown keeps the focus in the input, so the list stays open -->
            <button
              class:active={i === active}
              class:banned={s.ban > 0}
              onpointerdown={(e) => (e.preventDefault(), commit(s))}
              onpointerenter={() => (active = i)}
            >
              <span>{s.word}</span>
              {#if s.ban}<em>{tag(s.ban)}</em>{/if}
            </button>
          </li>
        {:else}
          <li class="none">{game.t.noMatch}</li>
        {/each}
      </ul>
    {/if}
  </div>

  <div class="under">
    {#if game.notice}
      {#key game.notice.key}
        <p class="notice" class:warm={game.notice.tone === 'warm'} role="status">{game.notice.text}</p>
      {/key}
    {:else}
      <p class="hint">{game.t.keysHint}</p>
    {/if}
    <div class="actions">
      <button class="btn quiet" disabled={!game.terms.length} onclick={() => (game.clear(), input?.focus())}>
        {game.t.clear}
      </button>
      <button class="btn solid" disabled={!canCompute} onclick={compute}>
        <span class="eq mono">=</span>
        {game.t.compute}
      </button>
    </div>
  </div>
</section>

<style>
  .formula {
    position: relative;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.5rem 0.35rem;
    min-height: 64px;
    padding: 0.7rem 0.8rem;
    background: var(--sheet);
    border: 1.5px solid var(--ink);
    border-radius: 10px;
    cursor: text;
    transition: box-shadow 0.2s;
  }
  .formula.focused {
    box-shadow: 0 0 0 3px color-mix(in srgb, var(--plus) 22%, transparent);
  }
  .term,
  .entry {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
  }
  .entry {
    flex: 1 1 9rem;
    min-width: 7rem;
  }
  .sign {
    flex: none;
    width: 30px;
    height: 30px;
    border-radius: 50%;
    display: grid;
    place-items: center;
    font-family: var(--mono);
    font-size: 1.125rem;
    font-weight: 600;
    line-height: 1;
    color: #fff;
    background: var(--plus);
    transition:
      background-color 0.18s,
      transform 0.18s var(--ease);
  }
  .sign.minus {
    background: var(--minus);
  }
  :global([data-theme='dark']) .sign {
    color: #10131a;
  }
  .sign:active {
    transform: scale(0.88) rotate(90deg);
  }
  /* a leading plus is implied: keep it available but out of the way */
  .sign.lead {
    width: 18px;
    background: none;
    color: var(--ink-3);
    font-size: 0.9375rem;
  }
  .sign.pending {
    background: none;
    color: var(--plus);
    box-shadow: inset 0 0 0 1.5px currentColor;
  }
  .sign.pending.minus {
    color: var(--minus);
  }
  .word {
    display: inline-flex;
    align-items: center;
    gap: 0.15rem;
    padding: 0.28rem 0.3rem 0.28rem 0.7rem;
    border-radius: var(--radius);
    font-family: var(--mono);
    font-size: 0.9375rem;
    font-weight: 500;
    background: var(--plus-soft);
    color: var(--ink);
    white-space: nowrap;
    transition: background-color 0.18s;
  }
  .word.minus {
    background: var(--minus-soft);
  }
  .remove {
    width: 24px;
    height: 24px;
    border-radius: 4px;
    color: var(--ink-3);
    font-size: 1.05rem;
    line-height: 1;
  }
  @media (hover: hover) {
    .remove:hover {
      color: var(--ink);
      background: color-mix(in srgb, var(--ink) 10%, transparent);
    }
  }
  input {
    flex: 1;
    min-width: 0;
    width: 100%;
    height: 34px;
    padding: 0 0.2rem;
    border: 0;
    outline: 0;
    background: none;
    font-family: var(--mono);
    font-size: 1rem;
  }
  input::placeholder {
    color: var(--ink-3);
  }

  .suggestions {
    position: absolute;
    z-index: 4;
    left: -1.5px;
    right: -1.5px;
    top: calc(100% + 6px);
    margin: 0;
    padding: 4px;
    list-style: none;
    background: var(--sheet);
    border: 1.5px solid var(--ink);
    border-radius: 10px;
    box-shadow: 0 14px 30px -12px color-mix(in srgb, var(--ink) 35%, transparent);
  }
  .suggestions button {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 1rem;
    width: 100%;
    padding: 0.5rem 0.65rem;
    border-radius: 6px;
    text-align: left;
    font-family: var(--mono);
    font-size: 0.9375rem;
  }
  .suggestions button.active {
    background: color-mix(in srgb, var(--plus) 13%, transparent);
  }
  .suggestions button.banned span {
    color: var(--ink-3);
    text-decoration: line-through;
  }
  .suggestions em {
    font-family: var(--sans);
    font-style: normal;
    font-size: 0.75rem;
    font-weight: 600;
    color: var(--warm);
  }
  .none {
    padding: 0.5rem 0.65rem;
    color: var(--ink-3);
    font-size: 0.875rem;
  }

  .under {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 0.75rem 1rem;
    margin-top: 0.7rem;
  }
  .hint,
  .notice {
    font-size: 0.8125rem;
    color: var(--ink-3);
    text-wrap: pretty;
  }
  .notice {
    color: var(--minus);
    font-weight: 500;
    animation: pop 0.25s var(--ease);
  }
  .notice.warm {
    color: var(--warm);
  }
  @keyframes pop {
    from {
      opacity: 0;
      transform: translateY(-3px);
    }
  }
  .actions {
    display: flex;
    gap: 0.5rem;
    flex: none;
  }
  .eq {
    font-size: 1.1rem;
    line-height: 1;
  }
  @media (max-width: 640px) {
    .under {
      flex-direction: column-reverse;
      align-items: stretch;
    }
    .actions .solid {
      flex: 1;
    }
    .hint {
      display: none;
    }
  }
</style>
