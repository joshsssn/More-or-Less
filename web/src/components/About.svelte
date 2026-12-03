<script lang="ts">
  import { game } from '../lib/game.svelte';
  import { formatInt } from '../lib/i18n';
  import Modal from './Modal.svelte';

  let { onclose }: { onclose: () => void } = $props();
  const fr = $derived(game.lang === 'fr');
  const n = $derived(formatInt(game.size, game.lang));

  // Share of 45 hand-written "intuitive" formulas whose expected answer comes out first / in the
  // top 5, and the median rank of that answer. Measured offline (pipeline/spike).
  const BENCH = [
    { model: 'Qwen3-Embedding-4B', note: { fr: 'consigne « le sens, pas l’orthographe »', en: '“meaning, not spelling” instruction' }, first: 30, top5: 56, median: 5, pick: true },
    { model: 'Qwen3-Embedding-0.6B', note: { fr: 'même consigne', en: 'same instruction' }, first: 28, top5: 49, median: 7 },
    { model: 'Wikipedia2Vec', note: { fr: 'word2vec + entités', en: 'word2vec + entities' }, first: 15, top5: 32, median: 22 },
    { model: 'Qwen3-Embedding-0.6B', note: { fr: 'sans consigne', en: 'no instruction' }, first: 12, top5: 26, median: 36 },
    { model: 'Qwen3-Embedding-0.6B', note: { fr: 'consigne générique', en: 'generic instruction' }, first: 7, top5: 35, median: 14 },
    { model: 'multilingual-e5-large', note: { fr: '', en: '' }, first: 5, top5: 19, median: 60 },
    { model: 'multilingual-e5-small', note: { fr: '', en: '' }, first: 9, top5: 16, median: 552 },
  ];
</script>

<Modal title={game.t.about} {onclose} wide>
  <article>
    <p class="lede">
      {#if fr}
        More or Less est un jeu de sémantique vectorielle. Aucun serveur, aucune IA qui tourne en
        direct : tout est précalculé une fois, puis rejoué dans ton navigateur par un moteur écrit
        en Rust.
      {:else}
        More or Less is a game of vector semantics. No server, no AI running live: everything is
        computed once ahead of time, then replayed in your browser by an engine written in Rust.
      {/if}
    </p>

    <ol class="steps">
      <li>
        <span class="k mono">01</span>
        <div>
          <h3>{fr ? 'Des mots aux vecteurs' : 'From words to vectors'}</h3>
          <p>
            {#if fr}
              Chaque entrée du dictionnaire ({n} mots et noms propres) passe dans un modèle
              d’embedding, Qwen3-Embedding-4B, qui la transforme en un point d’un espace à
              2 560 dimensions. Deux concepts proches par le sens donnent deux points proches.
            {:else}
              Every dictionary entry ({n} words and names) goes through an embedding model,
              Qwen3-Embedding-4B, which turns it into a point in a 2,560-dimensional space. Two
              concepts close in meaning give two points close together.
            {/if}
          </p>
        </div>
      </li>
      <li>
        <span class="k mono">02</span>
        <div>
          <h3>{fr ? 'Redresser l’espace' : 'Straightening the space'}</h3>
          <p>
            {#if fr}
              Bruts, ces vecteurs sont tassés dans un cône étroit : deux mots pris au hasard ont déjà
              une similarité cosinus de <b class="mono">0,44</b>. On retire leur moyenne, puis une
              analyse en composantes principales garde les 256 directions les plus informatives.
              La similarité moyenne tombe à <b class="mono">0,00</b> : les sommes et les différences
              prennent enfin un sens.
            {:else}
              Raw, these vectors are packed in a narrow cone: two random words already have a cosine
              similarity of <b class="mono">0.44</b>. We subtract their mean, then a principal
              component analysis keeps the 256 most informative directions. The average similarity
              drops to <b class="mono">0.00</b>: sums and differences finally mean something.
            {/if}
          </p>
        </div>
      </li>
      <li>
        <span class="k mono">03</span>
        <div>
          <h3>{fr ? 'Compresser quarante fois' : 'Compressing forty times'}</h3>
          <p>
            {#if fr}
              Chaque coordonnée est arrondie sur un octet. Un mot pèse 256 octets au lieu de
              10 240, et le dictionnaire entier se télécharge en 3,8 Mo. La perte est invisible :
              la similarité entre un vecteur et sa version compressée est de
              <b class="mono">0,9999</b>.
            {:else}
              Each coordinate is rounded to one byte. A word weighs 256 bytes instead of 10,240, and
              the whole dictionary downloads in 3.8 MB. The loss is invisible: the similarity
              between a vector and its compressed version is <b class="mono">0.9999</b>.
            {/if}
          </p>
        </div>
      </li>
      <li>
        <span class="k mono">04</span>
        <div>
          <h3>{fr ? 'Calculer chez toi' : 'Computing on your side'}</h3>
          <p>
            {#if fr}
              Ta formule additionne et soustrait des vecteurs. Le moteur, compilé en WebAssembly
              avec des instructions SIMD, compare ensuite le résultat aux {n} entrées et les classe
              toutes, en une à deux millisecondes. C’est une recherche exacte, sans index
              approximatif.
            {:else}
              Your formula adds and subtracts vectors. The engine, compiled to WebAssembly with SIMD
              instructions, then compares the result to all {n} entries and ranks every one of
              them, in a millisecond or two. It is an exact search, with no approximate
              index.
            {/if}
          </p>
        </div>
      </li>
    </ol>

    <h3 class="section">{fr ? 'Choisir le modèle' : 'Choosing the model'}</h3>
    <p>
      {#if fr}
        Sept candidats ont été notés sur 45 formules écrites à la main, comme
        « roi − homme + femme » ou « fer + Paris + monument ». La question : où tombe la réponse
        qu’un humain attend ?
      {:else}
        Seven candidates were scored on 45 hand-written formulas, such as “king − man + woman” or
        “iron + Paris + monument”. The question: where does the answer a human expects land?
      {/if}
    </p>
    <div class="tablewrap">
      <table class="mono">
        <thead>
          <tr>
            <th>{fr ? 'Modèle' : 'Model'}</th>
            <th>{fr ? 'Rang 1' : 'Rank 1'}</th>
            <th>Top 5</th>
            <th>{fr ? 'Rang médian' : 'Median rank'}</th>
          </tr>
        </thead>
        <tbody>
          {#each BENCH as row (row.model + row.note.en)}
            <tr class:pick={row.pick}>
              <td>
                {row.model}
                {#if row.note[game.lang]}<small>{row.note[game.lang]}</small>{/if}
              </td>
              <td>{row.first} %</td>
              <td>{row.top5} %</td>
              <td>#{row.median}</td>
            </tr>
          {/each}
        </tbody>
      </table>
    </div>
    <p>
      {#if fr}
        La leçon principale : la consigne donnée au modèle compte plus que sa taille. Demander
        explicitement d’ignorer l’orthographe fait passer le petit modèle de 7 % à 28 % de
        réponses exactes. Sans cela, « roi − homme + femme » renvoie « royale » et « rosace »,
        des mots qui ressemblent à « roi » au lieu de « reine ».
      {:else}
        The main lesson: the instruction given to the model matters more than its size. Explicitly
        asking it to ignore spelling takes the small model from 7% to 28% exact answers. Without
        it, “king − man + woman” returns words that merely look like “king” instead of “queen”.
      {/if}
    </p>

    <h3 class="section">{fr ? 'Ce que les premiers joueurs ont cassé' : 'What the first players broke'}</h3>
    <p>
      {#if fr}
        La première version classait la cible parmi tout le dictionnaire, et elle était injouable
        dès que la cible était un nom propre. La mesure a montré pourquoi : deux noms propres pris
        au hasard ont une similarité de <b class="mono">0,22</b>, deux mots communs de
        <b class="mono">0,00</b>. Les noms forment un îlot à part, qu’une somme de mots communs
        n’atteint jamais. Depuis, une cible est classée parmi les entrées de sa catégorie.
      {:else}
        The first version ranked the target against the whole dictionary, and it was unplayable
        whenever the target was a name. Measuring showed why: two random names have a similarity
        of <b class="mono">0.22</b>, two common words <b class="mono">0.00</b>. Names form an
        island of their own, which a sum of common words never reaches. A target is now ranked
        among the entries of its own category.
      {/if}
    </p>
    <p class="gap">
      {#if fr}
        Deuxième défaut : « mer + grand + animal » répondait « océan, large, eau ». Le quasi-synonyme
        d’un seul mot battait le mot qui correspond un peu à tous. Les quasi-synonymes de ta formule
        ne comptent donc plus. Sur 58 formules de test, la réponse attendue sort première dans
        <b class="mono">81 %</b> des cas, contre <b class="mono">52 %</b> avant. Deux corrections
        classiques, la pénalité de « hubness » et le score multiplicatif, ont été essayées et
        écartées : elles n’amélioraient rien.
      {:else}
        Second flaw: “sea + big + animal” answered “ocean, large, water”. The near-synonym of a
        single word beat the word that matches all of them a little. Near-synonyms of your formula
        no longer count. On 58 test formulas, the expected answer now comes first
        <b class="mono">81%</b> of the time, against <b class="mono">52%</b> before. Two textbook
        fixes, hubness correction and multiplicative scoring, were tried and dropped: they
        improved nothing.
      {/if}
    </p>

    <h3 class="section">{fr ? 'Pourquoi c’est utile ailleurs' : 'Why it matters elsewhere'}</h3>
    <p>
      {#if fr}
        Le même enchaînement, embedding, réduction, compression, recherche de voisins, est celui
        d’un moteur de recherche sémantique, d’un système de recommandation ou de la mémoire d’un
        assistant. Ici il tient dans un site statique gratuit, sans une seule requête payante.
      {:else}
        The same chain, embedding, reduction, compression, nearest-neighbour search, powers
        semantic search engines, recommender systems and assistant memory. Here it fits in a free
        static site, without a single paid request.
      {/if}
    </p>
  </article>
</Modal>

<style>
  article {
    font-size: 0.9375rem;
    color: var(--ink-2);
  }
  p {
    text-wrap: pretty;
  }
  .gap {
    margin-top: 0.7rem;
  }
  .lede {
    font-family: var(--serif);
    font-size: 1.3rem;
    line-height: 1.3;
    color: var(--ink);
  }
  b {
    color: var(--ink);
    font-weight: 600;
  }
  .steps {
    margin: 1.3rem 0 0;
    padding: 0;
    list-style: none;
    display: grid;
    gap: 1rem;
  }
  .steps li {
    display: grid;
    grid-template-columns: 2.2rem 1fr;
    gap: 0.5rem;
  }
  .k {
    font-size: 0.75rem;
    color: var(--plus);
    font-weight: 600;
    padding-top: 0.2rem;
  }
  h3 {
    font-size: 0.9375rem;
    font-weight: 650;
    color: var(--ink);
  }
  .section {
    margin: 1.6rem 0 0.4rem;
    padding-top: 1.1rem;
    border-top: 1px dashed var(--rule);
    font-family: var(--serif);
    font-weight: 400;
    font-size: 1.35rem;
  }
  .tablewrap {
    margin: 0.8rem 0;
    overflow-x: auto;
  }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.75rem;
  }
  th,
  td {
    padding: 0.4rem 0.5rem;
    text-align: right;
    white-space: nowrap;
    border-bottom: 1px solid var(--rule);
  }
  th:first-child,
  td:first-child {
    text-align: left;
    white-space: normal;
  }
  th {
    font-weight: 500;
    color: var(--ink-3);
    font-size: 0.6875rem;
    letter-spacing: 0.06em;
    text-transform: uppercase;
  }
  td small {
    display: block;
    font-family: var(--sans);
    font-size: 0.75rem;
    color: var(--ink-3);
  }
  tr.pick td {
    color: var(--ink);
    font-weight: 600;
    background: var(--win-soft);
  }
</style>
