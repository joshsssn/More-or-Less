# SPECIFICATION TECHNIQUE COMPLETE — "VECTO" (Jeu Web d'Arithmétique Sémantique)

## 1. VISION DU PROJET & PITCH
Créer un jeu web quotidien et rejouable ("infinite mode"), bilingue (Français / Anglais, espaces séparés), inspiré de l'arithmétique des word embeddings (`Roi - Homme + Femme ≈ Reine`), croisant l'esprit de Wordle, Cémantix et Little Alchemy avec une logique de "Code Golf".

**Concept central ("L'Équation Inversée sans mot de départ") :**
- Seul le **Mot/Concept Cible** est affiché à l'écran (ex: `SORCIER`, `DARK VADOR`, `VAMPIRE`, `TOUR EIFFEL`).
- Il n'y a **aucun mot de départ imposé** : le joueur part d'une équation totalement vierge.
- Le joueur doit construire une formule arithmétique composée de mots ou d'expressions courtes issus d'un dictionnaire pré-calculé, reliés par des opérateurs `+` et `-` (ex: `[Père] + [Espace] + [Sabre laser] - [Gentil]`), afin que le vecteur résultant tombe sur la Cible.
- **Objectif de score :** Atteindre la cible avec la **formule la plus courte possible** (le moins d'opérandes possible), tout en respectant une **Zone d'Exclusion Sémantique et Morphologique** qui interdit tous les mots trop proches de la cible (impossible de faire `Sorcière + Masculin = Sorcier`).

**Contrainte d'infrastructure stricte :**
- **100% Client-Side & Statique :** Hébergement gratuit sur **GitHub Pages**. Zéro serveur backend, zéro appel API payant, zéro modèle de réseau de neurones exécuté dans le navigateur.
- **Séparation Build Offline / Runtime Client :**
  1. **Offline (Python + GPU Local RTX 3050 Ti Laptop 4 Go VRAM) :** Pré-calcul nocturne d'un dictionnaire curé (mots courants + entités pop-culture/Wikipédia) avec `Qwen/Qwen3-Embedding-4B` quantifié en 4-bit, post-traitement isotrope + réduction dimensionnelle à 256D + quantification `int8` binaire compressée.
  2. **Runtime Client (Rust compilé en WebAssembly + Frontend TypeScript moderne) :** Téléchargement unique (avec cache IndexedDB) du pack binaire de la langue choisie (~12-16 Mo), calculs vectoriels et recherche exacte k-NN en moins de 2 ms dans le navigateur.

---

## 2. PIPELINE OFFLINE DE PRÉ-CALCUL (PYTHON — GPU 4 Go VRAM)

### 2.1. Constitution du Dictionnaire Jouable (Par langue : `fr` et `en`)
Construire un script Python automatisé et reproductible qui génère pour chaque langue un vocabulaire propre d'environ **50 000 à 65 000 entrées** :
1. **Socle lexical (~35 000 entrées) :** Lemmes fréquents (noms communs au singulier, adjectifs au masculin singulier, verbes à l'infinitif) extraits de bases ouvertes (ex: Lexique383 / Wiktionnaire pour le FR, WordFreq / WordNet pour l'EN). Filtrer les stop-words grammaticaux purs (`le`, `de`, `avec`, `the`, `of`), les insultes/NSFW, et les flexions redondantes (`mangeons`, `mangera`).
2. **Entités Pop-Culture, Histoire & Géographie (~20 000 entrées) :** Titres d'articles Wikipédia les plus consultés / ayant le plus de liens entrants (FR et EN respectivement) de 1 à 3 mots maximum, nettoyés des parenthèses d'homonymie (ex: garder `Harry Potter`, `Dark Vador`, `Guerre des Étoiles`, `Napoléon`, `Japon`, ` Moyen Âge`, `Sabre laser` ; retirer `*(film, 2001)`).
3. **Séparation des cibles et des briques :** Toutes les ~55 000 entrées sont utilisables comme opérandes par le joueur (et visibles comme résultats k-NN), mais marquer un sous-ensemble curé d'environ **2 000 entrées emblématiques et connues de tous** (`is_target_eligible = true`) pour servir de Cibles quotidiennes ou en mode infini.

### 2.2. Modèle d'Embedding & Contraintes Matérielles (RTX 3050 Ti 4 Go VRAM)
- **Modèle imposé :** `Qwen/Qwen3-Embedding-4B` (Apache 2.0, support multilingue 100+ langues, Matryoshka Representation Learning natif, pooling `last-token`).
- **Chargement VRAM 4 Go :** Charger impérativement avec `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)` (ou fallback GGUF `Q4_K_M` via `llama-cpp-python` si environnement Windows récalcitrant). Consommation cible : ~2.5 Go VRAM. Utiliser des petits `batch_size` (ex: 32 ou 64) avec `torch.inference_mode()` et vidage périodique du cache CUDA + sauvegarde par checkpoints sur disque tous les 5 000 mots pour ne rien perdre en cas d'interruption nocturne.
- **PIÈGE CRITIQUE — Prompt Symétrique Obligatoire :** Ne JAMAIS encoder les cibles sans prompt et les requêtes avec prompt. Dans un jeu d'arithmétique vectorielle, tous les vecteurs doivent habiter exactement la même variété géométrique. Appliquer le **même préfixe d'instruction** à 100% des entrées (FR comme EN) :
  `Instruct: Represent the core semantic meaning, properties, and cultural attributes of this concept or entity.\nQuery: {mot_ou_expression}`
- Extraire l'embedding via **last-token pooling** sur le dernier token non-paddé, puis normaliser $L_2$ en `float32`.

### 2.3. Post-Processing Mathématique ("All-but-the-Top", PCA & Quantization Int8)
Les embeddings issus de LLMs décodeurs souffrent d'anisotropie (cône étroit où deux concepts aléatoires ont déjà une forte similarité cosinus). Pour que l'arithmétique `A - B + C` soit chirurgicale, appliquer dans l'ordre **indépendamment sur le corpus FR et sur le corpus EN** :
1. **Centrage moyen :** Calculer $\vec{\mu} = \frac{1}{N}\sum_{i=1}^N \vec{v}_i$ et remplacer chaque vecteur par $\vec{v}_i' = \vec{v}_i - \vec{\mu}$.
2. **PCA + Suppression des composantes dominantes biaisées (optionnel / Whiten partiel) ou Troncature MRL + PCA à $D = 256$ dimensions :** Projeter de 2560D vers **256 dimensions** via `sklearn.decomposition.PCA(n_components=256)`.
3. **Re-normalisation $L_2$ stricte :** $\hat{v}_i = \frac{\vec{u}_i}{\|\vec{u}_i\|_2}$ de sorte que $\|\hat{v}_i\|_2 = 1.0$.
4. **Quantification symétrique `int8` par vecteur :** Puisque chaque vecteur est unitaire (coordonnées bornées, typiquement dans $[-0.4, +0.4]$), pour chaque vecteur $i$, calculer $m_i = \max_d |\hat{v}_{i,d}|$, mapper linéairement sur $[-127, +127]$ via `q_{i,d} = round(127.0 * v_{i,d} / m_i)` en `int8` (ou stocker une échelle globale après clipping + renormalisation dans Rust à la lecture). **Important :** À la déquantification dans Rust, chaque vecteur doit être remis à norme unitaire $\|\vec{w}_i\|_2 = 1.0$ pour que le produit scalaire soit exactement égal à la similarité cosinus.

### 2.4. Validation Automatique des Cibles ("Solvability & Par Generator")
Écrire un script Python de pré-validation des cibles éligibles :
- Pour chaque cible candidate $T$, vérifier sur un sous-ensemble des 10 000 mots fréquents (hors zone interdite de $T$) s'il existe au moins **5 combinaisons** en 2 ou 3 termes (`A + B`, `A - B`, `A + B - C`, `A + B + C`) qui placent $T$ dans le **Top 10** des plus proches voisins.
- Enregistrer pour chaque cible validée son **"Par"** (nombre d'opérandes minimal connu + 1, typiquement Par 2 ou Par 3) ainsi qu'un indice optionnel (catégorie générale ou l'un des mots d'une solution valide masqué).

### 2.5. Format des Assets Statiques (Compatibilité GitHub Pages)
Respecter strictement les limites de GitHub Pages (< 100 Mo par fichier, < 1 Go total, pas de Git LFS) :
- `public/data/fr/vectors.bin.gz` : Tableau contigu `N * 256` octets (`int8`), compressé Gzip (~11-14 Mo).
- `public/data/fr/vocab.json.gz` : Liste ordonnée des mots affichés + formes normalisées pour la recherche + liste des cibles validées avec leur Par.
- `public/data/en/vectors.bin.gz` et `public/data/en/vocab.json.gz` : Idem pour l'anglais.
- Décompression côté client via l'API Web standard `DecompressionStream('gzip')` et mise en cache persistante dans **IndexedDB** (versionnée par un hash de build) pour ne télécharger les ~13 Mo qu'à la toute première visite.

---

## 3. MOTEUR DE CALCUL & RÈGLES MATHÉMATIQUES (RUST -> WEBASSEMBLY)

Développer un crate Rust léger compilé via `wasm-pack --target web` avec activation explicite de **WASM SIMD128** (`RUSTFLAGS="-C target-feature=+simd128"`).

### 3.1. Formule de Calcul d'une Équation
Une équation valide comporte $k$ termes ($k \ge 2$, maximum recommandé $k \le 6$ pour garder l'esprit puzzle) :
- Le premier terme a implicitement le signe $s_1 = +1$ (ou $-1$ si l'utilisateur le force, mais interdire une équation composée uniquement de signes négatifs).
- Chaque terme $i \in \{1, \dots, k\}$ correspond à un mot unique du dictionnaire de vecteur unitaire $\hat{w}_i$ ($\|\hat{w}_i\|_2 = 1$) et un signe $s_i \in \{+1, -1\}$.
- **Interdiction des doublons dans l'équation :** Un même mot ne peut pas apparaître deux fois dans la même formule (empêche `A + A + A - B` pour biaiser les poids ou `A - A` pour gonfler le score).
- **Vecteur résultant normalisé :**
  $$\vec{R}_{\text{raw}} = \sum_{i=1}^{k} s_i \hat{w}_i, \qquad \hat{R} = \frac{\vec{R}_{\text{raw}}}{\|\vec{R}_{\text{raw}}\|_2}$$
  *(Edge case : si $\|\vec{R}_{\text{raw}}\|_2 < 10^{-6}$, retourner une erreur gracieuse "Vecteur nul / annulation sémantique").*

### 3.2. Le Bouclier Anti-Triche ("Zone d'Exclusion de la Cible")
Lorsqu'une cible $T$ (vecteur $\hat{w}_T$) est active, un mot candidat $W$ choisi par le joueur est **REFUSÉ** avant le calcul s'il enfreint l'une de ces 3 règles :
1. **Exclusion Sémantique (Rayon & Rang k-NN) :** $W$ fait partie des **Top $K_{\text{ban}}$ voisins les plus proches** de $T$ (configurer $K_{\text{ban}} = 500$ par défaut, ajustable) **OU** $\cos(\hat{w}_W, \hat{w}_T) > \tau_{\text{ban}}$ (ex: $\tau_{\text{ban}} = 0.42$ après centrage PCA — à calibrer empiriquement lors du build Python pour bloquer `sorcière`, `magicien`, `baguette`, `Poudlard` pour `Sorcier`, tout en laissant passer `homme`, `forêt`, `secret`, `bâton`, `livre`, `ancien`).
2. **Exclusion Morphologique & Lexicale (Anti-"Sorcière + Masculin") :** Normaliser $W$ et $T$ en minuscules sans accents (NFD ASCII folding). Bloquer $W$ si :
   - $W$ est une sous-chaîne de $T$ ou $T$ est une sous-chaîne de $W$ (pour les mots de $\ge 4$ lettres, ex: interdit d'utiliser `Dark` ou `Vador` pour trouver `Dark Vador`, ou `Tour` pour `Tour Eiffel`).
   - $W$ et $T$ partagent un préfixe commun de $\ge 5$ caractères (bloque la même racine morphologique : `sorcier` / `sorcière` / `sorcellerie`).
   - La distance de Levenshtein normalisée entre $W$ et $T$ (ou l'un des mots composant $T$) est trop faible ($\text{dist} \le 1$ sur mots courts de 4-5 lettres, $\le 2$ sur mots longs).
3. **Feedback UX immédiat sur mot banni :** Si le joueur sélectionne un mot interdit dans l'autocomplétion, ne pas le punir silencieusement : afficher un badge stylé **"🔥 TROP PROCHE DE LA CIBLE (Similarité : XX% / Même famille)"** qui confirme au joueur qu'il chauffe mais qu'il doit contourner le concept !

### 3.3. Recherche k-NN, Exclusion des Inputs et Condition de Victoire
À chaque validation d'équation produisant $\hat{R}$ :
1. Calculer le produit scalaire $\text{sim}(j) = \hat{R} \cdot \hat{w}_j$ pour les $N$ entrées du dictionnaire (boucle SIMD ultra-rapide en Rust).
2. **RÈGLE D'OR WORD2VEC (Exclusion des opérandes) :** Exclure systématiquement du classement des résultats les $k$ mots $w_1, \dots, w_k$ utilisés dans l'équation courante (sinon `Roi - Homme + Femme` retourne très souvent `Roi` en rang #1 !), ainsi que leurs variantes quasi-identiques de préfixe si présentes.
3. **Extraction des résultats retournés au JS :**
   - Le **Top 10** des mots du dictionnaire les plus proches de $\hat{R}$ (avec leur score cosinus converti en température/pourcentage lisible). Le mot #1 est affiché en grand comme **"Résultat de votre équation"** (sauf si la cible est atteinte dans la fenêtre de victoire, auquel cas on célèbre la cible tout en montrant le podium exact).
   - Le **rang exact de la Cible $T$** parmi les $N$ mots (ex: `Rang #42 / 55 000`) et sa similarité exacte $\hat{R} \cdot \hat{w}_T$.
4. **Conditions de Victoire (Paliers) :**
   - **Victoire Validée :** La cible $T$ tombe dans le **Top 5** des résultats de l'équation (`rank_target <= 5`). *(Pourquoi Top 5 et pas uniquement #1 : pour éviter la frustration quand 4 synonymes quasi-exacts se battent à 0.002 près).*
   - **Snipe Parfait (Couronne / Platine) :** La cible $T$ tombe exactement au **Rang #1** (`rank_target == 1`) !
   - Même après une victoire en 4 mots ou au rang #4, le joueur peut continuer à optimiser son équation sur la même partie pour tenter le **Rang #1** ou réduire le nombre de mots (battre le Par).

---

## 4. INTERFACE, UX & DIRECTION ARTISTIQUE (AESTHETIC)

### 4.1. Direction Artistique : "Laboratoire Géométrique Néo-Éditorial"
Éviter absolument le look générique "template IA violet/néon sombre". Viser une esthétique tactile, limpide et iconique à mi-chemin entre un **manuel de mathématiques français élégant** (clin d'œil aux schémas vectoriels LaTeX/TikZ), **NYT Games (Wordle/Connections)** et une **calculatrice Braun de Dieter Rams** :
- **Palette (Mode Clair chaud par défaut + Mode Sombre "Tableau Noir Craie/Obsidienne") :**
  - Clair : Fond papier ivoire subtil (`#F7F5F0`), encre anthracite (`#18181B`), grille millimétrée ultra-légère en arrière-plan.
  - Opérateur `+` : Bleu cobalt franc (`#2563EB`).
  - Opérateur `-` : Vermillon / Corail vif (`#E11D48`).
  - Zone Interdite / Trop proche : Ambre chaud (`#D97706`).
  - Victoire / Cible : Vert émeraude (`#059669`) & Or mat pour le Snipe #1.
- **Typographie :** Titres et cible dans une police Serif éditoriale ou Grotesk géométrique forte (`Instrument Serif` ou `Space Grotesk`), équations et métriques vectorielles en police Monospace nette (`JetBrains Mono`).

### 4.2. Composants & Boucle de Gameplay Écran par Écran
1. **Header minimaliste :** Sélecteur de langue instantané (`FR 🇫🇷` / `EN 🇬🇧`), Sélecteur de mode (`Mot du Jour #XX` déterministe par date UTC vs `Mode Infini / Libre`), bouton `Règles (?)`, bouton `Stats`, switch Dark Mode.
2. **Carte de la Cible (Hero Zone) :**
   - Affiche en grand la cible (ex: **`DARK VADOR`**), le `Par` du jour (ex: `Objectif : 3 mots`), et le compteur du meilleur essai actuel.
   - Un petit radar ou jauge visuelle d'approche sémantique qui s'anime à chaque essai.
3. **Constructeur d'Équation Interactif (Le cœur UX) :**
   - Des "Jetons / Tuiles" manipulables au clavier ET à la souris/tactile : `[ Mot 1 ]  [+]  [ Mot 2 ]  [-]  [ Mot 3 ]`.
   - **Raccourcis clavier fluides (crucial sur Desktop) :** Taper `+` ou `-` dans le champ de saisie valide automatiquement le mot sélectionné dans l'autocomplétion et crée immédiatement le jeton suivant avec le bon opérateur ! `Backspace` sur un champ vide supprime le dernier jeton. `Entrée` lance le calcul.
   - Cliquer sur un opérateur `[+]` le bascule instantanément en `[-]` (et inversement) pour tester des variations en une demi-seconde.
   - **Autocomplétion ultra-rapide (Fuzzy / Prefix search insensible aux accents et majuscules) :** Taper `etoile` propose `Étoile`, `Étoile Noire`, `Guerre des Étoiles`. Afficher une petite icône 🔒/🔥 directement dans le menu déroulant si un mot est dans la Zone d'Exclusion de la cible (ou le révéler au clic pour ne pas spoiler la cible, mais bloquer l'ajout avec une micro-animation shake + explication).
4. **Journal des Essais & Panneau de Résultat (L'Effet "Aha / Fou rire") :**
   - Chaque essai validé s'ajoute dans l'historique avec l'équation complète et ce qu'elle a produit :
     `[Père] + [Espace] + [Méchant]  ≈  EMPEREUR PALPATINE` *(Top 2: Dark Vador 🎯 VICTIME / VICTOIRE ! | Top 3: Kylo Ren)*.
   - Si la cible est encore loin, afficher :
     - Le mot #1 réellement trouvé par le modèle (avec un bouton **"Repartir de l'équation"** en un clic pour juste ajouter `- Politique` à l'essai précédent !).
     - Le badge de progression de la cible : `🎯 Cible classée #38 sur 55 420 (Flèche ↗ +140 places par rapport à l'essai précédent)` + Barre de température.
   - **Micro-visualisation 2D fun :** Un petit graphe SVG minimaliste projetant en 2D la position de la Cible au centre, le cercle pointillé rouge de la "Zone Interdite" autour d'elle, et la trajectoire des essais successifs du joueur qui atterrissent autour !
5. **Écran de Victoire & Partage Social (Viralité type Wordle) :**
   - Récapitulatif du score (Étoiles selon la longueur de la formule par rapport au Par + Bonus Platine si Rang #1).
   - Bouton **"Copier mon équation (Sans Spoiler)"** générant un texte propre pour Discord / X / WhatsApp :
     ```text
     VECTO FR #1 — 🎯 Atteint au Rang #1 !
     Formule en 3 mots (Par 3) ⚡
     🟦 + 🟦 - 🟥 = 🏆 (#1)
     Essais : #412 → #29 → #1
     https://<ton-pseudo>.github.io/vecto/
     ```
   - Possibilité de copier un **Lien de Défi Custom** (`?lang=fr&target_id=1492`) pour défier ses amis sur un mot précis ("Essaie de trouver * Harry Potter* en 2 mots !").

---

## 5. ARCHITECTURE DU REPOSITORY & PLAN D'EXÉCUTION

Organiser le projet en monorepo propre :
```text
/
├── pipeline/                  # Scripts Python de pré-calcul (non déployés sur Pages)
│   ├── 01_build_vocab.py      # Extraction dictionnaire FR/EN + entités Wikipédia nettoyées
│   ├── 02_embed_qwen4b.py     # Inférence Qwen3-Embedding-4B (4-bit NF4, checkpoints, prompt symétrique)
│   ├── 03_postprocess_pca.py  # Centrage moyen, PCA 256D, L2-norm, quantif int8, validation des cibles & Par
│   └── requirements.txt
├── engine-wasm/               # Crate Rust compilé en WebAssembly
│   ├── Cargo.toml             # wasm-bindgen, js-sys, serde
│   └── src/lib.rs             # Déquantification, SIMD dot-product k-NN, filtres morpho/sémantiques
├── web/                       # Application Frontend (Vite + TypeScript + React ou Svelte + Tailwind)
│   ├── public/data/           # Fichiers .bin.gz et vocab.json.gz générés (< 20 Mo par langue)
│   └── src/
│       ├── wasm/              # Bindings générés par wasm-pack
│       ├── storage/           # Cache IndexedDB + DecompressionStream('gzip')
│       └── components/        # Constructeur d'équation, Autocomplete, Graphe 2D, Modal Partage
└── .github/workflows/
    └── deploy.yml             # Build Rust WASM + Build Vite + Déploiement automatique sur GitHub Pages
