# Journal des décisions — More or Less

Ce document reprend les décisions prises pendant la conception du jeu, avec pour chacune la raison, la mesure qui la justifie quand il y en a une, et les options écartées. Il sert de mémoire au projet : avant de rouvrir une question, vérifier ici si elle a déjà été tranchée et sur quelle base.

Dernière mise à jour : 3 décembre 2026.

## Le projet en une phrase

Un jeu web quotidien où une cible est affichée et où le joueur écrit une formule de mots reliés par `+` et `−` (`roi − homme + femme ≈ reine`) dont le résultat doit tomber sur la cible, avec le moins de mots possible. Tout repose sur un embedding de mots : c'est le principe du jeu et le sujet du cours (NLP for business).

## Avertissement sur les chiffres

Presque toutes les mesures ci-dessous viennent d'un banc de formules « intuitives » écrites à la main par l'auteur des tests (45 formules au départ, 58 ensuite), comme `fer + Paris + monument → Tour Eiffel`. Ce banc a deux limites :

- les formules ont été écrites en connaissant la réponse, donc elles sont plus faciles que ce qu'un vrai joueur tente ;
- deux seuils (zone taboue, masquage des synonymes) ont été réglés sur ce même banc.

Les pourcentages indiquent donc une direction fiable, pas une performance garantie en jeu. Le seul retour réel de joueur à ce jour a été négatif sur la première version en ligne (voir D11 et D12).

---

## Décisions actées

### D1 — Architecture : tout précalculé, rien sur un serveur

- **Décision.** Les vecteurs sont calculés une fois hors ligne. Le site est statique, hébergé sur GitHub Pages. Le moteur du jeu est en Rust compilé en WebAssembly ; l'interface est en Svelte + TypeScript.
- **Pourquoi.** Contrainte du cours (Rust/WebAssembly pour le moteur) et contrainte de coût (aucun serveur, aucune API payante). L'interface n'avait pas de contrainte de langage : Svelte a été retenu pour la qualité du rendu.
- **Mesure.** Le moteur classe les 17 000 entrées en 1 à 2 ms dans le navigateur, donc une recherche exacte suffit, sans index approximatif.

### D2 — Nom : More or Less

- **Décision.** Le jeu s'appelle « More or Less », avec « Plus ou moins. » comme signature en français.
- **Écarté.** Vecto (nom de travail, trop technique), Somme Toute (intraduisible), Cosinus, Motéquation.

### D3 — Licence : tous droits réservés

- **Décision.** Le dépôt est public mais sans licence d'utilisation.
- **Limite connue.** Le droit d'auteur protège le code, le nom et l'habillage, pas l'idée du jeu. Les données dérivent de Lexique383 et de Wikipédia (CC BY-SA), créditées dans le README.

### D4 — Langue : français uniquement

- **Décision (3 décembre).** Le jeu ne vise plus que le français.
- **Pourquoi.** Concentrer l'effort : chaque étape (dictionnaire, banc de formules, données d'entraînement, validation) doit être faite et jugée par langue, et le banc de formules n'existe qu'en français.
- **Conséquence.** Le pack anglais déjà généré n'est plus maintenu ni proposé. L'interface reste traduisible, mais seule la version française est livrée.

### D5 — Modèle d'embedding de départ : Qwen3-Embedding-4B

- **Décision.** Les vecteurs viennent de Qwen3-Embedding-4B, chargé en 4-bit (2,66 Go de VRAM sur une RTX 3050 Ti de 4 Go, 8 minutes pour 17 000 entrées).
- **Mesure** (45 formules, réponse attendue classée parmi tout le dictionnaire, règles de l'époque) :

| Modèle | Réponse en #1 | Top 5 | Rang médian |
|---|---|---|---|
| **Qwen3-Embedding-4B, consigne « le sens, pas l'orthographe »** | **30 %** | **56 %** | **#5** |
| Qwen3-Embedding-0.6B, même consigne | 28 % | 49 % | #7 |
| Wikipedia2Vec | 15 % | 32 % | #22 |
| Qwen3-Embedding-0.6B, sans consigne | 12 % | 26 % | #36 |
| Qwen3-Embedding-0.6B, consigne du plan initial | 7 % | 35 % | #14 |
| multilingual-e5-large | 5 % | 19 % | #60 |
| multilingual-e5-small | 9 % | 16 % | #552 |

- **Écarté.**
  - *multilingual-e5 (small et large)* : nettement moins bons, et deux fois plus de fuite orthographique.
  - *Qwen 0.6B* : proche du 4B en #1 mais moins bon en top 5 et top 20.
  - *Wikipedia2Vec* : écarté à ce stade parce qu'une somme de mots communs n'atteignait presque jamais un nom propre (Harry Potter au rang #8436). **Ce verdict est rouvert**, voir « Questions ouvertes ».

### D6 — La consigne donnée au modèle : « le sens, pas l'orthographe »

- **Décision.** Chaque entrée est encodée avec la même consigne : représenter ce que le mot signifie et ce à quoi il est associé, en ignorant son orthographe et sa prononciation.
- **Pourquoi.** Avec la consigne générique du plan initial, l'espace encodait autant la forme que le sens : `roi + femme − homme` répondait « royale, rosir, rosace ».
- **Mesure.** Sur le petit modèle, cette seule consigne fait passer la réponse en #1 de 7 % à 28 %, et divise la fuite orthographique par deux (15,9 % → 7,5 %). C'est le levier le plus rentable de tout le projet : il a compté plus que la taille du modèle.
- **Écarté.** Consigne du plan, aucune consigne, définition rédigée en français, moyenne de quatre formulations : tous entre 7 % et 12 % en #1.

### D7 — Pas de Qwen 8B

- **Décision.** On ne passe pas au modèle de 8 milliards de paramètres.
- **Pourquoi.** Le gain attendu est faible et le coût élevé. Passer de 0.6B à 4B n'a fait gagner que 7 points de top 5 (49 % → 56 %), bien moins que la consigne ou les règles de classement. Le 8B ne tient pas dans 4 Go de VRAM : il faudrait plusieurs heures par passage en débordant sur le processeur, ou un GPU loué.
- **Réserve.** Le gain du 8B n'a pas été mesuré, c'est une extrapolation. Comme le grand modèle ne sert qu'une fois (voir D15), l'option reste ouverte si un GPU plus gros devient disponible.

### D8 — Pas de ConceptNet Numberbatch

- **Décision.** Numberbatch est écarté sans être testé.
- **Pourquoi.** C'est un espace construit à partir d'un graphe de connaissances rédigé à la main, pas un embedding appris sur du texte. Le projet est un projet de NLP dont le principe est précisément l'embedding ; s'appuyer sur un graphe de relations sortirait du sujet.

### D9 — Post-traitement : centrage, PCA à 256 dimensions, quantification int8

- **Décision.** On retire le vecteur moyen, on garde 256 composantes principales, on renormalise, puis on stocke un octet par dimension.
- **Pourquoi.** Les vecteurs bruts sont tassés dans un cône : deux mots au hasard ont déjà un cosinus de 0,44, ce qui rend les sommes et différences peu discriminantes.
- **Mesure.** Cosinus moyen entre deux mots au hasard : 0,44 → 0,00. La PCA conserve 80 % de la variance. Le cosinus entre un vecteur et sa version quantifiée est de 0,9999. Le pack pèse 3,8 Mo au lieu des 12 à 16 Mo prévus.
- **Écarté.** Retirer en plus les premières composantes principales (« all-but-the-top ») : aucun gain mesuré.

### D10 — Dictionnaire : 16 000 lemmes, des icônes choisies à la main, des entités durables

- **Décision.** Environ 17 100 entrées : 16 000 lemmes courants (Lexique383 : noms, adjectifs, verbes à l'infinitif), 609 icônes ajoutées à la main (personnages, monuments, œuvres), et les articles Wikipédia restés dans le top mensuel des consultations pendant au moins 24 mois.
- **Pourquoi.**
  - Le plan visait 55 000 entrées. Les lemmes rares polluaient les résultats (« rosir », « roussâtre ») sans rien apporter au joueur.
  - Les pages Wikipédia les plus consultées sont dominées par des célébrités du moment, et il y manquait Dark Vador, Pikachu, Shrek ou Mario. D'où la liste manuelle et le critère de durée.
  - Les sous-titres de films laissent dans Lexique383 des mots anglais, espagnols et italiens (« black », « hombre », « water »), retirés par une liste d'exclusion.
- **Écarté.** Un filtre statistique des mots étrangers par comparaison de fréquences : il supprimait trop de mots français légitimes (« four », « muscle », « ticket »).

### D11 — Zone interdite : 5 mots tabous affichés, et non 500 voisins cachés

- **Décision.** Sont refusés dans une formule : les mots de la même famille que la cible, et ses 5 plus proches voisins, affichés au joueur comme « mots tabous ».
- **Pourquoi.** Le plan interdisait les 500 plus proches voisins. La mesure a montré que cela vide le jeu de tous les mots intuitifs.
- **Mesure.** Interdire seulement 10 voisins bloque déjà 23 % des mots qu'un joueur utilise spontanément et rend la moitié des formules injouables ; à 50 voisins, plus aucune ne gagne.
- **Bénéfice annexe.** Afficher les tabous supprime la frustration d'un refus invisible et donne un indice sur le voisinage de la cible.

### D12 — Classement de la cible dans sa propre catégorie

- **Décision.** Un nom propre (ou une expression) est classé parmi les noms propres ; un mot commun parmi les mots communs.
- **Pourquoi.** Retour du premier joueur sur la version en ligne : 13 essais sur « Daft Punk », meilleur rang #80. La mesure a expliqué pourquoi : les noms propres forment un îlot à part.
- **Mesure.**
  - Cosinus moyen entre deux noms propres : 0,22. Entre deux mots communs : 0,00. Une somme de mots communs reste donc toujours plus proche d'autres mots communs.
  - Sur 29 formules visant un nom propre, la cible en #1 passe de 7 % à 62 %, et le top 10 de 52 % à 97 %.
- **Écarté.** Recentrer chaque catégorie sur sa propre moyenne : aucun effet (7 % en #1, comme avant).
- **Limite.** C'est un contournement par la règle du jeu. L'écart existe toujours dans l'espace ; le fermer pour de bon est l'un des objectifs de D15.

### D13 — Les quasi-synonymes des mots de la formule ne comptent pas

- **Décision.** Un candidat dont le cosinus avec un seul mot de la formule dépasse 0,5 est exclu du classement.
- **Pourquoi.** Deuxième retour du joueur : « il me ressort toujours les mêmes mots faciles ». `mer + grand + animal` répondait « océan, large, eau » : le quasi-synonyme d'un seul mot battait le mot qui correspond un peu à tous.
- **Mesure** (58 formules, classement par catégorie) :

| Règle | Réponse en #1 | Top 3 | Top 5 |
|---|---|---|---|
| Sans masquage | 52 % | 76 % | 81 % |
| Synonymes masqués, seuil 0,5 | **81 %** | **91 %** | **93 %** |

- **Écarté, après test.**
  - *Correction du « hubness »* (pénaliser les mots proches de tout) : dégrade les résultats (top 5 : 81 % → 71 %).
  - *Score multiplicatif (3CosMul)* : quasi sans effet (top 3 : 76 % → 79 %).
- **Limite.** La cible elle-même est exemptée du masquage, ce qui l'avantage. Certaines cibles restent très dures : `mer + petit + rose` laisse « crevette » au-delà du rang 700.

### D14 — Victoire, médailles, par et choix du mot du jour

- **Décision.**
  - Victoire quand la cible est dans le top 5 de sa catégorie. Bronze : top 5, argent : top 3, or : rang 1.
  - Le par est le plus petit nombre de mots pour lequel au moins 8 % des formules plausibles gagnent.
  - Seules les cibles « abordables » peuvent être mot du jour ; les autres restent en mode libre.
- **Pourquoi.** Le premier mot du jour tiré (« crevette ») était l'une des cibles les plus dures : une mauvaise première impression.
- **Constat à traiter.** Avec les règles D12 et D13, le par vaut 2 pour 1 479 cibles sur 1 484. Il ne différencie plus rien et devra être recalibré.

### D15 — Notre propre modèle : une table statique distillée puis spécialisée

- **Décision.** On construit un modèle d'embedding à nous, sous la forme d'une table qui associe un vecteur à chacune des 17 000 entrées, entraînée avec la règle du jeu comme objectif : la somme des vecteurs des mots d'une définition doit avoir le mot défini pour plus proche voisin.
- **Vocabulaire exact.** Une table de vecteurs est un modèle d'embedding « statique », de même nature que word2vec. Comme elle part de vecteurs existants et non du hasard, le procédé est une *distillation* (le savoir d'un grand modèle est copié dans la table) suivie d'une *spécialisation* (la table est entraînée sur notre tâche). On ne peut donc pas dire que le modèle est créé de zéro ; on peut dire qu'il est distillé puis spécialisé avec un objectif conçu pour le jeu.
- **Trois points de départ, testés tous les trois.**

| Table de départ | Atout attendu | Faiblesse attendue |
|---|---|---|
| Vecteurs de Qwen3-Embedding-4B | Connaît les noms propres et la pop culture | Reste d'orthographe, îlot des noms propres |
| Wikipedia2Vec | Arithmétique native sur les mots communs, presque pas de fuite orthographique (3 %) | Noms propres mal placés, entrées manquantes |
| Fusion des deux (vecteurs accolés puis réduits) | Les atouts des deux | À vérifier |

- **Pourquoi tester les trois.** Préparer les données d'entraînement est le seul coût important, et il est commun aux trois. Entraîner une table prend quelques minutes.
- **Écarté.**
  - *Fine-tuner les poids de Qwen lui-même* : trop lourd pour 4 Go de VRAM, et inutile puisque seul son résultat (la table) sert au jeu.
  - *Entraîner un embedding de zéro comme moteur du jeu* : ce serait un word2vec de plus, au niveau de Wikipedia2Vec. Reste envisageable comme point de comparaison pour le rendu, sans décision à ce jour.
- **Conséquence acceptée.** Le vocabulaire est fermé : ajouter un mot impose de repasser par le modèle de départ puis de réentraîner.
- **Garde-fous décidés.** 10 % des entrées et toutes les formules du banc sont exclues de l'entraînement ; le verdict se rend sur ces données mises de côté et sur des formules nouvelles. Si aucune table ne bat nettement le pack actuel, on garde le pack actuel.

### D16 — Retour au joueur : montrer ce que chaque mot apporte

- **Décision.** Après chaque essai, l'interface affiche la similarité de chaque mot de la formule avec la cible.
- **Pourquoi.** Réponse au sentiment que « certains mots valent cent fois plus que d'autres » : le joueur voit lequel de ses mots ne sert à rien et peut le remplacer.

---

## Questions ouvertes

- **Wikipedia2Vec mérite-t-il mieux que son premier verdict ?** Il a été écarté avant la découverte du classement par catégorie (D12), et son premier test était faussé par un bug sur « Paris » et par 11 formules manquantes. Son banc d'essai avec les règles actuelles est en cours.
- **Quelle source de définitions ?** Wiktionnaire pour les mots communs et première phrase de l'article Wikipédia pour les noms propres sont pressentis, sans validation.
- **Faut-il lire une autre couche de Qwen, et effacer les directions d'orthographe et de « nom propre » ?** Trois examens internes du modèle ont été proposés (choix de la couche, effacement de l'orthographe par sonde linéaire, effacement de la direction « nom propre »). Ils amélioreraient le point de départ avant spécialisation. Non décidés.
- **Recalibrer le par** (voir D14).
- **Le banc de formules est écrit par une seule personne.** Il faut des formules venant de vrais joueurs pour juger honnêtement.

## État au 3 décembre

- En ligne (https://joshsssn.github.io/More-or-Less/) : la première version, celle qui a reçu le retour négatif (classement dans tout le dictionnaire, sans masquage).
- Prêt mais pas déployé : moteur et pack français avec D12, D13 et D14 ; interface avec D16.
- Pas commencé : D15.
