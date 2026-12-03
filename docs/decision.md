# Journal de bord — More or Less

Ce document raconte le projet dans l'ordre où il s'est fait : ce qu'on a essayé, pourquoi, ce que ça a donné, et ce que les retours ont changé. Ce n'est pas un règlement. C'est la mémoire du projet : avant de rouvrir une question, on peut y vérifier si elle a déjà été posée et ce que la mesure avait répondu.

Le jeu est en ligne sur https://joshsssn.github.io/More-or-Less/.

## Lire les chiffres avec prudence

Presque toutes les mesures viennent d'un banc de formules « intuitives » écrites à la main, du type `fer + Paris + monument → Tour Eiffel` : 45 formules au début, 58 ensuite. Il a deux limites.

- Les formules ont été écrites en connaissant la réponse. Elles sont plus faciles que ce qu'un joueur tente réellement.
- Deux seuils du jeu (taille de la zone taboue, masquage des synonymes) ont été réglés sur ce même banc.

Les pourcentages donnent donc une direction fiable, pas une performance garantie. Un second jeu de formules, écrit avant tout entraînement et jamais utilisé pour régler quoi que ce soit, sert de juge pour les modèles entraînés (voir la nuit du 3 au 4 décembre).

---

## 1. Le point de départ

L'idée : un jeu web quotidien, dans l'esprit de Wordle et de Cémantix, bâti sur l'arithmétique des embeddings de mots (`roi − homme + femme ≈ reine`). Une cible est affichée, le joueur écrit une formule de mots reliés par `+` et `−`, et il gagne si le résultat tombe sur la cible, avec le moins de mots possible. C'est un projet pour un cours de NLP for business : l'embedding n'est pas un détail d'implémentation, c'est le sujet.

Le cahier des charges initial fixait :

- un site entièrement statique sur GitHub Pages, sans serveur ni API payante ;
- un moteur en Rust compilé en WebAssembly ;
- un dictionnaire de 50 000 à 65 000 entrées par langue, en français et en anglais ;
- des vecteurs produits par Qwen3-Embedding-4B, avec une consigne d'encodage imposée, réduits à 256 dimensions et quantifiés sur un octet ;
- une « zone d'exclusion » interdisant au joueur les 500 mots les plus proches de la cible ;
- une victoire quand la cible entre dans les 5 premiers résultats.

Plusieurs de ces choix n'ont pas survécu à la mesure. La suite raconte lesquels et pourquoi.

## 2. Soir du 2 décembre : vérifier que l'idée tient avant de coder

La première demande a été explicite : ne pas se lancer tête baissée, et savoir tout de suite si le concept n'avait aucune chance. On a donc commencé par un test de faisabilité au lieu d'écrire le jeu : 25 000 lemmes français et 190 noms propres, encodés avec le petit modèle Qwen 0.6B et la consigne du cahier des charges.

**Ce qui marchait.** Le post-traitement prévu fait son travail : le cosinus moyen entre deux mots au hasard passe de 0,38 à 0,00 après centrage et réduction, et la quantification sur un octet ne dégrade rien de visible. Toutes les cibles avaient au moins une solution.

**Premier problème : l'espace encodait l'orthographe autant que le sens.** `roi + femme − homme` répondait « royale, rosir, rosace ». Les solutions trouvées automatiquement passaient par les lettres : `nappe + croisade → Napoléon`, `juin + jus → Japon`. Les formules qu'un humain écrirait échouaient : `père + espace + méchant` donnait « papa, baba, paternaliste ».

**Second problème : interdire 500 voisins rendait le jeu injouable.** Avec cette zone, le meilleur mot encore autorisé n'avait que 0,21 de similarité avec la cible. Pour « Titanic », il restait « Newton » et « damner ».

| Taille de la zone interdite (sur 25 000 mots) | `A + B` atteint le top 5 | Triplets plausibles gagnants |
|---|---|---|
| 100 voisins | 96 % des cibles | 3,5 % |
| 200 voisins | 65 % | 1,4 % |
| 500 voisins | 6 % | 0,15 % |

Le concept n'était pas condamné, mais pas avec les réglages prévus. À ce moment, le cahier des charges a cessé d'être une contrainte : la consigne est devenue « un jeu qui marche, avec l'embedding et les réglages qu'il faut ».

## 3. Choisir le modèle d'embedding

Pour comparer des candidats, on a écrit le banc de 45 formules intuitives et une mesure de la fuite orthographique (part des plus proches voisins qui partagent les trois premières lettres sans être de la même famille).

### La consigne compte plus que le modèle

Cinq façons d'interroger le petit modèle ont été comparées.

| Consigne (Qwen 0.6B) | Réponse en #1 | Top 5 | Fuite orthographique |
|---|---|---|---|
| Celle du cahier des charges | 7 % | 35 % | 15,9 % |
| Aucune | 12 % | 26 % | 14,5 % |
| Une définition rédigée en français | 9 % | 37 % | 16,6 % |
| Moyenne de quatre formulations | 7 % | 35 % | 19,4 % |
| **« Représente le sens ; ignore l'orthographe et la prononciation »** | **28 %** | **49 %** | **7,5 %** |

Demander explicitement au modèle d'ignorer l'orthographe a quadruplé le taux de réponses exactes. C'est resté le levier le plus rentable de tout le projet.

### Les autres candidats

| Modèle | Réponse en #1 | Top 5 | Rang médian |
|---|---|---|---|
| **Qwen3-Embedding-4B (4-bit), consigne « sens »** | **30 %** | **56 %** | **#5** |
| Qwen3-Embedding-0.6B, même consigne | 28 % | 49 % | #7 |
| Wikipedia2Vec | 15 % | 32 % | #22 |
| multilingual-e5-large | 5 % | 19 % | #60 |
| multilingual-e5-small | 9 % | 16 % | #552 |

- **Wikipedia2Vec** (un word2vec qui apprend dans le même espace les mots et les articles Wikipédia) a été essayé parce que l'arithmétique de mots est native dans word2vec. Sur les mots communs il est excellent (`roi − homme + femme → reine` en #1, presque pas de fuite orthographique). Mais une somme de mots communs n'y atteint presque jamais un nom propre : Harry Potter sortait au rang #8436 pour `magie + école + garçon`. Or les cibles amusantes sont justement des noms propres. Ce premier test était aussi faussé par un bug (« Paris » fusionné avec « Pâris ») et par 11 formules manquantes ; il a été refait plus tard.
- **Les modèles E5 de Microsoft** ont été testés sur suggestion : nettement moins bons, avec deux fois plus de fuite orthographique.
- **Qwen 4B** tient dans 2,66 Go de mémoire graphique en 4-bit et encode 17 000 entrées en 8 minutes sur une RTX 3050 Ti. Il a été retenu.

**Pas de Qwen 8B.** La question s'est posée plus tard. Passer de 0.6B à 4B n'avait fait gagner que 7 points de top 5, bien moins que la consigne. Le 8B ne tient pas dans 4 Go de mémoire graphique. Gain attendu faible, coût élevé : écarté, sans avoir été mesuré.

## 4. Le moteur et les premières règles

Le moteur a été écrit en Rust pendant que les bancs tournaient, puisqu'il ne dépend pas du modèle. Il garde les vecteurs sur un octet par dimension, quantifie la formule sur 16 bits et calcule tous les produits scalaires en entiers, avec des instructions SIMD en WebAssembly. Mesuré dans le navigateur : 1 à 2 millisecondes pour classer les 17 000 entrées. Une recherche exacte suffit, aucun index approximatif n'est nécessaire.

### De 500 voisins interdits à 5 mots tabous

Avec le bon modèle, on a remesuré la zone interdite sur les formules intuitives.

| Voisins interdits | Mots intuitifs devenus interdits | Formules encore jouables |
|---|---|---|
| 0 | 1 % | 42 sur 43 |
| 5 | 15 % | 27 |
| 10 | 23 % | 22 |
| 50 | 48 % | 7 |

Interdire seulement 10 voisins bloque déjà un quart des mots qu'un joueur utilise spontanément. La zone est devenue : la famille du mot cible, plus ses 5 plus proches voisins. Et ces 5 mots sont affichés, à la manière du jeu Taboo : « atteins REINE sans utiliser impératrice, dame… ». Un refus invisible frustre ; un interdit affiché devient un indice.

### Les dérivés des mots saisis

`plombier + jeu + champignon` remplissait le podium de « plomber, plomberie ». Les mots de la même famille qu'un mot de la formule ont été exclus du classement, en plus des mots de la formule eux-mêmes.

## 5. Le dictionnaire

Le cahier des charges visait 55 000 entrées. On est descendu à 17 000, pour trois raisons apparues en regardant les données.

- **Les lemmes rares polluent sans rien apporter.** « rosir », « roussâtre », « entresol » encombraient les résultats et l'autocomplétion. On a gardé 16 000 lemmes courants de Lexique383 (noms, adjectifs, verbes à l'infinitif).
- **Les pages Wikipédia les plus consultées ne sont pas les choses que tout le monde connaît.** Le classement est dominé par des célébrités du moment, et il y manquait Dark Vador, Pikachu, Shrek ou Mario. Deux corrections : ne garder que les articles restés au moins 24 mois dans le top mensuel, et ajouter à la main une liste de 609 icônes (personnages, monuments, œuvres, marques).
- **Lexique383 contient des mots étrangers** issus de sous-titres de films : « black », « hombre », « water » apparaissaient dans les résultats français. Un filtre statistique (comparer les fréquences entre langues) a été essayé et abandonné, parce qu'il supprimait des mots français légitimes comme « four », « muscle » ou « ticket ». Une liste d'exclusion explicite l'a remplacé.

Un incident au passage : l'API de consultations de Wikimedia limite strictement le débit. La première version du script s'est fait bloquer ; elle a été réécrite pour espacer les requêtes et respecter le délai demandé.

## 6. Nuit du 2 au 3 décembre : le premier précalcul

Les vecteurs des deux langues ont été calculés pendant la nuit par une chaîne détachée, reprenable en cas d'interruption. Résultat au matin : 17 102 entrées françaises et 17 242 anglaises, environ 1 500 cibles par langue, 3,8 Mo par pack au lieu des 12 à 16 Mo prévus. La recherche automatique de solutions sortait des formules parlantes : `loup + sauvage → sanglier`, `plage + montagne → dune`, `botte + cuir → soulier`.

On a découvert plus tard que l'ordinateur était entré en veille pendant cette nuit, quelques minutes avant la fin du calcul (voir la section 11).

## 7. Matin du 3 décembre : l'interface et la mise en ligne

- **Nom.** « More or Less », avec « Plus ou moins. » comme signature. Écartés : Vecto (nom de travail, trop technique), Somme Toute (intraduisible), Cosinus, Motéquation.
- **Interface.** Svelte et TypeScript, CSS écrit à la main, polices hébergées avec le site. La direction : papier quadrillé ivoire et encre, bleu pour `+`, vermillon pour `−`, un serif éditorial pour la cible, une police à chasse fixe pour l'équation. Un thème sombre « tableau noir ». Jouable au clavier (taper `+` ou `−` enchaîne le mot suivant) comme au téléphone.
- **Côté NLP.** Une page « comment ça marche » explique le pipeline aux joueurs, et chaque résultat affiche le temps réel de classement dans le navigateur.
- **Dépôt.** Licence « tous droits réservés » : le droit d'auteur protège le code, le nom et l'habillage, pas l'idée du jeu. Tests du moteur, build et déploiement automatiques à chaque envoi.

Avant d'annoncer que ça marchait, le jeu a été piloté dans un vrai navigateur, en local puis sur l'adresse publique : chargement du pack, saisie d'une formule, calcul, sans erreur en console.

## 8. Le premier retour de joueur, et ce qu'il a révélé

Le premier vrai essai a été sévère : sur la cible « Daft Punk », 13 tentatives et un meilleur rang de #80 avec cinq mots pourtant bien choisis (masque, français, platine, électronique, frère). Verdict du joueur : le jeu marche mal.

L'hypothèse a été vérifiée dans l'heure : les noms propres vivent sur un îlot à part.

| | Cosinus moyen |
|---|---|
| Entre deux noms propres pris au hasard | 0,22 |
| Entre deux mots communs | 0,00 |
| Entre un nom propre et un mot commun | −0,02 |

Une somme de mots communs reste donc toujours plus proche d'autres mots communs que d'un nom propre. La formule du joueur battait sans doute tous les autres artistes, mais des dizaines de mots ordinaires passaient devant.

Deux remèdes ont été comparés sur 29 formules visant un nom propre.

| Règle | Cible en #1 | Top 3 | Top 10 | Rang médian |
|---|---|---|---|---|
| Classement dans tout le dictionnaire | 7 % | 14 % | 52 % | #10 |
| Recentrer chaque catégorie sur sa moyenne | 7 % | 17 % | 45 % | #12 |
| **Classer la cible dans sa propre catégorie** | **62 %** | **90 %** | **97 %** | **#1** |

Recentrer ne change rien. Classer un nom propre parmi les noms propres, et un mot commun parmi les mots communs, change tout. Les formules du joueur sur Daft Punk passent de #92 à #14, et `casque + robot + musique + français` de #46 à #6. Les cibles « mots communs » ne sont pas affectées.

C'est un contournement par la règle du jeu : l'écart existe toujours dans l'espace. Le fermer pour de bon est l'un des buts du travail de la nuit suivante.

## 9. Le deuxième retour : « toujours les mêmes mots faciles »

Second reproche, tout aussi juste : certains mots semblent peser cent fois plus que d'autres, et le jeu ressort sans cesse les mêmes mots passe-partout, comme « mer » ou « océan ».

Deux explications classiques ont d'abord été avancées, avec leur correction standard. Les deux ont été testées, et les deux ont échoué.

| Correction testée (58 formules, classement par catégorie) | Cible en #1 | Top 3 | Top 5 |
|---|---|---|---|
| Aucune | 52 % | 76 % | 81 % |
| Pénaliser les mots proches de tout (« hubness ») | 43 % | 66 % | 71 % |
| Score multiplicatif (3CosMul) | 52 % | 79 % | 83 % |

La pénalité de hubness dégrade les résultats ; le score multiplicatif ne change presque rien. Elles ont été abandonnées.

Le vrai mécanisme était plus simple : dans `mer + grand + animal`, le quasi-synonyme d'un seul mot (« océan » pour « mer ») bat le mot qui correspond un peu aux trois (« baleine »). D'où une règle ciblée : un candidat trop proche d'un seul mot de la formule ne compte pas.

| Seuil de masquage | Cible en #1 | Top 3 | Top 5 |
|---|---|---|---|
| Aucun | 52 % | 76 % | 81 % |
| Cosinus > 0,6 | 69 % | 88 % | 91 % |
| **Cosinus > 0,5** | **81 %** | **91 %** | **93 %** |
| Cosinus > 0,4 | 90 % | 95 % | 95 % |

Le seuil 0,5 a été retenu : à 0,4 on masque plus de 200 mots par formule et le podium devient arbitraire. Effet sur les exemples qui posaient problème : `poisson + rose` répond « saumon » en #1 au lieu de « fleur, tulipe, truite », `mer + voleur + bateau` répond « pirate, corsaire ». Tout n'est pas réglé : `mer + petit + rose` laisse « crevette » au-delà du rang 700.

Pour répondre à l'impression que certains mots ne servent à rien, l'interface affiche maintenant, après chaque essai, ce que chaque mot de la formule apporte : sa similarité avec la cible. Le joueur voit lequel remplacer.

Au passage, le seuil de victoire est passé du top 10 au top 5, avec trois médailles (top 5, top 3, rang 1), et seules les cibles abordables peuvent être tirées comme mot du jour : le tout premier, « crevette », était l'une des plus dures.

## 10. Faut-il notre propre modèle ?

Les retours ont ouvert une discussion de fond : au lieu de contourner les défauts de l'espace par des règles, peut-on avoir un embedding fait pour ce jeu ?

**Ce qui a été écarté.**

- *ConceptNet Numberbatch.* Un espace construit à partir d'un graphe de connaissances, qui correspond bien à la façon dont un joueur associe les idées. Refusé sans test : le projet porte sur l'embedding appris sur du texte, pas sur un graphe rédigé à la main.
- *Fine-tuner les poids de Qwen.* Trop lourd pour 4 Go de mémoire graphique, et inutile puisque seul le résultat du modèle sert au jeu.
- *Un modèle prêt à l'emploi.* Une recherche n'a trouvé aucun modèle d'embedding entraîné pour l'arithmétique de mots.

**Le vocabulaire a dû être clarifié.** Une table qui associe un vecteur à chaque mot est un modèle d'embedding à part entière, dit statique : c'est ce qu'est word2vec. Si cette table part de vecteurs existants et non du hasard, le procédé est une *distillation* (le savoir d'un grand modèle est copié dans la table) suivie d'une *spécialisation* (la table est entraînée sur notre tâche). On ne peut donc pas dire qu'on a créé un modèle de zéro. On peut dire qu'on a distillé un grand modèle dans un modèle statique, puis qu'on l'a spécialisé avec un objectif conçu pour le jeu.

**L'objectif d'entraînement est la règle du jeu elle-même** : la somme des vecteurs des mots d'une définition doit avoir le mot défini pour plus proche voisin. « Baleine : très grand mammifère marin » fournit l'exemple `grand + mammifère + marin → baleine`.

**Wikipedia2Vec a été rejugé**, puisque son premier verdict datait d'avant le classement par catégorie. Avec les règles actuelles, sur les mêmes formules :

| Table | Cible en #1 | Top 5 | Noms propres en #1 | Mots communs en #1 |
|---|---|---|---|---|
| Qwen 4B | 81 % | 93 % | 80 % | 82 % |
| Wikipedia2Vec, meilleur réglage | 33 % | 56 % | 37 % | 29 % |

Les règles l'aident (il part de 9 %), pas assez. Trois causes : il travaille sur les formes écrites et non sur les lemmes (« lit » y est surtout le verbe lire, d'où `lit + bébé → cadavre`), il lui manque 366 de nos entrées dont Dark Vador et la plupart des mots composés, et ses noms propres restent mal reliés à leurs descripteurs.

**Ce qui a été décidé.**

- Tester trois points de départ, parce que préparer les données est le seul coût important et qu'il est commun aux trois : les vecteurs de Qwen, ceux de Wikipedia2Vec, et la fusion des deux.
- Avant cela, regarder dans Qwen lui-même : quelle couche lire, et peut-on effacer chirurgicalement l'orthographe et la direction « nom propre ».
- Mettre de côté, avant tout entraînement, 10 % des entrées et toutes les cibles des formules de test.
- Ne garder une table entraînée que si elle bat nettement le pack actuel sur ces données mises de côté et sur des formules nouvelles.
- **Français uniquement.** Chaque étape doit être faite et jugée par langue, et le banc n'existe qu'en français. L'anglais a été retiré du jeu.

## 11. Soir du 3 décembre : remise en ligne, et une veille qu'on n'avait pas vue

Les règles validées (classement par catégorie, synonymes masqués, top 5, apport de chaque mot) ont été déployées en français uniquement, puis vérifiées sur l'adresse publique : les formules du premier joueur sur Daft Punk y donnent maintenant #12, #4 et #1.

Un avertissement du joueur a évité un échec de la nuit : l'écran s'éteint et se verrouille tout seul. Vérification faite dans le journal système, l'ordinateur n'a pas de veille classique mais une « veille moderne », qui se déclenche dès que l'écran s'éteint, après 20 minutes. La nuit précédente, il y était entré à 21 h 36 et n'en était sorti qu'à 3 h 52. Désactiver la mise en veille ne suffisait pas. Pour la nuit, l'extinction de l'écran a été désactivée et un petit processus maintient le système éveillé ; les valeurs d'origine sont notées pour être rétablies à la fin.

## 12. Nuit du 3 au 4 décembre : regarder dans Qwen

Avant de spécialiser quoi que ce soit, on a voulu savoir si le point de départ pouvait être amélioré en intervenant directement sur ce que le modèle produit. Deux examens, sans aucune donnée d'entraînement.

### Quelle couche lire ?

Le jeu utilise la sortie finale de Qwen, qui est entraînée pour retrouver des documents. L'hypothèse : les couches intermédiaires portent une représentation plus conceptuelle, moins liée à la forme du mot. On a extrait l'état de 13 couches pour les 17 101 entrées, transformé chacune en table de 256 dimensions, et noté chaque table sur le banc.

| Couche (sur 36) | Cible en #1 | Top 5 | Fuite orthographique | Cosinus entre deux noms propres |
|---|---|---|---|---|
| 8 | 9 % | 9 % | 5,9 % | 0,55 |
| 16 | 17 % | 19 % | 2,4 % | 0,60 |
| 20 | 19 % | 24 % | 1,9 % | 0,55 |
| 24 | 28 % | 40 % | 2,8 % | 0,44 |
| 28 | 60 % | 81 % | 4,7 % | 0,34 |
| 32 | 76 % | 95 % | 5,7 % | 0,24 |
| **36 (sortie)** | **81 %** | **93 %** | **8,2 %** | **0,22** |

L'hypothèse était fausse pour le jeu : la dernière couche est de loin la meilleure, et la qualité monte presque sans interruption à partir de la couche 24. Deux observations restent intéressantes. La fuite orthographique est la plus faible au milieu du réseau et augmente vers la sortie : c'est en fin de calcul que le modèle « se souvient » de la forme du mot. À l'inverse, l'îlot des noms propres est beaucoup plus marqué au milieu (cosinus 0,60) qu'à la sortie (0,22) : les dernières couches le résorbent en partie, sans le faire disparaître.

On garde donc la sortie finale.

### Effacer un concept au scalpel

Seconde intervention : retirer des vecteurs l'information dont on ne veut pas. La méthode (LEACE, effacement de concept par moindres carrés) calcule en une fois le plus petit changement à appliquer aux vecteurs pour qu'aucun modèle linéaire ne puisse plus y lire un concept donné. On mesure le résultat avec une sonde : un classifieur linéaire entraîné à deviner le concept à partir du vecteur.

**Ce que la sonde lisait avant.** À partir du seul vecteur d'un mot, elle devine sa première lettre dans 91 % des cas (le hasard donnerait 12 %), et si c'est un nom propre dans 99 % des cas. Malgré la consigne « ignore l'orthographe », la forme du mot reste donc très lisible dans l'espace.

| Opération | Directions retirées | Sonde « première lettre » | Cible en #1 | Top 5 | Cosinus entre noms propres |
|---|---|---|---|---|---|
| Aucune | 0 | 91 % | 81 % | 93 % | 0,22 |
| Effacer la première lettre | 25 | 9 % | 72 % | 93 % | 0,12 |
| **Effacer la première lettre et la longueur** | 26 | 9 % | **84 %** | **97 %** | 0,08 |
| Effacer les deux premières lettres et la longueur | 52 | 8 % | 74 % | 93 % | 0,05 |
| Effacer toutes les lettres, la première et la longueur | 52 | 9 % | 81 % | 93 % | 0,01 |
| Effacer « c'est un nom propre » | 1 | 91 % | 72 % | 93 % | 0,00 |

**Ce qu'il faut en retenir.**

- *L'effacement fonctionne au sens technique.* Après l'opération, la sonde retombe au niveau du hasard : l'information a bien disparu de ce qu'un modèle linéaire peut lire.
- *Il ne change presque rien au jeu.* Les écarts entre variantes (72 % à 84 %) correspondent à trois ou quatre formules sur 58 : c'est du bruit. La fuite orthographique mesurée sur les voisins ne baisse que de 8,2 % à 6,9 %, parce que l'essentiel de cette « fuite » tient à des ressemblances de forme plus profondes que la première lettre.
- *L'îlot des noms propres n'est pas une direction.* Retirer la direction « nom propre » ramène bien le cosinus moyen entre noms à 0,00 et aveugle la sonde, mais le classement dans tout le dictionnaire ne s'améliore pas (7 % des noms en #1, comme avant). Les noms ne sont pas simplement décalés le long d'un axe : ils forment un amas de forme plus complexe. C'est cohérent avec l'échec du recentrage par catégorie constaté plus tôt.

La variante « première lettre et longueur » a été gardée comme table de départ, parce qu'elle est la moins mauvaise et qu'elle n'abîme rien. Mais ce n'est pas par là que le jeu s'améliorera, et il aurait été faux d'annoncer le contraire.

## 13. Nuit du 3 au 4 décembre : nos propres tables

### Les données

Chaque entrée du dictionnaire a été reliée à une définition, dont on ne garde que les mots présents dans le dictionnaire, ramenés à leur lemme, hors mots de la même famille et hors remplissage (« action », « manière », « relatif »…).

- Mots communs : le Wiktionnaire français. 15 531 des 15 745 mots y ont une définition.
- Noms propres et expressions : les premières phrases de l'article Wikipédia. 1 328 sur 1 356 en ont une.

Au total 44 486 exemples couvrant 15 832 entrées, avec 5 indices en moyenne. Quelques exemples tirés au hasard : `religion + prière → litanie`, `autorité + absolu → dictature`, `tendre + embûche + piège → insidieux`, `poisson + mer + corps + mince + mâchoire → anchois`. Tout n'est pas propre : une note de grammaire donne `complément + indirect → luire`.

Ces définitions sont nettement plus arides que les formules d'un joueur. Avant tout entraînement, à partir de trois mots de sa définition, la table Qwen ne retrouve le mot défini en première place que dans 2,3 % des cas, et dans le top 5 dans 8 % des cas.

### La séparation des données

Avant d'entraîner, les entrées ont été réparties une fois pour toutes : 80 % pour l'entraînement, 10 % pour choisir les réglages et le moment d'arrêt, 10 % pour le verdict. Les 133 cibles des deux jeux de formules sont exclues des trois.

### Le modèle

Une table statique d'un vecteur de 256 dimensions par entrée, écrite comme `E = normaliser(E0 · M + Δ)`.

- `M` est une transformation commune à toutes les entrées. Elle remodèle l'espace entier, donc ce qu'elle apprend profite aussi aux entrées qu'elle n'a jamais vues comme cibles.
- `Δ` laisse chaque entrée bouger pour son propre compte, sous une pénalité qui la retient près de son point de départ.

L'objectif est la règle du jeu : on tire au hasard 2 à 4 indices d'une définition, on additionne leurs vecteurs, et la cible doit être la plus proche parmi les entrées de sa catégorie.

Un piège a été évité à la conception. Une entrée qui n'est jamais cible pendant l'entraînement (entrée mise de côté, ou sans définition) ne doit pas non plus servir de mauvaise réponse. Sinon le modèle apprend simplement qu'elle n'est jamais la bonne et l'éloigne de tout, ce qui fausserait le verdict et abîmerait le jeu.

### Les trois points de départ

| Table | Contenu |
|---|---|
| A | Qwen, sortie finale, première lettre et longueur effacées |
| B | Wikipedia2Vec. Les 366 entrées qu'il ne connaît pas sont reconstituées à partir de leur vecteur Qwen ; cette reconstitution est médiocre (cosinus 0,47 avec le vrai vecteur sur des entrées connues) |
| C | Les deux vecteurs de chaque entrée accolés, puis réduits à 256 dimensions |

### Premier essai : la table apprend par cœur

Avec les premiers réglages, l'erreur d'entraînement s'effondrait tandis que le score sur les entrées de validation montait à la première époque puis redescendait : la table mémorisait ses exemples au lieu d'apprendre quelque chose de transférable. Ce premier essai était aussi très lent, 95 secondes par époque, parce que les exemples étaient traités un par un. La boucle a été réécrite pour travailler par lots : 2 secondes par époque, ce qui a permis de chercher les réglages sérieusement plutôt qu'au jugé.

Treize réglages ont été comparés sur les entrées de validation.

| Ce qu'on laisse bouger | Meilleur score de validation (mot retrouvé dans le top 5) |
|---|---|
| Rien (table de départ) | 8,0 % |
| La transformation commune `M` seule | 11 % |
| Chaque entrée, fortement retenue | 12 à 13 % |
| Chaque entrée, peu retenue, avec arrêt précoce | 16 à 18 % |

Contre l'intuition de départ, la transformation commune rapporte peu, et c'est le mouvement individuel des vecteurs qui généralise le mieux, à condition d'arrêter très tôt (dès la première époque). L'explication probable : les mots qui servent d'indices reviennent dans des centaines de définitions, donc leur vecteur est ajusté par de très nombreux exemples, et cet ajustement profite ensuite à des cibles jamais vues.

### La définition n'est pas la formule d'un joueur

Retrouver un mot à partir de sa définition est une tâche voisine du jeu, pas le jeu. Pour choisir entre les variantes, on a donc regardé deux choses : les entrées de validation, et le banc de 58 formules d'origine, dont les cibles avaient été exclues de l'entraînement. Le second jeu de formules est resté fermé jusqu'au verdict.

Le résultat a été instructif.

| Table Qwen | Sans masquage des synonymes (#1 / top 5) | Avec la règle du jeu, seuil 0,5 (#1 / top 5) |
|---|---|---|
| De départ | 45 % / 83 % | 84 % / 97 % |
| Entraînée | 67 % / 91 % | 78 % / 97 % |
| Mélange à parts égales des deux | 72 % / 90 % | 88 % / 97 % |

La table entraînée est bien meilleure quand on lui retire la béquille du masquage : l'entraînement a appris à l'espace ce que la règle imposait de l'extérieur. Mais avec la règle, elle n'apporte rien, et fait même un peu moins bien. Intégrer la règle de masquage dans l'objectif d'entraînement a été essayé : cela n'a rien amélioré.

Ce qui marche le mieux est le plus simple : faire la moyenne de la table entraînée et de sa table de départ. Le mélange garde ce que l'entraînement a appris sans perdre ce que la table savait déjà. C'est ce mélange qui a été désigné candidat au déploiement.

### La règle de décision, écrite avant le verdict

Avant d'ouvrir le second jeu de formules, la règle a été consignée dans l'historique du dépôt : le candidat ne remplace le pack en ligne que s'il fait au moins aussi bien sur la première place et sur le top 5, mieux d'au moins 5 points sur l'un des deux, et s'il améliore aussi la recherche par définition sur les entrées mises de côté.

### Le verdict

Trois juges, du plus indépendant au moins indépendant : 66 formules neuves jamais utilisées pour régler quoi que ce soit, 4 308 définitions d'entrées mises de côté, et le banc d'origine.

| Table | Formules neuves, règles du jeu (#1 / top 5) | Formules neuves, tout le dictionnaire, sans masquage (#1 / top 5) | Définitions mises de côté (top 5, rang médian) |
|---|---|---|---|
| **En ligne** (Qwen, sans intervention) | 67 % / 91 % | 26 % / 50 % | 10,2 %, #282 |
| A — Qwen après effacement, non entraînée | 71 % / 88 % | 24 % / 55 % | 10,1 %, #291 |
| A entraînée | 73 % / 89 % | 42 % / 77 % | 19,6 %, #97 |
| **A mélangée (candidat)** | **71 % / 92 %** | 38 % / 67 % | 15,6 %, #144 |
| B — Wikipedia2Vec, non entraînée | 32 % / 52 % | 12 % / 24 % | 7,6 %, #553 |
| B entraînée | 39 % / 62 % | 17 % / 38 % | 14,5 %, #191 |
| C — fusion, non entraînée | 61 % / 80 % | 26 % / 50 % | 11,1 %, #252 |
| C entraînée | 65 % / 86 % | 39 % / 64 % | 21,2 %, #78 |
| C mélangée | 70 % / 88 % | 38 % / 62 % | 17,5 %, #122 |

**Ce que dit ce tableau.**

- *Le chiffre honnête du jeu en ligne est 67 % et 91 %*, pas les 81 % et 93 % du banc d'origine. L'écart mesure exactement le biais annoncé en tête de ce journal : les règles avaient été réglées sur ce banc.
- *L'entraînement améliore réellement l'espace.* Les définitions d'entrées jamais vues sont retrouvées deux fois plus souvent (10 % → 20 %), et sans aucune règle d'aide, la bonne réponse sort première dans 42 % des formules neuves au lieu de 26 %. L'îlot des noms propres et le problème des quasi-synonymes sont en partie résorbés dans les vecteurs eux-mêmes.
- *Sous les règles du jeu, le gain est dans le bruit.* Le candidat fait 71 % contre 67 % en première place et 92 % contre 91 % dans le top 5. Formule par formule, il fait mieux sur 14, moins bien sur 6, et pareil sur 46 ; un test des signes donne p = 0,12. Ce n'est pas un écart qu'on peut affirmer.
- *Wikipedia2Vec ne rattrape pas son retard.* L'entraînement lui fait gagner 7 à 10 points, mais il reste loin derrière, y compris sur les mots communs où on l'attendait. La fusion hérite de sa faiblesse : elle est la meilleure pour retrouver un mot par sa définition (21 %), mais moins bonne que Qwen seul sur les formules.
- *Les gains et les pertes ne sont pas au même endroit.* L'entraînement redresse des cas durs (`lettre + boîte + homme → facteur` passe du rang 881 au rang 103, `argent + voler + banque → braquage` de 57 à 15) et abîme légèrement quelques cas faciles (`école + pause → récréation` de 1 à 2).

**Décision.** La règle fixée à l'avance n'est pas remplie : +4,5 points en première place, +1,5 dans le top 5. Le pack en ligne n'a donc pas été remplacé à ce stade. Les trois tables entraînées sont conservées dans le dossier `models/` du dépôt, avec la table Qwen de départ.

Le classement des trois modèles entraînés, sur les formules neuves avec les règles du jeu : Qwen (73 % / 89 %), fusion (65 % / 86 %), Wikipedia2Vec (39 % / 62 %).

## 14. Matin du 4 décembre : le second tour, celui qui a marché

Au réveil, le bilan du premier tour était clair mais décevant : trois tables entraînées, un espace réellement meilleur, et aucun gain démontrable dans le jeu. La consigne a alors été élargie : pousser aussi haut que possible, avec plus de données et plus d'entraînement, y compris en touchant aux poids de Qwen si nécessaire, à condition que tout reste documenté.

### Un par qui veut de nouveau dire quelque chose

Premier correctif, indépendant du modèle. Depuis le classement par catégorie, le par valait 2 pour 1 479 cibles sur 1 484. Il a été redéfini : c'est le plus petit nombre de mots pour lequel atteindre le rang 1 n'est plus un coup de chance (une part suffisante de formules plausibles y arrive), plafonné à 4. Le seuil a été réglé pour obtenir une répartition utile.

### Un juge plus grand, écrit par quelqu'un qui ne sait rien

Avec 66 formules, un écart de 4 points représente trois formules : on ne peut rien trancher. Un nouveau jeu de 200 formules a donc été commandé à un agent distinct, à qui on n'a donné que la liste des cibles, le dictionnaire et les formules déjà existantes à ne pas réutiliser. Il n'a vu ni table, ni résultat, ni ce journal. Cent noms propres, cent mots communs, toutes les formules vérifiées contre le dictionnaire. Leurs cibles ont été retirées de toutes les données d'entraînement.

Ce juge a d'abord été appliqué aux tables du premier tour, et il a confirmé qu'il ne fallait pas les déployer.

| Table du premier tour | Réponse en #1 | Top 5 | Face au pack en ligne, formule par formule |
|---|---|---|---|
| Pack en ligne | 61 % | 79 % | – |
| Qwen entraînée sur les définitions | 49 % | 74 % | mieux sur 38, moins bien sur 64 |
| Mélange à parts égales | 61 % | 82 % | mieux sur 47, moins bien sur 39 |
| Fusion entraînée | 42 % | 65 % | mieux sur 40, moins bien sur 84 |

Le léger avantage observé sur 66 formules était du bruit. Sur 200, l'entraînement sur les définitions seules *dégrade* le jeu. Et le score honnête du pack en ligne descend encore : 61 % et 79 %, là où le banc d'origine annonçait 81 % et 93 %.

Au passage, une erreur de protocole a été repérée et corrigée : ajouter ce juge rebattait la répartition des entrées mises de côté, de sorte que des entrées vues à l'entraînement se retrouvaient dans le jeu de test. La répartition est maintenant figée une fois pour toutes, et les cibles du juge en sont retirées sans rien rebattre.

### Le diagnostic : une définition n'est pas une association d'idées

Le dictionnaire définit la baleine comme un « mammifère marin de très grande taille ». Un joueur écrit `mer + grand + animal`. L'entraînement apprenait la première langue et on le jugeait sur la seconde.

Trois sources ont été ajoutées.

| Source | Exemples | Nature |
|---|---|---|
| Définitions du Wiktionnaire | 43 182 | Déjà utilisées |
| Introductions Wikipédia des noms propres | 1 304 | Déjà utilisées |
| Listes de mots apparentés du Wiktionnaire (synonymes, termes plus généraux, vocabulaire lié) | 4 778 | Nouveau |
| Introductions Wikipédia des noms communs | 6 524 | Nouveau |
| **Indices « façon joueur » pour chacune des 1 484 cibles** | 7 094 | Nouveau, synthétique |

La dernière source est la plus importante et la plus discutable, donc elle doit être décrite précisément. Pour chaque cible du jeu, un modèle de langue a rédigé quatre formules qu'un joueur pourrait taper et douze associations supplémentaires, selon une consigne conservée dans le dépôt (`pipeline/data/BRIEF_clues.md`). Exemples : pour « matelot », `marin + bateau`, `mer + équipage + bleu` ; pour « cigare », `fumer + Cuba`, `tabac + fumée + riche`. 90 % des mots proposés existent dans le dictionnaire, les autres sont écartés. Ce sont des données écrites par une machine, pas observées chez des joueurs : elles disent ce qu'un modèle de langue croit qu'un joueur écrirait.

### Ce qui a fait la différence

Les formules « façon joueur » des cibles de validation, jamais vues à l'entraînement, ont servi à choisir les réglages, cette fois sous les règles complètes du jeu.

| Table Qwen | Réponse en #1 | Top 5 |
|---|---|---|
| Pack en ligne | 43 % | 58 % |
| Entraînée sur les définitions enrichies, sans indices de joueur | 38 % | 59 % |
| Avec les indices de joueur | 47 % | 67 % |
| Idem, avec la règle de masquage des synonymes dans l'objectif | 51 % | 69 % |
| **Idem, avec une température d'entraînement plus douce** | **55 %** | **71 %** |

Trois enseignements.

- *Les définitions enrichies seules n'apportent toujours rien au jeu.* Ce sont bien les indices de joueur qui comptent.
- *L'objectif doit connaître les règles.* Au premier tour, intégrer le masquage des synonymes à l'entraînement n'avait rien donné. Avec les bonnes données, cela rapporte 4 points : inutile que le modèle dépense son énergie à battre des réponses que le jeu n'affiche jamais.
- *Le mélange avec la table de départ, utile au premier tour, ne l'est plus.* Il diluait un apprentissage qui, cette fois, va dans le bon sens.

Le candidat a été fixé et consigné dans l'historique du dépôt avant d'ouvrir le juge, avec la même règle de décision qu'au premier tour.

### Le verdict du second tour

Sur le juge de 200 formules, dont aucune cible n'a servi à l'entraînement, sous les règles du jeu.

| Table | Réponse en #1 | Top 3 | Top 5 |
|---|---|---|---|
| Pack en ligne | 61 % | 75 % | 79 % |
| **Qwen entraînée avec les indices de joueur** | **80 %** | **88 %** | **92 %** |
| Fusion, même entraînement | 74 % | 86 % | 90 % |
| Wikipedia2Vec, même entraînement | 39 % | 56 % | 63 % |

Formule par formule, la table Qwen fait mieux que le pack en ligne sur 67 formules, moins bien sur 13, pareil sur 120 (test des signes : p inférieur à un milliardième). Sur les 66 formules du premier juge, elle passe de 67 % à 79 % en première place. Sur les formules de joueur des 132 cibles de test, que rien n'avait touché jusque-là, de 41 % à 56 % en première place et de 55 % à 69 % dans le top 5.

La règle demandait 5 points d'écart. Il y en a 19 sur la première place et 13 sur le top 5. La table a été déployée.

**Le classement final des trois points de départ ne change pas** : Qwen, puis la fusion, puis Wikipedia2Vec loin derrière. La fusion n'a jamais dépassé Qwen seul sur les formules ; accoler un espace plus faible à un espace plus fort l'affaiblit.

### Le jeu tel qu'il se joue vraiment

Les juges ci-dessus ignorent une règle : les mots tabous sont refusés. Or l'entraînement rapproche de chaque cible les mots qui la décrivent, donc ces mots deviennent plus souvent tabous. Une simulation a été faite sur les 239 cibles mises de côté : on retire de leurs indices naturels ceux qui sont tabous, on tire des formules au hasard dans ce qui reste, et on applique toutes les règles.

| Table | Indices naturels devenus tabous | Formule de 3 mots : victoire (top 5) | Formule de 3 mots : rang 1 |
|---|---|---|---|
| Pack en ligne | 8 % | 48 % | 29 % |
| Table entraînée, cibles jamais vues | 11 % | 62 % | 42 % |

Le gain résiste à la règle des tabous. Les listes de tabous deviennent aussi plus parlantes. Pour « Godzilla », l'ancien pack interdisait King Kong, Goku, Hulk, Dragon Ball et Yéti ; la table entraînée interdit monstre, King Kong, géant, dinosaure et créature, ce qui ressemble davantage au jeu Taboo qu'on voulait.

### Ce qui est en ligne, et ce qu'on ne sait pas

La table mise en ligne utilise les mêmes réglages, mais entraînée sur toutes les cibles, y compris celles qui avaient été mises de côté pour l'évaluation. C'est la pratique habituelle une fois une méthode validée. Conséquence : les scores annoncés plus haut sont ceux de la version d'évaluation ; pour la version en ligne, il n'existe plus de cible jamais vue sur laquelle la mesurer.

Trois réserves doivent accompagner ce résultat.

- **Le jeu est peut-être devenu trop facile.** Sur les cibles de la simulation, une fois entraînées, 24 % des indices naturels sont tabous, mais une formule de 3 mots tirée des indices restants gagne presque à coup sûr. Ce chiffre est gonflé, puisque ces indices ont servi à l'entraînement, mais il annonce un jeu où l'on gagne souvent au premier essai. Les deux leviers pour le durcir sont dans la configuration du pack : le nombre de mots tabous et le rang exigé pour gagner. Ils n'ont pas été touchés sans retour d'un joueur.
- **Le juge et les données d'entraînement ont le même genre d'auteur.** Les indices comme les 200 formules ont été écrits par des modèles de langue. Un vrai joueur associe peut-être autrement. Seul un retour humain tranchera.
- **Le premier joueur n'a pas encore rejoué.** Ses formules sur « Daft Punk », qui donnaient les rangs 92 et 46 sur la première version, donnent maintenant le rang 1. Mais c'est justement le cas sur lequel tout a été réglé.

Le par a été recalculé pour la nouvelle table, plus exigeant puisque les formules courtes y réussissent mieux : 323 cibles à 2 mots, 808 à 3, 353 à 4.

## 15. Chercher le plafond

Une fois la table en ligne, la consigne restait de pousser. Trois pistes ont été examinées.

### Plus de données du même genre : le plateau est atteint

Une courbe d'apprentissage a d'abord été tracée, en n'utilisant qu'une partie des indices de joueur et en mesurant sur les cibles de validation.

| Part des indices de joueur utilisée | Réponse en #1 | Top 5 |
|---|---|---|
| 0 % (pack précédent) | 43 % | 58 % |
| 25 % | 50 % | 65 % |
| 50 % | 51 % | 70 % |
| 75 % | 54 % | 70 % |
| 100 % | 55 % | 71 % |

La courbe monte encore mais s'aplatit. Une seconde vague a quand même été commandée : six formules de plus par cible, écrites par « un autre joueur » qui devait prendre d'autres angles, et des indices pour 1 500 entrées courantes qui ne sont pas des cibles. Les rédacteurs ont eux-mêmes signalé une qualité inégale : beaucoup de formules ont été assemblées mécaniquement à partir d'une liste de mots, avec des répétitions.

Sur le juge de 200 formules, la table entraînée avec cette seconde vague fait 78 % en première place et 91 % dans le top 5, contre 80 % et 92 % sans elle : mieux sur 19 formules, moins bien sur 27. Aucun gain. Les 1 500 entrées supplémentaires, testées seules, n'apportent rien non plus. La table en ligne n'a donc pas été remplacée, et la seconde vague n'a pas été utilisée pour l'entraînement.

### La seconde vague comme jeu de test

Ces formules servent en revanche à mesurer ce qui se passe réellement dans une partie : la cible est connue du modèle, la formule ne l'est pas. Sur 1 500 formules tirées au hasard, avec toutes les règles et les tabous refusés.

| Table | Formules refusées pour un mot tabou | Parmi les acceptées : rang 1 | Victoire (top 5) | Rang médian |
|---|---|---|---|---|
| Pack précédent | 15 % | 19 % | 36 % | #20 |
| **Table en ligne** | 41 % | **62 %** | **78 %** | **#1** |

C'est la mesure la plus proche du jeu réel dont on dispose, et c'est aussi la plus favorable : le taux de victoire fait plus que doubler. Le pack précédent s'en sortait mal sur ces formules moins évidentes que celles des premiers bancs.

Le prix à payer se lit dans la première colonne : 41 % des formules naturelles contiennent désormais un mot tabou. L'entraînement rapproche de chaque cible ses descripteurs les plus évidents, et ce sont eux qui deviennent tabous. C'est l'esprit du jeu Taboo, et l'interface explique le refus (« tu chauffes, contourne-le »), mais quatre refus sur dix peuvent lasser. Le nombre de mots tabous est un réglage du pack ; le baisser à 3 rendrait le jeu plus permissif et plus facile. Cela n'a pas été changé sans l'avis d'un joueur.

### Toucher aux poids de Qwen : examiné, écarté

La possibilité avait été ouverte explicitement. Elle a été écartée pour une raison de fond. Le dictionnaire du jeu est fermé : 17 101 entrées, pas une de plus. Une table dispose déjà d'une liberté totale sur chacun de ses vecteurs, donc elle peut apprendre tout ce qu'un réglage fin du réseau lui apprendrait sur ces entrées. Réentraîner Qwen lui-même n'aurait d'intérêt que pour produire de bons vecteurs sur des mots absents du dictionnaire, ce qui n'arrive jamais dans ce jeu. Le coût, lui, aurait été réel : un modèle de 4 milliards de paramètres à faire tenir avec ses gradients dans 4 Go de mémoire graphique.

### Ce que la nuit a appris

- **Le facteur limitant n'était ni le modèle ni l'algorithme, mais la nature des données.** Trois modèles de départ, treize réglages, l'effacement de concepts, un entraînement sur 44 000 définitions : rien de tout cela n'a amélioré le jeu. Sept mille exemples écrits dans la langue du joueur ont fait gagner 19 points.
- **Un espace meilleur n'est pas un jeu meilleur.** Le premier tour améliorait toutes les mesures « propres » de l'espace et dégradait le jeu. Il a fallu mesurer sur la tâche réelle, avec les règles réelles, pour s'en apercevoir.
- **Un petit banc ment.** Sur 66 formules, le premier candidat semblait gagner 4 points. Sur 200, il n'en gagnait aucun. Et le pack d'origine valait 61 %, pas les 81 % que le banc de réglage affichait.
- **Fixer la règle de décision avant de regarder a évité une erreur.** Sans elle, le premier candidat aurait été déployé sur la foi d'un écart qui n'existait pas.
- **L'intervention chirurgicale est un bon outil de diagnostic, pas un remède.** Effacer l'orthographe ou la direction « nom propre » prouve que l'information est là et qu'on sait la retirer. Cela n'a pas rendu le jeu meilleur.

## État du projet

- **En ligne** : la table Qwen spécialisée, entraînée sur les définitions et sur la première vague d'indices de joueur. Règles : classement dans la catégorie de la cible, 5 mots tabous, quasi-synonymes masqués, victoire au top 5, par de 2 à 4 mots.
- **Dans le dépôt** : les tables (`models/`), les données d'entraînement synthétiques et leurs consignes (`pipeline/data/`), tous les scripts d'expérience, et ce journal.
- **Ce qui manque** : le retour de vrais joueurs. Tous les juges de ce projet sont des formules écrites par l'auteur ou par des modèles de langue.

## Questions ouvertes

- **Le jeu est-il devenu trop facile, ou trop souvent bloqué par les tabous ?** Deux réglages du pack y répondent (nombre de mots tabous, rang exigé pour gagner). Il faut un avis de joueur avant d'y toucher.
- **Les indices écrits par un modèle ressemblent-ils à ceux d'un humain ?** Collecter les formules réellement tapées permettrait de le vérifier, puis de réentraîner sur de vraies données. Un site statique ne les enregistre pas ; il faudrait un moyen de les remonter.
- **L'anglais** a été retiré pour concentrer l'effort. Toute la méthode est transposable, mais chaque étape devrait être refaite et jugée dans cette langue.
