# Plan d'action — More or Less

Figé le 3 décembre 2026. Les raisons des choix sont dans [decision.md](decision.md) ; ce document ne dit que quoi faire, dans quel ordre, et comment savoir que c'est fait.

Périmètre : **français uniquement** (décision D4).

## Objectif

Remplacer le pack de vecteurs actuel par notre propre modèle d'embedding, une table statique distillée puis spécialisée pour l'arithmétique de mots (décision D15), à condition qu'il soit mesurablement meilleur. En attendant, remettre en ligne une version jouable.

## Étapes

### 1. Remettre le jeu d'aplomb en ligne

- Déployer les règles déjà validées : classement dans la catégorie de la cible (D12), quasi-synonymes masqués (D13), victoire au top 5 et mots du jour abordables (D14), apport de chaque mot affiché (D16).
- Retirer l'anglais : pack, sélecteur de langue.
- **Fait quand** : la version en ligne applique ces règles, vérifié dans un navigateur sur l'adresse publique, et le joueur a rejoué.
- **Durée** : une demi-heure.

### 2. Finir la mesure de Wikipedia2Vec

- Le noter sur le banc de 58 formules avec les règles actuelles, à égalité avec Qwen.
- Compter les entrées de notre dictionnaire qui n'y ont pas de vecteur.
- **Fait quand** : un tableau Qwen contre Wikipedia2Vec, mêmes formules, mêmes règles, ajouté à decision.md.

### 3. Construire les données d'entraînement

- Mots communs : définitions du Wiktionnaire français.
- Noms propres et expressions : première phrase de l'article Wikipédia.
- Transformer chaque définition en exemple `indices → cible` : ne garder que les mots présents dans notre dictionnaire, hors famille du mot défini.
- **Mise de côté, avant tout entraînement** : 10 % des entrées tirées au hasard, et toutes les cibles des formules du banc. Ces données ne servent qu'au verdict.
- **Fait quand** : un fichier d'exemples avec le nombre d'entrées couvertes, le nombre moyen d'indices par entrée, et la liste des entrées sans définition exploitable.
- **Durée** : 1 à 2 heures. C'est le gros morceau.

### 4. Préparer les trois tables de départ

| Table | Source |
|---|---|
| A | Vecteurs de Qwen3-Embedding-4B (déjà calculés) |
| B | Wikipedia2Vec, aligné sur notre dictionnaire |
| C | Fusion : vecteurs A et B accolés, puis réduits |

- Les entrées absentes de Wikipedia2Vec sont signalées ; dans C elles reposent sur Qwen seul.
- **Fait quand** : trois tables de même forme, notées toutes les trois sur le banc avant entraînement. Ce sont les scores de référence.

### 5. Entraîner chaque table

- Objectif : la somme des vecteurs des indices doit avoir la cible pour plus proche voisin, parmi les entrées de sa catégorie.
- Une contrainte retient chaque vecteur près de son point de départ, pour que la table ne perde pas ce qu'elle savait.
- Les trois entraînements tournent en parallèle, avec une progression visible en temps réel.
- **Fait quand** : pour chaque table, une courbe d'apprentissage sur les données d'entraînement et sur les données mises de côté.

### 6. Rendre le verdict

- Juger sur trois choses, dans cet ordre : les entrées mises de côté, les 58 formules du banc, et une série de formules nouvelles jamais utilisées pour régler quoi que ce soit.
- Comparer les six tables : A, B, C avant et après entraînement.
- **Règle de décision** : la meilleure table remplace le pack actuel seulement si elle le bat nettement sur les données mises de côté et sur les formules nouvelles. Sinon on garde le pack actuel, et le comparatif reste un résultat du projet.
- Si une table gagne : régénérer le pack, recalibrer le par (qui vaut aujourd'hui 2 pour presque toutes les cibles), redéployer, mettre à jour decision.md, le README et la page « comment ça marche ».

## Durée totale

Une demi-heure pour l'étape 1, une demi-journée pour les étapes 2 à 6.

## À trancher

| Question | Recommandation |
|---|---|
| Faire l'étape 1 d'abord, ou tout d'un bloc ? | L'étape 1 d'abord : le retour du joueur sur les nouvelles règles dira si le reste vaut l'effort. |
| Faire les trois examens internes de Qwen (lire une autre couche, effacer l'orthographe par sonde linéaire, effacer la direction « nom propre ») ? | Oui, entre les étapes 2 et 3 : 30 à 40 minutes, et ils améliorent la table A avant spécialisation. |

## Hors périmètre

- L'anglais.
- Qwen 8B, ConceptNet Numberbatch, le fine-tuning des poids de Qwen (écartés, voir decision.md).
- Entraîner un embedding de zéro : envisageable comme point de comparaison pour le rendu, non planifié.

## Risques

- **Sur-apprentissage.** 17 000 définitions, c'est peu : une table peut apprendre ses exemples par cœur. C'est la raison de la mise de côté à l'étape 3.
- **Gagnant par hasard.** Trois tables et plusieurs réglages sur 58 formules : le verdict ne se rend pas sur le banc seul.
- **Définitions inégales.** Une définition du Wiktionnaire n'emploie pas toujours les mots auxquels un joueur pense. Si les exemples sont trop pauvres, le signal d'entraînement sera faible.
- **Banc écrit par une seule personne.** Les chiffres restent optimistes tant que des formules de vrais joueurs ne sont pas collectées.
