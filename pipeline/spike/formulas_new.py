"""A second set of French formulas, written on 3 December BEFORE any table was trained and never
used to tune a rule or a threshold. It is the fairest judge available for the trained tables.

Their targets, like those of formulas.py, are excluded from the training data.
"""

FRESH = [
    # common words
    ("abeille + maison", "ruche"), ("vache + boisson + blanc", "lait"), ("cheveu + couper + métier", "coiffeur"),
    ("dent + médecin", "dentiste"), ("avion + conduire", "pilote"), ("pain + métier", "boulanger"),
    ("eau + chute + rivière", "cascade"), ("sable + mer + vacances", "plage"), ("école + pause", "récréation"),
    ("feu + camion + homme", "pompier"), ("lettre + boîte + homme", "facteur"), ("oeil + verre", "lunette"),
    ("pied + vêtement", "chaussette"), ("tête + protection", "casque"), ("musique + corde + bois", "guitare"),
    ("temps + mur + aiguille", "horloge"), ("lumière + plafond", "lampe"), ("argent + voler + banque", "braquage"),
    ("cuisine + chef + recette", "cuisinier"), ("étoile + regarder + instrument", "télescope"), ("mouton + poil", "laine"),
    ("roi + chaise", "trône"), ("mort + boîte + bois", "cercueil"), ("fleur + insecte + couleur", "papillon"),
    ("pluie + protection", "parapluie"), ("sommeil + mauvais + rêve", "cauchemar"), ("lait + vache + jaune", "beurre"),
    ("jardin + légume", "potager"), ("livre + écrire + homme", "écrivain"), ("porte + métal + ouvrir", "clé"),
    ("enfant + jeu + ours", "peluche"), ("hiver + cou + laine", "écharpe"),
    ("bébé + chien", "chiot"), ("arbre + fruit + rouge", "cerise"), ("bateau + sous + mer", "sous-marin"),
    # names and expressions
    ("sorcier + anneau + vieux", "Gandalf"), ("roi + table + épée", "Roi Arthur"), ("île + naufrage + seul", "Robinson Crusoé"),
    ("vampire + château + comte", "Dracula"), ("monstre + savant + éclair", "Frankenstein"), ("jungle + enfant + loup", "Mowgli"),
    ("bois + menteur + nez", "Pinocchio"), ("pantoufle + minuit + princesse", "Cendrillon"), ("pomme + nain + princesse", "Blanche-Neige"),
    ("éléphant + oreille + voler", "Dumbo"), ("poisson + clown + océan", "Nemo"), ("hérisson + bleu + rapide", "Sonic"),
    ("statue + New York + flamme", "Statue de la Liberté"), ("pyramide + désert + lion", "Sphinx"),
    ("Chine + pierre + frontière", "Grande Muraille de Chine"), ("horloge + Londres + cloche", "Big Ben"),
    ("peintre + oreille + tournesol", "Van Gogh"), ("peintre + cubisme + Espagne", "Picasso"),
    ("musique + enfant + prodige + Autriche", "Mozart"), ("écrivain + misérable + exil", "Victor Hugo"),
    ("théâtre + comédie + roi", "Molière"), ("pharaon + tombeau + enfant", "Toutânkhamon"), ("Rome + empereur + poignard", "Jules César"),
    ("bergère + voix + bûcher", "Jeanne d'Arc"), ("lune + premier + astronaute", "Neil Armstrong"),
    ("radioactivité + femme + Pologne", "Marie Curie"), ("évolution + singe + savant", "Charles Darwin"),
    ("boxe + papillon + champion", "Mohamed Ali"), ("basket + taureau + champion", "Michael Jordan"),
    ("course + éclair + Jamaïque", "Usain Bolt"), ("reggae + Jamaïque + chanteur", "Bob Marley"), ("roi + pop + danse", "Michael Jackson"),
    ("ordinateur + pomme + téléphone", "Apple"), ("recherche + internet + moteur", "Google"), ("brique + jouet + Danemark", "Lego"),
    ("fête + citrouille + peur", "Halloween"), ("oeuf + chocolat + lapin", "Pâques"), ("sapin + décembre + cadeau", "Noël"),
    ("course + vélo + juillet", "Tour de France"), ("anneau + sport + flamme", "Jeux olympiques"),
    ("explosion + univers + début", "Big Bang"), ("espace + lumière + gravité", "Trou noir"),
]
