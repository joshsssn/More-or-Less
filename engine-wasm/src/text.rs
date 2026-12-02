//! Normalisation de texte et règles morphologiques de la zone d'exclusion.

use unicode_normalization::char::is_combining_mark;
use unicode_normalization::UnicodeNormalization;

/// Minuscules, sans accents, ponctuation ramenée à des espaces simples.
/// « Guerre des Étoiles » → « guerre des etoiles », « Spider-Man » → « spider man ».
pub fn fold(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut pending_space = false;
    for c in s.nfd() {
        if is_combining_mark(c) {
            continue;
        }
        let mut push = |ch: char, out: &mut String| {
            if pending_space && !out.is_empty() {
                out.push(' ');
            }
            pending_space = false;
            out.push(ch);
        };
        match c {
            'œ' | 'Œ' => {
                push('o', &mut out);
                out.push('e');
            }
            'æ' | 'Æ' => {
                push('a', &mut out);
                out.push('e');
            }
            'ß' => {
                push('s', &mut out);
                out.push('s');
            }
            c if c.is_alphanumeric() => {
                for l in c.to_lowercase() {
                    push(l, &mut out);
                }
            }
            _ => pending_space = true,
        }
    }
    out
}

/// Distance de Levenshtein plafonnée : renvoie `cap + 1` dès que la distance dépasse `cap`.
pub fn levenshtein_capped(a: &[u8], b: &[u8], cap: usize) -> usize {
    if a.len().abs_diff(b.len()) > cap {
        return cap + 1;
    }
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut cur = vec![0usize; b.len() + 1];
    for (i, &ca) in a.iter().enumerate() {
        cur[0] = i + 1;
        let mut row_min = cur[0];
        for (j, &cb) in b.iter().enumerate() {
            let v = (prev[j] + usize::from(ca != cb))
                .min(prev[j + 1] + 1)
                .min(cur[j] + 1);
            cur[j + 1] = v;
            row_min = row_min.min(v);
        }
        if row_min > cap {
            return cap + 1;
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()]
}

fn common_prefix(a: &[u8], b: &[u8]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// Morceaux comparables d'une forme normalisée : la forme entière, puis chaque mot d'au
/// moins 4 lettres (les « de », « des », « la » ne comptent pas).
fn parts(folded: &str) -> Vec<&str> {
    let mut v = vec![folded];
    if folded.contains(' ') {
        v.extend(folded.split(' ').filter(|p| p.len() >= 4));
    }
    v
}

fn same_family(a: &str, b: &str) -> bool {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    let short = a.len().min(b.len());
    if short < 4 {
        return a == b;
    }
    let (s, l) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    if l.windows(s.len()).any(|w| w == s) {
        return true; // l'un contient l'autre : « tour » / « tour eiffel »
    }
    if short >= 5 && common_prefix(a, b) >= 5 {
        return true; // même racine : « sorcier » / « sorcellerie »
    }
    let cap = if short >= 8 { 2 } else { 1 };
    levenshtein_capped(a, b, cap) <= cap
}

/// Vrai si le mot (normalisé) appartient à la même famille morphologique que la cible.
pub fn morph_related(word: &str, target: &str) -> bool {
    let tp = parts(target);
    parts(word).iter().any(|w| tp.iter().any(|t| same_family(w, t)))
}

/// Vrai si `other` est une variante quasi identique de `word` (pluriel, féminin…) :
/// même forme, ou l'une prolonge l'autre d'au plus 2 lettres.
pub fn near_variant(word: &str, other: &str) -> bool {
    if word == other {
        return true;
    }
    let (s, l) = if word.len() <= other.len() { (word, other) } else { (other, word) };
    s.len() >= 4 && l.len() - s.len() <= 2 && l.starts_with(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn folds_accents_case_and_punctuation() {
        assert_eq!(fold("Guerre des Étoiles"), "guerre des etoiles");
        assert_eq!(fold("Spider-Man"), "spider man");
        assert_eq!(fold("Jeanne d'Arc"), "jeanne d arc");
        assert_eq!(fold("cœur"), "coeur");
        assert_eq!(fold("  Moyen  Âge "), "moyen age");
    }

    #[test]
    fn levenshtein_basics() {
        assert_eq!(levenshtein_capped(b"chat", b"chat", 2), 0);
        assert_eq!(levenshtein_capped(b"chat", b"chats", 2), 1);
        assert_eq!(levenshtein_capped(b"maison", b"raisin", 2), 2);
        assert_eq!(levenshtein_capped(b"abc", b"xyzuvw", 2), 3);
    }

    #[test]
    fn morphological_family() {
        assert!(morph_related("sorciere", "sorcier"));
        assert!(morph_related("sorciers", "sorcier"));
        assert!(morph_related("dark", "dark vador"));
        assert!(morph_related("vador", "dark vador"));
        assert!(morph_related("tour", "tour eiffel"));
        assert!(morph_related("guerre", "guerre des etoiles"));
        assert!(!morph_related("des", "guerre des etoiles"));
        assert!(!morph_related("magie", "sorcier"));
        assert!(!morph_related("homme", "sorcier"));
        assert!(!morph_related("art", "dark vador"));
    }

    #[test]
    fn variants() {
        assert!(near_variant("chat", "chats"));
        assert!(near_variant("grand", "grande"));
        assert!(!near_variant("roi", "roie"));
        assert!(!near_variant("chat", "chateau"));
    }
}
