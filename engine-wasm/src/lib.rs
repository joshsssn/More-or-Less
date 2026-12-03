//! Moteur de Vecto.
//!
//! Le navigateur lui confie le pack d'une langue (matrice `int8` N × D + vocabulaire JSON) ;
//! tout le jeu se passe ensuite ici : arithmétique de vecteurs, classement exact des N mots,
//! zone d'exclusion autour de la cible, autocomplétion et tirage du mot du jour.
//!
//! Les méthodes exposées à JavaScript renvoient du JSON (chaînes) : l'interface n'a qu'à
//! faire `JSON.parse`.

mod simd;
pub mod text;

use serde::{Deserialize, Serialize};
use wasm_bindgen::prelude::*;

use text::{fold, levenshtein_capped, morph_related};

const TOP_K: usize = 10;

/// Réglages de jeu, calibrés par le pipeline et livrés avec le vocabulaire.
#[derive(Deserialize, Clone, Debug)]
#[serde(default)]
pub struct Config {
    /// Les `ban_k` plus proches voisins de la cible sont interdits comme opérandes…
    pub ban_k: usize,
    /// …ainsi que tout mot dont la similarité avec la cible dépasse `ban_tau`.
    pub ban_tau: f32,
    /// La cible doit tomber dans les `win_rank` premiers résultats pour gagner.
    pub win_rank: u32,
    pub min_terms: usize,
    pub max_terms: usize,
    /// Un candidat dont la similarité avec un seul mot de la formule dépasse ce seuil est un
    /// quasi-synonyme de ce mot (« océan » pour « mer ») : il ne compte pas dans le classement.
    pub mask_sim: f32,
}

impl Default for Config {
    fn default() -> Self {
        Config { ban_k: 5, ban_tau: 1.0, win_rank: 5, min_terms: 2, max_terms: 6, mask_sim: 0.5 }
    }
}

#[derive(Deserialize, Serialize, Clone, Debug)]
pub struct TargetDef {
    pub id: u32,
    #[serde(default)]
    pub par: u8,
    #[serde(default)]
    pub hint: String,
    /// Faux pour les cibles réservées au mode libre (trop difficiles pour un mot du jour).
    #[serde(default = "yes")]
    pub daily: bool,
}

fn yes() -> bool {
    true
}

#[derive(Deserialize)]
struct VocabFile {
    words: Vec<String>,
    #[serde(default)]
    targets: Vec<TargetDef>,
    #[serde(default)]
    config: Config,
    /// Identifiants des noms propres et expressions (le reste : mots communs).
    #[serde(default)]
    entities: Vec<u32>,
}

/// Pourquoi un mot est refusé comme opérande.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum Ban {
    Free = 0,
    /// Trop proche de la cible par le sens.
    Semantic = 1,
    /// Même famille de mots que la cible.
    Morph = 2,
    /// C'est la cible elle-même.
    Target = 3,
}

struct TargetState {
    id: u32,
    /// Similarité cosinus de chaque mot du dictionnaire avec la cible.
    sims: Vec<f32>,
    ban: Vec<Ban>,
    /// Similarité à partir de laquelle un mot est dans la zone interdite.
    zone_sim: f32,
    /// Repère 2D orthonormé, orthogonal à la cible, pour la petite carte.
    e1: Vec<f32>,
    e2: Vec<f32>,
}

#[derive(Serialize, Debug, Clone)]
pub struct Hit {
    pub id: u32,
    pub word: String,
    /// Similarité avec le résultat de l'équation.
    pub sim: f32,
    /// Vrai si ce mot est dans la zone interdite de la cible (donc tout près d'elle).
    pub zone: bool,
    pub x: f32,
    pub y: f32,
}

#[derive(Serialize, Debug, Default)]
pub struct Eval {
    pub ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<&'static str>,
    /// Mot fautif quand l'erreur en désigne un.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bad_id: Option<u32>,
    pub top: Vec<Hit>,
    /// L'entrée la plus proche toutes catégories confondues, si elle n'est pas déjà en tête du podium.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub closest: Option<Hit>,
    pub target_rank: u32,
    pub target_sim: f32,
    pub n: u32,
    pub terms: u32,
    pub win: bool,
    pub snipe: bool,
    pub x: f32,
    pub y: f32,
}

impl Eval {
    fn fail(error: &'static str, bad_id: Option<u32>) -> Eval {
        Eval { error: Some(error), bad_id, ..Default::default() }
    }
}

#[derive(Serialize, Debug)]
pub struct Suggestion {
    pub id: u32,
    pub word: String,
    pub ban: u8,
}

#[derive(Serialize, Debug)]
pub struct WordCheck {
    pub id: u32,
    pub word: String,
    pub ban: u8,
    pub sim: f32,
}

#[derive(Serialize, Debug)]
pub struct TargetInfo {
    pub id: u32,
    pub word: String,
    pub par: u8,
    pub hint: String,
    /// Nombre de mots interdits autour de cette cible (0 tant qu'elle n'est pas active).
    pub banned: u32,
    /// Rayon de la zone interdite sur la carte 2D.
    pub zone_r: f32,
    /// Vrai si la cible est un nom propre ou une expression.
    pub entity: bool,
    /// Nombre d'entrées de sa catégorie : c'est parmi elles que la cible est classée.
    pub scope: u32,
}

#[wasm_bindgen]
pub struct Engine {
    dim: usize,
    n: usize,
    vecs: Vec<i8>,
    inv_norm: Vec<f32>,
    words: Vec<String>,
    folded: Vec<String>,
    /// Catégorie de chaque entrée : nom propre / expression, ou mot commun.
    is_ent: Vec<bool>,
    targets: Vec<TargetDef>,
    cfg: Config,
    state: Option<TargetState>,
}

fn splitmix64(x: &mut u64) -> u64 {
    *x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn normalize(v: &mut [f32]) -> f32 {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        v.iter_mut().for_each(|x| *x /= norm);
    }
    norm
}

fn dot_f(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Distance angulaire à la cible ramenée sur [0, 1.2] : 0 = sur la cible, 1 = orthogonal.
fn radius(sim_to_target: f32) -> f32 {
    (sim_to_target.clamp(-1.0, 1.0).acos() / std::f32::consts::FRAC_PI_2).min(1.2)
}

impl Engine {
    /// Construit le moteur à partir de la matrice `int8` (N × `dim`, ligne par ligne) et du JSON
    /// de vocabulaire.
    pub fn build(vectors: &[u8], dim: usize, vocab_json: &str) -> Result<Engine, String> {
        let vocab: VocabFile = serde_json::from_str(vocab_json).map_err(|e| format!("vocabulaire illisible : {e}"))?;
        let n = vocab.words.len();
        if dim == 0 || n == 0 || vectors.len() != n * dim {
            return Err(format!(
                "pack incohérent : {} octets pour {} mots × {} dimensions",
                vectors.len(),
                n,
                dim
            ));
        }
        let vecs: Vec<i8> = vectors.iter().map(|&b| b as i8).collect();
        let inv_norm = vecs
            .chunks_exact(dim)
            .map(|row| {
                let s: f32 = row.iter().map(|&x| (x as f32) * (x as f32)).sum();
                if s > 0.0 { 1.0 / s.sqrt() } else { 0.0 }
            })
            .collect();
        let folded = vocab.words.iter().map(|w| fold(w)).collect();
        let targets = vocab.targets.into_iter().filter(|t| (t.id as usize) < n).collect();
        let mut is_ent = vec![false; n];
        for &id in &vocab.entities {
            if let Some(flag) = is_ent.get_mut(id as usize) {
                *flag = true;
            }
        }
        Ok(Engine { dim, n, vecs, inv_norm, words: vocab.words, folded, is_ent, targets, cfg: vocab.config, state: None })
    }

    fn row(&self, id: usize) -> &[i8] {
        &self.vecs[id * self.dim..(id + 1) * self.dim]
    }

    /// Similarité cosinus entre deux entrées du dictionnaire.
    fn cos(&self, a: usize, b: usize) -> f32 {
        let dot: i32 = self.row(a).iter().zip(self.row(b)).map(|(&x, &y)| x as i32 * y as i32).sum();
        dot as f32 * self.inv_norm[a] * self.inv_norm[b]
    }

    /// Vecteur unitaire (norme 1) d'un mot.
    fn unit(&self, id: usize) -> Vec<f32> {
        let k = self.inv_norm[id];
        self.row(id).iter().map(|&x| x as f32 * k).collect()
    }

    /// Similarité cosinus d'un vecteur unitaire avec les N mots du dictionnaire.
    fn sims_to(&self, r: &[f32]) -> Vec<f32> {
        let peak = r.iter().fold(0.0f32, |m, x| m.max(x.abs())).max(1e-12);
        let q: Vec<i16> = r.iter().map(|x| (x / peak * simd::QUERY_SCALE).round() as i16).collect();
        let qn = q.iter().map(|&x| (x as f32) * (x as f32)).sum::<f32>().sqrt().max(1e-12);
        self.vecs
            .chunks_exact(self.dim)
            .zip(&self.inv_norm)
            .map(|(row, &inv)| simd::dot(&q, row) as f32 * inv / qn)
            .collect()
    }

    fn project(&self, a: f32, b: f32, sim_to_target: f32) -> (f32, f32) {
        let rad = radius(sim_to_target);
        let len = (a * a + b * b).sqrt();
        if len < 1e-9 {
            return (rad, 0.0);
        }
        (rad * a / len, rad * b / len)
    }

    fn project_word(&self, st: &TargetState, id: usize) -> (f32, f32) {
        let k = self.inv_norm[id];
        let (mut a, mut b) = (0.0f32, 0.0f32);
        for (d, &x) in self.row(id).iter().enumerate() {
            a += x as f32 * st.e1[d];
            b += x as f32 * st.e2[d];
        }
        self.project(a * k, b * k, st.sims[id])
    }

    pub fn target_def(&self, id: u32) -> TargetDef {
        self.targets
            .iter()
            .find(|t| t.id == id)
            .cloned()
            .unwrap_or(TargetDef { id, par: 0, hint: String::new(), daily: false })
    }

    pub fn target_info(&self, id: u32) -> Option<TargetInfo> {
        let word = self.words.get(id as usize)?.clone();
        let def = self.target_def(id);
        let (banned, zone_r) = match &self.state {
            Some(st) if st.id == id => (
                st.ban.iter().filter(|&&b| b == Ban::Semantic || b == Ban::Morph).count() as u32,
                radius(st.zone_sim),
            ),
            _ => (0, 0.0),
        };
        let entity = self.is_ent[id as usize];
        let scope = self.is_ent.iter().filter(|&&e| e == entity).count() as u32;
        Some(TargetInfo { id, word, par: def.par, hint: def.hint, banned, zone_r, entity, scope })
    }

    /// Active une cible : calcule sa zone interdite et le repère de la carte.
    pub fn activate(&mut self, id: u32) -> Option<TargetInfo> {
        let t = id as usize;
        if t >= self.n {
            return None;
        }
        let tv = self.unit(t);
        let sims = self.sims_to(&tv);

        // Famille de mots d'abord (toujours interdite), puis les `ban_k` plus proches voisins
        // parmi les mots restants : ce sont les « mots tabous » affichés au joueur.
        let tf = &self.folded[t];
        let mut ban: Vec<Ban> = (0..self.n)
            .map(|j| {
                if j == t {
                    Ban::Target
                } else if morph_related(&self.folded[j], tf) {
                    Ban::Morph
                } else {
                    Ban::Free
                }
            })
            .collect();
        let mut zone_sim = self.cfg.ban_tau;
        let mut free: Vec<f32> = (0..self.n).filter(|&j| ban[j] == Ban::Free).map(|j| sims[j]).collect();
        if self.cfg.ban_k > 0 && free.len() > self.cfg.ban_k {
            let k = self.cfg.ban_k - 1;
            free.select_nth_unstable_by(k, |a, b| b.total_cmp(a));
            zone_sim = zone_sim.min(free[k]);
        }
        for j in 0..self.n {
            if ban[j] == Ban::Free && sims[j] >= zone_sim {
                ban[j] = Ban::Semantic;
            }
        }

        // Repère : les deux premiers axes du pack (les plus informatifs après PCA), rendus
        // orthogonaux à la cible puis entre eux (Gram-Schmidt).
        let mut e1 = vec![0.0f32; self.dim];
        e1[0] = 1.0;
        let p = dot_f(&e1, &tv);
        e1.iter_mut().zip(&tv).for_each(|(e, t)| *e -= p * t);
        normalize(&mut e1);
        let mut e2 = vec![0.0f32; self.dim];
        e2[1.min(self.dim - 1)] = 1.0;
        let (p, q) = (dot_f(&e2, &tv), dot_f(&e2, &e1));
        e2.iter_mut().enumerate().for_each(|(d, e)| *e -= p * tv[d] + q * e1[d]);
        normalize(&mut e2);

        self.state = Some(TargetState { id, sims, ban, zone_sim, e1, e2 });
        self.target_info(id)
    }

    pub fn ban_of(&self, id: u32) -> Ban {
        match &self.state {
            Some(st) => st.ban.get(id as usize).copied().unwrap_or(Ban::Free),
            None => Ban::Free,
        }
    }

    pub fn check(&self, id: u32) -> Option<WordCheck> {
        let word = self.words.get(id as usize)?.clone();
        let sim = self.state.as_ref().map(|st| st.sims[id as usize]).unwrap_or(0.0);
        Some(WordCheck { id, word, ban: self.ban_of(id) as u8, sim })
    }

    /// Évalue l'équation `Σ signe_i · mot_i` contre la cible active.
    pub fn eval(&self, ids: &[u32], signs: &[i8]) -> Eval {
        let Some(st) = &self.state else { return Eval::fail("no_target", None) };
        if ids.len() != signs.len() || ids.len() < self.cfg.min_terms {
            return Eval::fail("too_few", None);
        }
        if ids.len() > self.cfg.max_terms {
            return Eval::fail("too_many", None);
        }
        for (i, &id) in ids.iter().enumerate() {
            if id as usize >= self.n {
                return Eval::fail("bad_id", Some(id));
            }
            if ids[..i].contains(&id) {
                return Eval::fail("duplicate", Some(id));
            }
            if st.ban[id as usize] != Ban::Free {
                return Eval::fail("banned", Some(id));
            }
        }
        if signs.iter().all(|&s| s < 0) {
            return Eval::fail("all_negative", None);
        }

        let mut r = vec![0.0f32; self.dim];
        for (&id, &s) in ids.iter().zip(signs) {
            let k = self.inv_norm[id as usize] * if s < 0 { -1.0 } else { 1.0 };
            r.iter_mut().zip(self.row(id as usize)).for_each(|(a, &x)| *a += x as f32 * k);
        }
        if normalize(&mut r) < 1e-6 {
            return Eval::fail("null_vector", None);
        }

        let sims = self.sims_to(&r);
        let t = st.id as usize;
        let target_sim = sims[t];
        let ops: Vec<&str> = ids.iter().map(|&id| self.folded[id as usize].as_str()).collect();

        // Les noms propres vivent dans une région de l'espace à part : une somme de mots communs
        // reste toujours plus proche d'autres mots communs. La cible est donc classée parmi les
        // entrées de sa propre catégorie.
        let scope = self.is_ent[t];
        // Règle d'or word2vec : les opérandes (et les mots de leur famille : pluriels, dérivés) ne
        // comptent ni dans le podium ni dans le rang de la cible.
        // Même sort pour leurs quasi-synonymes : sans cela, « mer + grand + animal » répond
        // « océan, large » au lieu de « baleine ».
        let related = |j: usize| {
            j != t
                && (ids.iter().any(|&id| self.cos(j, id as usize) > self.cfg.mask_sim)
                    || ops.iter().any(|op| morph_related(&self.folded[j], op)))
        };
        let mut top: Vec<(f32, usize)> = Vec::with_capacity(TOP_K + 1);
        let mut better = 0u32;
        let mut closest: Option<(f32, usize)> = None;
        for (j, &s) in sims.iter().enumerate() {
            if self.is_ent[j] != scope {
                if closest.map_or(true, |(best, _)| s > best) && !related(j) {
                    closest = Some((s, j));
                }
                continue;
            }
            let beats_target = s > target_sim;
            let enters_top = top.len() < TOP_K || s > top[top.len() - 1].0;
            if !(beats_target || enters_top) || related(j) {
                continue;
            }
            if beats_target {
                better += 1;
            }
            if enters_top {
                let pos = top.partition_point(|&(v, _)| v >= s);
                top.insert(pos, (s, j));
                top.truncate(TOP_K);
            }
        }
        let hit = |sim: f32, j: usize| {
            let (x, y) = self.project_word(st, j);
            Hit { id: j as u32, word: self.words[j].clone(), sim, zone: st.ban[j] != Ban::Free, x, y }
        };
        // l'autre catégorie n'est signalée que si elle fait mieux que la tête du podium
        let closest = closest.filter(|&(s, _)| top.first().map_or(true, |&(best, _)| s > best)).map(|(s, j)| hit(s, j));

        let target_rank = better + 1;
        let (x, y) = self.project(dot_f(&r, &st.e1), dot_f(&r, &st.e2), target_sim);
        let top = top.into_iter().map(|(sim, j)| hit(sim, j)).collect();
        Eval {
            ok: true,
            error: None,
            bad_id: None,
            top,
            closest,
            target_rank,
            target_sim,
            n: self.is_ent.iter().filter(|&&e| e == scope).count() as u32,
            terms: ids.len() as u32,
            win: target_rank <= self.cfg.win_rank,
            snipe: target_rank == 1,
            x,
            y,
        }
    }

    /// Autocomplétion insensible aux accents et à la casse. Le dictionnaire est trié par
    /// popularité, donc à classe égale les mots les plus connus sortent en premier.
    pub fn suggest(&self, query: &str, limit: usize) -> Vec<Suggestion> {
        let q = fold(query);
        if q.is_empty() || limit == 0 {
            return Vec::new();
        }
        let spaced = format!(" {q}");
        // 0 : mot exact · 1 : début du mot · 2 : début d'un des mots · 3 : au milieu
        let mut classes: [Vec<usize>; 4] = Default::default();
        for (i, f) in self.folded.iter().enumerate() {
            let class = if *f == q {
                0
            } else if f.starts_with(&q) {
                1
            } else if f.contains(&spaced) {
                2
            } else if q.len() >= 3 && f.contains(&q) {
                3
            } else {
                continue;
            };
            if classes[class].len() < limit {
                classes[class].push(i);
            }
        }
        let mut ids: Vec<usize> = classes.into_iter().flatten().collect();
        ids.truncate(limit);
        if ids.is_empty() && q.len() >= 4 {
            // Faute de frappe : on tolère une lettre d'écart (deux sur les mots longs).
            let cap = if q.len() >= 8 { 2 } else { 1 };
            ids = self
                .folded
                .iter()
                .enumerate()
                .filter(|(_, f)| levenshtein_capped(q.as_bytes(), f.as_bytes(), cap) <= cap)
                .map(|(i, _)| i)
                .take(limit)
                .collect();
        }
        ids.into_iter()
            .map(|i| Suggestion { id: i as u32, word: self.words[i].clone(), ban: self.ban_of(i as u32) as u8 })
            .collect()
    }

    /// Les mots les plus proches de la cible active (révélés en fin de partie).
    pub fn neighbors(&self, k: usize) -> Vec<Hit> {
        let Some(st) = &self.state else { return Vec::new() };
        let mut order: Vec<usize> = (0..self.n).filter(|&j| j != st.id as usize).collect();
        let k = k.min(order.len());
        if k == 0 {
            return Vec::new();
        }
        order.select_nth_unstable_by(k - 1, |&a, &b| st.sims[b].total_cmp(&st.sims[a]));
        order.truncate(k);
        order.sort_by(|&a, &b| st.sims[b].total_cmp(&st.sims[a]));
        order
            .into_iter()
            .map(|j| {
                let (x, y) = self.project_word(st, j);
                Hit { id: j as u32, word: self.words[j].clone(), sim: st.sims[j], zone: st.ban[j] != Ban::Free, x, y }
            })
            .collect()
    }

    /// Les mots tabous de la cible active (interdits par le sens), du plus proche au moins proche.
    pub fn taboo(&self) -> Vec<Hit> {
        let Some(st) = &self.state else { return Vec::new() };
        let mut ids: Vec<usize> = (0..self.n).filter(|&j| st.ban[j] == Ban::Semantic).collect();
        ids.sort_by(|&a, &b| st.sims[b].total_cmp(&st.sims[a]));
        ids.into_iter()
            .map(|j| {
                let (x, y) = self.project_word(st, j);
                Hit { id: j as u32, word: self.words[j].clone(), sim: st.sims[j], zone: true, x, y }
            })
            .collect()
    }

    /// Cible du jour : chaque « tour » de la liste est une permutation différente, donc
    /// aucune cible ne revient avant que toutes soient passées.
    pub fn daily(&self, day: u32) -> Option<u32> {
        let mut pool: Vec<u32> = self.targets.iter().filter(|t| t.daily).map(|t| t.id).collect();
        if pool.is_empty() {
            pool = self.targets.iter().map(|t| t.id).collect();
        }
        let len = pool.len();
        if len == 0 {
            return None;
        }
        let mut seed = 0x5EC7_0000_u64 ^ (day as u64 / len as u64);
        for i in (1..len).rev() {
            let j = (splitmix64(&mut seed) % (i as u64 + 1)) as usize;
            pool.swap(i, j);
        }
        Some(pool[day as usize % len])
    }

    pub fn random(&self, seed: u32) -> Option<u32> {
        let len = self.targets.len();
        if len == 0 {
            return None;
        }
        let mut s = seed as u64;
        Some(self.targets[(splitmix64(&mut s) % len as u64) as usize].id)
    }

    pub fn find_exact(&self, text: &str) -> Option<u32> {
        let q = fold(text);
        self.folded.iter().position(|f| *f == q).map(|i| i as u32)
    }
}

fn json<T: Serialize>(v: &T) -> String {
    serde_json::to_string(v).unwrap_or_else(|_| "null".into())
}

/// Interface JavaScript. Tout ce qui est structuré voyage en JSON.
#[wasm_bindgen]
impl Engine {
    #[wasm_bindgen(constructor)]
    pub fn new(vectors: &[u8], dim: usize, vocab_json: &str) -> Result<Engine, JsError> {
        Engine::build(vectors, dim, vocab_json).map_err(|e| JsError::new(&e))
    }

    #[wasm_bindgen(getter)]
    pub fn size(&self) -> u32 {
        self.n as u32
    }

    #[wasm_bindgen(getter, js_name = targetCount)]
    pub fn target_count(&self) -> u32 {
        self.targets.len() as u32
    }

    #[wasm_bindgen(getter, js_name = winRank)]
    pub fn win_rank(&self) -> u32 {
        self.cfg.win_rank
    }

    #[wasm_bindgen(getter, js_name = minTerms)]
    pub fn min_terms(&self) -> u32 {
        self.cfg.min_terms as u32
    }

    #[wasm_bindgen(getter, js_name = maxTerms)]
    pub fn max_terms(&self) -> u32 {
        self.cfg.max_terms as u32
    }

    pub fn word(&self, id: u32) -> Option<String> {
        self.words.get(id as usize).cloned()
    }

    /// Identifiant du mot exactement égal (aux accents et à la casse près), ou -1.
    pub fn find(&self, text: &str) -> i32 {
        self.find_exact(text).map(|i| i as i32).unwrap_or(-1)
    }

    #[wasm_bindgen(js_name = dailyTarget)]
    pub fn daily_target(&self, day: u32) -> i32 {
        self.daily(day).map(|i| i as i32).unwrap_or(-1)
    }

    #[wasm_bindgen(js_name = randomTarget)]
    pub fn random_target(&self, seed: u32) -> i32 {
        self.random(seed).map(|i| i as i32).unwrap_or(-1)
    }

    #[wasm_bindgen(js_name = targetInfo)]
    pub fn target_info_json(&self, id: u32) -> String {
        json(&self.target_info(id))
    }

    #[wasm_bindgen(js_name = setTarget)]
    pub fn set_target(&mut self, id: u32) -> String {
        json(&self.activate(id))
    }

    #[wasm_bindgen(js_name = checkWord)]
    pub fn check_word(&self, id: u32) -> String {
        json(&self.check(id))
    }

    pub fn search(&self, query: &str, limit: usize) -> String {
        json(&self.suggest(query, limit))
    }

    pub fn evaluate(&self, ids: &[u32], signs: &[i8]) -> String {
        json(&self.eval(ids, signs))
    }

    #[wasm_bindgen(js_name = tabooWords)]
    pub fn taboo_words(&self) -> String {
        json(&self.taboo())
    }

    #[wasm_bindgen(js_name = targetNeighbors)]
    pub fn target_neighbors(&self, k: usize) -> String {
        json(&self.neighbors(k))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DIM: usize = 16;
    // Axes : 0 royal · 1 masculin · 2 féminin · 3 félin · 4 magie · 5 âge · 6 lieu
    const WORDS: &[(&str, &[(usize, i8)])] = &[
        ("roi", &[(0, 100), (1, 100)]),
        ("reine", &[(0, 100), (2, 100)]),
        ("homme", &[(1, 100)]),
        ("femme", &[(2, 100)]),
        ("chat", &[(3, 100)]),
        ("chats", &[(3, 100), (6, 8)]),
        ("sorcier", &[(4, 100), (1, 60), (5, 40)]),
        ("sorcière", &[(4, 100), (2, 60), (5, 40)]),
        ("magie", &[(4, 100)]),
        ("vieux", &[(5, 100)]),
        ("Tour Eiffel", &[(6, 100), (7, 50)]),
        ("princesse", &[(0, 70), (2, 100), (8, 30)]),
        ("Big Ben", &[(6, 100), (9, 50)]),
    ];

    fn engine(config: &str) -> Engine {
        let mut bytes = vec![0u8; WORDS.len() * DIM];
        for (i, (_, feats)) in WORDS.iter().enumerate() {
            for &(d, v) in *feats {
                bytes[i * DIM + d] = v as u8;
            }
        }
        let words: Vec<&str> = WORDS.iter().map(|w| w.0).collect();
        let vocab = format!(
            r#"{{"words":{},"targets":[{{"id":1,"par":3,"hint":"royauté"}},{{"id":6,"par":3}},{{"id":10,"par":2,"daily":false}}],"entities":[10,12],"config":{}}}"#,
            serde_json::to_string(&words).unwrap(),
            config
        );
        Engine::build(&bytes, DIM, &vocab).unwrap()
    }

    fn id(e: &Engine, w: &str) -> u32 {
        e.find_exact(w).unwrap()
    }

    #[test]
    fn rejects_inconsistent_pack() {
        assert!(Engine::build(&[0u8; 10], 16, r#"{"words":["a"]}"#).is_err());
    }

    #[test]
    fn king_minus_man_plus_woman_is_queen() {
        let mut e = engine(r#"{"ban_k":0,"ban_tau":0.99,"mask_sim":2.0}"#);
        e.activate(id(&e, "reine")).unwrap();
        let r = e.eval(&[id(&e, "roi"), id(&e, "homme"), id(&e, "femme")], &[1, -1, 1]);
        assert!(r.ok, "{:?}", r.error);
        assert_eq!(r.target_rank, 1);
        assert!(r.win && r.snipe);
        assert_eq!(r.top[0].word, "reine");
        assert!(r.target_sim > 0.8);
        // les opérandes ne figurent jamais au podium
        assert!(r.top.iter().all(|h| !["roi", "homme", "femme"].contains(&h.word.as_str())));
    }

    #[test]
    fn operands_do_not_count_in_rank() {
        let mut e = engine(r#"{"ban_k":0,"ban_tau":0.99,"mask_sim":2.0}"#);
        e.activate(id(&e, "reine")).unwrap();
        // « femme » seule + « roi » : sans l'exclusion, roi et femme passeraient devant reine.
        let r = e.eval(&[id(&e, "roi"), id(&e, "femme")], &[1, 1]);
        assert_eq!(r.target_rank, 1);
    }

    #[test]
    fn validation_errors() {
        let mut e = engine(r#"{"ban_k":0,"ban_tau":0.99,"mask_sim":2.0}"#);
        assert_eq!(e.eval(&[0, 2], &[1, 1]).error, Some("no_target"));
        e.activate(id(&e, "reine")).unwrap();
        assert_eq!(e.eval(&[0], &[1]).error, Some("too_few"));
        assert_eq!(e.eval(&[0, 0], &[1, 1]).error, Some("duplicate"));
        assert_eq!(e.eval(&[0, 2], &[-1, -1]).error, Some("all_negative"));
        assert_eq!(e.eval(&[0, 999], &[1, 1]).error, Some("bad_id"));
        assert_eq!(e.eval(&[0, 2, 3, 4, 8, 9, 10], &[1; 7]).error, Some("too_many"));
        let t = id(&e, "reine");
        let r = e.eval(&[0, t], &[1, 1]);
        assert_eq!((r.error, r.bad_id), (Some("banned"), Some(t)));
    }

    #[test]
    fn exclusion_zone() {
        let mut e = engine(r#"{"ban_k":1,"ban_tau":0.99,"mask_sim":2.0}"#);
        let info = e.activate(id(&e, "sorcier")).unwrap();
        assert_eq!(e.ban_of(id(&e, "sorcier")), Ban::Target);
        assert_eq!(e.ban_of(id(&e, "sorcière")), Ban::Morph);
        // le plus proche voisin hors famille est « magie »
        assert_eq!(e.ban_of(id(&e, "magie")), Ban::Semantic);
        assert_eq!(e.ban_of(id(&e, "homme")), Ban::Free);
        assert_eq!(e.ban_of(id(&e, "vieux")), Ban::Free);
        assert_eq!(info.banned, 2);
        let taboo: Vec<String> = e.taboo().into_iter().map(|h| h.word).collect();
        assert_eq!(taboo, ["magie"]);
        let r = e.eval(&[id(&e, "magie"), id(&e, "homme")], &[1, 1]);
        assert_eq!(r.error, Some("banned"));
    }

    #[test]
    fn similarity_threshold_bans_too() {
        let mut e = engine(r#"{"ban_k":0,"ban_tau":0.5}"#);
        e.activate(id(&e, "reine")).unwrap();
        assert_eq!(e.ban_of(id(&e, "princesse")), Ban::Semantic);
        assert_eq!(e.ban_of(id(&e, "chat")), Ban::Free);
    }

    #[test]
    fn multiword_target_bans_its_words() {
        let mut e = engine(r#"{"ban_k":0,"ban_tau":0.99,"mask_sim":2.0}"#);
        e.activate(id(&e, "Tour Eiffel")).unwrap();
        let c = e.check(id(&e, "chat")).unwrap();
        assert_eq!(c.ban, 0);
    }

    #[test]
    fn a_name_is_ranked_among_names_only() {
        let mut e = engine(r#"{"ban_k":0,"ban_tau":0.99,"mask_sim":2.0}"#);
        let info = e.activate(id(&e, "Tour Eiffel")).unwrap();
        assert!(info.entity);
        assert_eq!(info.scope, 2);
        // « chat + vieux » n'a rien à voir avec la cible, mais elle n'a qu'un rival : Big Ben
        let r = e.eval(&[id(&e, "chat"), id(&e, "vieux")], &[1, 1]);
        assert!(r.target_rank <= 2);
        assert_eq!(r.n, 2);
        assert!(r.top.iter().all(|h| h.word == "Tour Eiffel" || h.word == "Big Ben"));
        // le mot commun le plus proche est signalé à part
        assert!(r.closest.is_some());
        // une cible « mot commun » n'est jamais concurrencée par un nom propre
        e.activate(id(&e, "reine")).unwrap();
        let r = e.eval(&[id(&e, "roi"), id(&e, "femme")], &[1, 1]);
        assert!(r.top.iter().all(|h| h.word != "Tour Eiffel" && h.word != "Big Ben"));
    }

    #[test]
    fn near_synonyms_of_an_operand_do_not_count() {
        // « princesse » est un quasi-synonyme de « femme » : sans seuil elle figure au podium.
        let mut loose = engine(r#"{"ban_k":0,"ban_tau":0.99,"mask_sim":2.0}"#);
        loose.activate(id(&loose, "reine")).unwrap();
        let before = loose.eval(&[id(&loose, "femme"), id(&loose, "chat")], &[1, 1]);
        assert!(before.top.iter().any(|h| h.word == "princesse"));

        let mut strict = engine(r#"{"ban_k":0,"ban_tau":0.99,"mask_sim":0.5}"#);
        strict.activate(id(&strict, "reine")).unwrap();
        let after = strict.eval(&[id(&strict, "femme"), id(&strict, "chat")], &[1, 1]);
        // « princesse » (cosinus 0,8 avec « femme ») sort du classement, la cible y reste
        assert!(after.top.iter().all(|h| h.word != "princesse"));
        assert!(after.top.iter().any(|h| h.word == "reine"));
        assert!(after.target_rank <= before.target_rank);
    }

    #[test]
    fn autocomplete() {
        let e = engine("{}");
        let words = |q: &str| e.suggest(q, 5).into_iter().map(|s| s.word).collect::<Vec<_>>();
        assert_eq!(words("sorc"), ["sorcier", "sorcière"]);
        assert_eq!(words("SORCIERE"), ["sorcière"]);
        assert_eq!(words("eiff"), ["Tour Eiffel"]);
        assert_eq!(words("chat"), ["chat", "chats"]);
        assert_eq!(words("riene"), Vec::<String>::new());
        assert_eq!(words("sorcler"), ["sorcier"]); // faute de frappe
        assert!(words("").is_empty());
    }

    #[test]
    fn daily_target_is_deterministic_and_cycles_through_all() {
        let e = engine("{}");
        assert_eq!(e.daily(42), e.daily(42));
        // la cible 10 est réservée au mode libre : elle ne sort jamais comme mot du jour
        let mut seen: Vec<u32> = (0..2).map(|d| e.daily(d).unwrap()).collect();
        seen.sort();
        assert_eq!(seen, [1, 6]);
        assert!((0..50).all(|d| e.daily(d) != Some(10)));
    }

    #[test]
    fn map_coordinates_are_finite_and_target_is_centre() {
        let mut e = engine(r#"{"ban_k":0,"ban_tau":0.99,"mask_sim":2.0}"#);
        e.activate(id(&e, "reine")).unwrap();
        let r = e.eval(&[id(&e, "roi"), id(&e, "homme"), id(&e, "femme")], &[1, -1, 1]);
        let far = e.eval(&[id(&e, "chat"), id(&e, "vieux")], &[1, 1]);
        assert!(far.x.is_finite() && far.y.is_finite());
        assert!(far.x.hypot(far.y) > 0.9);
        assert!(r.x.hypot(r.y) < 0.5 * far.x.hypot(far.y));
        assert!(e.neighbors(3).len() == 3);
        assert_eq!(e.neighbors(1)[0].word, "princesse");
    }

    #[test]
    fn json_api_shapes() {
        let mut e = engine(r#"{"ban_k":0,"ban_tau":0.99,"mask_sim":2.0}"#);
        let info: serde_json::Value = serde_json::from_str(&e.set_target(1)).unwrap();
        assert_eq!(info["word"], "reine");
        assert_eq!(info["par"], 3);
        let ev: serde_json::Value = serde_json::from_str(&e.evaluate(&[0, 2, 3], &[1, -1, 1])).unwrap();
        assert_eq!(ev["ok"], true);
        assert_eq!(ev["target_rank"], 1);
        // 13 entrées, moins 3 opérandes, moins les 2 noms propres (autre catégorie)
        assert_eq!(ev["top"].as_array().unwrap().len(), 8);
        assert_eq!(ev["n"], 11);
    }
}
