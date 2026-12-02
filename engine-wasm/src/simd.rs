//! Produit scalaire entier `i16 · i8`, le cœur de la recherche k-NN.
//!
//! Les vecteurs du dictionnaire restent en `int8` (tels que téléchargés) ; la requête est
//! quantifiée en `i16`. Tout se calcule en entiers, donc le résultat est identique bit à bit
//! entre la version SIMD (WebAssembly) et la version scalaire (tests natifs).

/// Borne de quantification de la requête. 127 × 16383 × 256 dimensions < 2³¹ : pas de débordement.
pub const QUERY_SCALE: f32 = 16383.0;

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
pub fn dot(q: &[i16], v: &[i8]) -> i32 {
    use core::arch::wasm32::*;
    debug_assert_eq!(q.len(), v.len());
    let n = v.len() & !15;
    let mut acc = i32x4_splat(0);
    let mut i = 0;
    // SAFETY : i + 16 <= n <= len pour les deux tranches ; v128_load accepte les adresses non alignées.
    unsafe {
        while i < n {
            let b = v128_load(v.as_ptr().add(i) as *const v128);
            let q0 = v128_load(q.as_ptr().add(i) as *const v128);
            let q1 = v128_load(q.as_ptr().add(i + 8) as *const v128);
            acc = i32x4_add(acc, i32x4_dot_i16x8(i16x8_extend_low_i8x16(b), q0));
            acc = i32x4_add(acc, i32x4_dot_i16x8(i16x8_extend_high_i8x16(b), q1));
            i += 16;
        }
    }
    let mut sum = i32x4_extract_lane::<0>(acc)
        + i32x4_extract_lane::<1>(acc)
        + i32x4_extract_lane::<2>(acc)
        + i32x4_extract_lane::<3>(acc);
    for j in n..v.len() {
        sum += q[j] as i32 * v[j] as i32;
    }
    sum
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline]
pub fn dot(q: &[i16], v: &[i8]) -> i32 {
    q.iter().zip(v).map(|(&a, &b)| a as i32 * b as i32).sum()
}
