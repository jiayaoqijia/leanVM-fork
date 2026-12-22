//! The permutation over any lane type, and the batched entry points that permute several states at once, one vector
//! register per state lane: AVX-512 (eight states), AVX2 (four), NEON on little-endian AArch64 (two, with the SHA3
//! instructions where the CPU has them), or one at a time elsewhere. Every batched function is byte-identical to its
//! one-input form.
//!
//! Each entry point takes the widest backend the CPU runs. With the `std` feature it asks the OS, so a build for the
//! architecture's baseline still uses every backend; without it, the build's target features decide.

use crate::{END_BIT, OUT_LEN, PAD_FIRST, RATE, RATE_LANES, RC, STATE_LANES, hash_from_state, keccak_f};
use core::mem::MaybeUninit;
use core::ops::Range;

/// The widest `WIDTH`.
pub(crate) const MAX_WIDTH: usize = 8;

// The x86 rounds go in pairs, one into each state.
#[cfg(target_arch = "x86_64")]
const _: () = assert!(RC.len().is_multiple_of(2));

/// The batched functions of one backend, in its module, over its lane type `V`: one state lane across `WIDTH` states.
/// The permutation is written once, here.
///
/// The module has `V`, `WIDTH` and the operations on a lane: `load`, `store`, `splat`, `xor`, `rotl` (rotate left by
/// `0 <= N < 64`), `chi` (`a ^ (!b & c)`), `xor5` and `theta_d` (`c_prev ^ rotl(c_next, 1)`), and `absorb` and
/// `digests`, or those of `lane_io!`. `$attr` is how its functions are inlined and the target feature they need: a vector
/// instruction is safe in a function with its feature, which a method of a safe trait cannot have.
///
/// A function with a target feature cannot be forced inline, but the compiler inlines one with a single caller. So
/// `permute` and `permute_first_row` take the number of their caller, `CALLER`, and each caller gets its own copy.
macro_rules! backend {
    ($(#[$attr:meta])*) => {
        /// The lane holding `f(l)` in state `l`.
        $(#[$attr])*
        fn gather(f: impl Fn(usize) -> u64) -> V {
            let mut words = [0; MAX_WIDTH];
            for (l, word) in words[..WIDTH].iter_mut().enumerate() {
                *word = f(l);
            }
            load(&words[..WIDTH])
        }

        /// Every state a copy of `state`.
        $(#[$attr])*
        fn splat_all(state: &[u64; STATE_LANES]) -> [V; STATE_LANES] {
            let mut st = [splat(0); STATE_LANES];
            for (lane, &x) in st.iter_mut().zip(state) {
                *lane = splat(x);
            }
            st
        }

        /// Every state's word of `lane`, in the first `WIDTH` entries.
        $(#[$attr])*
        fn scatter(lane: V) -> [u64; MAX_WIDTH] {
            let mut words = [0; MAX_WIDTH];
            store(lane, &mut words[..WIDTH]);
            words
        }

        /// The column parities of `a`.
        $(#[$attr])*
        fn parities(a: &[V; STATE_LANES]) -> [V; 5] {
            [
                xor5(a[0], a[5], a[10], a[15], a[20]),
                xor5(a[1], a[6], a[11], a[16], a[21]),
                xor5(a[2], a[7], a[12], a[17], a[22]),
                xor5(a[3], a[8], a[13], a[18], a[23]),
                xor5(a[4], a[9], a[14], a[19], a[24]),
            ]
        }

        /// θ's effect on each column, from the column parities `c`.
        $(#[$attr])*
        fn theta(c: &[V; 5]) -> [V; 5] {
            let mut d = *c;
            for (x, d) in d.iter_mut().enumerate() {
                *d = theta_d(c[(x + 4) % 5], c[(x + 1) % 5]);
            }
            d
        }

        /// Lane `i` of `a` after θ.
        $(#[$attr])*
        fn t(a: &[V; STATE_LANES], d: &[V; 5], i: usize) -> V {
            xor(a[i], d[i % 5])
        }

        /// Output row `y`'s lanes before χ: the lanes π sends there, after θ, each rotated by its ρ. `y` is a constant
        /// at every call, so the match folds away.
        $(#[$attr])*
        fn pi_row(a: &[V; STATE_LANES], d: &[V; 5], y: usize) -> [V; 5] {
            match y {
                0 => [
                    t(a, d, 0),
                    rotl::<44>(t(a, d, 6)),
                    rotl::<43>(t(a, d, 12)),
                    rotl::<21>(t(a, d, 18)),
                    rotl::<14>(t(a, d, 24)),
                ],
                1 => [
                    rotl::<28>(t(a, d, 3)),
                    rotl::<20>(t(a, d, 9)),
                    rotl::<3>(t(a, d, 10)),
                    rotl::<45>(t(a, d, 16)),
                    rotl::<61>(t(a, d, 22)),
                ],
                2 => [
                    rotl::<1>(t(a, d, 1)),
                    rotl::<6>(t(a, d, 7)),
                    rotl::<25>(t(a, d, 13)),
                    rotl::<8>(t(a, d, 19)),
                    rotl::<18>(t(a, d, 20)),
                ],
                3 => [
                    rotl::<27>(t(a, d, 4)),
                    rotl::<36>(t(a, d, 5)),
                    rotl::<10>(t(a, d, 11)),
                    rotl::<15>(t(a, d, 17)),
                    rotl::<56>(t(a, d, 23)),
                ],
                _ => [
                    rotl::<62>(t(a, d, 2)),
                    rotl::<55>(t(a, d, 8)),
                    rotl::<39>(t(a, d, 14)),
                    rotl::<41>(t(a, d, 15)),
                    rotl::<2>(t(a, d, 21)),
                ],
            }
        }

        /// Output row `y` from its lanes before χ (`pi_row`), each rotated by its ρ: χ, ι on row 0, stored into `out`
        /// and folded into the column parities `c`.
        $(#[$attr])*
        fn chi_row(out: &mut [V; STATE_LANES], c: &mut [V; 5], y: usize, [b0, b1, b2, b3, b4]: [V; 5], rc: u64) {
            let mut r = [
                chi(b0, b1, b2),
                chi(b1, b2, b3),
                chi(b2, b3, b4),
                chi(b3, b4, b0),
                chi(b4, b0, b1),
            ];
            if y == 0 {
                r[0] = xor(r[0], splat(rc));
            }
            for x in 0..5 {
                out[5 * y + x] = r[x];
                c[x] = if y == 0 { r[x] } else { xor(c[x], r[x]) };
            }
        }

        /// The 24 rounds of θ, ρ, π, χ and ι, on x86. Straight-line, so every rotation is an immediate and every lane a
        /// register.
        ///
        /// Each round reads one state and writes the other, a whole output row at a time: its five lanes, rotated by
        /// their ρ from where π takes them, then χ, then the row is stored and folded into the next round's column
        /// parities. A row at a time keeps about sixteen values live, which fits AVX2's sixteen registers, where
        /// forming all twenty-five lanes before χ spills.
        #[cfg(target_arch = "x86_64")]
        $(#[$attr])*
        pub(crate) fn permute<const CALLER: usize>(a: &mut [V; STATE_LANES]) {
            let mut c = parities(a);
            let mut e = *a;
            for &[rc0, rc1] in RC.as_chunks::<2>().0 {
                round::<5>(a, &mut e, &mut c, rc0);
                round::<5>(&e, a, &mut c, rc1);
            }
        }

        /// [`permute`] where only the first row of the result is read, as a digest, a grind's lane or a challenge reads
        /// it: lanes `0..5` come out permuted, the others are left stale. The last round computes that row alone.
        #[cfg(target_arch = "x86_64")]
        $(#[$attr])*
        fn permute_first_row<const CALLER: usize>(a: &mut [V; STATE_LANES]) {
            let mut c = parities(a);
            let mut e = *a;
            for &[rc0, rc1] in RC[..RC.len() - 2].as_chunks::<2>().0 {
                round::<5>(a, &mut e, &mut c, rc0);
                round::<5>(&e, a, &mut c, rc1);
            }
            round::<5>(a, &mut e, &mut c, RC[RC.len() - 2]);
            round::<1>(&e, a, &mut c, RC[RC.len() - 1]);
        }

        /// One round from `a` into the first `ROWS` rows of `out`, `c` holding the column parities of `a` on entry and,
        /// for a whole round, of `out` on exit.
        #[cfg(target_arch = "x86_64")]
        $(#[$attr])*
        fn round<const ROWS: usize>(a: &[V; STATE_LANES], out: &mut [V; STATE_LANES], c: &mut [V; 5], rc: u64) {
            let d = theta(c);
            chi_row(out, c, 0, pi_row(a, &d, 0), rc);
            if ROWS > 1 {
                chi_row(out, c, 1, pi_row(a, &d, 1), rc);
            }
            if ROWS > 2 {
                chi_row(out, c, 2, pi_row(a, &d, 2), rc);
            }
            if ROWS > 3 {
                chi_row(out, c, 3, pi_row(a, &d, 3), rc);
            }
            if ROWS > 4 {
                chi_row(out, c, 4, pi_row(a, &d, 4), rc);
            }
        }

        /// The 24 rounds of θ, ρ, π, χ and ι, elsewhere. Straight-line, so every rotation is an immediate and every
        /// lane a register.
        ///
        /// ρ and π are written by output row, χ takes the rows in turn, and the next round's column parities accumulate
        /// from the lanes χ writes, which schedules better than forming every lane before χ and every parity after it.
        /// With 32 vector registers (NEON) nothing spills, and the x86 form's second state only adds loads and stores.
        #[cfg(not(target_arch = "x86_64"))]
        $(#[$attr])*
        pub(crate) fn permute<const CALLER: usize>(a: &mut [V; STATE_LANES]) {
            let mut c = parities(a);
            for &rc in &RC {
                let d = theta(&c);
                let rows = [
                    pi_row(a, &d, 0),
                    pi_row(a, &d, 1),
                    pi_row(a, &d, 2),
                    pi_row(a, &d, 3),
                    pi_row(a, &d, 4),
                ];
                for (y, &row) in rows.iter().enumerate() {
                    chi_row(a, &mut c, y, row, rc);
                }
            }
        }

        /// The whole [`permute`]: every lane comes out permuted, which covers the first row the callers read.
        #[cfg(not(target_arch = "x86_64"))]
        $(#[$attr])*
        fn permute_first_row<const CALLER: usize>(a: &mut [V; STATE_LANES]) {
            permute::<CALLER>(a);
        }

        /// [`keccak_f_many`] `WIDTH` states at a time and the remainder one at a time.
        $(#[$attr])*
        pub(super) fn keccak_f_many(states: &mut [[u64; STATE_LANES]]) {
            let mut groups = states.chunks_exact_mut(WIDTH);
            for group in &mut groups {
                // Register `i` holds lane `i` of every state.
                let mut st = [splat(0); STATE_LANES];
                for (i, lane) in st.iter_mut().enumerate() {
                    *lane = gather(|l| group[l][i]);
                }
                permute::<0>(&mut st);
                for (i, &lane) in st.iter().enumerate() {
                    for (state, word) in group.iter_mut().zip(scatter(lane)) {
                        state[i] = word;
                    }
                }
            }
            groups.into_remainder().iter_mut().for_each(keccak_f);
        }

        /// [`first_nonce`] `WIDTH` nonces at a time.
        $(#[$attr])*
        pub(super) fn first_nonce(
            template: &[u64; STATE_LANES],
            at: usize,
            nonces: Range<u64>,
            out: usize,
            mask: u64,
        ) -> Option<u64> {
            let template = splat_all(template);
            let mut first = nonces.start;
            while first < nonces.end {
                let mut st = template;
                st[at] = xor(st[at], gather(|l| first.wrapping_add(l as u64)));
                permute_first_row::<0>(&mut st);
                let n = (nonces.end - first).min(WIDTH as u64) as usize;
                if let Some(l) = scatter(st[out])[..n].iter().position(|w| w & mask == 0) {
                    return Some(first + l as u64);
                }
                first = first.saturating_add(WIDTH as u64);
            }
            None
        }

        /// [`hash_many_from_state`] `WIDTH` inputs at a time and the remainder one at a time.
        $(#[$attr])*
        pub(super) fn hash_many(data: &[u8], len: usize, state: &[u64; STATE_LANES], out: &mut [MaybeUninit<u8>]) {
            let n = out.len() / OUT_LEN;
            for (g, digests) in out.chunks_exact_mut(WIDTH * OUT_LEN).enumerate() {
                hash_group(&data[g * WIDTH * len..][..WIDTH * len], len, state, digests);
            }
            for i in n / WIDTH * WIDTH..n {
                out[i * OUT_LEN..][..OUT_LEN].write_copy_of_slice(&hash_from_state(&data[i * len..][..len], state));
            }
        }

        /// The digests of `WIDTH` inputs of `len` bytes, input `l` at `inputs[l * len..]`.
        $(#[$attr])*
        fn hash_group(inputs: &[u8], len: usize, state: &[u64; STATE_LANES], out: &mut [MaybeUninit<u8>]) {
            let mut st = splat_all(state);
            let (blocks, tail) = (len / RATE, len % RATE);
            for b in 0..blocks {
                absorb(&mut st, inputs, len, b * RATE, RATE_LANES);
                permute::<1>(&mut st);
            }
            // The final block: the tail's whole words, its last partial word, then the padding, the same in every
            // input.
            let (words, part) = (tail / 8, tail % 8);
            absorb(&mut st, inputs, len, blocks * RATE, words);
            if part > 0 {
                let at = blocks * RATE + 8 * words;
                st[words] = xor(st[words], gather(|l| {
                    let mut bytes = [0u8; 8];
                    bytes[..part].copy_from_slice(&inputs[l * len + at..][..part]);
                    u64::from_le_bytes(bytes)
                }));
            }
            st[words] = xor(st[words], splat(u64::from(PAD_FIRST) << (8 * part)));
            st[RATE_LANES - 1] = xor(st[RATE_LANES - 1], splat(END_BIT));
            permute_first_row::<1>(&mut st);
            digests(&st, out);
        }
    };
}

/// `absorb` and `digests` a word at a time, for a backend without its own.
macro_rules! lane_io {
    ($(#[$attr:meta])*) => {
        /// XOR the `words` little-endian words of every input from byte `at` on into `st[..words]`, input `l` at
        /// `inputs[l * len..]`.
        $(#[$attr])*
        fn absorb(st: &mut [V; STATE_LANES], inputs: &[u8], len: usize, at: usize, words: usize) {
            for (w, lane) in st[..words].iter_mut().enumerate() {
                *lane = xor(*lane, gather(|l| {
                    u64::from_le_bytes(*inputs[l * len + at + 8 * w..].first_chunk().unwrap())
                }));
            }
        }

        /// Every input's digest, the first [`OUT_LEN`] bytes of its state, input `l`'s at `out[l * OUT_LEN..]`.
        $(#[$attr])*
        fn digests(st: &[V; STATE_LANES], out: &mut [MaybeUninit<u8>]) {
            let mut words = [[0; MAX_WIDTH]; OUT_LEN / 8];
            for (words, &lane) in words.iter_mut().zip(st) {
                *words = scatter(lane);
            }
            for (l, digest) in out.as_chunks_mut::<OUT_LEN>().0.iter_mut().enumerate() {
                for (w, bytes) in digest.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                    bytes.write_copy_of_slice(&words[w][l].to_le_bytes());
                }
            }
        }
    };
}

/// One state: the scalar permutation, and the batched one where no vector backend applies.
// Where NEON is in the baseline, only the permutation runs outside tests.
#[cfg_attr(target_feature = "neon", allow(dead_code))]
pub(crate) mod scalar {
    use super::*;

    type V = u64;
    pub(super) const WIDTH: usize = 1;

    #[inline(always)]
    fn load(src: &[u64]) -> V {
        src[0]
    }

    #[inline(always)]
    fn store(v: V, dst: &mut [u64]) {
        dst[0] = v;
    }

    #[inline(always)]
    fn splat(x: u64) -> V {
        x
    }

    #[inline(always)]
    fn xor(a: V, b: V) -> V {
        a ^ b
    }

    #[inline(always)]
    fn rotl<const N: i32>(v: V) -> V {
        v.rotate_left(N as u32)
    }

    #[inline(always)]
    fn chi(a: V, b: V, c: V) -> V {
        a ^ (!b & c)
    }

    #[inline(always)]
    fn xor5(a: V, b: V, c: V, d: V, e: V) -> V {
        a ^ b ^ c ^ d ^ e
    }

    #[inline(always)]
    fn theta_d(c_prev: V, c_next: V) -> V {
        c_prev ^ c_next.rotate_left(1)
    }

    lane_io!(#[inline(always)]);
    backend!(#[inline(always)]);
}

/// Four states in a YMM register. No 64-bit rotate before AVX-512, so a rotation is a shift pair.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
mod avx2 {
    use super::*;
    use core::arch::x86_64::*;

    type V = __m256i;
    pub(super) const WIDTH: usize = 4;

    #[inline]
    #[target_feature(enable = "avx2")]
    fn load(src: &[u64]) -> V {
        let [a, b, c, d] = *src.first_chunk().unwrap();
        _mm256_set_epi64x(d as i64, c as i64, b as i64, a as i64)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn store(v: V, dst: &mut [u64]) {
        *dst.first_chunk_mut().unwrap() = [
            _mm256_extract_epi64::<0>(v) as u64,
            _mm256_extract_epi64::<1>(v) as u64,
            _mm256_extract_epi64::<2>(v) as u64,
            _mm256_extract_epi64::<3>(v) as u64,
        ];
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn splat(x: u64) -> V {
        _mm256_set1_epi64x(x as i64)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn xor(a: V, b: V) -> V {
        _mm256_xor_si256(a, b)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn rotl<const N: i32>(v: V) -> V {
        let l = if N == 1 {
            _mm256_add_epi64(v, v)
        } else {
            _mm256_sll_epi64(v, _mm_cvtsi32_si128(N))
        };
        let r = _mm256_srl_epi64(v, _mm_cvtsi32_si128(64 - N));
        _mm256_or_si256(l, r)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn chi(a: V, b: V, c: V) -> V {
        _mm256_xor_si256(a, _mm256_andnot_si256(b, c))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn xor5(a: V, b: V, c: V, d: V, e: V) -> V {
        xor(xor(xor(xor(a, b), c), d), e)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn theta_d(c_prev: V, c_next: V) -> V {
        xor(c_prev, rotl::<1>(c_next))
    }

    lane_io!(#[inline] #[target_feature(enable = "avx2")]);
    backend!(#[inline] #[target_feature(enable = "avx2")]);
}

/// Eight states in a ZMM register, with a native rotate and `vpternlogq` for χ and the column parity.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
mod avx512 {
    use super::*;
    use core::arch::x86_64::*;

    type V = __m512i;
    pub(super) const WIDTH: usize = 8;

    #[inline]
    #[target_feature(enable = "avx512f")]
    fn load(src: &[u64]) -> V {
        let [a, b, c, d, e, f, g, h] = src.first_chunk().unwrap().map(|x: u64| x as i64);
        _mm512_set_epi64(h, g, f, e, d, c, b, a)
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    fn store(v: V, dst: &mut [u64]) {
        let (low, high) = (_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64::<1>(v));
        *dst.first_chunk_mut().unwrap() = [
            _mm256_extract_epi64::<0>(low) as u64,
            _mm256_extract_epi64::<1>(low) as u64,
            _mm256_extract_epi64::<2>(low) as u64,
            _mm256_extract_epi64::<3>(low) as u64,
            _mm256_extract_epi64::<0>(high) as u64,
            _mm256_extract_epi64::<1>(high) as u64,
            _mm256_extract_epi64::<2>(high) as u64,
            _mm256_extract_epi64::<3>(high) as u64,
        ];
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    fn splat(x: u64) -> V {
        _mm512_set1_epi64(x as i64)
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    fn xor(a: V, b: V) -> V {
        _mm512_xor_si512(a, b)
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    fn rotl<const N: i32>(v: V) -> V {
        _mm512_rol_epi64::<N>(v)
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    fn chi(a: V, b: V, c: V) -> V {
        // The truth table of `a ^ (!b & c)` over (a, b, c) = (0xF0, 0xCC, 0xAA).
        _mm512_ternarylogic_epi64::<0xD2>(a, b, c)
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    fn xor5(a: V, b: V, c: V, d: V, e: V) -> V {
        let t = _mm512_ternarylogic_epi64::<0x96>(a, b, c);
        _mm512_ternarylogic_epi64::<0x96>(t, d, e)
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    fn theta_d(c_prev: V, c_next: V) -> V {
        xor(c_prev, rotl::<1>(c_next))
    }

    /// `absorb` on eight inputs: each input's words in rows of eight, transposed into one register per word, then the
    /// last words one at a time.
    #[inline]
    #[target_feature(enable = "avx512f")]
    fn absorb(st: &mut [V; STATE_LANES], inputs: &[u8], len: usize, at: usize, words: usize) {
        let word = |l: usize, w: usize| u64::from_le_bytes(*inputs[l * len + at + 8 * w..].first_chunk().unwrap());
        for (g, lanes) in st[..words].as_chunks_mut::<8>().0.iter_mut().enumerate() {
            let mut rows = [splat(0); 8];
            for (l, row) in rows.iter_mut().enumerate() {
                *row = load_bytes(inputs[l * len + at + 64 * g..].first_chunk().unwrap());
            }
            for (lane, col) in lanes.iter_mut().zip(transpose8(rows)) {
                *lane = xor(*lane, col);
            }
        }
        for w in words / 8 * 8..words {
            st[w] = xor(st[w], gather(|l| word(l, w)));
        }
    }

    /// `load` of little-endian words.
    #[inline]
    #[target_feature(enable = "avx512f")]
    fn load_bytes(bytes: &[u8; 64]) -> V {
        // SAFETY: `bytes` is 64 readable bytes.
        unsafe { _mm512_loadu_si512(bytes.as_ptr().cast()) }
    }

    /// `digests` on eight inputs: the four digest lanes transposed into rows, two inputs' rows at a time.
    #[inline]
    #[target_feature(enable = "avx512f")]
    fn digests(st: &[V; STATE_LANES], out: &mut [MaybeUninit<u8>]) {
        let zero = splat(0);
        let rows = transpose8([st[0], st[1], st[2], st[3], zero, zero, zero, zero]);
        for ([first, second], digests) in rows
            .as_chunks::<2>()
            .0
            .iter()
            .zip(out.as_chunks_mut::<{ 2 * OUT_LEN }>().0)
        {
            // SAFETY: `digests` is 64 writable bytes.
            unsafe {
                _mm512_storeu_si512(
                    digests.as_mut_ptr().cast(),
                    _mm512_shuffle_i64x2::<0x44>(*first, *second),
                )
            }
        }
    }

    /// The 8x8 transpose of 64-bit words: word `j` of row `i` becomes word `i` of row `j`.
    #[inline]
    #[target_feature(enable = "avx512f")]
    fn transpose8(r: [V; 8]) -> [V; 8] {
        // Pairs of words, then 128-bit lane picks to finish.
        let (a0, a1) = (_mm512_unpacklo_epi64(r[0], r[1]), _mm512_unpackhi_epi64(r[0], r[1]));
        let (a2, a3) = (_mm512_unpacklo_epi64(r[2], r[3]), _mm512_unpackhi_epi64(r[2], r[3]));
        let (a4, a5) = (_mm512_unpacklo_epi64(r[4], r[5]), _mm512_unpackhi_epi64(r[4], r[5]));
        let (a6, a7) = (_mm512_unpacklo_epi64(r[6], r[7]), _mm512_unpackhi_epi64(r[6], r[7]));
        let b0 = _mm512_shuffle_i64x2::<0x88>(a0, a2);
        let b1 = _mm512_shuffle_i64x2::<0x88>(a1, a3);
        let b2 = _mm512_shuffle_i64x2::<0xDD>(a0, a2);
        let b3 = _mm512_shuffle_i64x2::<0xDD>(a1, a3);
        let b4 = _mm512_shuffle_i64x2::<0x88>(a4, a6);
        let b5 = _mm512_shuffle_i64x2::<0x88>(a5, a7);
        let b6 = _mm512_shuffle_i64x2::<0xDD>(a4, a6);
        let b7 = _mm512_shuffle_i64x2::<0xDD>(a5, a7);
        [
            _mm512_shuffle_i64x2::<0x88>(b0, b4),
            _mm512_shuffle_i64x2::<0x88>(b1, b5),
            _mm512_shuffle_i64x2::<0x88>(b2, b6),
            _mm512_shuffle_i64x2::<0x88>(b3, b7),
            _mm512_shuffle_i64x2::<0xDD>(b0, b4),
            _mm512_shuffle_i64x2::<0xDD>(b1, b5),
            _mm512_shuffle_i64x2::<0xDD>(b2, b6),
            _mm512_shuffle_i64x2::<0xDD>(b3, b7),
        ]
    }

    backend!(#[inline] #[target_feature(enable = "avx512f")]);
}

/// The lane type of two states in a NEON register, and the operations that both ARM backends do alike.
#[cfg(all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"))]
macro_rules! neon_lane {
    ($(#[$attr:meta])*) => {
        use super::*;
        use core::arch::aarch64::*;

        type V = uint64x2_t;
        pub(super) const WIDTH: usize = 2;

        #[inline]
        $(#[$attr])*
        fn load(src: &[u64]) -> V {
            let [a, b] = *src.first_chunk().unwrap();
            vcombine_u64(vcreate_u64(a), vcreate_u64(b))
        }

        #[inline]
        $(#[$attr])*
        fn store(v: V, dst: &mut [u64]) {
            *dst.first_chunk_mut().unwrap() = [vgetq_lane_u64::<0>(v), vgetq_lane_u64::<1>(v)];
        }

        #[inline]
        $(#[$attr])*
        fn splat(x: u64) -> V {
            vdupq_n_u64(x)
        }

        #[inline]
        $(#[$attr])*
        fn xor(a: V, b: V) -> V {
            veorq_u64(a, b)
        }

        #[inline]
        $(#[$attr])*
        fn rotl<const N: i32>(v: V) -> V {
            let l = vshlq_u64(v, vdupq_n_s64(N as i64));
            let r = vshlq_u64(v, vdupq_n_s64(N as i64 - 64));
            vorrq_u64(l, r)
        }

        /// `absorb` on two inputs: two words of each per load, `ZIP1` and `ZIP2` turning the two rows into two lanes.
        #[inline]
        $(#[$attr])*
        fn absorb(st: &mut [V; STATE_LANES], inputs: &[u8], len: usize, at: usize, words: usize) {
            let (a, b) = (&inputs[at..][..8 * words], &inputs[len + at..][..8 * words]);
            for (p, (x, y)) in a.as_chunks().0.iter().zip(b.as_chunks().0).enumerate() {
                let (x, y) = (load_bytes(x), load_bytes(y));
                st[2 * p] = xor(st[2 * p], vzip1q_u64(x, y));
                st[2 * p + 1] = xor(st[2 * p + 1], vzip2q_u64(x, y));
            }
            if words % 2 == 1 {
                let w = words - 1;
                let word = |input: &[u8]| u64::from_le_bytes(*input[8 * w..].first_chunk().unwrap());
                st[w] = xor(st[w], load(&[word(a), word(b)]));
            }
        }

        /// `load` of little-endian words.
        #[inline]
        $(#[$attr])*
        fn load_bytes(bytes: &[u8; 16]) -> V {
            // SAFETY: `bytes` is 16 readable bytes.
            unsafe { vld1q_u64(bytes.as_ptr().cast()) }
        }

        /// `digests` on two inputs: `ZIP1` of two digest lanes is two words of the first input, `ZIP2` of the second.
        #[inline]
        $(#[$attr])*
        fn digests(st: &[V; STATE_LANES], out: &mut [MaybeUninit<u8>]) {
            let halves = [
                vzip1q_u64(st[0], st[1]),
                vzip1q_u64(st[2], st[3]),
                vzip2q_u64(st[0], st[1]),
                vzip2q_u64(st[2], st[3]),
            ];
            for (bytes, half) in out.as_chunks_mut::<16>().0.iter_mut().zip(halves) {
                let words = [vgetq_lane_u64::<0>(half), vgetq_lane_u64::<1>(half)];
                for (bytes, word) in bytes.as_chunks_mut::<8>().0.iter_mut().zip(words) {
                    bytes.write_copy_of_slice(&word.to_le_bytes());
                }
            }
        }
    };
}

/// Two states in a NEON register.
#[cfg(all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"))]
mod neon {
    neon_lane!(#[target_feature(enable = "neon")]);

    #[inline]
    #[target_feature(enable = "neon")]
    fn chi(a: V, b: V, c: V) -> V {
        veorq_u64(a, vbicq_u64(c, b))
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn xor5(a: V, b: V, c: V, d: V, e: V) -> V {
        xor(xor(xor(xor(a, b), c), d), e)
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn theta_d(c_prev: V, c_next: V) -> V {
        xor(c_prev, rotl::<1>(c_next))
    }

    backend!(#[inline] #[target_feature(enable = "neon")]);
}

/// [`neon`] with the SHA3 instructions: χ is one `BCAX`, the column parity two `EOR3` and θ's rotate-and-XOR one
/// `RAX1`.
#[cfg(all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"))]
mod sha3 {
    neon_lane!(#[target_feature(enable = "sha3")]);

    #[inline]
    #[target_feature(enable = "sha3")]
    fn chi(a: V, b: V, c: V) -> V {
        // BCAX(a, c, b) = a ^ (c & !b).
        vbcaxq_u64(a, c, b)
    }

    #[inline]
    #[target_feature(enable = "sha3")]
    fn xor5(a: V, b: V, c: V, d: V, e: V) -> V {
        veor3q_u64(veor3q_u64(a, b, c), d, e)
    }

    #[inline]
    #[target_feature(enable = "sha3")]
    fn theta_d(c_prev: V, c_next: V) -> V {
        vrax1q_u64(c_prev, c_next)
    }

    backend!(#[inline] #[target_feature(enable = "sha3")]);
}

/// Whether the CPU runs target feature `$f`: the OS's answer with `std`, else whether the build enables it.
#[cfg(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    all(target_arch = "aarch64", target_endian = "little", target_feature = "neon")
))]
macro_rules! cpu_has {
    ($f:tt) => {
        cfg_select! {
            all(feature = "std", target_arch = "x86_64") => std::arch::is_x86_feature_detected!($f),
            all(feature = "std", target_arch = "aarch64") => std::arch::is_aarch64_feature_detected!($f),
            _ => cfg!(target_feature = $f),
        }
    };
}

/// `$function($args)` of the widest backend the CPU runs. Only where the architecture's vector registers are in the
/// baseline: a soft-float target (`x86_64-unknown-none`, `aarch64-unknown-none-softfloat`) cannot enable a vector
/// feature on a function, so it hashes one state at a time, as big-endian AArch64 does.
macro_rules! dispatch {
    ($function:ident $args:tt) => {
        cfg_select! {
            all(target_arch = "x86_64", target_feature = "sse2") => {
                if cpu_has!("avx512f") {
                    // SAFETY: the CPU runs the feature the backend is compiled with.
                    unsafe { avx512::$function $args }
                } else if cpu_has!("avx2") {
                    // SAFETY: the CPU runs the feature the backend is compiled with.
                    unsafe { avx2::$function $args }
                } else {
                    scalar::$function $args
                }
            }
            all(target_arch = "aarch64", target_endian = "little", target_feature = "neon") => {
                if cpu_has!("sha3") {
                    // SAFETY: the CPU runs the feature the backend is compiled with.
                    unsafe { sha3::$function $args }
                } else {
                    // SAFETY: the build enables neon.
                    unsafe { neon::$function $args }
                }
            }
            _ => scalar::$function $args,
        }
    };
}

/// How many states the batched entry points permute at once on this CPU. They take any count, and permute the
/// remainder one at a time.
pub fn lanes() -> usize {
    cfg_select! {
        all(target_arch = "x86_64", target_feature = "sse2") => {
            if cpu_has!("avx512f") {
                avx512::WIDTH
            } else if cpu_has!("avx2") {
                avx2::WIDTH
            } else {
                scalar::WIDTH
            }
        }
        all(target_arch = "aarch64", target_endian = "little", target_feature = "neon") => neon::WIDTH,
        _ => scalar::WIDTH,
    }
}

/// Keccak-f\[1600\] of every state in place.
pub fn keccak_f_many(states: &mut [[u64; STATE_LANES]]) {
    dispatch!(keccak_f_many(states))
}

/// The first of `nonces` that, XORed into lane `at` of `template`, leaves lane `out` of the permuted state zero under
/// `mask`.
pub fn first_nonce(template: &[u64; STATE_LANES], at: usize, nonces: Range<u64>, out: usize, mask: u64) -> Option<u64> {
    assert!(
        out < 5,
        "the tested lane is in the first row, all the permutation computes in full"
    );
    dispatch!(first_nonce(template, at, nonces, out, mask))
}

/// Batched Keccak-256 of `data` split into `len`-byte inputs, writing one 32-byte digest per input to `out`.
pub fn hash_many(data: &[u8], len: usize, out: &mut [u8]) {
    hash_many_from_state(data, len, &[0; STATE_LANES], out);
}

/// [`hash_many`] continued from one sponge state shared by every input, which has absorbed whole blocks (see
/// [`zero_prefix_state`](crate::zero_prefix_state)). Byte-identical to hashing each full image.
pub fn hash_many_from_state(data: &[u8], len: usize, state: &[u64; STATE_LANES], out: &mut [u8]) {
    // SAFETY: the hash writes only whole digests, so the bytes stay initialized.
    let out = unsafe { &mut *(out as *mut [u8] as *mut [MaybeUninit<u8>]) };
    hash_many_from_state_uninit(data, len, state, out);
}

/// [`hash_many_from_state`] into bytes not yet written, every one of which it writes.
pub fn hash_many_from_state_uninit(data: &[u8], len: usize, state: &[u64; STATE_LANES], out: &mut [MaybeUninit<u8>]) {
    let n = out.len() / OUT_LEN;
    assert_eq!((data.len(), out.len()), (n * len, n * OUT_LEN));
    dispatch!(hash_many(data, len, state, out))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every batched entry point of `$backend` against one state at a time: whole groups and a remainder.
    macro_rules! matches_the_scalar_backend {
        ($backend:ident) => {{
            // SAFETY of the calls: the caller has found the backend's feature.
            let name = stringify!($backend);
            let w = MAX_WIDTH as u64;
            let template: [u64; STATE_LANES] = core::array::from_fn(|i| (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));

            let states: Vec<[u64; STATE_LANES]> = (0..2 * w + 1).map(|l| template.map(|x| x ^ (l << 32))).collect();
            let (mut got, mut want) = (states.clone(), states);
            unsafe { $backend::keccak_f_many(&mut got) };
            scalar::keccak_f_many(&mut want);
            assert_eq!(got, want, "{name} keccak_f_many");

            for start in 0..2 * w {
                for end in start..start + 3 * w {
                    assert_eq!(
                        unsafe { $backend::first_nonce(&template, 4, start..end, 3, 0xf) },
                        scalar::first_nonce(&template, 4, start..end, 3, 0xf),
                        "{name} first_nonce {start}..{end}"
                    );
                }
            }

            for len in [0usize, 8, 64, 135, 136, 137, 408] {
                let n = 2 * w as usize + 1;
                let data: Vec<u8> = (0..n * len).map(|i| (i * 31 + len) as u8).collect();
                let mut got = vec![MaybeUninit::uninit(); n * OUT_LEN];
                let mut want = vec![MaybeUninit::uninit(); n * OUT_LEN];
                unsafe { $backend::hash_many(&data, len, &template, &mut got) };
                scalar::hash_many(&data, len, &template, &mut want);
                // SAFETY: the hash writes every byte of its output.
                let (got, want) = unsafe { (got.assume_init_ref(), want.assume_init_ref()) };
                assert_eq!(got, want, "{name} hash_many {len}");
            }
        }};
    }

    /// The entry points pick the widest backend the CPU runs, not a narrower one.
    #[test]
    fn the_widest_backend_runs() {
        let widest = cfg_select! {
            all(target_arch = "x86_64", target_feature = "sse2") => {
                if cpu_has!("avx512f") {
                    8
                } else if cpu_has!("avx2") {
                    4
                } else {
                    1
                }
            }
            all(target_arch = "aarch64", target_endian = "little", target_feature = "neon") => 2,
            _ => 1,
        };
        assert_eq!(lanes(), widest);
    }

    /// Every backend this CPU runs, each of which the entry points may pick.
    #[test]
    fn every_backend_matches_the_scalar_one() {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        {
            if cpu_has!("avx2") {
                matches_the_scalar_backend!(avx2);
            }
            if cpu_has!("avx512f") {
                matches_the_scalar_backend!(avx512);
            }
        }
        #[cfg(all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"))]
        {
            matches_the_scalar_backend!(neon);
            if cpu_has!("sha3") {
                matches_the_scalar_backend!(sha3);
            }
        }
    }
}
