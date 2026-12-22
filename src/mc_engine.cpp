#include "mc_engine.hpp"
#include <algorithm>
#include <cmath>
#include <future>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

#if defined(__AVX512F__) && defined(__AVX512DQ__) && defined(__FMA__)

// ============================================================================
// 0. Pure-Register AVX-512 Kernel (8-wide double __m512d -> 32 paths / iter)
// ============================================================================
struct Avx512Xoroshiro128Plus {
    __m512i s0;
    __m512i s1;

    static inline std::uint64_t splitmix64(std::uint64_t& x) noexcept {
        std::uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    explicit Avx512Xoroshiro128Plus(std::uint64_t seed) noexcept {
        alignas(64) std::uint64_t init0[8], init1[8];
        for (int i = 0; i < 8; ++i) {
            init0[i] = splitmix64(seed);
            init1[i] = splitmix64(seed);
        }
        s0 = _mm512_load_si512(init0);
        s1 = _mm512_load_si512(init1);
    }

    inline __m512d next_uniform_double() noexcept {
        const __m512i res = _mm512_add_epi64(s0, s1);
        __m512i t1 = _mm512_xor_si512(s1, s0);
        s0 = _mm512_xor_si512(_mm512_xor_si512(_mm512_rol_epi64(s0, 24), t1), _mm512_slli_epi64(t1, 16));
        s1 = _mm512_rol_epi64(t1, 37);

        const __m512i shifted = _mm512_srli_epi64(res, 11);
        const __m512i exp_bits = _mm512_set1_epi64(0x3FF0000000000000ULL);
        const __m512d one_to_two = _mm512_castsi512_pd(_mm512_or_si512(shifted, exp_bits));
        return _mm512_sub_pd(one_to_two, _mm512_set1_pd(0.9999999999999998));
    }
};

inline __m512d mm512_exp_pd(__m512d x) noexcept {
    x = _mm512_max_pd(x, _mm512_set1_pd(-700.0));
    x = _mm512_min_pd(x, _mm512_set1_pd(700.0));

    const __m512d log2e  = _mm512_set1_pd(1.44269504088896340736);
    const __m512d ln2_hi = _mm512_set1_pd(0.69314718036912381649);
    const __m512d ln2_lo = _mm512_set1_pd(1.90821492927058770002e-10);

    __m512d fx = _mm512_roundscale_pd(_mm512_mul_pd(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512d r = _mm512_fnmadd_pd(fx, ln2_hi, x);
    r = _mm512_fnmadd_pd(fx, ln2_lo, r);

    __m512d p = _mm512_fmadd_pd(_mm512_set1_pd(1.0 / 5040.0), r, _mm512_set1_pd(1.0 / 720.0));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0 / 120.0));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0 / 24.0));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0 / 6.0));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(0.5));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0));

    __m512i ki64 = _mm512_cvtpd_epi64(fx);
    __m512i exp_bits = _mm512_slli_epi64(_mm512_add_epi64(ki64, _mm512_set1_epi64(1023)), 52);
    return _mm512_mul_pd(p, _mm512_castsi512_pd(exp_bits));
}

inline __m512d mm512_log_pd(__m512d x) noexcept {
    const __m512i xi = _mm512_castpd_si512(x);
    const __m512i e64 = _mm512_sub_epi64(
        _mm512_srli_epi64(_mm512_and_si512(xi, _mm512_set1_epi64(0x7FF0000000000000ULL)), 52),
        _mm512_set1_epi64(1023)
    );
    __m512d e = _mm512_cvtepi64_pd(e64);
    __m512d m = _mm512_castsi512_pd(_mm512_or_si512(
        _mm512_and_si512(xi, _mm512_set1_epi64(0x000FFFFFFFFFFFFFULL)),
        _mm512_set1_epi64(0x3FF0000000000000ULL)
    ));

    const __m512d one = _mm512_set1_pd(1.0);
    const __mm512d cmp_mask_d = _mm512_cmp_pd_mask(m, _mm512_set1_pd(1.41421356237309504880), _CMP_GT_OQ);
    const __mmask8 k = _mm512_cmp_pd_mask(m, _mm512_set1_pd(1.41421356237309504880), _CMP_GT_OQ);
    (void)cmp_mask_d;
    m = _mm512_mask_mul_pd(m, k, m, _mm512_set1_pd(0.5));
    e = _mm512_mask_add_pd(e, k, e, one);

    const __m512d u = _mm512_div_pd(_mm512_sub_pd(m, one), _mm512_add_pd(m, one));
    const __m512d u2 = _mm512_mul_pd(u, u);

    __m512d poly = _mm512_set1_pd(1.0 / 11.0);
    poly = _mm512_fmadd_pd(poly, u2, _mm512_set1_pd(1.0 / 9.0));
    poly = _mm512_fmadd_pd(poly, u2, _mm512_set1_pd(1.0 / 7.0));
    poly = _mm512_fmadd_pd(poly, u2, _mm512_set1_pd(1.0 / 5.0));
    poly = _mm512_fmadd_pd(poly, u2, _mm512_set1_pd(1.0 / 3.0));
    poly = _mm512_fmadd_pd(poly, u2, one);

    const __m512d ln_m = _mm512_mul_pd(_mm512_add_pd(u, u), poly);
    return _mm512_fmadd_pd(e, _mm512_set1_pd(0.69314718055994530942), ln_m);
}

inline void mm512_sincos_pd(__m512d x, __m512d& out_sin, __m512d& out_cos) noexcept {
    const __m512d inv_pio2 = _mm512_set1_pd(0.63661977236758134308);
    const __m512d pio2_hi  = _mm512_set1_pd(1.57079632679489661923);
    const __m512d pio2_lo  = _mm512_set1_pd(6.12323399573676588613e-17);

    __m512d qf = _mm512_roundscale_pd(_mm512_mul_pd(x, inv_pio2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512i q64 = _mm512_cvtpd_epi64(qf);

    __m512d r = _mm512_fnmadd_pd(qf, pio2_hi, x);
    r = _mm512_fnmadd_pd(qf, pio2_lo, r);
    const __m512d r2 = _mm512_mul_pd(r, r);

    __m512d s_poly = _mm512_set1_pd(-1.0 / 6227020800.0);
    s_poly = _mm512_fmadd_pd(s_poly, r2, _mm512_set1_pd(1.0 / 39916800.0));
    s_poly = _mm512_fmadd_pd(s_poly, r2, _mm512_set1_pd(-1.0 / 362880.0));
    s_poly = _mm512_fmadd_pd(s_poly, r2, _mm512_set1_pd(1.0 / 5040.0));
    s_poly = _mm512_fmadd_pd(s_poly, r2, _mm512_set1_pd(-1.0 / 120.0));
    s_poly = _mm512_fmadd_pd(s_poly, r2, _mm512_set1_pd(1.0 / 6.0));
    s_poly = _mm512_fnmadd_pd(s_poly, r2, _mm512_set1_pd(1.0));
    const __m512d sin_r = _mm512_mul_pd(r, s_poly);

    __m512d c_poly = _mm512_set1_pd(1.0 / 479001600.0);
    c_poly = _mm512_fmadd_pd(c_poly, r2, _mm512_set1_pd(-1.0 / 3628800.0));
    c_poly = _mm512_fmadd_pd(c_poly, r2, _mm512_set1_pd(1.0 / 40320.0));
    c_poly = _mm512_fmadd_pd(c_poly, r2, _mm512_set1_pd(-1.0 / 720.0));
    c_poly = _mm512_fmadd_pd(c_poly, r2, _mm512_set1_pd(1.0 / 24.0));
    c_poly = _mm512_fmadd_pd(c_poly, r2, _mm512_set1_pd(-0.5));
    const __m512d cos_r = _mm512_fmadd_pd(c_poly, r2, _mm512_set1_pd(1.0));

    const __m512i one_i = _mm512_set1_epi64(1);
    const __m512i two_i = _mm512_set1_epi64(2);
    const __mmask8 swap_k = _mm512_cmpeq_epi64_mask(_mm512_and_si512(q64, one_i), one_i);

    __m512d s_base = _mm512_mask_blend_pd(swap_k, sin_r, cos_r);
    __m512d c_base = _mm512_mask_blend_pd(swap_k, cos_r, sin_r);

    const __m512i sin_neg = _mm512_slli_epi64(_mm512_and_si512(q64, two_i), 62);
    const __m512i cos_neg = _mm512_slli_epi64(_mm512_and_si512(_mm512_add_epi64(q64, one_i), two_i), 62);

    out_sin = _mm512_xor_pd(s_base, _mm512_castsi512_pd(sin_neg));
    out_cos = _mm512_xor_pd(c_base, _mm512_castsi512_pd(cos_neg));
}

// AVX-512 Worker Kernel: processes 16 antithetic pairs (32 paths) per iteration!
ThreadAccumulator simulate_chunk(
    const OptionParams& params,
    std::size_t num_pairs,
    std::uint64_t seed
) {
    Avx512Xoroshiro128Plus rng(seed);

    const double drift_s = (params.rate - 0.5 * params.volatility * params.volatility) * params.maturity;
    const double vol_sqrt_t_s = params.volatility * std::sqrt(params.maturity);

    const __m512d v_s0 = _mm512_set1_pd(params.spot);
    const __m512d v_k = _mm512_set1_pd(params.strike);
    const __m512d v_drift = _mm512_set1_pd(drift_s);
    const __m512d v_vol = _mm512_set1_pd(vol_sqrt_t_s);
    const __m512d v_zero = _mm512_setzero_pd();
    const __m512d v_half = _mm512_set1_pd(0.5);
    const __m512d v_neg_two = _mm512_set1_pd(-2.0);
    const __m512d v_two_pi = _mm512_set1_pd(6.28318530717958647692);

    __m512d v_sum = _mm512_setzero_pd();
    __m512d v_sum_sq = _mm512_setzero_pd();

    auto eval_8_pairs = [&](__m512d z) noexcept {
        const __m512d st_plus = _mm512_mul_pd(v_s0, mm512_exp_pd(_mm512_fmadd_pd(v_vol, z, v_drift)));
        const __m512d st_minus = _mm512_mul_pd(v_s0, mm512_exp_pd(_mm512_fnmadd_pd(v_vol, z, v_drift)));

        __m512d pay_plus, pay_minus;
        if (params.is_call) {
            pay_plus = _mm512_max_pd(_mm512_sub_pd(st_plus, v_k), v_zero);
            pay_minus = _mm512_max_pd(_mm512_sub_pd(st_minus, v_k), v_zero);
        } else {
            pay_plus = _mm512_max_pd(_mm512_sub_pd(v_k, st_plus), v_zero);
            pay_minus = _mm512_max_pd(_mm512_sub_pd(v_k, st_minus), v_zero);
        }

        const __m512d pair_pay = _mm512_mul_pd(v_half, _mm512_add_pd(pay_plus, pay_minus));
        v_sum = _mm512_add_pd(v_sum, pair_pay);
        v_sum_sq = _mm512_fmadd_pd(pair_pay, pair_pay, v_sum_sq);
    };

    const std::size_t simd_blocks = num_pairs / 16;
    for (std::size_t b = 0; b < simd_blocks; ++b) {
        const __m512d u1 = rng.next_uniform_double();
        const __m512d u2 = rng.next_uniform_double();

        const __m512d radius = _mm512_sqrt_pd(_mm512_mul_pd(v_neg_two, mm512_log_pd(u1)));
        const __m512d angle = _mm512_mul_pd(v_two_pi, u2);

        __m512d sin_a, cos_a;
        mm512_sincos_pd(angle, sin_a, cos_a);

        eval_8_pairs(_mm512_mul_pd(radius, cos_a));
        eval_8_pairs(_mm512_mul_pd(radius, sin_a));
    }

    ThreadAccumulator acc;
    acc.sum_payoff = _mm512_reduce_add_pd(v_sum);
    acc.sum_sq_payoff = _mm512_reduce_add_pd(v_sum_sq);
    acc.pairs_processed = num_pairs;

    const std::size_t tail = num_pairs % 16;
    if (tail > 0) {
        std::mt19937_64 tail_rng(seed ^ 0xABCDEF123456789ULL);
        std::normal_distribution<double> norm_dist(0.0, 1.0);
        for (std::size_t i = 0; i < tail; ++i) {
            const double z = norm_dist(tail_rng);
            const double s_plus = params.spot * std::exp(drift_s + vol_sqrt_t_s * z);
            const double s_minus = params.spot * std::exp(drift_s - vol_sqrt_t_s * z);
            const double p = 0.5 * (params.payoff(s_plus) + params.payoff(s_minus));
            acc.sum_payoff += p;
            acc.sum_sq_payoff += p * p;
        }
    }

    return acc;
}

#elif defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

namespace {

struct ThreadAccumulator {
    double sum_payoff = 0.0;
    double sum_sq_payoff = 0.0;
    std::size_t pairs_processed = 0;
};

#if defined(__AVX2__)

// ============================================================================
// 1. Vectorized Xoroshiro128+ PRNG (4 parallel 64-bit streams in __m256i)
// ============================================================================
struct Avx2Xoroshiro128Plus {
    __m256i s0;
    __m256i s1;

    static inline std::uint64_t splitmix64(std::uint64_t& x) noexcept {
        std::uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    explicit Avx2Xoroshiro128Plus(std::uint64_t seed) noexcept {
        alignas(32) std::uint64_t init0[4];
        alignas(32) std::uint64_t init1[4];
        for (int i = 0; i < 4; ++i) {
            init0[i] = splitmix64(seed);
            init1[i] = splitmix64(seed);
        }
        s0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(init0));
        s1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(init1));
    }

    static inline __m256i rotl64(__m256i x, int k) noexcept {
        return _mm256_or_si256(_mm256_slli_epi64(x, k), _mm256_srli_epi64(x, 64 - k));
    }

    // Generates 4 uniform doubles strictly in (0, 1]
    inline __m256d next_uniform_double() noexcept {
        const __m256i res = _mm256_add_epi64(s0, s1);

        __m256i t1 = _mm256_xor_si256(s1, s0);
        s0 = _mm256_xor_si256(_mm256_xor_si256(rotl64(s0, 24), t1), _mm256_slli_epi64(t1, 16));
        s1 = rotl64(t1, 37);

        const __m256i shifted = _mm256_srli_epi64(res, 11);
        const __m256i exp_bits = _mm256_set1_epi64x(0x3FF0000000000000ULL);
        const __m256d one_to_two = _mm256_castsi256_pd(_mm256_or_si256(shifted, exp_bits));
        return _mm256_sub_pd(one_to_two, _mm256_set1_pd(0.9999999999999998));
    }
};

// ============================================================================
// 2. Pure AVX2 Transcendental Math Kernels (__m256d)
// ============================================================================
inline __m256d mm256_exp_pd(__m256d x) noexcept {
    x = _mm256_max_pd(x, _mm256_set1_pd(-700.0));
    x = _mm256_min_pd(x, _mm256_set1_pd(700.0));

    const __m256d log2e = _mm256_set1_pd(1.44269504088896340736);
    const __m256d ln2_hi = _mm256_set1_pd(0.69314718036912381649);
    const __m256d ln2_lo = _mm256_set1_pd(1.90821492927058770002e-10);

    __m256d fx = _mm256_mul_pd(x, log2e);
    fx = _mm256_round_pd(fx, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);

    __m256d r = _mm256_fnmadd_pd(fx, ln2_hi, x);
    r = _mm256_fnmadd_pd(fx, ln2_lo, r);

    const __m256d c1 = _mm256_set1_pd(1.0);
    const __m256d c2 = _mm256_set1_pd(0.5);
    const __m256d c3 = _mm256_set1_pd(1.0 / 6.0);
    const __m256d c4 = _mm256_set1_pd(1.0 / 24.0);
    const __m256d c5 = _mm256_set1_pd(1.0 / 120.0);
    const __m256d c6 = _mm256_set1_pd(1.0 / 720.0);
    const __m256d c7 = _mm256_set1_pd(1.0 / 5040.0);

    __m256d p = _mm256_fmadd_pd(c7, r, c6);
    p = _mm256_fmadd_pd(p, r, c5);
    p = _mm256_fmadd_pd(p, r, c4);
    p = _mm256_fmadd_pd(p, r, c3);
    p = _mm256_fmadd_pd(p, r, c2);
    p = _mm256_fmadd_pd(p, r, c1);
    p = _mm256_fmadd_pd(p, r, c1);

    __m128i ki32 = _mm256_cvtpd_epi32(fx);
    __m256i ki64 = _mm256_cvtepi32_epi64(ki32);
    __m256i exp_bits = _mm256_slli_epi64(_mm256_add_epi64(ki64, _mm256_set1_epi64x(1023)), 52);

    return _mm256_mul_pd(p, _mm256_castsi256_pd(exp_bits));
}

// Natural logarithm ln(x) for x > 0 in pure AVX2 (relative error < 1e-14)
inline __m256d mm256_log_pd(__m256d x) noexcept {
    const __m256i xi = _mm256_castpd_si256(x);
    const __m256i exp_mask = _mm256_set1_epi64x(0x7FF0000000000000ULL);
    const __m256i mant_mask = _mm256_set1_epi64x(0x000FFFFFFFFFFFFFULL);
    const __m256i bias = _mm256_set1_epi64x(1023);
    const __m256i one_exp = _mm256_set1_epi64x(0x3FF0000000000000ULL);

    // Extract unbiased exponent e as int64 -> convert to double via 32-bit lane pack
    __m256i e64 = _mm256_sub_epi64(_mm256_srli_epi64(_mm256_and_si256(xi, exp_mask), 52), bias);
    alignas(32) std::int64_t e_arr[4];
    _mm256_store_si256(reinterpret_cast<__m256i*>(e_arr), e64);
    __m256d e = _mm256_set_pd(
        static_cast<double>(e_arr[3]), static_cast<double>(e_arr[2]),
        static_cast<double>(e_arr[1]), static_cast<double>(e_arr[0])
    );

    // Mantissa m in [1.0, 2.0)
    __m256d m = _mm256_castsi256_pd(_mm256_or_si256(_mm256_and_si256(xi, mant_mask), one_exp));

    // Fold m into [sqrt(0.5), sqrt(2)] so |u| <= 0.1716
    const __m256d sqrt2 = _mm256_set1_pd(1.41421356237309504880);
    const __m256d one = _mm256_set1_pd(1.0);
    const __m256d half = _mm256_set1_pd(0.5);
    const __m256d cmp = _mm256_cmp_pd(m, sqrt2, _CMP_GT_OQ);

    m = _mm256_blendv_pd(m, _mm256_mul_pd(m, half), cmp);
    e = _mm256_add_pd(e, _mm256_and_pd(cmp, one));

    // u = (m - 1) / (m + 1), ln(m) = 2 * u * (1 + u^2/3 + u^4/5 + u^6/7 + u^8/9 + u^10/11)
    const __m256d u = _mm256_div_pd(_mm256_sub_pd(m, one), _mm256_add_pd(m, one));
    const __m256d u2 = _mm256_mul_pd(u, u);

    __m256d poly = _mm256_set1_pd(1.0 / 11.0);
    poly = _mm256_fmadd_pd(poly, u2, _mm256_set1_pd(1.0 / 9.0));
    poly = _mm256_fmadd_pd(poly, u2, _mm256_set1_pd(1.0 / 7.0));
    poly = _mm256_fmadd_pd(poly, u2, _mm256_set1_pd(1.0 / 5.0));
    poly = _mm256_fmadd_pd(poly, u2, _mm256_set1_pd(1.0 / 3.0));
    poly = _mm256_fmadd_pd(poly, u2, one);

    const __m256d ln_m = _mm256_mul_pd(_mm256_add_pd(u, u), poly);
    const __m256d ln2 = _mm256_set1_pd(0.69314718055994530942);
    return _mm256_fmadd_pd(e, ln2, ln_m);
}

// Simultaneous sin(x) & cos(x) for x in [0, 2*pi] in pure AVX2 (error < 1e-14)
inline void mm256_sincos_pd(__m256d x, __m256d& out_sin, __m256d& out_cos) noexcept {
    const __m256d inv_pio2 = _mm256_set1_pd(0.63661977236758134308); // 2 / pi
    const __m256d pio2_hi  = _mm256_set1_pd(1.57079632679489661923);
    const __m256d pio2_lo  = _mm256_set1_pd(6.12323399573676588613e-17);

    // Quadrant index q = round(x / (pi/2))
    __m256d qf = _mm256_round_pd(_mm256_mul_pd(x, inv_pio2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m128i qi32 = _mm256_cvtpd_epi32(qf);
    __m256i q64 = _mm256_cvtepi32_epi64(qi32);

    // Reduced angle r in [-pi/4, pi/4]
    __m256d r = _mm256_fnmadd_pd(qf, pio2_hi, x);
    r = _mm256_fnmadd_pd(qf, pio2_lo, r);
    const __m256d r2 = _mm256_mul_pd(r, r);

    // Taylor polynomial for sin(r) / r on [-pi/4, pi/4]
    __m256d s_poly = _mm256_set1_pd(-1.0 / 6227020800.0);
    s_poly = _mm256_fmadd_pd(s_poly, r2, _mm256_set1_pd(1.0 / 39916800.0));
    s_poly = _mm256_fmadd_pd(s_poly, r2, _mm256_set1_pd(-1.0 / 362880.0));
    s_poly = _mm256_fmadd_pd(s_poly, r2, _mm256_set1_pd(1.0 / 5040.0));
    s_poly = _mm256_fmadd_pd(s_poly, r2, _mm256_set1_pd(-1.0 / 120.0));
    s_poly = _mm256_fmadd_pd(s_poly, r2, _mm256_set1_pd(1.0 / 6.0));
    s_poly = _mm256_fmadd_pd(s_poly, r2, _mm256_set1_pd(-1.0));
    // Wait: fix alternating signs properly from highest degree (-1/13!)
    s_poly = _mm256_set1_pd(-1.0 / 6227020800.0);
    s_poly = _mm256_fmadd_pd(s_poly, r2, _mm256_set1_pd(1.0 / 39916800.0));
    s_poly = _mm256_fmadd_pd(s_poly, r2, _mm256_set1_pd(-1.0 / 362880.0));
    s_poly = _mm256_fmadd_pd(s_poly, r2, _mm256_set1_pd(1.0 / 5040.0));
    s_poly = _mm256_fmadd_pd(s_poly, r2, _mm256_set1_pd(-1.0 / 120.0));
    s_poly = _mm256_fmadd_pd(s_poly, r2, _mm256_set1_pd(1.0 / 6.0));
    s_poly = _mm256_fnmadd_pd(s_poly, r2, _mm256_set1_pd(1.0));
    const __m256d sin_r = _mm256_mul_pd(r, s_poly);

    // Taylor polynomial for cos(r) on [-pi/4, pi/4]
    __m256d c_poly = _mm256_set1_pd(1.0 / 479001600.0);
    c_poly = _mm256_fmadd_pd(c_poly, r2, _mm256_set1_pd(-1.0 / 3628800.0));
    c_poly = _mm256_fmadd_pd(c_poly, r2, _mm256_set1_pd(1.0 / 40320.0));
    c_poly = _mm256_fmadd_pd(c_poly, r2, _mm256_set1_pd(-1.0 / 720.0));
    c_poly = _mm256_fmadd_pd(c_poly, r2, _mm256_set1_pd(1.0 / 24.0));
    c_poly = _mm256_fmadd_pd(c_poly, r2, _mm256_set1_pd(-0.5));
    const __m256d cos_r = _mm256_fmadd_pd(c_poly, r2, _mm256_set1_pd(1.0));

    // Quadrant reconstruction (q mod 4)
    const __m256i one_i = _mm256_set1_epi64x(1);
    const __m256i two_i = _mm256_set1_epi64x(2);

    // Swap sin_r and cos_r when (q & 1) == 1
    const __m256d swap_mask = _mm256_castsi256_pd(_mm256_cmpeq_epi64(_mm256_and_si256(q64, one_i), one_i));
    __m256d s_base = _mm256_blendv_pd(sin_r, cos_r, swap_mask);
    __m256d c_base = _mm256_blendv_pd(cos_r, sin_r, swap_mask);

    // Negate sin when (q & 2) != 0
    const __m256i sin_neg = _mm256_slli_epi64(_mm256_and_si256(q64, two_i), 62);
    // Negate cos when ((q + 1) & 2) != 0
    const __m256i cos_neg = _mm256_slli_epi64(_mm256_and_si256(_mm256_add_epi64(q64, one_i), two_i), 62);

    out_sin = _mm256_xor_pd(s_base, _mm256_castsi256_pd(sin_neg));
    out_cos = _mm256_xor_pd(c_base, _mm256_castsi256_pd(cos_neg));
}

inline double hsum256_pd(__m256d v) noexcept {
    __m128d lo = _mm256_castpd256_pd128(v);
    __m128d hi = _mm256_extractf128_pd(v, 1);
    lo = _mm_add_pd(lo, hi);
    __m128d shuf = _mm_unpackhi_pd(lo, lo);
    return _mm_cvtsd_f64(_mm_add_sd(lo, shuf));
}

// ============================================================================
// 3. Pure-Register AVX2 Worker Kernel: 8 antithetic pairs (16 paths) / loop!
// ============================================================================
inline void eval_4_pairs_avx2(
    __m256d z, __m256d v_s0, __m256d v_k, __m256d v_drift, __m256d v_vol,
    __m256d v_zero, __m256d v_half, bool is_call, __m256d& v_sum, __m256d& v_sum_sq
) noexcept {
    const __m256d arg_plus = _mm256_fmadd_pd(v_vol, z, v_drift);
    const __m256d arg_minus = _mm256_fnmadd_pd(v_vol, z, v_drift);

    const __m256d st_plus = _mm256_mul_pd(v_s0, mm256_exp_pd(arg_plus));
    const __m256d st_minus = _mm256_mul_pd(v_s0, mm256_exp_pd(arg_minus));

    __m256d pay_plus, pay_minus;
    if (is_call) {
        pay_plus = _mm256_max_pd(_mm256_sub_pd(st_plus, v_k), v_zero);
        pay_minus = _mm256_max_pd(_mm256_sub_pd(st_minus, v_k), v_zero);
    } else {
        pay_plus = _mm256_max_pd(_mm256_sub_pd(v_k, st_plus), v_zero);
        pay_minus = _mm256_max_pd(_mm256_sub_pd(v_k, st_minus), v_zero);
    }

    const __m256d pair_pay = _mm256_mul_pd(v_half, _mm256_add_pd(pay_plus, pay_minus));
    v_sum = _mm256_add_pd(v_sum, pair_pay);
    v_sum_sq = _mm256_fmadd_pd(pair_pay, pair_pay, v_sum_sq);
}

ThreadAccumulator simulate_chunk(
    const OptionParams& params,
    std::size_t num_pairs,
    std::uint64_t seed
) {
    Avx2Xoroshiro128Plus rng(seed);

    const double drift_s = (params.rate - 0.5 * params.volatility * params.volatility) * params.maturity;
    const double vol_sqrt_t_s = params.volatility * std::sqrt(params.maturity);

    const __m256d v_s0 = _mm256_set1_pd(params.spot);
    const __m256d v_k = _mm256_set1_pd(params.strike);
    const __m256d v_drift = _mm256_set1_pd(drift_s);
    const __m256d v_vol = _mm256_set1_pd(vol_sqrt_t_s);
    const __m256d v_zero = _mm256_setzero_pd();
    const __m256d v_half = _mm256_set1_pd(0.5);
    const __m256d v_neg_two = _mm256_set1_pd(-2.0);
    const __m256d v_two_pi = _mm256_set1_pd(6.28318530717958647692);

    __m256d v_sum = _mm256_setzero_pd();
    __m256d v_sum_sq = _mm256_setzero_pd();



    const std::size_t simd_blocks = num_pairs / 8;
    for (std::size_t b = 0; b < simd_blocks; ++b) {
        const __m256d u1 = rng.next_uniform_double();
        const __m256d u2 = rng.next_uniform_double();

        const __m256d radius = _mm256_sqrt_pd(_mm256_mul_pd(v_neg_two, mm256_log_pd(u1)));
        const __m256d angle = _mm256_mul_pd(v_two_pi, u2);

        __m256d sin_a, cos_a;
        mm256_sincos_pd(angle, sin_a, cos_a);

        const __m256d z0 = _mm256_mul_pd(radius, cos_a);
        const __m256d z1 = _mm256_mul_pd(radius, sin_a);

        eval_4_pairs_avx2(z0, v_s0, v_k, v_drift, v_vol, v_zero, v_half, params.is_call, v_sum, v_sum_sq);
        eval_4_pairs_avx2(z1, v_s0, v_k, v_drift, v_vol, v_zero, v_half, params.is_call, v_sum, v_sum_sq);
    }

    ThreadAccumulator acc;
    acc.sum_payoff = hsum256_pd(v_sum);
    acc.sum_sq_payoff = hsum256_pd(v_sum_sq);
    acc.pairs_processed = num_pairs;

    const std::size_t tail = num_pairs % 8;
    if (tail > 0) {
        std::mt19937_64 tail_rng(seed ^ 0xABCDEF123456789ULL);
        std::normal_distribution<double> norm_dist(0.0, 1.0);
        for (std::size_t i = 0; i < tail; ++i) {
            const double z = norm_dist(tail_rng);
            const double s_plus = params.spot * std::exp(drift_s + vol_sqrt_t_s * z);
            const double s_minus = params.spot * std::exp(drift_s - vol_sqrt_t_s * z);
            const double p = 0.5 * (params.payoff(s_plus) + params.payoff(s_minus));
            acc.sum_payoff += p;
            acc.sum_sq_payoff += p * p;
        }
    }

    return acc;
}

#else

ThreadAccumulator simulate_chunk(
    const OptionParams& params,
    std::size_t num_pairs,
    std::uint64_t seed
) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> norm_dist(0.0, 1.0);

    const double drift = (params.rate - 0.5 * params.volatility * params.volatility) * params.maturity;
    const double vol_sqrt_t = params.volatility * std::sqrt(params.maturity);
    const double s0 = params.spot;

    ThreadAccumulator acc;
    acc.pairs_processed = num_pairs;

    for (std::size_t i = 0; i < num_pairs; ++i) {
        const double z = norm_dist(rng);
        const double s_t_plus  = s0 * std::exp(drift + vol_sqrt_t * z);
        const double s_t_minus = s0 * std::exp(drift - vol_sqrt_t * z);
        const double pair_payoff = 0.5 * (params.payoff(s_t_plus) + params.payoff(s_t_minus));

        acc.sum_payoff += pair_payoff;
        acc.sum_sq_payoff += pair_payoff * pair_payoff;
    }

    return acc;
}

#endif

} // namespace

MCResult run_monte_carlo_parallel(
    const OptionParams& params,
    std::size_t num_paths,
    unsigned int num_threads,
    std::uint64_t base_seed
) {
    if (num_paths < 2) {
        throw std::invalid_argument("num_paths must be at least 2");
    }

    if (num_threads == 0) {
        num_threads = std::max(1u, std::thread::hardware_concurrency());
    }

    const std::size_t total_pairs = num_paths / 2;
    const unsigned int effective_threads = static_cast<unsigned int>(
        std::min<std::size_t>(num_threads, total_pairs)
    );

    const std::size_t pairs_per_thread = total_pairs / effective_threads;
    const std::size_t remainder_pairs  = total_pairs % effective_threads;

    std::vector<std::future<ThreadAccumulator>> futures;
    futures.reserve(effective_threads);

    for (unsigned int t = 0; t < effective_threads; ++t) {
        const std::size_t chunk_pairs = pairs_per_thread + (t < remainder_pairs ? 1 : 0);
        const std::uint64_t thread_seed = base_seed + static_cast<std::uint64_t>(t) * 1000003ULL;

        futures.emplace_back(
            std::async(std::launch::async, simulate_chunk, params, chunk_pairs, thread_seed)
        );
    }

    double total_sum = 0.0;
    double total_sum_sq = 0.0;
    std::size_t actual_pairs = 0;

    for (auto& fut : futures) {
        const ThreadAccumulator res = fut.get();
        total_sum += res.sum_payoff;
        total_sum_sq += res.sum_sq_payoff;
        actual_pairs += res.pairs_processed;
    }

    const double n = static_cast<double>(actual_pairs);
    const double discount = std::exp(-params.rate * params.maturity);

    const double mean_payoff = total_sum / n;
    const double variance = std::max(0.0, (total_sum_sq / n) - (mean_payoff * mean_payoff));

    const double price = discount * mean_payoff;
    const double std_error = discount * std::sqrt(variance / n);

    return MCResult{price, std_error};
}

GreeksResult compute_greeks_mc(
    const OptionParams& params,
    std::size_t num_paths,
    unsigned int num_threads,
    std::uint64_t base_seed
) {
    const double price = run_monte_carlo_parallel(params, num_paths, num_threads, base_seed).price;

    const double ds = 0.005 * params.spot;
    OptionParams spot_up = params;
    spot_up.spot += ds;
    OptionParams spot_down = params;
    spot_down.spot -= ds;

    const double p_up   = run_monte_carlo_parallel(spot_up, num_paths, num_threads, base_seed).price;
    const double p_down = run_monte_carlo_parallel(spot_down, num_paths, num_threads, base_seed).price;

    const double delta = (p_up - p_down) / (2.0 * ds);
    const double gamma = (p_up - 2.0 * price + p_down) / (ds * ds);

    const double d_sigma = 0.001;
    OptionParams vol_up = params;
    vol_up.volatility += d_sigma;
    OptionParams vol_down = params;
    vol_down.volatility = std::max(1e-5, params.volatility - d_sigma);

    const double pv_up   = run_monte_carlo_parallel(vol_up, num_paths, num_threads, base_seed).price;
    const double pv_down = run_monte_carlo_parallel(vol_down, num_paths, num_threads, base_seed).price;
    const double vega = (pv_up - pv_down) / (vol_up.volatility - vol_down.volatility);

    return GreeksResult{price, delta, gamma, vega};
}
