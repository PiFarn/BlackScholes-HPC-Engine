#include "mc_engine.hpp"
#include <algorithm>
#include <cmath>
#include <future>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace {

struct ThreadAccumulator {
    double sum_payoff = 0.0;
    double sum_sq_payoff = 0.0;
    std::size_t pairs_processed = 0;
};

#if defined(__AVX2__)

// 1. Vectorized Xoroshiro128+ PRNG (4 parallel 64-bit streams in __m256i)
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

// 2. Fast Vectorized exp(x) for 4 doubles (__m256d)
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

inline double hsum256_pd(__m256d v) noexcept {
    __m128d lo = _mm256_castpd256_pd128(v);
    __m128d hi = _mm256_extractf128_pd(v, 1);
    lo = _mm_add_pd(lo, hi);
    __m128d shuf = _mm_unpackhi_pd(lo, lo);
    return _mm_cvtsd_f64(_mm_add_sd(lo, shuf));
}

// 3. AVX2 Worker Kernel: processes 4 antithetic pairs (8 paths) per iteration
ThreadAccumulator simulate_chunk(
    const OptionParams& params,
    std::size_t num_pairs,
    std::uint64_t seed
) {
    Avx2Xoroshiro128Plus rng(seed);

    const double drift_s = (params.rate - 0.5 * params.volatility * params.volatility) * params.maturity;
    const double vol_sqrt_t_s = params.volatility * std::sqrt(params.maturity);
    const double two_pi = 6.28318530717958647692;

    const __m256d v_s0 = _mm256_set1_pd(params.spot);
    const __m256d v_k = _mm256_set1_pd(params.strike);
    const __m256d v_drift = _mm256_set1_pd(drift_s);
    const __m256d v_vol = _mm256_set1_pd(vol_sqrt_t_s);
    const __m256d v_zero = _mm256_setzero_pd();
    const __m256d v_half = _mm256_set1_pd(0.5);

    __m256d v_sum = _mm256_setzero_pd();
    __m256d v_sum_sq = _mm256_setzero_pd();

    const std::size_t simd_blocks = num_pairs / 4;
    for (std::size_t b = 0; b < simd_blocks; ++b) {
        __m256d u1 = rng.next_uniform_double();
        __m256d u2 = rng.next_uniform_double();

        alignas(32) double u1_arr[4], u2_arr[4], z_arr[4];
        _mm256_store_pd(u1_arr, u1);
        _mm256_store_pd(u2_arr, u2);
        for (int i = 0; i < 2; ++i) {
            const double radius = std::sqrt(-2.0 * std::log(u1_arr[i]));
            const double angle = two_pi * u2_arr[i];
            z_arr[2 * i]     = radius * std::cos(angle);
            z_arr[2 * i + 1] = radius * std::sin(angle);
        }
        const __m256d z = _mm256_load_pd(z_arr);

        const __m256d arg_plus = _mm256_fmadd_pd(v_vol, z, v_drift);
        const __m256d arg_minus = _mm256_fnmadd_pd(v_vol, z, v_drift);

        const __m256d st_plus = _mm256_mul_pd(v_s0, mm256_exp_pd(arg_plus));
        const __m256d st_minus = _mm256_mul_pd(v_s0, mm256_exp_pd(arg_minus));

        __m256d pay_plus, pay_minus;
        if (params.is_call) {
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

    ThreadAccumulator acc;
    acc.sum_payoff = hsum256_pd(v_sum);
    acc.sum_sq_payoff = hsum256_pd(v_sum_sq);
    acc.pairs_processed = num_pairs;

    const std::size_t tail = num_pairs % 4;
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

#else // Scalar fallback for non-AVX2 architectures (e.g., ARM64)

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

#endif // __AVX2__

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
