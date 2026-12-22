import numpy as np
from scipy.stats import norm
import bs_hpc

def bs_exact_greeks(S: float, K: float, r: float, sigma: float, T: float, is_call: bool = True):
    sqrt_t = np.sqrt(T)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    pdf_d1 = norm.pdf(d1)

    if is_call:
        price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
        delta = norm.cdf(d1)
    else:
        price = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
        delta = norm.cdf(d1) - 1.0

    gamma = pdf_d1 / (S * sigma * sqrt_t)
    vega = S * pdf_d1 * sqrt_t
    return float(price), float(delta), float(gamma), float(vega)

def run_tests():
    S, K, r, sigma, T = 100.0, 100.0, 0.05, 0.20, 1.0
    call_eu = bs_hpc.OptionParams(S, K, r, sigma, T, is_call=True, is_american=False)
    put_eu  = bs_hpc.OptionParams(S, K, r, sigma, T, is_call=False, is_american=False)
    put_am  = bs_hpc.OptionParams(S, K, r, sigma, T, is_call=False, is_american=True)

    # 1. Exact Analytical Reference
    exact_p, exact_d, exact_g, exact_v = bs_exact_greeks(S, K, r, sigma, T, is_call=True)

    # 2. PDE Crank-Nicolson & Greeks
    pde_g = bs_hpc.greeks_pde(call_eu, space_steps=4000, time_steps=1000)
    assert abs(pde_g.price - exact_p) < 1e-4, f"PDE Price mismatch: {pde_g.price} vs {exact_p}"
    assert abs(pde_g.delta - exact_d) < 1e-4, f"PDE Delta mismatch: {pde_g.delta} vs {exact_d}"
    assert abs(pde_g.gamma - exact_g) < 1e-4, f"PDE Gamma mismatch: {pde_g.gamma} vs {exact_g}"
    assert abs(pde_g.vega  - exact_v) < 1e-3, f"PDE Vega mismatch:  {pde_g.vega} vs {exact_v}"
    print("[PASS] PDE European Call Price & Greeks (Delta, Gamma, Vega)")

    # 3. Zero-copy NumPy capsule memory integrity check
    grid = bs_hpc.price_pde_crank_nicolson(call_eu, space_steps=1000, time_steps=200)
    assert isinstance(grid, np.ndarray) and grid.shape == (1001,)
    assert np.all(np.isfinite(grid))
    print("[PASS] Zero-copy NumPy grid transfer & memory safety")

    # 4. American Put (PSOR solver): American Put >= European Put
    put_eu_price = bs_hpc.greeks_pde(put_eu, space_steps=2000, time_steps=500).price
    put_am_price = bs_hpc.greeks_pde(put_am, space_steps=2000, time_steps=500).price
    assert put_am_price > put_eu_price, f"American Put ({put_am_price}) must exceed European Put ({put_eu_price})"
    print(f"[PASS] American Put PSOR solver (EU: {put_eu_price:.4f} < US: {put_am_price:.4f})")

    # 5. Monte Carlo & Common Random Numbers (CRN) Greeks
    mc_g = bs_hpc.greeks_mc(call_eu, num_paths=2_000_000, num_threads=4, seed=42)
    assert abs(mc_g.price - exact_p) < 2e-2, f"MC Price mismatch: {mc_g.price} vs {exact_p}"
    assert abs(mc_g.delta - exact_d) < 5e-3, f"MC Delta mismatch: {mc_g.delta} vs {exact_d}"
    assert abs(mc_g.gamma - exact_g) < 5e-3, f"MC Gamma mismatch: {mc_g.gamma} vs {exact_g}"
    assert abs(mc_g.vega  - exact_v) < 5e-2, f"MC Vega mismatch:  {mc_g.vega} vs {exact_v}"
    print("[PASS] Monte Carlo Parallel Engine & CRN Greeks")


    # 6. Discrete Arithmetic Asian Option (Control Variate + Antithetic)
    asian_p, asian_err = bs_hpc.price_asian_mc(call_eu, num_steps=252, num_paths=500_000, num_threads=8)
    assert 0.0 < asian_p < exact_p, f"Asian Call ({asian_p}) must be less than Vanilla Call ({exact_p})"
    assert asian_err < 1e-3, f"Control variate std_error too high: {asian_err}"
    print(f"[PASS] Arithmetic Asian Call MC (Price: {asian_p:.4f} +/- {1.96*asian_err:.5f} < Vanilla {exact_p:.4f})")

    # 7. Barrier Options In-Out Parity: Down-and-Out + Down-and-In == Vanilla Call
    dao_p, _ = bs_hpc.price_barrier_mc(call_eu, barrier=85.0, barrier_type=bs_hpc.BarrierType.DownAndOut, num_steps=252, num_paths=500_000, num_threads=8)
    dai_p, _ = bs_hpc.price_barrier_mc(call_eu, barrier=85.0, barrier_type=bs_hpc.BarrierType.DownAndIn,  num_steps=252, num_paths=500_000, num_threads=8)
    assert abs((dao_p + dai_p) - exact_p) < 5e-2, f"Barrier In-Out parity failed: {dao_p + dai_p} vs {exact_p}"
    print(f"[PASS] Barrier In-Out Parity (DO: {dao_p:.4f} + DI: {dai_p:.4f} = {dao_p + dai_p:.4f} vs Vanilla {exact_p:.4f})")


    # 8. Heston Stochastic Volatility (Andersen QE) -> Black-Scholes limit when xi -> 0
    heston_bs = bs_hpc.HestonParams(
        spot=S, strike=K, rate=r, maturity=T,
        v0=sigma**2, kappa=2.0, theta=sigma**2, xi=1e-3, rho=-0.7, is_call=True
    )
    h_price, h_err = bs_hpc.price_heston_mc(heston_bs, num_steps=100, num_paths=500_000, num_threads=8)
    assert abs(h_price - exact_p) < 3e-2, f"Heston BS-limit mismatch: {h_price} vs {exact_p}"
    print(f"[PASS] Heston Andersen-QE MC (BS limit: {h_price:.4f} +/- {1.96*h_err:.4f} vs Exact {exact_p:.4f})")

    print("\nALL TESTS PASSED SUCCESSFULLY!")

if __name__ == "__main__":
    run_tests()

