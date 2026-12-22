#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <vector>

// Pure C++ headers
#include "option.hpp"
#include "pde_solver.hpp"
#include "mc_engine.hpp"
#include "exotics.hpp"
#include "heston.hpp"

namespace py = pybind11;

// Helper: converts a std::vector<double> into a 1D NumPy array without copying (zero-leak)
py::array_t<double> vector_to_numpy(std::vector<double>&& vec) {
    auto* vec_ptr = new std::vector<double>(std::move(vec));
    auto capsule = py::capsule(vec_ptr, [](void* p) {
        delete reinterpret_cast<std::vector<double>*>(p);
    });
    return py::array_t<double>(
        {vec_ptr->size()},          // Shape (1D)
        {sizeof(double)},           // Strides
        vec_ptr->data(),            // Raw data pointer
        capsule                     // Python lifetime manager
    );
}

PYBIND11_MODULE(bs_hpc, m) {
    m.doc() = "High-Performance Black-Scholes Engine (C++20 Crank-Nicolson PDE & Monte Carlo)";

    // 1. Expose OptionParams struct
    py::class_<OptionParams>(m, "OptionParams")
        .def(py::init<double, double, double, double, double, bool, bool>(),
             py::arg("spot"), py::arg("strike"), py::arg("rate"),
             py::arg("volatility"), py::arg("maturity"),
             py::arg("is_call") = true, py::arg("is_american") = false)
        .def_readwrite("spot", &OptionParams::spot)
        .def_readwrite("strike", &OptionParams::strike)
        .def_readwrite("rate", &OptionParams::rate)
        .def_readwrite("volatility", &OptionParams::volatility)
        .def_readwrite("maturity", &OptionParams::maturity)
        .def_readwrite("is_call", &OptionParams::is_call)
        .def_readwrite("is_american", &OptionParams::is_american);

    // 2. Expose Crank-Nicolson PDE solver
    m.def("price_pde_crank_nicolson",
        [](const OptionParams& params, size_t space_steps, size_t time_steps) {
            std::vector<double> price_grid;
            {
                // Explicitly release the Python GIL during C++ computation
                py::gil_scoped_release release;
                price_grid = solve_crank_nicolson(params, space_steps, time_steps);
            }
            // Return directly as a zero-copy numpy.ndarray
            return vector_to_numpy(std::move(price_grid));
        },
        py::arg("params"), py::arg("space_steps") = 500, py::arg("time_steps") = 500,
        "Solves the Black-Scholes PDE via Crank-Nicolson and returns the price grid."
    );

    // 3. Expose multi-threaded Monte Carlo engine
    m.def("price_monte_carlo",
        [](const OptionParams& params, size_t num_paths, unsigned int num_threads) {
            MCResult res;
            {
                // Required so C++ threads run in parallel without blocking Python
                py::gil_scoped_release release;
                res = run_monte_carlo_parallel(params, num_paths, num_threads);
            }
            return py::make_tuple(res.price, res.std_error);
        },
        py::arg("params"), py::arg("num_paths") = 1000000, py::arg("num_threads") = 4,
        "Simulates Monte Carlo paths (antithetic variates) and returns (price, std_error)."
    );

    // Expose GreeksResult struct
    py::class_<GreeksResult>(m, "GreeksResult")
        .def_readonly("price", &GreeksResult::price)
        .def_readonly("delta", &GreeksResult::delta)
        .def_readonly("gamma", &GreeksResult::gamma)
        .def_readonly("vega", &GreeksResult::vega);

    // Greeks via Crank-Nicolson PDE
    m.def("greeks_pde",
        [](const OptionParams& params, size_t space_steps, size_t time_steps) {
            py::gil_scoped_release release;
            return compute_greeks_pde(params, space_steps, time_steps);
        },
        py::arg("params"), py::arg("space_steps") = 2000, py::arg("time_steps") = 500
    );

    // Greeks via Monte Carlo (Common Random Numbers)
    m.def("greeks_mc",
        [](const OptionParams& params, size_t num_paths, unsigned int num_threads, uint64_t seed) {
            py::gil_scoped_release release;
            return compute_greeks_mc(params, num_paths, num_threads, seed);
        },
        py::arg("params"), py::arg("num_paths") = 2000000, py::arg("num_threads") = 8, py::arg("seed") = 42
    );

    // 4. Exotic Options (Asian & Barrier)
    py::enum_<BarrierType>(m, "BarrierType")
        .value("DownAndOut", BarrierType::DownAndOut)
        .value("UpAndOut", BarrierType::UpAndOut)
        .value("DownAndIn", BarrierType::DownAndIn)
        .value("UpAndIn", BarrierType::UpAndIn);

    m.def("price_asian_mc",
        [](const OptionParams& params, size_t num_steps, size_t num_paths, unsigned int num_threads, uint64_t seed) {
            MCResult res;
            {
                py::gil_scoped_release release;
                res = price_asian_arithmetic_mc(params, num_steps, num_paths, num_threads, seed);
            }
            return py::make_tuple(res.price, res.std_error);
        },
        py::arg("params"), py::arg("num_steps") = 252, py::arg("num_paths") = 1000000,
        py::arg("num_threads") = 8, py::arg("seed") = 42,
        "Prices a discrete arithmetic Asian option using geometric control variates."
    );

    m.def("price_barrier_mc",
        [](const OptionParams& params, double barrier, BarrierType barrier_type,
           size_t num_steps, size_t num_paths, unsigned int num_threads, uint64_t seed) {
            MCResult res;
            {
                py::gil_scoped_release release;
                res = price_barrier_mc(params, barrier, barrier_type, num_steps, num_paths, num_threads, seed);
            }
            return py::make_tuple(res.price, res.std_error);
        },
        py::arg("params"), py::arg("barrier"), py::arg("barrier_type"),
        py::arg("num_steps") = 252, py::arg("num_paths") = 1000000,
        py::arg("num_threads") = 8, py::arg("seed") = 42,
        "Prices a continuous-monitoring Barrier option with Brownian Bridge correction."
    );

    // 5. Heston Stochastic Volatility Model (Andersen QE Scheme)
    py::class_<HestonParams>(m, "HestonParams")
        .def(py::init<double, double, double, double, double, double, double, double, double, bool>(),
             py::arg("spot"), py::arg("strike"), py::arg("rate"), py::arg("maturity"),
             py::arg("v0"), py::arg("kappa"), py::arg("theta"), py::arg("xi"), py::arg("rho"),
             py::arg("is_call") = true)
        .def_readwrite("spot", &HestonParams::spot)
        .def_readwrite("strike", &HestonParams::strike)
        .def_readwrite("rate", &HestonParams::rate)
        .def_readwrite("maturity", &HestonParams::maturity)
        .def_readwrite("v0", &HestonParams::v0)
        .def_readwrite("kappa", &HestonParams::kappa)
        .def_readwrite("theta", &HestonParams::theta)
        .def_readwrite("xi", &HestonParams::xi)
        .def_readwrite("rho", &HestonParams::rho)
        .def_readwrite("is_call", &HestonParams::is_call);

    m.def("price_heston_mc",
        [](const HestonParams& params, size_t num_steps, size_t num_paths, unsigned int num_threads, uint64_t seed) {
            MCResult res;
            {
                py::gil_scoped_release release;
                res = price_heston_qe_mc(params, num_steps, num_paths, num_threads, seed);
            }
            return py::make_tuple(res.price, res.std_error);
        },
        py::arg("params"), py::arg("num_steps") = 252, py::arg("num_paths") = 500000,
        py::arg("num_threads") = 8, py::arg("seed") = 42,
        "Prices a European option under the Heston model using Andersen QE Monte Carlo."
    );
}
