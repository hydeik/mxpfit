///
/// \file benchmark.cpp
///
/// Timing of the C++ implementation on the two cases the Rust port is
/// measured on (`benches/fit.rs`), single-threaded:
///
/// - Example 1: `FastESPRIT<double>::compute` on sinc(x) with the spacing
///   1/16, N = 2^8 ... 2^18, L = N / 2, M = min(L, 500), eps = 1e-12. The
///   solver is constructed outside the measurement.
/// - Example 3: `BalancedTruncation<T>::compute` on the random exponential
///   sum of 500 terms of the oracle fixtures, delta = 1e-12, for `double` and
///   `std::complex<double>`.
///
/// Usage: oracle_benchmark [example1] [example3] [n=<N>] [seed=<S>]
///
/// Without arguments both examples run; `n=<N>` runs Example 1 for the number
/// of samples `N` only. The C++ implementation draws the starting vector of
/// the Lanczos bidiagonalization with the unseeded `std::rand`, and the time
/// of a fit depends on it (through the number of iterations of the weights
/// solve, and through its fallback to the dense solve). Every run of a case
/// is therefore given the same starting vector, that of `std::srand(S)`
/// (default 1).
///
/// Every case is repeated for at least two seconds and at least ten times;
/// the minimum, the median and the mean of the times are printed in
/// microseconds.
///
#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include <mxpfit/balanced_truncation.hpp>
#include <mxpfit/exponential_sum.hpp>
#include <mxpfit/fast_esprit.hpp>

namespace
{

using Index = Eigen::Index;
using Clock = std::chrono::steady_clock;

double sinc(double x)
{
    return std::abs(x) < 1.0e-4 ? 1.0 - x * x / 6.0 : std::sin(x) / x;
}

// Runs `f` repeatedly and prints the statistics of its running time.
template <typename F>
void measure(const char* name, F&& f)
{
    const double min_total_us = 2.0e6;
    const std::size_t min_runs = 10;

    f(); // warm-up
    std::vector<double> times;
    double total = 0.0;
    while (times.size() < min_runs || total < min_total_us)
    {
        const auto start = Clock::now();
        f();
        const double us =
            std::chrono::duration<double, std::micro>(Clock::now() - start)
                .count();
        times.push_back(us);
        total += us;
    }
    std::sort(times.begin(), times.end());
    const std::size_t n = times.size();
    const double median =
        n % 2 == 1 ? times[n / 2] : 0.5 * (times[n / 2 - 1] + times[n / 2]);
    std::printf("%-44s runs %6zu  min %12.2f  median %12.2f  mean %12.2f us\n",
                name, n, times.front(), median, total / double(n));
    std::fflush(stdout);
}

// A value that the optimizer must assume is used.
volatile double g_sink;

void example1(long only_n, unsigned seed)
{
    using ESPRIT = mxpfit::FastESPRIT<double>;
    const double h   = 1.0 / 16.0;
    const double eps = 1.0e-12;
    for (int log2_n = 8; log2_n <= 18; ++log2_n)
    {
        const Index N = Index(1) << log2_n;
        if (only_n != 0 && only_n != static_cast<long>(N))
        {
            continue;
        }
        const Index L = N / 2;
        const Index M = std::min(L, Index(500));
        Eigen::VectorXd fvals(N);
        for (Index i = 0; i < N; ++i)
        {
            fvals(i) = sinc(double(i) * h);
        }
        ESPRIT esprit(N, L, M);
        Index n_terms = 0;
        Index rank    = 0;
        char name[64];
        std::snprintf(name, sizeof(name), "example1_fast_esprit_sinc/%ld",
                      static_cast<long>(N));
        measure(name, [&]() {
            // The starting vector of the Lanczos bidiagonalization is drawn
            // with `std::rand`: the same one in every run.
            std::srand(seed);
            const auto ret = esprit.compute(fvals, 0.0, h, eps);
            n_terms        = ret.size();
            rank           = esprit.lanczos().rank();
            g_sink         = std::real(ret.weight(0));
        });
        std::printf("    terms: %ld, Lanczos rank: %ld\n",
                    static_cast<long>(n_terms), static_cast<long>(rank));
    }
}

template <typename R>
R uniform(std::mt19937& gen, R lo, R hi)
{
    return std::uniform_real_distribution<R>(lo, hi)(gen);
}

// The random sums of `oracle/generate_fixtures.cpp`.
void random_exponential_sum(std::mt19937& gen,
                            mxpfit::ExponentialSum<double>& f)
{
    for (Index i = 0; i < f.size(); ++i)
    {
        f.exponent(i) = uniform(gen, 0.0, 1.0);
        f.weight(i)   = uniform(gen, 0.0, 1.0);
    }
}

void random_exponential_sum(std::mt19937& gen,
                            mxpfit::ExponentialSum<std::complex<double>>& f)
{
    const double pi = double(EIGEN_PI);
    for (Index i = 0; i < f.size(); ++i)
    {
        const double radius = uniform(gen, 0.0, 1.0);
        const double angle  = pi * (uniform(gen, 0.0, 1.0) - 0.5);
        const double w_re   = 2.0 * uniform(gen, 0.0, 1.0) - 1.0;
        const double w_im   = 2.0 * uniform(gen, 0.0, 1.0) - 1.0;
        f.exponent(i)       = -std::log(std::polar(radius, angle));
        f.weight(i)         = std::complex<double>(w_re, w_im);
    }
}

template <typename T>
void example3(const char* name)
{
    // The seed and the size of the fixtures `balanced_truncation_*`.
    std::mt19937 gen(3003u);
    mxpfit::ExponentialSum<T> orig(500);
    random_exponential_sum(gen, orig);

    mxpfit::BalancedTruncation<T> truncation;
    Index n_terms = 0;
    measure(name, [&]() {
        const mxpfit::ExponentialSum<T> ret = truncation.compute(orig, 1.0e-12);
        n_terms                             = ret.size();
        g_sink                              = std::real(ret.weight(0));
    });
    std::printf("    terms: %ld, first exponent (real part) %.17g\n",
                static_cast<long>(n_terms), std::real(orig.exponent(0)));
}

} // namespace

int main(int argc, char** argv)
{
    bool run1 = argc == 1;
    bool run3 = argc == 1;
    long only_n   = 0; // Example 1 for this number of samples only
    unsigned seed = 1; // of the starting vector in Example 1
    for (int i = 1; i < argc; ++i)
    {
        run1 = run1 || std::strcmp(argv[i], "example1") == 0;
        run3 = run3 || std::strcmp(argv[i], "example3") == 0;
        if (std::strncmp(argv[i], "n=", 2) == 0)
        {
            only_n = std::atol(argv[i] + 2);
            run1   = true;
        }
        if (std::strncmp(argv[i], "seed=", 5) == 0)
        {
            seed = static_cast<unsigned>(std::atol(argv[i] + 5));
        }
    }
    if (run1)
    {
        example1(only_n, seed);
    }
    if (run3)
    {
        example3<double>("example3_balanced_truncation/f64");
        example3<std::complex<double>>("example3_balanced_truncation/c64");
    }
    return 0;
}
