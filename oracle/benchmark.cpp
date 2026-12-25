///
/// \file benchmark.cpp
///
/// Timing of the C++ implementation on the two cases the Rust port is
/// measured on (`benches/fit.rs`), single-threaded:
///
/// - Example 1: `FastESPRIT<T>::compute` on sinc(x) with the spacing 1/16,
///   N = 2^8 ... 2^18, L = N / 2, M = min(L, 500), for `float` and `double`.
///   The solver is constructed outside the measurement.
/// - Example 3: `BalancedTruncation<T>::compute` on the random exponential
///   sum of 500 terms of the oracle fixtures, for `float`, `double` and their
///   complex types. The sum is read from the fixture, so that it does not
///   depend on the random distributions of the C++ standard library.
///
/// The accuracy is 1e-12 in double and 1e-4 in single precision, that of the
/// oracle fixtures of the same cases.
///
/// Usage: oracle_benchmark [example1] [example3] [f32] [c32] [f64] [c64]
///                         [n=<N>] [seed=<S>] [fixtures=<DIR>]
///                         [time=<SECONDS>] [runs=<N>] [warmup=0|1] [ftz]
///
/// Without the name of an example both run, and without that of a scalar all
/// of them; `n=<N>` runs Example 1 for the number of samples `N` only;
/// `fixtures=<DIR>` is the directory of the end-to-end fixtures. The C++ implementation draws the starting vector of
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
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__SSE2__)
#include <xmmintrin.h>
#endif

#include <mxpfit/balanced_truncation.hpp>
#include <mxpfit/exponential_sum.hpp>
#include <mxpfit/fast_esprit.hpp>

namespace
{

using Index = Eigen::Index;
using Clock = std::chrono::steady_clock;

// The accuracy of the single and of the double precision cases.
template <typename R>
R accuracy();

template <>
float accuracy<float>()
{
    return 1.0e-4f;
}

template <>
double accuracy<double>()
{
    return 1.0e-12;
}

double sinc(double x)
{
    return std::abs(x) < 1.0e-4 ? 1.0 - x * x / 6.0 : std::sin(x) / x;
}

// The least time and number of runs of a case (`time=`, `runs=`), and whether
// a run that is not timed comes first (`warmup=`).
double g_seconds   = 2.0;
std::size_t g_runs = 10;
bool g_warmup      = true;

// Runs `f` repeatedly and prints the statistics of its running time.
template <typename F>
void measure(const char* name, F&& f)
{
    const double min_total_us  = g_seconds * 1.0e6;
    const std::size_t min_runs = g_runs;

    if (g_warmup)
    {
        f();
    }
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

template <typename R>
void example1(const char* scalar, long only_n, unsigned seed)
{
    using ESPRIT = mxpfit::FastESPRIT<R>;
    const R h    = R(1) / R(16);
    const R eps  = accuracy<R>();
    for (int log2_n = 8; log2_n <= 18; ++log2_n)
    {
        const Index N = Index(1) << log2_n;
        if (only_n != 0 && only_n != static_cast<long>(N))
        {
            continue;
        }
        const Index L = N / 2;
        const Index M = std::min(L, Index(500));
        // Evaluated in double precision and rounded, as in `benches/fit.rs`.
        Eigen::Matrix<R, Eigen::Dynamic, 1> fvals(N);
        for (Index i = 0; i < N; ++i)
        {
            fvals(i) = static_cast<R>(sinc(double(i) * double(h)));
        }
        ESPRIT esprit(N, L, M);
        Index n_terms = 0;
        Index rank    = 0;
        char name[64];
        std::snprintf(name, sizeof(name), "example1_fast_esprit_sinc/%s/%ld",
                      scalar, static_cast<long>(N));
        measure(name, [&]() {
            // The starting vector of the Lanczos bidiagonalization is drawn
            // with `std::rand`: the same one in every run.
            std::srand(seed);
            const auto ret = esprit.compute(fvals, R(0), h, eps);
            n_terms        = ret.size();
            rank           = esprit.lanczos().rank();
            g_sink         = std::real(ret.weight(0));
        });
        std::printf("    terms: %ld, Lanczos rank: %ld\n",
                    static_cast<long>(n_terms), static_cast<long>(rank));
    }
}

// Reads the next number at or after `pos`, which is moved behind it.
template <typename R>
R next_number(const std::string& text, std::size_t& pos)
{
    pos = text.find_first_of("-0123456789", pos);
    if (pos == std::string::npos)
    {
        throw std::runtime_error("the fixture ends early");
    }
    const char* first = text.c_str() + pos;
    char* last        = nullptr;
    const double x    = std::strtod(first, &last);
    pos += static_cast<std::size_t>(last - first);
    return static_cast<R>(x);
}

template <typename R>
void read_number(const std::string& text, std::size_t& pos, R& x)
{
    x = next_number<R>(text, pos);
}

// A complex number is written as `[re, im]`.
template <typename R>
void read_number(const std::string& text, std::size_t& pos, std::complex<R>& x)
{
    const R re = next_number<R>(text, pos);
    const R im = next_number<R>(text, pos);
    x          = std::complex<R>(re, im);
}

// The input of the fixture `balanced_truncation_<scalar>.json`.
template <typename T>
mxpfit::ExponentialSum<T> read_sum(const std::string& directory,
                                   const char* scalar)
{
    const std::string path =
        directory + "/balanced_truncation_" + scalar + ".json";
    std::ifstream file(path);
    if (!file)
    {
        throw std::runtime_error("cannot read " + path);
    }
    const std::string text((std::istreambuf_iterator<char>(file)),
                           std::istreambuf_iterator<char>());
    const auto behind = [&](const char* key, std::size_t from) {
        const std::size_t pos = text.find(key, from);
        if (pos == std::string::npos)
        {
            throw std::runtime_error(path + " has no " + key);
        }
        return pos + std::strlen(key);
    };
    const std::size_t input = behind("\"input\"", 0);
    std::size_t pos         = behind("\"n_terms\"", input);
    mxpfit::ExponentialSum<T> f(next_number<Index>(text, pos));
    pos = behind("\"exponents\"", input);
    for (Index i = 0; i < f.size(); ++i)
    {
        read_number(text, pos, f.exponent(i));
    }
    pos = behind("\"weights\"", input);
    for (Index i = 0; i < f.size(); ++i)
    {
        read_number(text, pos, f.weight(i));
    }
    return f;
}

template <typename T>
void example3(const char* scalar, const std::string& fixtures)
{
    using R = typename Eigen::NumTraits<T>::Real;

    const mxpfit::ExponentialSum<T> orig = read_sum<T>(fixtures, scalar);
    const R delta                        = accuracy<R>();
    const std::string name =
        std::string("example3_balanced_truncation/") + scalar;

    mxpfit::BalancedTruncation<T> truncation;
    Index n_terms = 0;
    measure(name.c_str(), [&]() {
        const mxpfit::ExponentialSum<T> ret = truncation.compute(orig, delta);
        n_terms                             = ret.size();
        g_sink                              = std::real(ret.weight(0));
    });
    std::printf("    terms: %ld, first exponent (real part) %.17g\n",
                static_cast<long>(n_terms),
                static_cast<double>(std::real(orig.exponent(0))));
}

} // namespace

int main(int argc, char** argv)
{
    long only_n          = 0; // Example 1 for this number of samples only
    unsigned seed        = 1; // of the starting vector in Example 1
    std::string fixtures = MXPFIT_FIXTURES;
    std::vector<std::string> names;
    for (int i = 1; i < argc; ++i)
    {
        const std::string arg = argv[i];
        if (arg.compare(0, 2, "n=") == 0)
        {
            only_n = std::atol(arg.c_str() + 2);
        }
        else if (arg.compare(0, 5, "seed=") == 0)
        {
            seed = static_cast<unsigned>(std::atol(arg.c_str() + 5));
        }
        else if (arg.compare(0, 5, "time=") == 0)
        {
            g_seconds = std::atof(arg.c_str() + 5);
        }
        else if (arg.compare(0, 5, "runs=") == 0)
        {
            g_runs = static_cast<std::size_t>(std::atol(arg.c_str() + 5));
        }
        else if (arg.compare(0, 7, "warmup=") == 0)
        {
            g_warmup = arg.substr(7) != "0";
        }
#if defined(__SSE2__)
        else if (arg == "ftz")
        {
            // Flush subnormal operands and results to zero (FTZ and DAZ).
            _mm_setcsr(_mm_getcsr() | 0x8040u);
        }
#endif
        else if (arg.compare(0, 9, "fixtures=") == 0)
        {
            fixtures = arg.substr(9);
        }
        else if (arg == "example1" || arg == "example3" || arg == "f32" ||
                 arg == "c32" || arg == "f64" || arg == "c64")
        {
            names.push_back(arg);
        }
        else
        {
            std::fprintf(stderr, "unknown argument: %s\n", arg.c_str());
            return 1;
        }
    }
    const auto named = [&](const char* name) {
        return std::find(names.begin(), names.end(), name) != names.end();
    };
    const bool any_example = !named("example1") && !named("example3");
    const bool any_scalar =
        !named("f32") && !named("c32") && !named("f64") && !named("c64");
    const bool run1 = named("example1") || any_example;
    const bool run3 = named("example3") || (any_example && only_n == 0);
    const auto scalar = [&](const char* name) {
        return any_scalar || named(name);
    };

    try
    {
        if (run1 && scalar("f32"))
        {
            example1<float>("f32", only_n, seed);
        }
        if (run1 && scalar("f64"))
        {
            example1<double>("f64", only_n, seed);
        }
        if (run3 && scalar("f32"))
        {
            example3<float>("f32", fixtures);
        }
        if (run3 && scalar("c32"))
        {
            example3<std::complex<float>>("c32", fixtures);
        }
        if (run3 && scalar("f64"))
        {
            example3<double>("f64", fixtures);
        }
        if (run3 && scalar("c64"))
        {
            example3<std::complex<double>>("c64", fixtures);
        }
    }
    catch (const std::exception& e)
    {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    return 0;
}
