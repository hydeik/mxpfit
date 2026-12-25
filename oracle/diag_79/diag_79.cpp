///
/// \file diag_79.cpp
///
/// Throwaway diagnosis for issue #79: what the C++ oracle does with the
/// samples of Example 1 (sinc, spacing 1/16) from the starting vectors of the
/// bug report.
///
/// Builds against the C++ library at the tag `cpp-final`, with the patched
/// copy of `partial_lanczos_bidiagonalization.hpp` next to this file ahead of
/// it on the include path (the patch lets the program supply the starting
/// vector, which the library draws at random):
///
///   c++ -std=c++14 -O3 -DNDEBUG -I include -I <cpp-final>/cpp/include \
///       -I <eigen3> -I <fftw>/include diag_79.cpp -L <fftw>/lib \
///       -lfftw3 -lfftw3f -o diag_79
///
/// Usage: diag_79 <f32|f64> <log2 N> <eps> [norm=port] <start>...
///
/// `<start>` is `default` (the vector the library draws itself, after
/// `std::srand(1)`) or a seed of the SplitMix64 generator of the bug report.
/// `norm=port` normalizes a seeded vector as the Rust port does (scaled by
/// its largest entry, then a sequential sum of squares) before the library
/// normalizes it again.
///
#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <mxpfit/fast_esprit.hpp>
#include <mxpfit/vandermonde_least_squares.hpp>

namespace
{

using Index = Eigen::Index;
using Clock = std::chrono::steady_clock;

double sinc(double x)
{
    return std::abs(x) < 1.0e-4 ? 1.0 - x * x / 6.0 : std::sin(x) / x;
}

template <typename R>
void run(int log2_n, R eps, const std::string& start, bool port_norm)
{
    using Complex       = std::complex<R>;
    using Vector        = Eigen::Matrix<R, Eigen::Dynamic, 1>;
    using Matrix        = Eigen::Matrix<R, Eigen::Dynamic, Eigen::Dynamic>;
    using ComplexVector = Eigen::Matrix<Complex, Eigen::Dynamic, 1>;
    using ComplexMatrix =
        Eigen::Matrix<Complex, Eigen::Dynamic, Eigen::Dynamic>;
    using Eigen::VectorXd;
    using Eigen::VectorXcd;

    const Index N = Index(1) << log2_n;
    const Index L = N / 2;
    const Index M = std::min(L, Index(500));
    const R h     = R(1) / R(16);
    const Index nc = N - L + 1;

    Vector fvals(N);
    for (Index i = 0; i < N; ++i)
    {
        fvals(i) = static_cast<R>(sinc(double(i) / 16.0));
    }

    // The starting vector.
    Vector q0(nc);
    const bool seeded = start != "default";
    if (seeded)
    {
        const std::uint64_t seed = std::strtoull(start.c_str(), nullptr, 10);
        std::uint64_t state      = seed * 0x123456789abcdef1ULL;
        for (Index i = 0; i < nc; ++i)
        {
            state += 0x9e3779b97f4a7c15ULL;
            std::uint64_t z = state;
            z               = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z               = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            z ^= z >> 31;
            q0(i) = static_cast<R>(double(z >> 40) / 8388608.0 - 1.0);
        }
        if (port_norm)
        {
            const R largest = q0.cwiseAbs().maxCoeff();
            R norm2         = R(0);
            for (Index i = 0; i < nc; ++i)
            {
                q0(i) /= largest;
                norm2 += q0(i) * q0(i);
            }
            const R scale = R(1) / std::sqrt(norm2);
            for (Index i = 0; i < nc; ++i)
            {
                q0(i) *= scale;
            }
        }
        diag79::start_vector() = q0.data();
    }
    else
    {
        diag79::start_vector() = nullptr;
    }

    std::printf("[DEBUG-79] ---- %s N=2^%d eps=%g start=%s%s\n",
                sizeof(R) == 4 ? "f32" : "f64", log2_n, double(eps),
                start.c_str(), port_norm && seeded ? " (port norm)" : "");

    // --- The fit of the library, timed.
    mxpfit::FastESPRIT<R> esprit(N, L, M);
    double best_ms = 1.0e300;
    mxpfit::ExponentialSum<Complex, Complex> ret;
    for (int rep = 0; rep < 3; ++rep)
    {
        std::srand(1);
        const auto t0 = Clock::now();
        ret           = esprit.compute(fvals, R(0), h, eps);
        const double ms =
            std::chrono::duration<double, std::milli>(Clock::now() - t0)
                .count();
        std::printf("[DEBUG-79] compute: %.1f ms, %ld terms\n", ms,
                    static_cast<long>(ret.size()));
        best_ms = std::min(best_ms, ms);
    }

    // --- The same steps again on the bidiagonalization of the last call.
    const auto& plbd     = esprit.lanczos();
    const Index nlanczos = plbd.rank();
    const Index nterms   = std::min(nlanczos, M);
    const Matrix& matQ   = plbd.matrixQ();

    // Orthonormality of the right Lanczos vectors, in double precision.
    double max_diag = 0.0, max_off = 0.0;
    {
        const Eigen::MatrixXd Qd =
            matQ.leftCols(nlanczos).template cast<double>();
        const Eigen::MatrixXd gram = Qd.transpose() * Qd;
        for (Index i = 0; i < nlanczos; ++i)
        {
            for (Index j = 0; j < nlanczos; ++j)
            {
                if (i == j)
                {
                    max_diag = std::max(max_diag, std::abs(gram(i, i) - 1.0));
                }
                else
                {
                    max_off = std::max(max_off, std::abs(gram(i, j)));
                }
            }
        }
    }
    std::printf("[DEBUG-79] lanczos rank %ld, max|q_i.q_i-1| %.3e, "
                "max|q_i.q_j| %.3e\n",
                static_cast<long>(nlanczos), max_diag, max_off);
    // The sum of squares of every right Lanczos vector, summed by Eigen and
    // sequentially in the scalar of the fit, against double precision.
    {
        double eigen_err = 0.0, naive_err = 0.0;
        for (Index j = 0; j < nlanczos; ++j)
        {
            const double exact =
                matQ.col(j).template cast<double>().squaredNorm();
            const double eigen = double(matQ.col(j).squaredNorm());
            volatile R naive   = R(0);
            for (Index i = 0; i < nc; ++i)
            {
                naive = naive + matQ(i, j) * matQ(i, j);
            }
            eigen_err = std::max(eigen_err, std::abs(eigen / exact - 1.0));
            naive_err =
                std::max(naive_err, std::abs(double(naive) / exact - 1.0));
        }
        std::printf("[DEBUG-79] relative error of the sum of squares of a "
                    "column of Q: Eigen %.3e, sequential %.3e\n",
                    eigen_err, naive_err);
    }
    if (nlanczos > M)
    {
        std::printf("[DEBUG-79] rank exceeds M: not replicated\n");
        return;
    }

    auto Q0 = matQ.block(0, 0, nc - 1, nterms);
    auto Q1 = matQ.block(1, 0, nc - 1, nterms);
    auto nu = matQ.block(nc - 1, 0, 1, nterms).adjoint();
    Matrix G(Q0.adjoint() * Q1);
    Vector phi(G.adjoint() * nu);
    auto scal = R(1) / (R(1) - nu.squaredNorm());
    G += scal * nu * phi.adjoint();
    ComplexVector all_roots(G.eigenvalues());

    Index n_outside   = 0;
    double max_excess = -1.0;
    for (Index i = 0; i < all_roots.size(); ++i)
    {
        const double excess =
            std::abs(std::complex<double>(all_roots(i))) - 1.0;
        max_excess = std::max(max_excess, excess);
        if (excess > 0.0)
        {
            ++n_outside;
            std::printf("[DEBUG-79]   root outside: (%.9g, %.9g), |z|-1 = "
                        "%.3e, |z|^(N-1) = %.3e\n",
                        double(all_roots(i).real()),
                        double(all_roots(i).imag()), excess,
                        std::pow(1.0 + excess, double(N - 1)));
        }
    }
    ComplexVector roots = mxpfit::detail::prony_roots_on_unit_disk<R>::compute(
        all_roots, std::sqrt(eps));
    Index kept_outside = 0;
    for (Index i = 0; i < roots.size(); ++i)
    {
        if (std::abs(std::complex<double>(roots(i))) > 1.0)
        {
            ++kept_outside;
        }
    }
    std::printf("[DEBUG-79] roots: %ld eigenvalues, %ld outside the unit "
                "circle (largest |z|-1 %.3e), %ld kept, %ld of them outside\n",
                static_cast<long>(all_roots.size()),
                static_cast<long>(n_outside), max_excess,
                static_cast<long>(roots.size()),
                static_cast<long>(kept_outside));

    // --- The weights solve.
    using VandermondeGEMV =
        mxpfit::MatrixFreeGEMV<mxpfit::VandermondeMatrix<Complex>>;
    mxpfit::VandermondeMatrix<Complex> matV(N, roots);
    VandermondeGEMV opV(matV);

    {
        const Index n = roots.size();
        ComplexMatrix ldlt(n, n);
        ComplexMatrix work(n, 4);
        mxpfit::detail::cholesky_vandermonde_gramian(matV, ldlt, work);
        Index negative = 0, not_finite = 0;
        std::printf("[DEBUG-79] D =");
        for (Index i = 0; i < n; ++i)
        {
            const double d = double(ldlt(i, i).real());
            std::printf(" %.3g", d);
            negative += d < 0.0;
            not_finite += !std::isfinite(d);
        }
        std::printf("\n[DEBUG-79] D: %ld negative, %ld not finite\n",
                    static_cast<long>(negative),
                    static_cast<long>(not_finite));
    }

    const Index max_iter = std::max(Index(100), 5 * roots.size());
    mxpfit::VandermondeLeastSquaresSolver<Complex> solver(opV);
    solver.setTolerance(eps);
    solver.setMaxIterations(max_iter);
    auto t0               = Clock::now();
    ComplexVector weights = solver.solve(fvals.template cast<Complex>());
    const double cg_ms =
        std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    const bool converged = solver.info() != Eigen::NoConvergence;
    std::printf("[DEBUG-79] iteration: %ld of at most %ld, error estimate "
                "%.3e, %s, %.1f ms\n",
                static_cast<long>(solver.iterations()),
                static_cast<long>(max_iter), double(solver.error()),
                converged ? "converged" : "NO CONVERGENCE", cg_ms);

    long svd_rank = -1;
    double svd_ms = 0.0;
    if (!converged)
    {
        t0          = Clock::now();
        auto denseV = matV.toDenseMatrix();
        Eigen::JacobiSVD<ComplexMatrix> svd(denseV, Eigen::ComputeThinU |
                                                        Eigen::ComputeThinV);
        weights = svd.solve(fvals.template cast<Complex>());
        svd_ms =
            std::chrono::duration<double, std::milli>(Clock::now() - t0)
                .count();
        svd_rank = static_cast<long>(svd.rank());
        std::printf("[DEBUG-79] dense solve: V finite %d, rank %ld of %ld, "
                    "%.1f ms\n[DEBUG-79] singular values:",
                    int(denseV.allFinite()), svd_rank,
                    static_cast<long>(roots.size()), svd_ms);
        for (Index i = 0; i < svd.singularValues().size(); ++i)
        {
            std::printf(" %.4g", double(svd.singularValues()(i)));
        }
        std::printf("\n");
    }

    // The replica must reproduce the fit of the library.
    bool same = ret.size() == roots.size();
    for (Index i = 0; same && i < roots.size(); ++i)
    {
        const Complex w = ret.weight(i);
        same = std::memcmp(&w, &weights(i), sizeof(Complex)) == 0;
    }

    // --- The error of the fit against the samples, in double precision.
    Index weights_not_finite = 0;
    for (Index i = 0; i < weights.size(); ++i)
    {
        weights_not_finite += !(std::isfinite(weights(i).real()) &&
                                std::isfinite(weights(i).imag()));
    }
    double max_err = 0.0, sum_err2 = 0.0, sum_f2 = 0.0;
    {
        const VectorXcd z = roots.template cast<std::complex<double>>();
        VectorXcd term    = weights.template cast<std::complex<double>>();
        for (Index k = 0; k < N; ++k)
        {
            const double err = std::abs(term.sum() - double(fvals(k)));
            max_err          = err > max_err || std::isnan(err) ? err : max_err;
            sum_err2 += err * err;
            sum_f2 += double(fvals(k)) * double(fvals(k));
            term.array() *= z.array();
        }
    }

    std::printf("[SUMMARY-79] %s N=2^%d eps=%g start=%s%s: terms %ld, "
                "outside %ld (kept %ld, max |z|-1 %.2e), qq-1 %.2e, "
                "iterations %ld %s, dense rank %ld, weights not finite %ld, "
                "max error %.3e, relative l2 error %.3e, time %.1f ms, "
                "replica %s\n",
                sizeof(R) == 4 ? "f32" : "f64", log2_n, double(eps),
                start.c_str(), port_norm && seeded ? "(port norm)" : "",
                static_cast<long>(roots.size()),
                static_cast<long>(n_outside),
                static_cast<long>(kept_outside), max_excess, max_diag,
                static_cast<long>(solver.iterations()),
                converged ? "converged" : "NOT-CONVERGED", svd_rank,
                static_cast<long>(weights_not_finite), max_err,
                std::sqrt(sum_err2 / sum_f2), best_ms,
                same ? "identical" : "DIFFERS");
    std::fflush(stdout);
}

} // namespace

int main(int argc, char** argv)
{
    if (argc < 5)
    {
        std::fprintf(
            stderr,
            "usage: diag_79 <f32|f64> <log2 N> <eps> [norm=port] <start>...\n");
        return 1;
    }
    const std::string scalar = argv[1];
    const int log2_n         = std::atoi(argv[2]);
    const double eps         = std::atof(argv[3]);
    bool port_norm           = false;
    for (int i = 4; i < argc; ++i)
    {
        const std::string arg = argv[i];
        if (arg == "norm=port")
        {
            port_norm = true;
        }
        else if (scalar == "f32")
        {
            run<float>(log2_n, static_cast<float>(eps), arg, port_norm);
        }
        else
        {
            run<double>(log2_n, eps, arg, port_norm);
        }
    }
    return 0;
}
