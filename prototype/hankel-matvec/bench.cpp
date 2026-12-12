// PROTOTYPE (issue #12): timing of the oracle's Hankel products and of its
// Lanczos bidiagonalization on the Hankel operator. Build with the oracle's
// flags (see README.md), run as `target/bench_cxx`.
#include <chrono>
#include <complex>
#include <cstdio>
#include <random>

#include <mxpfit/hankel_matrix.hpp>
#include <mxpfit/matrix_free_gemv.hpp>
#include <mxpfit/partial_lanczos_bidiagonalization.hpp>

using Clock = std::chrono::steady_clock;

template <typename F>
double time_ns(F&& f)
{
    double best = 1e300;
    for (int batch = 0; batch < 7; ++batch)
    {
        long reps = 0;
        const auto t0 = Clock::now();
        double elapsed = 0;
        do
        {
            f();
            ++reps;
            elapsed = std::chrono::duration<double, std::nano>(Clock::now() - t0).count();
        } while (elapsed < 3.0e7);
        best = std::min(best, elapsed / reps);
    }
    return best;
}

template <typename T>
void run(const char* tag)
{
    using Vec    = Eigen::Matrix<T, Eigen::Dynamic, 1>;
    using Hankel = mxpfit::HankelMatrix<T>;
    using GEMV   = mxpfit::MatrixFreeGEMV<Hankel>;
    const long sizes[] = {256, 1024, 4096, 16384, 65536, 1000, 3000, 4098, 4106, 10000, 20014, 65538};
    for (long N : sizes)
    {
        const long nr = N / 2, nc = N - nr + 1;
        std::srand(1);
        Vec h = Vec::Random(N), x = Vec::Random(nc), y = Vec::Random(nr);
        Vec Hx(nr), Hy(nc);
        Hankel matH(nr, nc);
        matH.setCoeffs(h);
        GEMV opH(matH);
        const double t = time_ns([&] {
            Hx = opH * x;
            Hy = opH.adjoint() * y;
        });
        std::printf("matvec %s %ld %.1f\n", tag, N, t);

        if (N == 4096 || N == 4106)
        {
            const long nsteps = 50;
            mxpfit::PartialLanczosBidiagonalization<GEMV> plbd;
            plbd.setTolerance(0);
            const double tl = time_ns([&] { plbd.compute(opH, nsteps); });
            std::printf("lanczos %s %ld %.1f\n", tag, N, tl);
        }
    }
}

int main()
{
    run<float>("f32");
    run<std::complex<float>>("c32");
    run<double>("f64");
    run<std::complex<double>>("c64");
}
