// PROTOTYPE (issue #11): what the oracle's std::complex division and
// multiplication return, bit for bit. Build with the oracle's flags:
//   c++ -std=c++14 -O3 -DNDEBUG divprobe.cpp -o target/divprobe_cxx
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>

template <typename R, typename U>
void run(const char* path, int lo_small, int lo_large, int hi_large)
{
    std::FILE* f = std::fopen(path, "w");
    std::mt19937_64 gen(20261213);
    std::uniform_real_distribution<double> mant(1.0, 10.0);
    auto bits = [](R v) { U u; std::memcpy(&u, &v, sizeof u); return (unsigned long long) u; };
    auto draw = [&](int emin, int emax) {
        std::uniform_int_distribution<int> e(emin, emax);
        const double s = (gen() & 1) ? 1.0 : -1.0;
        return static_cast<R>(s * mant(gen) * std::pow(10.0, e(gen)));
    };
    // category 0: ordinary; 1: divisor so small that |w|^2 underflows;
    // 2: divisor so large that |w|^2 overflows. The numerator is of the same
    // size as the divisor, so the quotient is ordinary.
    const int ranges[3][2] = {{-3, 3}, {lo_small, lo_small + 6}, {lo_large, hi_large}};
    for (int cat = 0; cat < 3; ++cat)
    {
        for (int i = 0; i < 100000; ++i)
        {
            volatile R a = draw(ranges[cat][0], ranges[cat][1]);
            volatile R b = draw(ranges[cat][0], ranges[cat][1]);
            volatile R c = draw(ranges[cat][0], ranges[cat][1]);
            volatile R d = draw(ranges[cat][0], ranges[cat][1]);
            const std::complex<R> z(a, b), w(c, d);
            const std::complex<R> q = z / w;
            const std::complex<R> p = (cat == 0) ? z * w : std::complex<R>();
            std::fprintf(f, "%d %llu %llu %llu %llu %llu %llu %llu %llu\n", cat,
                         bits(a), bits(b), bits(c), bits(d), bits(q.real()),
                         bits(q.imag()), bits(p.real()), bits(p.imag()));
        }
    }
    // category 3: every combination of special and extreme components.
    const R inf = std::numeric_limits<R>::infinity();
    const R sp[] = {R(0), -R(0), R(1), R(-2.5), inf, -inf,
                    std::numeric_limits<R>::quiet_NaN(),
                    std::numeric_limits<R>::denorm_min(),
                    std::numeric_limits<R>::max()};
    for (R a0 : sp) for (R b0 : sp) for (R c0 : sp) for (R d0 : sp)
    {
        volatile R a = a0, b = b0, c = c0, d = d0;
        const std::complex<R> z(a, b), w(c, d);
        const std::complex<R> q = z / w;
        std::fprintf(f, "3 %llu %llu %llu %llu %llu %llu 0 0\n", bits(a), bits(b),
                     bits(c), bits(d), bits(q.real()), bits(q.imag()));
    }
    std::fclose(f);
}

int main()
{
    // f32: sqrt(min) ~ 1e-19, sqrt(max) ~ 1.8e19. f64: 1.5e-154, 1.3e154.
    run<float, std::uint32_t>("target/divprobe_f32.txt", -27, 20, 36);
    run<double, std::uint64_t>("target/divprobe_f64.txt", -165, 155, 300);
}
