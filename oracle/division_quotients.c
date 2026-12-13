// Reference quotients for the ported complex division of the Rust crate.
//
// The oracle divides `std::complex` numbers through compiler-rt (`__divsc3`
// in single precision, `__divdc3` in double precision). This program calls
// the two functions directly and writes operands and quotients, as bit
// patterns, to
//
//   tests/fixtures/division/quotients_f32.txt
//   tests/fixtures/division/quotients_f64.txt
//
// Build and run from the repository root, on the platform of the oracle
// (Apple clang, arm64), where compiler-rt contracts the sums of products:
//
//   cc -O2 oracle/division_quotients.c -o /tmp/division_quotients
//   /tmp/division_quotients tests/fixtures/division
//
// The files are frozen like the other fixtures. The inputs come from a fixed
// generator, so a second run on the same platform writes identical files.
//
// Line format: `<class> <a> <b> <c> <d> <re> <im>`, the quotient
// `(a + ib) / (c + id) = re + i im`, every number as the hexadecimal bit
// pattern of its IEEE 754 representation. Classes:
//
//   ordinary   components of magnitude 1e-3 .. 1e4
//   underflow  the squared modulus of the divisor underflows
//   overflow   the squared modulus of the divisor overflows
//   bits       components with uniformly distributed bit patterns
//              (subnormal numbers, infinities and NaNs included)
//   special    every combination of 0, -0, 1, -2.5, inf, -inf, NaN, the
//              smallest subnormal number and the largest finite number

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

float _Complex __divsc3(float a, float b, float c, float d);
double _Complex __divdc3(double a, double b, double c, double d);

// SplitMix64.
static uint64_t state = 20261213u;
static uint64_t next_u64(void)
{
    uint64_t z = (state += 0x9e3779b97f4a7c15u);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9u;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebu;
    return z ^ (z >> 31);
}

// Uniform in [0, 1).
static double next_unit(void)
{
    return (double) (next_u64() >> 11) * 0x1.0p-53;
}

// A number of random sign with mantissa in [1, 10) and decimal exponent in
// [emin, emax].
static double draw(int emin, int emax)
{
    const double sign     = (next_u64() & 1) ? 1.0 : -1.0;
    const double mantissa = 1.0 + 9.0 * next_unit();
    const int exponent    = emin + (int) (next_u64() % (uint64_t) (emax - emin + 1));
    return sign * mantissa * pow(10.0, exponent);
}

#define N_RANDOM 2000
#define N_SPECIAL 9

#define DEFINE_RUN(NAME, REAL, UINT, DIV, FORMAT, MIN_SUBNORMAL, MAX_FINITE)  \
    static void print_##NAME(FILE* f, const char* class, REAL a, REAL b,      \
                             REAL c, REAL d)                                  \
    {                                                                         \
        const REAL _Complex q = DIV(a, b, c, d);                              \
        const REAL v[6]       = {a, b, c, d, __real__ q, __imag__ q};         \
        fputs(class, f);                                                      \
        for (int i = 0; i < 6; ++i)                                           \
        {                                                                     \
            UINT u;                                                           \
            memcpy(&u, &v[i], sizeof u);                                      \
            fprintf(f, " " FORMAT, u);                                        \
        }                                                                     \
        fputc('\n', f);                                                       \
    }                                                                         \
                                                                              \
    static REAL bits_##NAME(void)                                             \
    {                                                                         \
        const UINT u = (UINT) next_u64();                                     \
        REAL v;                                                               \
        memcpy(&v, &u, sizeof v);                                             \
        return v;                                                             \
    }                                                                         \
                                                                              \
    static void run_##NAME(const char* path, int small, int large_min,        \
                           int large_max)                                     \
    {                                                                         \
        FILE* f = fopen(path, "w");                                           \
        if (!f)                                                               \
        {                                                                     \
            perror(path);                                                     \
            return;                                                           \
        }                                                                     \
        const char* classes[3] = {"ordinary", "underflow", "overflow"};       \
        const int ranges[3][2] = {                                            \
            {-3, 3}, {small, small + 6}, {large_min, large_max}};             \
        for (int k = 0; k < 3; ++k)                                           \
        {                                                                     \
            for (int i = 0; i < N_RANDOM; ++i)                                \
            {                                                                 \
                const REAL a = (REAL) draw(ranges[k][0], ranges[k][1]);       \
                const REAL b = (REAL) draw(ranges[k][0], ranges[k][1]);       \
                const REAL c = (REAL) draw(ranges[k][0], ranges[k][1]);       \
                const REAL d = (REAL) draw(ranges[k][0], ranges[k][1]);       \
                print_##NAME(f, classes[k], a, b, c, d);                      \
            }                                                                 \
        }                                                                     \
        for (int i = 0; i < N_RANDOM; ++i)                                    \
        {                                                                     \
            const REAL a = bits_##NAME();                                     \
            const REAL b = bits_##NAME();                                     \
            const REAL c = bits_##NAME();                                     \
            const REAL d = bits_##NAME();                                     \
            print_##NAME(f, "bits", a, b, c, d);                              \
        }                                                                     \
        const REAL special[N_SPECIAL] = {                                     \
            0, -(REAL) 0, 1, (REAL) -2.5, (REAL) INFINITY, -(REAL) INFINITY,  \
            (REAL) NAN, MIN_SUBNORMAL, MAX_FINITE};                           \
        for (int i = 0; i < N_SPECIAL; ++i)                                   \
            for (int j = 0; j < N_SPECIAL; ++j)                               \
                for (int k = 0; k < N_SPECIAL; ++k)                           \
                    for (int l = 0; l < N_SPECIAL; ++l)                       \
                        print_##NAME(f, "special", special[i], special[j],    \
                                     special[k], special[l]);                 \
        fclose(f);                                                            \
    }

DEFINE_RUN(f32, float, uint32_t, __divsc3, "%08x", 0x1.0p-149f, 0x1.fffffep+127f)
DEFINE_RUN(f64, double, uint64_t, __divdc3, "%016llx", 0x1.0p-1074, 0x1.fffffffffffffp+1023)

int main(int argc, char** argv)
{
    if (argc != 2)
    {
        fprintf(stderr, "usage: %s <directory>\n", argv[0]);
        return 1;
    }
    char path[4096];
    // Square root of the smallest normal number: 1e-19 (single precision),
    // 1.5e-154 (double precision); of the largest: 1.8e19, 1.3e154.
    snprintf(path, sizeof path, "%s/quotients_f32.txt", argv[1]);
    run_f32(path, -27, 20, 36);
    snprintf(path, sizeof path, "%s/quotients_f64.txt", argv[1]);
    run_f64(path, -165, 155, 300);
    return 0;
}
