///
/// \file json_writer.hpp
///
/// Minimal JSON writer for the oracle fixtures.
///
/// Floating-point values are written in round-trip decimal: 17 significant
/// digits for `double` and 9 for `float`. Complex values are written as
/// `[re, im]`, vectors as arrays, and matrices as an object holding `rows`,
/// `cols` and `data`, the entries in column-major order.
///
#ifndef MXPFIT_ORACLE_JSON_WRITER_HPP
#define MXPFIT_ORACLE_JSON_WRITER_HPP

#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <ostream>
#include <string>
#include <vector>

#include <Eigen/Core>

namespace oracle
{

class JsonWriter
{
public:
    using Index = Eigen::Index;

    explicit JsonWriter(std::ostream& os) : m_os(os)
    {
    }

    // ----- structure

    void begin_object()
    {
        m_os << '{';
        m_first.push_back(true);
    }

    void end_object()
    {
        const bool empty = m_first.back();
        m_first.pop_back();
        if (!empty)
        {
            m_os << '\n';
            indent();
        }
        m_os << '}';
        if (m_first.empty())
        {
            m_os << '\n';
        }
    }

    void key(const std::string& name)
    {
        if (!m_first.back())
        {
            m_os << ',';
        }
        m_first.back() = false;
        m_os << '\n';
        indent();
        m_os << '"' << name << "\": ";
    }

    void begin_object(const std::string& name)
    {
        key(name);
        begin_object();
    }

    template <typename V>
    void field(const std::string& name, const V& v)
    {
        key(name);
        value(v);
    }

    // A value the oracle left non-finite (JSON has no NaN or infinity)
    void null_field(const std::string& name)
    {
        key(name);
        m_os << "null";
    }

    // ----- scalar values

    void value(bool v)
    {
        m_os << (v ? "true" : "false");
    }

    void value(int v)
    {
        m_os << v;
    }

    void value(long v)
    {
        m_os << v;
    }

    void value(long long v)
    {
        m_os << v;
    }

    void value(const char* v)
    {
        value(std::string(v));
    }

    void value(const std::string& v)
    {
        m_os << '"';
        for (char c : v)
        {
            if (c == '"' || c == '\\')
            {
                m_os << '\\' << c;
            }
            else if (c == '\n')
            {
                m_os << "\\n";
            }
            else
            {
                m_os << c;
            }
        }
        m_os << '"';
    }

    void value(float v)
    {
        number("%.9g", static_cast<double>(v));
    }

    void value(double v)
    {
        number("%.17g", v);
    }

    template <typename R>
    void value(const std::complex<R>& v)
    {
        m_os << '[';
        value(v.real());
        m_os << ", ";
        value(v.imag());
        m_os << ']';
    }

    // ----- vectors and matrices

    template <typename Derived>
    void value(const Eigen::DenseBase<Derived>& m)
    {
        if (Derived::IsVectorAtCompileTime)
        {
            m_os << '[';
            for (Index i = 0; i < m.size(); ++i)
            {
                if (i)
                {
                    m_os << ", ";
                }
                value(m.derived().coeff(i));
            }
            m_os << ']';
        }
        else
        {
            begin_object();
            field("rows", static_cast<long long>(m.rows()));
            field("cols", static_cast<long long>(m.cols()));
            key("data");
            m_os << '[';
            // One line per column.
            for (Index j = 0; j < m.cols(); ++j)
            {
                m_os << '\n';
                indent();
                m_os << "  ";
                for (Index i = 0; i < m.rows(); ++i)
                {
                    if (i)
                    {
                        m_os << ", ";
                    }
                    value(m.derived().coeff(i, j));
                }
                if (j + 1 < m.cols())
                {
                    m_os << ',';
                }
            }
            m_os << '\n';
            indent();
            m_os << ']';
            end_object();
        }
    }

private:
    void indent()
    {
        for (std::size_t i = 0; i < m_first.size(); ++i)
        {
            m_os << "  ";
        }
    }

    void number(const char* format, double v)
    {
        if (!std::isfinite(v))
        {
            std::cerr << "oracle: non-finite value cannot be stored in a "
                         "fixture\n";
            std::exit(EXIT_FAILURE);
        }
        char buf[64];
        std::snprintf(buf, sizeof(buf), format, v);
        m_os << buf;
    }

    std::ostream& m_os;
    std::vector<bool> m_first;
};

} // namespace oracle

#endif /* MXPFIT_ORACLE_JSON_WRITER_HPP */
