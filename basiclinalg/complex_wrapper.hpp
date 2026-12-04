#ifndef COMPLEX_WRAPPER
#define COMPLEX_WRAPPER



#include <bit>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>






namespace ngcore
{
  using Complex32 = std::complex<float>;
  
  typedef std::complex<double> Complex;
  using std::fabs;
  inline double fabs (Complex v) { return std::abs (v); }
  
}


/// namespace for basic linear algebra
namespace ngbla
{
  using ngcore::Complex;
  using ngcore::Complex32;

  namespace detail
  {
    template <typename Real>
    inline unsigned InComplexDivisionRange(Real value)
    {
      if constexpr (std::numeric_limits<Real>::is_iec559 &&
                    std::numeric_limits<Real>::digits == 53 &&
                    std::numeric_limits<Real>::max_exponent == 1024 &&
                    sizeof(Real) == sizeof(std::uint64_t) &&
                    (std::endian::native == std::endian::little ||
                     std::endian::native == std::endian::big))
        {
          constexpr auto sign = std::bit_cast<std::uint64_t>(Real(-0.0));
          constexpr auto lower = std::bit_cast<std::uint64_t>(Real(0x1p-200));
          constexpr auto upper = std::bit_cast<std::uint64_t>(Real(0x1p200));
          const auto magnitude = std::bit_cast<std::uint64_t>(value) & ~sign;
          return (magnitude == 0) | (magnitude - lower <= upper - lower);
        }
      else if constexpr (std::numeric_limits<Real>::radix != 2 ||
                         std::numeric_limits<Real>::digits > 53 ||
                         std::numeric_limits<Real>::min_exponent > -1021 ||
                         std::numeric_limits<Real>::max_exponent < 1024)
        return 0;
      else
        {
          const auto magnitude = std::abs(value);
          return (magnitude == 0) | ((magnitude >= 0x1p-200) & (magnitude <= 0x1p200));
        }
    }

    inline unsigned CanDivideComplex(Complex x, Complex y)
    {
      return InComplexDivisionRange(x.real()) & InComplexDivisionRange(x.imag()) &
             InComplexDivisionRange(y.real()) & InComplexDivisionRange(y.imag()) &
             ((y.real() != 0) | (y.imag() != 0));
    }

    // The caller leaves exponent headroom for products, cancellation and the quotient.
    inline Complex DivideComplexInRange(Complex x, Complex y)
    {
      const auto a = x.real();
      const auto b = x.imag();
      const auto c = y.real();
      const auto d = y.imag();
      const auto norm = c*c + d*d;
      return { (a*c + b*d) / norm, (b*c - a*d) / norm };
    }

    inline Complex DivideComplex(Complex x, Complex y)
    {
      return CanDivideComplex(x, y) ? DivideComplexInRange(x, y) : x / y;
    }

    inline void DivideComplexBlock(const Complex * x, const Complex * y,
                                   Complex * result, std::size_t size)
    {
      // Keep the common loop free of per-element branches and library calls.
      unsigned in_range = 1;
      for (std::size_t i = 0; i < size; ++i)
        in_range &= CanDivideComplex(x[i], y[i]);
      if (in_range)
        for (std::size_t i = 0; i < size; ++i)
          result[i] = DivideComplexInRange(x[i], y[i]);
      else
        for (std::size_t i = 0; i < size; ++i)
          result[i] = x[i] / y[i];
    }

    inline void DivideComplexRange(const Complex * x, const Complex * y,
                                   Complex * result, std::size_t size)
    {
      constexpr std::size_t block_size = 32;
      for (; size >= block_size; size -= block_size)
        {
          DivideComplexBlock(x, y, result, block_size);
          x += block_size;
          y += block_size;
          result += block_size;
        }
      DivideComplexBlock(x, y, result, size);
    }
  }

  using ngcore::AtomicAdd;
  inline void AtomicAdd (Complex32 & x, Complex32 y)
  {
    auto real = y.real();
    auto imag = y.imag();
    ngcore::AtomicAdd (reinterpret_cast<float(&)[2]>(x)[0], real);
    ngcore::AtomicAdd (reinterpret_cast<float(&)[2]>(x)[1], imag);
  }

  inline void AtomicAdd (Complex & x, Complex y)
  {
    auto real = y.real();
    ngcore::AtomicAdd (reinterpret_cast<double(&)[2]>(x)[0], real);
    auto imag = y.imag();
    ngcore::AtomicAdd (reinterpret_cast<double(&)[2]>(x)[1], imag);
  }

  inline bool IsComplex(double v) { return false; }
  inline bool IsComplex(Complex v) { return true; }
}


namespace ngstd
{
  using ngcore::Complex;
  INLINE Complex IfPos (Complex a, Complex b, Complex c)
  {
    return a.real() > 0 ? b : c;
  }
}



#endif
