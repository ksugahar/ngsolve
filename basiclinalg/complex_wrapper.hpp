#ifndef COMPLEX_WRAPPER
#define COMPLEX_WRAPPER



#include <complex>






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
    inline bool InComplexDivisionRange(double value)
    {
      const double magnitude = std::abs(value);
      return magnitude == 0 || (magnitude >= 0x1p-200 && magnitude <= 0x1p200);
    }

    inline bool CanDivideComplex(Complex x, Complex y)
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

    inline void DivideComplexRange(const Complex * x, const Complex * y,
                                   Complex * result, size_t size)
    {
      // Keep the common loop free of per-element branches and library calls.
      bool in_range = true;
      for (size_t i = 0; i < size; ++i)
        in_range &= CanDivideComplex(x[i], y[i]);
      if (in_range)
        for (size_t i = 0; i < size; ++i)
          result[i] = DivideComplexInRange(x[i], y[i]);
      else
        for (size_t i = 0; i < size; ++i)
          result[i] = x[i] / y[i];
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
