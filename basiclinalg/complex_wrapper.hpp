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

    inline Complex DivideComplex(Complex x, Complex y)
    {
      const auto a = x.real();
      const auto b = x.imag();
      const auto c = y.real();
      const auto d = y.imag();
      // Leave exponent headroom for products, cancellation and the quotient.
      if (InComplexDivisionRange(a) && InComplexDivisionRange(b) &&
          InComplexDivisionRange(c) && InComplexDivisionRange(d) &&
          (c != 0 || d != 0))
        {
          const auto norm = c*c + d*d;
          return { (a*c + b*d) / norm, (b*c - a*d) / norm };
        }
      return x / y;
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
