#include <core/register_archive.hpp>
#include <coefficient.hpp>
#include <coefficient_matrix.hpp>
#include "scalarfe.hpp"
#include <../ngstd/evalfunc.hpp>
#include <algorithm>
#include "coefficient_stdmath.hpp"


namespace ngfem
{

  

  shared_ptr<CoefficientFunction>
  GenericASinh::Diff (shared_ptr<CoefficientFunction> x) const
  {
    auto one = OneVectorCF(x->Dimensions());
    return one / sqrt(one+CWMult(x,x));
  }

  shared_ptr<CoefficientFunction>
  GenericACosh::Diff (shared_ptr<CoefficientFunction> x) const
  {
    auto one = OneVectorCF(x->Dimensions());
    return one / CWMult(sqrt(x-one),sqrt(x+one));
  }


  template <> shared_ptr<CoefficientFunction>
  cl_UnaryOpCF<GenericSqrt>::Diff(const CoefficientFunction * var,
                                  shared_ptr<CoefficientFunction> dir) const
  {
    if (this == var) return dir;
    auto deriv = 0.5 * OneVectorCF(c1->Dimensions()) / sqrt(c1);
    return CWMult (deriv, c1->Diff(var, dir));
  }

  template <> shared_ptr<CoefficientFunction>
  cl_UnaryOpCF<GenericSqrt>::DiffJacobi(const CoefficientFunction * var, T_DJC & cache) const
  {
    if (this == var || this->Dimensions().Size() != 0)
      return BASE::DiffJacobi(var, cache);
    return 0.5/sqrt(c1) * c1->DiffJacobi(var, cache);
  }


  /*
  template <> shared_ptr<CoefficientFunction>
  cl_UnaryOpCF<GenericSin>::Diff(const CoefficientFunction * var,
                                 shared_ptr<CoefficientFunction> dir) const
  {
    if (this == var) return dir;
    // return UnaryOpCF(c1, GenericCos(), "cos") * c1->Diff(var, dir);
    // return CWMult (UnaryOpCF(c1, GenericCos(), "cos"), c1->Diff(var, dir));
    return CWMult (cos(c1), c1->Diff(var, dir));
  }

  template <> shared_ptr<CoefficientFunction>
  cl_UnaryOpCF<GenericSin>::DiffJacobi(const CoefficientFunction * var, T_DJC & cache) const
  {
    if (this == var) return make_shared<ConstantCoefficientFunction>(1);
    return cos(c1) * c1->DiffJacobi(var, cache);
  }
  */
  

  /*
  template <> shared_ptr<CoefficientFunction>
  cl_UnaryOpCF<GenericCos>::Diff(const CoefficientFunction * var,
                                 shared_ptr<CoefficientFunction> dir) const
  {
    if (this == var) return dir;
    // return -1 * UnaryOpCF(c1, GenericSin(), "sin") * c1->Diff(var, dir);
    // return CWMult (-1 * UnaryOpCF(c1, GenericSin(), "sin"),  c1->Diff(var, dir));
    return CWMult (-sin(c1),  c1->Diff(var, dir));
  }

  template <> shared_ptr<CoefficientFunction>
  cl_UnaryOpCF<GenericCos>::DiffJacobi(const CoefficientFunction * var, T_DJC & cache) const
  {
    if (this == var) return make_shared<ConstantCoefficientFunction>(1);
    return -sin(c1) * c1->DiffJacobi(var, cache);
  }
  */

  
  
  template <> shared_ptr<CoefficientFunction>
  cl_UnaryOpCF<GenericTan>::Diff(const CoefficientFunction * var,
                                 shared_ptr<CoefficientFunction> dir) const
  {
    if (this == var) return dir;
    auto cosc1 = UnaryOpCF(c1, GenericCos(), "cos");
    auto deriv = OneVectorCF(c1->Dimensions()) / CWMult(cosc1, cosc1);
    return CWMult(deriv, c1->Diff(var, dir));
  }

  template <> shared_ptr<CoefficientFunction>
  cl_UnaryOpCF<GenericTan>::DiffJacobi(const CoefficientFunction * var, T_DJC & cache) const
  {
    if (this == var || this->Dimensions().Size() != 0)
      return BASE::DiffJacobi(var, cache);
    auto cosc1 = UnaryOpCF(c1, GenericCos(), "cos");
    return 1.0 / (cosc1*cosc1) * c1->DiffJacobi(var, cache);
  }
  

  template <> shared_ptr<CoefficientFunction>
  cl_UnaryOpCF<GenericASin>::Diff(const CoefficientFunction * var,
                                  shared_ptr<CoefficientFunction> dir) const
  {
    if (this == var) return dir;
    auto one = OneVectorCF(c1->Dimensions());
    auto deriv = one / sqrt(one-CWMult(c1,c1));
    return CWMult(deriv, c1->Diff(var, dir));
  }

  template <> shared_ptr<CoefficientFunction>
  cl_UnaryOpCF<GenericASin>::DiffJacobi(const CoefficientFunction * var, T_DJC & cache) const
  {
    if (this == var || this->Dimensions().Size() != 0)
      return BASE::DiffJacobi(var, cache);
    return 1.0 / sqrt(1.0-c1*c1) * c1->DiffJacobi(var, cache);
  }


  template <> shared_ptr<CoefficientFunction>
  cl_UnaryOpCF<GenericACos>::Diff(const CoefficientFunction * var,
                                  shared_ptr<CoefficientFunction> dir) const
  {
    if (this == var) return dir;
    auto one = OneVectorCF(c1->Dimensions());
    auto deriv = -one / sqrt(one-CWMult(c1,c1));
    return CWMult(deriv, c1->Diff(var, dir));
  }

  template <> shared_ptr<CoefficientFunction>
  cl_UnaryOpCF<GenericACos>::DiffJacobi(const CoefficientFunction * var, T_DJC & cache) const
  {
    if (this == var || this->Dimensions().Size() != 0)
      return BASE::DiffJacobi(var, cache);
    return -1.0 / sqrt(1.0-c1*c1) * c1->DiffJacobi(var, cache);
  }


  template <> shared_ptr<CoefficientFunction>
  cl_UnaryOpCF<GenericATan>::Diff(const CoefficientFunction * var,
                                  shared_ptr<CoefficientFunction> dir) const
  {
    if (this == var) return dir;
    auto one = OneVectorCF(c1->Dimensions());
    auto deriv = one / (CWMult(c1,c1)+one);
    return CWMult(deriv, c1->Diff(var, dir));
  }

  template <> shared_ptr<CoefficientFunction>
  cl_UnaryOpCF<GenericATan>::DiffJacobi(const CoefficientFunction * var, T_DJC & cache) const
  {
    if (this == var || this->Dimensions().Size() != 0)
      return BASE::DiffJacobi(var, cache);
    return 1.0 / (1.0+c1*c1) * c1->DiffJacobi(var, cache);
  }

  

  /*
  template <> shared_ptr<CoefficientFunction>
  cl_UnaryOpCF<GenericSinh>::Diff(const CoefficientFunction * var,
                                  shared_ptr<CoefficientFunction> dir) const
  {
    if (this == var) return dir;
    // return UnaryOpCF(c1, GenericCosh(), "cosh") * c1->Diff(var, dir);
    // return CWMult (UnaryOpCF(c1, GenericCosh(), "cosh"), c1->Diff(var, dir));
    return CWMult (cosh(c1), c1->Diff(var, dir));
  }
  */
  
  template <> shared_ptr<CoefficientFunction>
  cl_UnaryOpCF<GenericSinh>::DiffJacobi(const CoefficientFunction * var, T_DJC & cache) const
  {
    if (this == var || this->Dimensions().Size() != 0)
      return BASE::DiffJacobi(var, cache);
    return cosh(c1) * c1->DiffJacobi(var, cache);
  }

  /*
  template <> shared_ptr<CoefficientFunction>
  cl_UnaryOpCF<GenericCosh>::Diff(const CoefficientFunction * var,
                                  shared_ptr<CoefficientFunction> dir) const
  {
    if (this == var) return dir;
    // return UnaryOpCF(c1, GenericSinh(), "sinh") * c1->Diff(var, dir);
    // return CWMult (UnaryOpCF(c1, GenericSinh(), "sinh"), c1->Diff(var, dir));
    return CWMult (sinh(c1), c1->Diff(var, dir));
  }
  
  template <> shared_ptr<CoefficientFunction>
  cl_UnaryOpCF<GenericCosh>::DiffJacobi(const CoefficientFunction * var, T_DJC & cache) const
  {
    if (this == var) return make_shared<ConstantCoefficientFunction>(1);
    return sinh(c1) * c1->DiffJacobi(var, cache);
  }
  */



  /*
  template <> shared_ptr<CoefficientFunction>
  cl_UnaryOpCF<GenericExp>::Diff(const CoefficientFunction * var,
                                 shared_ptr<CoefficientFunction> dir) const
  {
    if (this == var) return dir;
    // return UnaryOpCF(c1, GenericExp(), "exp") * c1->Diff(var, dir);
    // return CWMult (UnaryOpCF(c1, GenericExp(), "exp"), c1->Diff(var, dir));
    return CWMult (lam.Diff(c1), c1->Diff(var, dir));
  }

  template <> shared_ptr<CoefficientFunction>
  cl_UnaryOpCF<GenericExp>::DiffJacobi(const CoefficientFunction * var, T_DJC & cache) const
  {
    if (this == var) return make_shared<ConstantCoefficientFunction> (1);
    if (Dimensions().Size() == 0)
      // return const_cast<cl_UnaryOpCF<GenericExp>*>(this)->shared_from_this() * c1->DiffJacobi(var, cache);
      return lam.Diff(c1) * c1->DiffJacobi(var, cache);
    else
      return make_shared<MultDiagMatCoefficientFunction> (lam.Diff(c1), 
                                                          c1->DiffJacobi(var, cache));
  }
  */


  /*
  template <> shared_ptr<CoefficientFunction>
  cl_UnaryOpCF<GenericLog>::Diff(const CoefficientFunction * var,
                                 shared_ptr<CoefficientFunction> dir) const
  {
    if (this == var) return dir;
    return c1->Diff(var, dir) / c1;
  }
  
  template <> shared_ptr<CoefficientFunction>
  cl_UnaryOpCF<GenericLog>::DiffJacobi(const CoefficientFunction * var, T_DJC & cache) const
  {
    if (this == var) return make_shared<ConstantCoefficientFunction>(1);
    return make_shared<ConstantCoefficientFunction>(1.0)/c1 * c1->DiffJacobi(var,cache);
  }
  */


  template <> shared_ptr<CoefficientFunction>
  cl_UnaryOpCF<GenericErf>::Diff(const CoefficientFunction * var,
                                 shared_ptr<CoefficientFunction> dir) const
  {
    if (this == var) return dir;
    auto deriv = 2. / sqrt(M_PI) * exp(-CWMult(c1,c1));
    return CWMult (deriv, c1->Diff(var, dir));
  }

  template <> shared_ptr<CoefficientFunction>
  cl_UnaryOpCF<GenericErf>::DiffJacobi(const CoefficientFunction * var, T_DJC & cache) const
  {
    if (this == var || this->Dimensions().Size() != 0)
      return BASE::DiffJacobi(var, cache);
    return 2. / sqrt(M_PI) * exp(-c1*c1) * c1->DiffJacobi(var, cache);
  }
  


  // Register before unpacking an archive in a fresh process.
  static const std::tuple<
    RegisterClassForArchive<cl_UnaryOpCF<GenericSin>, CoefficientFunction>,
    RegisterClassForArchive<cl_UnaryOpCF<GenericCos>, CoefficientFunction>,
    RegisterClassForArchive<cl_UnaryOpCF<GenericTan>, CoefficientFunction>,
    RegisterClassForArchive<cl_UnaryOpCF<GenericSinh>, CoefficientFunction>,
    RegisterClassForArchive<cl_UnaryOpCF<GenericCosh>, CoefficientFunction>,
    RegisterClassForArchive<cl_UnaryOpCF<GenericASinh>, CoefficientFunction>,
    RegisterClassForArchive<cl_UnaryOpCF<GenericACosh>, CoefficientFunction>,
    RegisterClassForArchive<cl_UnaryOpCF<GenericExp>, CoefficientFunction>,
    RegisterClassForArchive<cl_UnaryOpCF<GenericLog>, CoefficientFunction>,
    RegisterClassForArchive<cl_UnaryOpCF<GenericATan>, CoefficientFunction>,
    RegisterClassForArchive<cl_UnaryOpCF<GenericACos>, CoefficientFunction>,
    RegisterClassForArchive<cl_UnaryOpCF<GenericASin>, CoefficientFunction>,
    RegisterClassForArchive<cl_UnaryOpCF<GenericSqrt>, CoefficientFunction>,
    RegisterClassForArchive<cl_UnaryOpCF<GenericErf>, CoefficientFunction>,
    RegisterClassForArchive<cl_UnaryOpCF<GenericFloor>, CoefficientFunction>,
    RegisterClassForArchive<cl_UnaryOpCF<GenericCeil>, CoefficientFunction>
  > std_math_archive_types;

  template <typename FUNC>
  shared_ptr<CoefficientFunction> MakeStdMathFunction(shared_ptr<CoefficientFunction> x)
  {
    static RegisterClassForArchive<cl_UnaryOpCF<FUNC>, CoefficientFunction> reguopcf;
    
    FUNC func;
    return UnaryOpCF(x, func, FUNC::Name());
  }

  
  shared_ptr<CoefficientFunction> sqrt(shared_ptr<CoefficientFunction> x)
  {
    return MakeStdMathFunction<GenericSqrt>(x);
  }

  shared_ptr<CoefficientFunction> sin(shared_ptr<CoefficientFunction> x)
  {
    return MakeStdMathFunction<GenericSin>(x);
  }
  shared_ptr<CoefficientFunction> cos(shared_ptr<CoefficientFunction> x)
  {
    return MakeStdMathFunction<GenericCos>(x);
  }
  shared_ptr<CoefficientFunction> tan(shared_ptr<CoefficientFunction> x)
  {
    return MakeStdMathFunction<GenericTan>(x);
  }

  shared_ptr<CoefficientFunction> asin(shared_ptr<CoefficientFunction> x)
  {
    return MakeStdMathFunction<GenericASin>(x);
  }
  shared_ptr<CoefficientFunction> acos(shared_ptr<CoefficientFunction> x)
  {
    return MakeStdMathFunction<GenericACos>(x);
  }
  shared_ptr<CoefficientFunction> atan(shared_ptr<CoefficientFunction> x)
  {
    return MakeStdMathFunction<GenericATan>(x);
  }



  shared_ptr<CoefficientFunction> sinh(shared_ptr<CoefficientFunction> x)
  {
    return MakeStdMathFunction<GenericSinh>(x);
  }
  shared_ptr<CoefficientFunction> cosh(shared_ptr<CoefficientFunction> x)
  {
    return MakeStdMathFunction<GenericCosh>(x);
  }
  shared_ptr<CoefficientFunction> asinh(shared_ptr<CoefficientFunction> x)
  {
    return MakeStdMathFunction<GenericASinh>(x);
  }
  shared_ptr<CoefficientFunction> acosh(shared_ptr<CoefficientFunction> x)
  {
    return MakeStdMathFunction<GenericACosh>(x);
  }
  
  shared_ptr<CoefficientFunction> exp(shared_ptr<CoefficientFunction> x)
  {
    return MakeStdMathFunction<GenericExp>(x);
  }
  shared_ptr<CoefficientFunction> log(shared_ptr<CoefficientFunction> x)
  {
    return MakeStdMathFunction<GenericLog>(x);
  }

   shared_ptr<CoefficientFunction> erf(shared_ptr<CoefficientFunction> x)
  {
    return MakeStdMathFunction<GenericErf>(x);
  } 

  shared_ptr<CoefficientFunction> floor(shared_ptr<CoefficientFunction> x)
  {
    return MakeStdMathFunction<GenericFloor>(x);
  }
  shared_ptr<CoefficientFunction> ceil(shared_ptr<CoefficientFunction> x)
  {
    return MakeStdMathFunction<GenericCeil>(x);
  }

  
}
