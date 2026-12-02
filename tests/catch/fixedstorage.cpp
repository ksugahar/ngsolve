#include "catch.hpp"
#include <bla.hpp>
#include <core/autodiff.hpp>
#include <array>
#include <bit>
#include <type_traits>

using namespace ngbla;

template <typename A, typename B>
constexpr bool SameLayout =
  sizeof(A) == sizeof(B) && alignof(A) == alignof(B) &&
  std::is_trivially_copyable_v<A> == std::is_trivially_copyable_v<B> &&
  std::is_standard_layout_v<A> == std::is_standard_layout_v<B>;

template <typename T>
constexpr bool SameFixedLayout =
  sizeof(Vec<4,T>) == sizeof(HTArray<4,T>) &&
  alignof(Vec<4,T>) == alignof(HTArray<4,T>) &&
  !std::is_trivially_copyable_v<Vec<4,T>> &&
  std::is_standard_layout_v<Vec<4,T>> == std::is_standard_layout_v<HTArray<4,T>> &&
  SameLayout<Mat<2,3,T>, HTArray<2,HTArray<3,T>>> &&
  SameLayout<Mat<0,3,T>, HTArray<0,T>> &&
  SameLayout<Mat<3,0,T>, HTArray<0,T>>;

static_assert(SameFixedLayout<double>);
static_assert(SameFixedLayout<Complex>);
static_assert(SameFixedLayout<SIMD<double>>);
static_assert(SameFixedLayout<AutoDiff<2>>);
static_assert(SameFixedLayout<Mat<2,2>>);
static_assert(sizeof(Vec<0>) == 1);
constexpr Vec<3> vertex(1,2,3);
static_assert(std::bit_cast<std::array<double,3>>(vertex.HTData())
              == std::array<double,3>{1,2,3});

TEST_CASE ("Fixed vector flat storage", "[ngblas]")
{
  Vec<4> v(2,3,5,7);
  const auto & cv = v;
  CHECK(cv.Data()[3] == 7);
  v.Data()[2] = 11;
  CHECK(v.Get<2>() == 11);
  v.Range(1,4)(2) = 13;
  CHECK(v.Get<3>() == 13);
  Vec<4> copy = v;
  v = 17.;
  for (size_t i = 0; i < 4; ++i)
    CHECK(cv.Data()[i] == 17);
  CHECK(copy.Data()[3] == 13);
}

TEST_CASE ("Fixed matrix flat storage", "[ngblas]")
{
  Mat<2,3> m(2,3,5,7,11,13);
  const auto & cm = m;
  CHECK(cm.Data()[4] == 11);
  m.Data()[4] = 17;
  CHECK((m.Get<1,1>() == 17));
  m.AsVector()(5) = 19;
  CHECK((m.Get<1,2>() == 19));
  Mat<2,3> copy = m;
  m = 23.;
  for (size_t i = 0; i < 6; ++i)
    CHECK(cm.AsVector()(i) == 23);
  CHECK(copy.Data()[5] == 19);

  Mat<2,2,Mat<2,2>> blocks;
  blocks = 29.;
  blocks.AsVector()(3).Data()[2] = 31;
  const auto & cb = blocks;
  CHECK(cb.Data()[0](1,0) == 29);
  CHECK((cb.Get<1,1>()(1,0) == 31));
  auto copied_blocks = blocks;
  blocks = 37.;
  CHECK(copied_blocks.Data()[3](1,0) == 31);
}

TEST_CASE ("Empty fixed storage", "[ngblas]")
{
  Vec<0> v;
  Mat<0,3> empty_columns;
  Mat<3,0> empty_rows;
  const auto & ccols = empty_columns;
  const auto & crows = empty_rows;
  CHECK(v.Data() == nullptr);
  CHECK(ccols.Data() == nullptr);
  CHECK(crows.Data() == nullptr);
  CHECK(ccols.Col(2).Size() == 0);
  CHECK(crows.Row(2).Size() == 0);
  CHECK(empty_columns.AsVector().Size() == 0);
  CHECK(empty_rows.AsVector().Size() == 0);
}

TEST_CASE ("Fixed storage conversions", "[ngblas]")
{
  const Vec<3,int> integers(2,3,5);
  Vec<3,double> converted = integers;
  CHECK(converted.Get<2>() == 5);
  const auto constant_view = converted.View();
  CHECK(constant_view.Get<1>() == 3);
  const Mat<2,2,int> matrix(2,3,5,7);
  Mat<2,2,double> converted_matrix = matrix;
  CHECK((converted_matrix.Get<1,1>() == 7));

  struct Source { int n; };
  struct Target
  {
    int n;
    explicit Target(Source && source) : n(source.n) { }
  };
  Vec<2,Source> source(Source{11}, Source{13});
  Vec<2,Target> target = source;
  CHECK(target.Get<1>().n == 13);
}
