#include "catch.hpp"
#include <mptools.hpp>

using namespace ngsfmm;

TEST_CASE("FMM interaction exclusions preserve admitted source intervals")
{
  Array<FMMExcludedPair> pairs{
    FMMExcludedPair{{2,5},{0,2}},
    FMMExcludedPair{{4,7},{1,3}},
    FMMExcludedPair{{8,9},{1,2}}
  };
  FMMInteractionExclusions exclusions(pairs);
  CHECK(exclusions.Classify({2,5},{0,2}) == FMMInteraction::Excluded);
  CHECK(exclusions.Classify({0,10},{1,2}) == FMMInteraction::Mixed);
  CHECK(exclusions.Classify({0,10},{3,4}) == FMMInteraction::Admitted);

  Array<int> ranges;
  exclusions.AppendAdmittedSources(1,{0,10},ranges);
  REQUIRE(ranges.Size() == 6);
  CHECK(ranges[0] == 0);
  CHECK(ranges[1] == 2);
  CHECK(ranges[2] == 7);
  CHECK(ranges[3] == 1);
  CHECK(ranges[4] == 9);
  CHECK(ranges[5] == 1);
}
