// ERGO-Code/HiGHS#3736 (closed 2026-11-27 for PR 3820, not on latest yet; that PR
// fixes it)
// HiPO: "NaN detected" one iteration from the optimum when the up-looking
// factorisation is used
//
// Symptom on latest: on this LP (19 equality rows, 83 columns, entries +-1,
// x >= 0, optimum 8), with presolve off, HiPO stops with "NaN detected"
// (Solve error) at iteration 10. The multifrontal factorisation, IPX and
// simplex all solve it.
//
// Cause: near the optimum A Theta A^T is numerically singular, and
// elimination cancels some pivots down to rounding noise.
// UpLookingSolver::factor regularises a pivot only below the absolute
// reg_threshold_ = 1e-13, so these pivots are used as computed, and the
// factor no longer represents the matrix.
//
// Fix: branch fixes/3736-hipo-uplooking-relreg, on top of
// fixes/3718-hipo-relative-pivot-reg, whose relative threshold it uses.
#include "HConfig.h"
#include "KnownIssues.h"
#include "catch.hpp"

#ifdef HIPO
using namespace known_issues;

TEST_CASE("issue-3736-hipo-uplooking-nan", "[known-issue][!shouldfail]") {
  Highs highs;
  highs.setOptionValue("output_flag", kDevRun);
  highs.setOptionValue("solver", kHipoString);
  highs.setOptionValue("run_crossover", kHighsOffString);
  highs.setOptionValue("presolve", kHighsOffString);
  REQUIRE(highs.readModel(dataFile("issue-3736.mps")) == HighsStatus::kOk);
  const HighsLp lp = highs.getLp();
  // Since the up-looking kernels moved to highs_extras (PR 3719), the
  // original order solves by a change in rounding. The bug remains: with
  // rows and columns reordered, latest again stops with "NaN detected" at
  // iteration 10. Both orders must solve.
  const std::vector<HighsInt> rows = {13, 0,  1,  6,  3,  4, 14, 17, 11, 9,
                                      2,  12, 15, 10, 16, 8, 7,  5,  18};
  const std::vector<HighsInt> cols = {
      45, 13, 29, 16, 79, 10, 44, 55, 34, 1,  82, 51, 28, 37, 76, 65, 72,
      80, 50, 60, 18, 62, 61, 53, 14, 12, 68, 21, 30, 67, 77, 56, 59, 26,
      3,  57, 58, 78, 5,  9,  4,  47, 81, 48, 69, 23, 2,  70, 43, 11, 24,
      25, 75, 19, 42, 33, 22, 0,  20, 17, 32, 64, 49, 41, 73, 46, 8,  27,
      36, 74, 7,  15, 31, 71, 40, 35, 54, 6,  63, 66, 39, 52, 38};
  for (const HighsLp& model : {lp, permutedLp(lp, rows, cols)}) {
    REQUIRE(highs.passModel(model) == HighsStatus::kOk);
    // latest: Solve error ("NaN detected") for the reordered LP
    REQUIRE(highs.run() == HighsStatus::kOk);
    REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(highs.getInfo().objective_function_value == Approx(8));
  }
}
#endif
