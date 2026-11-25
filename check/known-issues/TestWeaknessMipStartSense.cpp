// Unreported (found in a review of PR 3762; an issue draft is pending)
// MIP: on a maximisation, a MIP start is replaced by the postsolved image
// of its reduced-space image even when that is worse, so the start is lost
//
// Symptom on latest (508bbcb23b): with the start below (objective 25),
// HiGHS logs "MIP start solution is has objective value 25 in the original
// space, but 23 in the reduced space" and continues from 23. With
// mip_max_nodes = 0 it returns 23 ("Solution limit reached"); without a
// limit it still finds the optimum 26, so the start is lost, but the
// optimum isn't wrong.
//
// Cause: checkAddSolution (since PR 3762) replaces the start with the
// postsolved image when that is better. Both objective values are in the
// original space, but new_solution_better tests mipsolver.model_->sense_,
// the sense of the presolved model, which presolve has turned into a
// minimisation. For a maximisation the test is inverted.
//
// Fix: branch fixes/3762-mip-start-sense (compare with the original
// model's sense).
#include "KnownIssues.h"
#include "catch.hpp"

using namespace known_issues;

TEST_CASE("weakness-mip-start-image-worse-maximize",
          "[known-issue][!shouldfail]") {
  //   max 10a + 13b + 7c + 8d + 3y + 2z
  //   5a + 7b + 4c + 5d + 3y + 3z <= 15
  //   2a + 3b + 5c + 4d + 2y + 2z <= 9
  //   a, b, c, d, z binary, y integer in [0, 10]
  // Presolve fixes z = 0 (y is parallel to it and more profitable). The
  // start has z = 1; its image in the reduced space is feasible, with
  // postsolved objective 23
  HighsLp lp;
  lp.num_col_ = 6;
  lp.num_row_ = 2;
  lp.sense_ = ObjSense::kMaximize;
  lp.col_cost_ = {10, 13, 7, 8, 3, 2};
  lp.col_lower_.assign(6, 0);
  lp.col_upper_ = {1, 1, 1, 1, 10, 1};
  lp.integrality_.assign(6, HighsVarType::kInteger);
  lp.row_lower_ = {-kHighsInf, -kHighsInf};
  lp.row_upper_ = {15, 9};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 6, 12};
  lp.a_matrix_.index_ = {0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5};
  lp.a_matrix_.value_ = {5, 7, 4, 5, 3, 3, 2, 3, 5, 4, 2, 2};
  const std::vector<double> start = {1, 1, 0, 0, 0, 1};
  const double start_objective = 25;

  Highs highs;
  highs.setOptionValue("output_flag", kDevRun);
  highs.setOptionValue("mip_max_nodes", 0);
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  REQUIRE(highs.getLp().objectiveValue(start) == start_objective);
  HighsSolution solution;
  solution.col_value = start;
  solution.value_valid = true;
  REQUIRE(highs.setSolution(solution) == HighsStatus::kOk);
  highs.run();
  REQUIRE(highs.getSolution().value_valid);
  // latest: 23, the worse image
  REQUIRE(highs.getInfo().objective_function_value >= start_objective);
}
