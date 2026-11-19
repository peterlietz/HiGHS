// Helpers for the reproducers of open upstream issues in check/known-issues
#ifndef CHECK_KNOWN_ISSUES_H_
#define CHECK_KNOWN_ISSUES_H_

#include <algorithm>
#include <string>
#include <utility>
#include <vector>

#include "HCheckConfig.h"
#include "Highs.h"

namespace known_issues {

// Set to true to see the solver logs of the known-issue tests
const bool kDevRun = false;

inline std::string dataFile(const std::string& name) {
  return std::string(HIGHS_DIR) + "/check/known-issues/data/" + name;
}

inline std::string instanceFile(const std::string& name) {
  return std::string(HIGHS_DIR) + "/check/instances/" + name;
}

// Collects the HiGHS log of a solve, so that a test can look for messages,
// without writing it to the console unless kDevRun is set
struct LogCapture {
  std::string text;
  bool contains(const std::string& s) const {
    return text.find(s) != std::string::npos;
  }
};

// The same LP with its rows and columns reordered: row i of the result is
// row rows[i] of lp, column j is column cols[j]. Each column's entries are
// sorted by row. A reproducer can use it when a change elsewhere in HiGHS
// alters the rounding so that the original order no longer shows a problem.
inline HighsLp permutedLp(const HighsLp& lp, const std::vector<HighsInt>& rows,
                          const std::vector<HighsInt>& cols) {
  HighsLp colwise = lp;
  colwise.a_matrix_.ensureColwise();
  const HighsSparseMatrix& a = colwise.a_matrix_;
  std::vector<HighsInt> new_row(lp.num_row_);
  for (HighsInt i = 0; i < lp.num_row_; i++) new_row[rows[i]] = i;
  HighsLp result;
  result.num_col_ = lp.num_col_;
  result.num_row_ = lp.num_row_;
  result.sense_ = lp.sense_;
  result.offset_ = lp.offset_;
  for (HighsInt i : rows) {
    result.row_lower_.push_back(lp.row_lower_[i]);
    result.row_upper_.push_back(lp.row_upper_[i]);
  }
  result.a_matrix_.format_ = MatrixFormat::kColwise;
  result.a_matrix_.num_col_ = lp.num_col_;
  result.a_matrix_.num_row_ = lp.num_row_;
  result.a_matrix_.start_ = {0};
  for (HighsInt j : cols) {
    result.col_cost_.push_back(lp.col_cost_[j]);
    result.col_lower_.push_back(lp.col_lower_[j]);
    result.col_upper_.push_back(lp.col_upper_[j]);
    std::vector<std::pair<HighsInt, double>> entries;
    for (HighsInt k = a.start_[j]; k < a.start_[j + 1]; k++)
      entries.emplace_back(new_row[a.index_[k]], a.value_[k]);
    std::sort(entries.begin(), entries.end());
    for (const auto& entry : entries) {
      result.a_matrix_.index_.push_back(entry.first);
      result.a_matrix_.value_.push_back(entry.second);
    }
    result.a_matrix_.start_.push_back(
        static_cast<HighsInt>(result.a_matrix_.index_.size()));
  }
  return result;
}

inline void captureLog(Highs& highs, LogCapture& log) {
  highs.setOptionValue("output_flag", true);
  highs.setOptionValue("log_to_console", kDevRun);
  highs.setCallback(
      [](int callback_type, const std::string& message,
         const HighsCallbackOutput*, HighsCallbackInput*, void* user_data) {
        if (callback_type == kCallbackLogging)
          static_cast<LogCapture*>(user_data)->text += message;
      },
      &log);
  highs.startCallback(kCallbackLogging);
}

}  // namespace known_issues

#endif
