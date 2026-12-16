// Standalone C++17 CLI oracle driver for XGBoost's C API (<xgboost/c_api.h>).
// Licensed under MIT OR Apache-2.0.
//
// Designed for reproducible differential parity and phase-isolated CPU timing
// benchmarks against shared headerless CSV inputs (column 0 = label,
// columns 1..F = features, NaN or empty token for missing values).

#include <xgboost/c_api.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/resource.h>
#endif

namespace {

using SteadyClock = std::chrono::steady_clock;

double elapsed_ms(SteadyClock::time_point start, SteadyClock::time_point end) {
  return std::chrono::duration<double, std::milli>(end - start).count();
}

int64_t get_peak_rss_kb() {
#if defined(__unix__) || defined(__APPLE__)
  struct rusage usage {};
  if (getrusage(RUSAGE_SELF, &usage) == 0) {
#if defined(__APPLE__)
    return static_cast<int64_t>(usage.ru_maxrss / 1024);
#else
    return static_cast<int64_t>(usage.ru_maxrss);
#endif
  }
#endif
  return -1;
}

std::string json_escape(const std::string& input) {
  std::string out;
  out.reserve(input.size() + 8);
  for (unsigned char c : input) {
    switch (c) {
      case '"':
        out += "\\\"";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '\b':
        out += "\\b";
        break;
      case '\f':
        out += "\\f";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
          out += buf;
        } else {
          out.push_back(static_cast<char>(c));
        }
        break;
    }
  }
  return out;
}

std::string format_double_param(double v) {
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.17g", v);
  return std::string(buf);
}

std::string to_lower_ascii(const std::string& s) {
  std::string out = s;
  for (char& c : out) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return out;
}

std::string trim_ascii(const std::string& s) {
  size_t begin = 0;
  while (begin < s.size() && (s[begin] == ' ' || s[begin] == '\t')) {
    ++begin;
  }
  size_t end = s.size();
  while (end > begin && (s[end - 1] == ' ' || s[end - 1] == '\t')) {
    --end;
  }
  return s.substr(begin, end - begin);
}

bool parse_u64_strict(const std::string& s, uint64_t* out) {
  if (s.empty()) {
    return false;
  }
  for (char c : s) {
    if (c < '0' || c > '9') {
      return false;
    }
  }
  errno = 0;
  char* end = nullptr;
  unsigned long long val = std::strtoull(s.c_str(), &end, 10);
  if (errno == ERANGE || end != s.c_str() + s.size()) {
    return false;
  }
  *out = static_cast<uint64_t>(val);
  return true;
}

bool parse_f64_finite_strict(const std::string& s, double* out) {
  if (s.empty() || std::isspace(static_cast<unsigned char>(s[0]))) {
    return false;
  }
  errno = 0;
  char* end = nullptr;
  double val = std::strtod(s.c_str(), &end);
  if (end != s.c_str() + s.size() || !std::isfinite(val)) {
    return false;
  }
  *out = val;
  return true;
}

bool parse_csv_float_token(const std::string& raw_token, bool allow_missing, float* out,
                           std::string* err_reason) {
  const std::string tok = trim_ascii(raw_token);
  if (tok.empty()) {
    if (allow_missing) {
      *out = std::numeric_limits<float>::quiet_NaN();
      return true;
    }
    *err_reason = "empty token not allowed";
    return false;
  }

  const std::string lower = to_lower_ascii(tok);
  if (lower == "nan") {
    if (allow_missing) {
      *out = std::numeric_limits<float>::quiet_NaN();
      return true;
    }
    *err_reason = "NaN not allowed";
    return false;
  }
  if (lower == "inf" || lower == "+inf" || lower == "-inf" || lower == "infinity" ||
      lower == "+infinity" || lower == "-infinity") {
    *err_reason = "non-finite +/-inf value rejected";
    return false;
  }

  errno = 0;
  char* end = nullptr;
  const float val = std::strtof(tok.c_str(), &end);
  if (end == tok.c_str() || *end != '\0') {
    *err_reason = "malformed numeric token '" + tok + "'";
    return false;
  }
  if (std::isinf(val)) {
    *err_reason = "float overflow to +/-inf for token '" + tok + "'";
    return false;
  }
  if (std::isnan(val)) {
    *err_reason = "unsupported NaN token '" + tok + "'";
    return false;
  }
  *out = (val == 0.0f) ? 0.0f : val;
  return true;
}

struct CsvDataset {
  size_t n_rows = 0;
  size_t n_cols = 0;
  std::vector<float> features;
  std::vector<float> labels;
};

bool load_csv_dataset(const std::string& path, size_t expected_features, CsvDataset* out,
                      std::string* err) {
  std::ifstream ifs(path);
  if (!ifs.is_open()) {
    *err = "failed to open CSV file: " + path;
    return false;
  }

  out->n_rows = 0;
  out->n_cols = expected_features;
  out->features.clear();
  out->labels.clear();

  std::string line;
  size_t line_no = 0;
  std::vector<std::string> fields;

  while (std::getline(ifs, line)) {
    ++line_no;
    if (!line.empty() && line.back() == '\r') {
      line.pop_back();
    }
    if (line.empty()) {
      *err = path + ":" + std::to_string(line_no) + ": unexpected empty line";
      return false;
    }

    fields.clear();
    size_t start = 0;
    while (true) {
      const size_t comma = line.find(',', start);
      if (comma == std::string::npos) {
        fields.emplace_back(line.substr(start));
        break;
      }
      fields.emplace_back(line.substr(start, comma - start));
      start = comma + 1;
    }

    if (fields.size() < 2) {
      *err = path + ":" + std::to_string(line_no) +
             ": expected at least 2 columns (label + >=1 feature), got " +
             std::to_string(fields.size());
      return false;
    }

    const size_t row_features = fields.size() - 1;
    if (out->n_cols == 0) {
      out->n_cols = row_features;
    } else if (row_features != out->n_cols) {
      *err = path + ":" + std::to_string(line_no) + ": inconsistent feature column count (got " +
             std::to_string(row_features) + ", expected " + std::to_string(out->n_cols) + ")";
      return false;
    }

    std::string reason;
    float label = 0.0f;
    if (!parse_csv_float_token(fields[0], false, &label, &reason)) {
      *err = path + ":" + std::to_string(line_no) + ": col 0 (label): " + reason;
      return false;
    }
    out->labels.push_back(label);

    for (size_t c = 0; c < row_features; ++c) {
      float fval = 0.0f;
      if (!parse_csv_float_token(fields[c + 1], true, &fval, &reason)) {
        *err = path + ":" + std::to_string(line_no) + ": col " + std::to_string(c + 1) +
               " (feature " + std::to_string(c) + "): " + reason;
        return false;
      }
      out->features.push_back(fval);
    }
    ++out->n_rows;
  }

  if (ifs.bad()) {
    *err = "I/O read error while reading CSV file: " + path;
    return false;
  }
  if (out->n_rows == 0) {
    *err = "CSV file contains zero rows: " + path;
    return false;
  }
  return true;
}

bool load_weights_file(const std::string& path, size_t expected_rows, std::vector<float>* out,
                       std::string* err) {
  std::ifstream ifs(path);
  if (!ifs.is_open()) {
    *err = "failed to open weight file: " + path;
    return false;
  }
  out->clear();
  out->reserve(expected_rows);
  std::string line;
  size_t line_no = 0;
  while (std::getline(ifs, line)) {
    ++line_no;
    if (!line.empty() && line.back() == '\r') {
      line.pop_back();
    }
    float w = 0.0f;
    std::string reason;
    if (!parse_csv_float_token(line, false, &w, &reason)) {
      *err = path + ":" + std::to_string(line_no) + ": invalid weight: " + reason;
      return false;
    }
    if (w < 0.0f) {
      *err = path + ":" + std::to_string(line_no) + ": negative weight rejected";
      return false;
    }
    out->push_back(w);
  }
  if (out->size() != expected_rows) {
    *err = "weight count (" + std::to_string(out->size()) + ") does not match train rows (" +
           std::to_string(expected_rows) + ")";
    return false;
  }
  return true;
}

bool load_groups_file(const std::string& path, size_t expected_rows, std::vector<uint32_t>* out,
                      std::string* err) {
  std::ifstream ifs(path);
  if (!ifs.is_open()) {
    *err = "failed to open group file: " + path;
    return false;
  }
  out->clear();
  std::string line;
  size_t line_no = 0;
  uint64_t total = 0;
  while (std::getline(ifs, line)) {
    ++line_no;
    if (!line.empty() && line.back() == '\r') {
      line.pop_back();
    }
    const std::string tok = trim_ascii(line);
    uint64_t g = 0;
    if (!parse_u64_strict(tok, &g) || g == 0 || g > std::numeric_limits<uint32_t>::max()) {
      *err = path + ":" + std::to_string(line_no) + ": invalid positive uint32 group size '" + tok +
             "'";
      return false;
    }
    total += g;
    out->push_back(static_cast<uint32_t>(g));
  }
  if (total != expected_rows) {
    *err = "sum of group sizes (" + std::to_string(total) + ") does not match train rows (" +
           std::to_string(expected_rows) + ")";
    return false;
  }
  return true;
}

struct Config {
  std::string train_csv;
  std::string test_csv;
  std::string pred_out;
  std::string metrics_json_out;
  std::string model_in;
  std::string model_out;
  std::string train_weight_path;
  std::string train_group_path;
  std::string cat_cols_raw;
  std::vector<size_t> cat_cols;

  std::string objective;
  uint64_t num_class = 0;
  bool has_num_class = false;

  uint64_t n_estimators = 0;
  bool has_n_estimators = false;

  double learning_rate = 0.0;
  bool has_learning_rate = false;

  uint64_t max_bin = 0;
  bool has_max_bin = false;

  std::string grow_policy;

  uint64_t max_leaves = 0;
  bool has_max_leaves = false;

  uint64_t max_depth = 0;
  bool has_max_depth = false;

  double min_child_weight = 0.0;
  bool has_min_child_weight = false;

  double reg_lambda = 0.0;
  bool has_reg_lambda = false;

  double reg_alpha = 0.0;
  double min_split_loss = 0.0;
  double subsample = 1.0;
  double colsample_bytree = 1.0;

  double quantile_alpha = 0.0;
  bool has_quantile_alpha = false;

  double huber_slope = 0.0;
  bool has_huber_slope = false;

  double tweedie_variance_power = 0.0;
  bool has_tweedie_variance_power = false;

  uint64_t nthread = 0;
  uint64_t seed = 0;
  int raw_margin = 0;
};

void print_usage(FILE* stream) {
  std::fprintf(
      stream,
      "Usage (train + predict): xgb_oracle \\\n"
      "  --train-csv <PATH> --test-csv <PATH> --pred-out <PATH> \\\n"
      "  [--metrics-json-out <PATH>] [--model-out <PATH>] \\\n"
      "  [--cat-cols <c0,c1,...>] [--train-weight <PATH>] [--train-group <PATH>] \\\n"
      "  --objective <reg:squarederror|reg:absoluteerror|reg:pseudohubererror|reg:quantileerror|\n"
      "               count:poisson|reg:tweedie|binary:logistic|multi:softprob|rank:ndcg> \\\n"
      "  [--num-class <K>] [--quantile-alpha <FLOAT>] [--huber-slope <FLOAT>] \\\n"
      "  [--tweedie-variance-power <FLOAT>] \\\n"
      "  --n-estimators <UINT> --learning-rate <FLOAT> --max-bin <UINT> \\\n"
      "  --grow-policy <lossguide|depthwise> --max-leaves <UINT> --max-depth <UINT> \\\n"
      "  --min-child-weight <FLOAT> --reg-lambda <FLOAT> \\\n"
      "  [--reg-alpha <FLOAT>] [--min-split-loss <FLOAT>] \\\n"
      "  [--subsample <FLOAT>] [--colsample-bytree <FLOAT>] \\\n"
      "  [--nthread <UINT>] [--seed <UINT>] [--raw-margin <0|1>]\n"
      "\n"
      "Usage (predict-only): xgb_oracle \\\n"
      "  --model-in <PATH> --test-csv <PATH> --pred-out <PATH> \\\n"
      "  [--metrics-json-out <PATH>] [--cat-cols <c0,c1,...>] \\\n"
      "  [--nthread <UINT>] [--raw-margin <0|1>]\n");
}

bool parse_cat_cols(const std::string& raw, std::vector<size_t>* out, std::string* err) {
  out->clear();
  if (raw.empty()) {
    return true;
  }
  size_t start = 0;
  while (true) {
    const size_t comma = raw.find(',', start);
    const std::string tok =
        trim_ascii(comma == std::string::npos ? raw.substr(start) : raw.substr(start, comma - start));
    uint64_t idx = 0;
    if (!parse_u64_strict(tok, &idx)) {
      *err = "invalid --cat-cols index token '" + tok + "'";
      return false;
    }
    out->push_back(static_cast<size_t>(idx));
    if (comma == std::string::npos) {
      break;
    }
    start = comma + 1;
  }
  std::sort(out->begin(), out->end());
  out->erase(std::unique(out->begin(), out->end()), out->end());
  return true;
}

bool parse_args(int argc, char** argv, Config* cfg, bool* show_help, std::string* err) {
  *show_help = false;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--help" || arg == "-h") {
      *show_help = true;
      return true;
    }
    auto require_val = [&](const std::string& flag, std::string* out_val) -> bool {
      if (i + 1 >= argc) {
        *err = "missing value for " + flag;
        return false;
      }
      *out_val = argv[++i];
      return true;
    };

    std::string val;
    if (arg == "--train-csv") {
      if (!require_val(arg, &cfg->train_csv)) return false;
    } else if (arg == "--test-csv") {
      if (!require_val(arg, &cfg->test_csv)) return false;
    } else if (arg == "--pred-out") {
      if (!require_val(arg, &cfg->pred_out)) return false;
    } else if (arg == "--metrics-json-out") {
      if (!require_val(arg, &cfg->metrics_json_out)) return false;
    } else if (arg == "--model-in") {
      if (!require_val(arg, &cfg->model_in)) return false;
    } else if (arg == "--model-out") {
      if (!require_val(arg, &cfg->model_out)) return false;
    } else if (arg == "--train-weight") {
      if (!require_val(arg, &cfg->train_weight_path)) return false;
    } else if (arg == "--train-group") {
      if (!require_val(arg, &cfg->train_group_path)) return false;
    } else if (arg == "--cat-cols") {
      if (!require_val(arg, &cfg->cat_cols_raw)) return false;
    } else if (arg == "--objective") {
      if (!require_val(arg, &cfg->objective)) return false;
    } else if (arg == "--num-class") {
      if (!require_val(arg, &val) || !parse_u64_strict(val, &cfg->num_class)) {
        *err = "invalid --num-class: '" + val + "'";
        return false;
      }
      cfg->has_num_class = true;
    } else if (arg == "--n-estimators") {
      if (!require_val(arg, &val) || !parse_u64_strict(val, &cfg->n_estimators)) {
        *err = "invalid --n-estimators: '" + val + "'";
        return false;
      }
      cfg->has_n_estimators = true;
    } else if (arg == "--learning-rate") {
      if (!require_val(arg, &val) || !parse_f64_finite_strict(val, &cfg->learning_rate)) {
        *err = "invalid --learning-rate: '" + val + "'";
        return false;
      }
      cfg->has_learning_rate = true;
    } else if (arg == "--max-bin") {
      if (!require_val(arg, &val) || !parse_u64_strict(val, &cfg->max_bin)) {
        *err = "invalid --max-bin: '" + val + "'";
        return false;
      }
      cfg->has_max_bin = true;
    } else if (arg == "--grow-policy") {
      if (!require_val(arg, &cfg->grow_policy)) return false;
    } else if (arg == "--max-leaves") {
      if (!require_val(arg, &val) || !parse_u64_strict(val, &cfg->max_leaves)) {
        *err = "invalid --max-leaves: '" + val + "'";
        return false;
      }
      cfg->has_max_leaves = true;
    } else if (arg == "--max-depth") {
      if (!require_val(arg, &val) || !parse_u64_strict(val, &cfg->max_depth)) {
        *err = "invalid --max-depth: '" + val + "'";
        return false;
      }
      cfg->has_max_depth = true;
    } else if (arg == "--min-child-weight") {
      if (!require_val(arg, &val) || !parse_f64_finite_strict(val, &cfg->min_child_weight)) {
        *err = "invalid --min-child-weight: '" + val + "'";
        return false;
      }
      cfg->has_min_child_weight = true;
    } else if (arg == "--reg-lambda") {
      if (!require_val(arg, &val) || !parse_f64_finite_strict(val, &cfg->reg_lambda)) {
        *err = "invalid --reg-lambda: '" + val + "'";
        return false;
      }
      cfg->has_reg_lambda = true;
    } else if (arg == "--reg-alpha") {
      if (!require_val(arg, &val) || !parse_f64_finite_strict(val, &cfg->reg_alpha)) {
        *err = "invalid --reg-alpha: '" + val + "'";
        return false;
      }
    } else if (arg == "--min-split-loss") {
      if (!require_val(arg, &val) || !parse_f64_finite_strict(val, &cfg->min_split_loss)) {
        *err = "invalid --min-split-loss: '" + val + "'";
        return false;
      }
    } else if (arg == "--subsample") {
      if (!require_val(arg, &val) || !parse_f64_finite_strict(val, &cfg->subsample)) {
        *err = "invalid --subsample: '" + val + "'";
        return false;
      }
    } else if (arg == "--colsample-bytree") {
      if (!require_val(arg, &val) || !parse_f64_finite_strict(val, &cfg->colsample_bytree)) {
        *err = "invalid --colsample-bytree: '" + val + "'";
        return false;
      }
    } else if (arg == "--quantile-alpha") {
      if (!require_val(arg, &val) || !parse_f64_finite_strict(val, &cfg->quantile_alpha)) {
        *err = "invalid --quantile-alpha: '" + val + "'";
        return false;
      }
      cfg->has_quantile_alpha = true;
    } else if (arg == "--huber-slope") {
      if (!require_val(arg, &val) || !parse_f64_finite_strict(val, &cfg->huber_slope)) {
        *err = "invalid --huber-slope: '" + val + "'";
        return false;
      }
      cfg->has_huber_slope = true;
    } else if (arg == "--tweedie-variance-power") {
      if (!require_val(arg, &val) || !parse_f64_finite_strict(val, &cfg->tweedie_variance_power)) {
        *err = "invalid --tweedie-variance-power: '" + val + "'";
        return false;
      }
      cfg->has_tweedie_variance_power = true;
    } else if (arg == "--nthread") {
      if (!require_val(arg, &val) || !parse_u64_strict(val, &cfg->nthread) ||
          cfg->nthread > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
        *err = "invalid --nthread: '" + val + "'";
        return false;
      }
    } else if (arg == "--seed") {
      if (!require_val(arg, &val) || !parse_u64_strict(val, &cfg->seed)) {
        *err = "invalid --seed: '" + val + "'";
        return false;
      }
    } else if (arg == "--raw-margin") {
      if (!require_val(arg, &val) || (val != "0" && val != "1")) {
        *err = "invalid --raw-margin (must be 0 or 1): '" + val + "'";
        return false;
      }
      cfg->raw_margin = (val == "1") ? 1 : 0;
    } else {
      *err = "unknown argument: " + arg;
      return false;
    }
  }

  if (cfg->test_csv.empty()) {
    *err = "missing required --test-csv";
    return false;
  }
  if (cfg->pred_out.empty()) {
    *err = "missing required --pred-out";
    return false;
  }
  if (!parse_cat_cols(cfg->cat_cols_raw, &cfg->cat_cols, err)) {
    return false;
  }

  if (!cfg->model_in.empty()) {
    if (!cfg->train_csv.empty()) {
      *err = "--model-in (predict-only mode) cannot be combined with --train-csv";
      return false;
    }
    if (!cfg->model_out.empty()) {
      *err = "--model-in (predict-only mode) cannot be combined with --model-out";
      return false;
    }
    return true;
  }

  if (cfg->train_csv.empty()) {
    *err = "missing required --train-csv";
    return false;
  }
  if (cfg->objective.empty()) {
    *err = "missing required --objective";
    return false;
  }
  const uint64_t kMaxI32 = static_cast<uint64_t>(std::numeric_limits<int32_t>::max());
  if (!cfg->has_n_estimators || cfg->n_estimators == 0 || cfg->n_estimators > kMaxI32) {
    *err = "--n-estimators must be an integer in [1, INT32_MAX]";
    return false;
  }
  if (!cfg->has_learning_rate || cfg->learning_rate <= 0.0) {
    *err = "--learning-rate must be finite and > 0";
    return false;
  }
  if (!cfg->has_max_bin || cfg->max_bin < 2 || cfg->max_bin > kMaxI32) {
    *err = "--max-bin must be in [2, INT32_MAX]";
    return false;
  }
  if (cfg->grow_policy != "lossguide" && cfg->grow_policy != "depthwise") {
    *err = "--grow-policy must be 'lossguide' or 'depthwise'";
    return false;
  }
  if (!cfg->has_max_leaves || cfg->max_leaves > kMaxI32) {
    *err = "--max-leaves is required and must be <= INT32_MAX";
    return false;
  }
  if (!cfg->has_max_depth || cfg->max_depth > kMaxI32) {
    *err = "--max-depth is required and must be <= INT32_MAX";
    return false;
  }
  if (!cfg->has_min_child_weight || cfg->min_child_weight < 0.0) {
    *err = "--min-child-weight must be finite and >= 0";
    return false;
  }
  if (!cfg->has_reg_lambda || cfg->reg_lambda < 0.0) {
    *err = "--reg-lambda must be finite and >= 0";
    return false;
  }
  if (cfg->reg_alpha < 0.0) {
    *err = "--reg-alpha must be finite and >= 0";
    return false;
  }
  if (cfg->min_split_loss < 0.0) {
    *err = "--min-split-loss must be finite and >= 0";
    return false;
  }
  if (cfg->subsample <= 0.0 || cfg->subsample > 1.0) {
    *err = "--subsample must be in (0, 1]";
    return false;
  }
  if (cfg->colsample_bytree <= 0.0 || cfg->colsample_bytree > 1.0) {
    *err = "--colsample-bytree must be in (0, 1]";
    return false;
  }
  if (cfg->objective.rfind("multi:", 0) == 0 &&
      (!cfg->has_num_class || cfg->num_class < 2 || cfg->num_class > kMaxI32)) {
    *err = "--num-class in [2, INT32_MAX] is required for multiclass objectives";
    return false;
  }
  if (cfg->has_num_class && (cfg->num_class < 2 || cfg->num_class > kMaxI32)) {
    *err = "--num-class must be in [2, INT32_MAX] when specified";
    return false;
  }
  if (cfg->has_quantile_alpha && (cfg->quantile_alpha <= 0.0 || cfg->quantile_alpha >= 1.0)) {
    *err = "--quantile-alpha must be finite and in (0, 1)";
    return false;
  }
  if (cfg->has_huber_slope && cfg->huber_slope <= 0.0) {
    *err = "--huber-slope must be finite and > 0";
    return false;
  }
  if (cfg->has_tweedie_variance_power &&
      (cfg->tweedie_variance_power <= 1.0 || cfg->tweedie_variance_power >= 2.0)) {
    *err = "--tweedie-variance-power must be finite and in (1, 2)";
    return false;
  }
  return true;
}

struct DMatrixGuard {
  DMatrixHandle handle = nullptr;
  ~DMatrixGuard() {
    if (handle != nullptr) {
      XGDMatrixFree(handle);
    }
  }
};

struct BoosterGuard {
  BoosterHandle handle = nullptr;
  ~BoosterGuard() {
    if (handle != nullptr) {
      XGBoosterFree(handle);
    }
  }
};

bool check_xgb(int rc, const char* expr) {
  if (rc != 0) {
    const char* msg = XGBGetLastError();
    std::fprintf(stderr, "xgb_oracle: %s failed (rc=%d): %s\n", expr, rc,
                 msg != nullptr ? msg : "(no error message)");
    return false;
  }
  return true;
}

#define XGB_TRY(call)            \
  do {                           \
    if (!check_xgb((call), #call)) { \
      return 1;                  \
    }                            \
  } while (0)

}  // namespace

int main(int argc, char** argv) {
  Config cfg;
  bool show_help = false;
  std::string err;
  if (!parse_args(argc, argv, &cfg, &show_help, &err)) {
    std::fprintf(stderr, "xgb_oracle: argument error: %s\n", err.c_str());
    print_usage(stderr);
    return 2;
  }
  if (show_help) {
    print_usage(stdout);
    return 0;
  }

  const bool predict_only = !cfg.model_in.empty();

  // Phase 1: Parse CSV inputs strictly into contiguous host buffers.
  const auto t_csv_start = SteadyClock::now();
  CsvDataset train_data;
  CsvDataset test_data;
  if (!predict_only) {
    if (!load_csv_dataset(cfg.train_csv, 0, &train_data, &err)) {
      std::fprintf(stderr, "xgb_oracle: %s\n", err.c_str());
      return 1;
    }
    if (!load_csv_dataset(cfg.test_csv, train_data.n_cols, &test_data, &err)) {
      std::fprintf(stderr, "xgb_oracle: %s\n", err.c_str());
      return 1;
    }
  } else {
    if (!load_csv_dataset(cfg.test_csv, 0, &test_data, &err)) {
      std::fprintf(stderr, "xgb_oracle: %s\n", err.c_str());
      return 1;
    }
  }

  const size_t n_features = test_data.n_cols;
  for (size_t col : cfg.cat_cols) {
    if (col >= n_features) {
      std::fprintf(stderr, "xgb_oracle: --cat-cols index %zu out of range (n_features=%zu)\n", col,
                   n_features);
      return 2;
    }
  }

  std::vector<float> train_weights;
  if (!predict_only && !cfg.train_weight_path.empty()) {
    if (!load_weights_file(cfg.train_weight_path, train_data.n_rows, &train_weights, &err)) {
      std::fprintf(stderr, "xgb_oracle: %s\n", err.c_str());
      return 1;
    }
  }

  std::vector<uint32_t> train_groups;
  if (!predict_only && !cfg.train_group_path.empty()) {
    if (!load_groups_file(cfg.train_group_path, train_data.n_rows, &train_groups, &err)) {
      std::fprintf(stderr, "xgb_oracle: %s\n", err.c_str());
      return 1;
    }
  }
  const auto t_csv_end = SteadyClock::now();
  const double csv_parse_ms = elapsed_ms(t_csv_start, t_csv_end);

  // Phase 2: Construct DMatrix handles and attach metadata.
  const auto t_dmat_start = SteadyClock::now();
  DMatrixGuard dtrain;
  DMatrixGuard dtest;
  const float missing_val = std::numeric_limits<float>::quiet_NaN();
  const int nthread_int = static_cast<int>(cfg.nthread);

  if (!predict_only) {
    XGB_TRY(XGDMatrixCreateFromMat_omp(train_data.features.data(),
                                       static_cast<bst_ulong>(train_data.n_rows),
                                       static_cast<bst_ulong>(train_data.n_cols), missing_val,
                                       &dtrain.handle, nthread_int));
    XGB_TRY(XGDMatrixSetFloatInfo(dtrain.handle, "label", train_data.labels.data(),
                                  static_cast<bst_ulong>(train_data.n_rows)));

    if (!train_weights.empty()) {
      XGB_TRY(XGDMatrixSetFloatInfo(dtrain.handle, "weight", train_weights.data(),
                                    static_cast<bst_ulong>(train_weights.size())));
    }
    if (!train_groups.empty()) {
      std::ostringstream group_json;
      group_json << "{\"data\": [" << reinterpret_cast<uintptr_t>(train_groups.data())
                 << ", true], \"shape\": [" << train_groups.size()
                 << "], \"typestr\": \"<u4\", \"version\": 3}";
      const std::string group_str = group_json.str();
      XGB_TRY(XGDMatrixSetInfoFromInterface(dtrain.handle, "group", group_str.c_str()));
    }
  }

  XGB_TRY(XGDMatrixCreateFromMat_omp(test_data.features.data(),
                                     static_cast<bst_ulong>(test_data.n_rows),
                                     static_cast<bst_ulong>(test_data.n_cols), missing_val,
                                     &dtest.handle, nthread_int));

  if (!cfg.cat_cols.empty()) {
    std::vector<const char*> feature_types(n_features, "q");
    for (size_t col : cfg.cat_cols) {
      feature_types[col] = "c";
    }
    if (!predict_only) {
      XGB_TRY(XGDMatrixSetStrFeatureInfo(dtrain.handle, "feature_type", feature_types.data(),
                                         static_cast<bst_ulong>(feature_types.size())));
    }
    XGB_TRY(XGDMatrixSetStrFeatureInfo(dtest.handle, "feature_type", feature_types.data(),
                                       static_cast<bst_ulong>(feature_types.size())));
  }
  const auto t_dmat_end = SteadyClock::now();
  const double dmatrix_init_ms = elapsed_ms(t_dmat_start, t_dmat_end);

  // Phase 3: Load an existing model (--model-in) or train n_estimators rounds.
  BoosterGuard booster;
  double iter0_ms = 0.0;
  double iter1_to_n_ms = 0.0;
  double train_wall_ms = 0.0;
  uint64_t reported_estimators = cfg.n_estimators;

  if (predict_only) {
    XGB_TRY(XGBoosterCreate(nullptr, 0, &booster.handle));
    XGB_TRY(XGBoosterLoadModel(booster.handle, cfg.model_in.c_str()));

    std::ostringstream pred_params;
    pred_params << "{\"params\": [[\"device\", \"cpu\"], [\"nthread\", \"" << cfg.nthread
                << "\"], [\"verbosity\", \"0\"]]}";
    const std::string pred_params_str = pred_params.str();
    XGB_TRY(XGBoosterSetParams(booster.handle, pred_params_str.c_str()));

    bst_ulong model_features = 0;
    XGB_TRY(XGBoosterGetNumFeature(booster.handle, &model_features));
    if (static_cast<size_t>(model_features) != n_features) {
      std::fprintf(stderr,
                   "xgb_oracle: loaded model expects %llu features, but --test-csv has %zu\n",
                   static_cast<unsigned long long>(model_features), n_features);
      return 1;
    }

    int boosted_rounds = 0;
    XGB_TRY(XGBoosterBoostedRounds(booster.handle, &boosted_rounds));
    reported_estimators = (boosted_rounds > 0) ? static_cast<uint64_t>(boosted_rounds) : 0;
  } else {
    DMatrixHandle cache_dmats[1] = {dtrain.handle};
    XGB_TRY(XGBoosterCreate(cache_dmats, 1, &booster.handle));
    if (!cfg.cat_cols.empty()) {
      std::vector<const char*> feature_types(n_features, "q");
      for (size_t col : cfg.cat_cols) {
        feature_types[col] = "c";
      }
      XGB_TRY(XGBoosterSetStrFeatureInfo(booster.handle, "feature_type", feature_types.data(),
                                         static_cast<bst_ulong>(feature_types.size())));
    }

    // XGBoost Context::seed is signed int64_t; mask bit 63 so arbitrary u64 seeds work cleanly.
    const uint64_t xgb_seed =
        cfg.seed & static_cast<uint64_t>(std::numeric_limits<int64_t>::max());

    std::vector<std::pair<std::string, std::string>> params = {
        {"device", "cpu"},
        {"booster", "gbtree"},
        {"tree_method", "hist"},
        {"objective", cfg.objective},
        {"eta", format_double_param(cfg.learning_rate)},
        {"max_bin", std::to_string(cfg.max_bin)},
        {"grow_policy", cfg.grow_policy},
        {"max_leaves", std::to_string(cfg.max_leaves)},
        {"max_depth", std::to_string(cfg.max_depth)},
        {"min_child_weight", format_double_param(cfg.min_child_weight)},
        {"lambda", format_double_param(cfg.reg_lambda)},
        {"alpha", format_double_param(cfg.reg_alpha)},
        {"gamma", format_double_param(cfg.min_split_loss)},
        {"subsample", format_double_param(cfg.subsample)},
        {"colsample_bytree", format_double_param(cfg.colsample_bytree)},
        {"nthread", std::to_string(cfg.nthread)},
        {"seed", std::to_string(xgb_seed)},
        {"verbosity", "0"},
    };
    if (cfg.has_num_class) {
      params.emplace_back("num_class", std::to_string(cfg.num_class));
    }
    if (cfg.has_quantile_alpha) {
      params.emplace_back("quantile_alpha", format_double_param(cfg.quantile_alpha));
    }
    if (cfg.has_huber_slope) {
      params.emplace_back("huber_slope", format_double_param(cfg.huber_slope));
    }
    if (cfg.has_tweedie_variance_power) {
      params.emplace_back("tweedie_variance_power",
                          format_double_param(cfg.tweedie_variance_power));
    }

    std::ostringstream params_json;
    params_json << "{\"params\": [";
    for (size_t i = 0; i < params.size(); ++i) {
      if (i > 0) params_json << ", ";
      params_json << "[\"" << json_escape(params[i].first) << "\", \""
                  << json_escape(params[i].second) << "\"]";
    }
    params_json << "]}";
    const std::string params_str = params_json.str();
    XGB_TRY(XGBoosterSetParams(booster.handle, params_str.c_str()));

    const auto t_train_start = SteadyClock::now();
    auto t_iter0_end = t_train_start;
    for (int iter = 0; iter < static_cast<int>(cfg.n_estimators); ++iter) {
      XGB_TRY(XGBoosterUpdateOneIter(booster.handle, iter, dtrain.handle));
      if (iter == 0) {
        t_iter0_end = SteadyClock::now();
      }
    }
    const auto t_train_end = SteadyClock::now();
    iter0_ms = elapsed_ms(t_train_start, t_iter0_end);
    iter1_to_n_ms = (cfg.n_estimators > 1) ? elapsed_ms(t_iter0_end, t_train_end) : 0.0;
    train_wall_ms = elapsed_ms(t_train_start, t_train_end);
  }

  // Phase 4: Predict on test DMatrix.
  std::ostringstream pred_cfg;
  pred_cfg << "{\"type\": " << (cfg.raw_margin ? 1 : 0)
           << ", \"training\": false, \"iteration_begin\": 0, \"iteration_end\": 0, "
              "\"strict_shape\": false}";
  const std::string pred_cfg_str = pred_cfg.str();

  bst_ulong const* out_shape = nullptr;
  bst_ulong out_dim = 0;
  float const* out_result = nullptr;

  const auto t_pred_start = SteadyClock::now();
  XGB_TRY(XGBoosterPredictFromDMatrix(booster.handle, dtest.handle, pred_cfg_str.c_str(),
                                      &out_shape, &out_dim, &out_result));
  const auto t_pred_end = SteadyClock::now();
  const double predict_wall_ms = elapsed_ms(t_pred_start, t_pred_end);

  if (out_shape == nullptr || out_result == nullptr || (out_dim != 1 && out_dim != 2)) {
    std::fprintf(stderr, "xgb_oracle: unexpected prediction output shape (dim=%llu)\n",
                 static_cast<unsigned long long>(out_dim));
    return 1;
  }
  const size_t pred_rows = static_cast<size_t>(out_shape[0]);
  const size_t pred_cols = (out_dim == 2) ? static_cast<size_t>(out_shape[1]) : 1;
  if (pred_rows != test_data.n_rows) {
    std::fprintf(stderr, "xgb_oracle: prediction row count mismatch (%zu != %zu)\n", pred_rows,
                 test_data.n_rows);
    return 1;
  }

  // Write predictions (1 line per row, tab-separated across classes, %.17g).
  FILE* pred_fp = std::fopen(cfg.pred_out.c_str(), "w");
  if (pred_fp == nullptr) {
    std::fprintf(stderr, "xgb_oracle: failed to open --pred-out '%s': %s\n", cfg.pred_out.c_str(),
                 std::strerror(errno));
    return 1;
  }
  for (size_t r = 0; r < pred_rows; ++r) {
    for (size_t c = 0; c < pred_cols; ++c) {
      if (c > 0 && std::fputc('\t', pred_fp) == EOF) {
        std::fprintf(stderr, "xgb_oracle: write error on --pred-out '%s'\n", cfg.pred_out.c_str());
        std::fclose(pred_fp);
        return 1;
      }
      const double v = static_cast<double>(out_result[r * pred_cols + c]);
      if (std::fprintf(pred_fp, "%.17g", v) < 0) {
        std::fprintf(stderr, "xgb_oracle: write error on --pred-out '%s'\n", cfg.pred_out.c_str());
        std::fclose(pred_fp);
        return 1;
      }
    }
    if (std::fputc('\n', pred_fp) == EOF) {
      std::fprintf(stderr, "xgb_oracle: write error on --pred-out '%s'\n", cfg.pred_out.c_str());
      std::fclose(pred_fp);
      return 1;
    }
  }
  if (std::fclose(pred_fp) != 0) {
    std::fprintf(stderr, "xgb_oracle: failed to close --pred-out '%s': %s\n", cfg.pred_out.c_str(),
                 std::strerror(errno));
    return 1;
  }

  if (!predict_only && !cfg.model_out.empty()) {
    XGB_TRY(XGBoosterSaveModel(booster.handle, cfg.model_out.c_str()));
  }

  // Explicitly check handle release before recording metrics.
  BoosterHandle bh = booster.handle;
  booster.handle = nullptr;
  XGB_TRY(XGBoosterFree(bh));

  DMatrixHandle dth = dtest.handle;
  dtest.handle = nullptr;
  XGB_TRY(XGDMatrixFree(dth));

  if (dtrain.handle != nullptr) {
    DMatrixHandle dtrh = dtrain.handle;
    dtrain.handle = nullptr;
    XGB_TRY(XGDMatrixFree(dtrh));
  }

  if (!cfg.metrics_json_out.empty()) {
    const int64_t peak_rss_kb = get_peak_rss_kb();
    int ver_major = 0;
    int ver_minor = 0;
    int ver_patch = 0;
    XGBoostVersion(&ver_major, &ver_minor, &ver_patch);

    FILE* mfp = std::fopen(cfg.metrics_json_out.c_str(), "w");
    if (mfp == nullptr) {
      std::fprintf(stderr, "xgb_oracle: failed to open --metrics-json-out '%s': %s\n",
                   cfg.metrics_json_out.c_str(), std::strerror(errno));
      return 1;
    }
    const int nwritten = std::fprintf(
        mfp,
        "{\n"
        "  \"xgboost_version\": \"%d.%d.%d\",\n"
        "  \"n_train\": %zu,\n"
        "  \"n_test\": %zu,\n"
        "  \"n_features\": %zu,\n"
        "  \"n_estimators\": %llu,\n"
        "  \"csv_parse_ms\": %.6f,\n"
        "  \"dmatrix_init_ms\": %.6f,\n"
        "  \"iter0_ms\": %.6f,\n"
        "  \"iter1_to_n_ms\": %.6f,\n"
        "  \"train_wall_ms\": %.6f,\n"
        "  \"predict_wall_ms\": %.6f,\n"
        "  \"peak_rss_kb\": %lld\n"
        "}\n",
        ver_major, ver_minor, ver_patch, predict_only ? 0 : train_data.n_rows, test_data.n_rows,
        n_features, static_cast<unsigned long long>(reported_estimators), csv_parse_ms,
        dmatrix_init_ms, iter0_ms, iter1_to_n_ms, train_wall_ms, predict_wall_ms,
        static_cast<long long>(peak_rss_kb));
    if (nwritten < 0 || std::fclose(mfp) != 0) {
      std::fprintf(stderr, "xgb_oracle: write error on --metrics-json-out '%s'\n",
                   cfg.metrics_json_out.c_str());
      return 1;
    }
  }

  return 0;
}
