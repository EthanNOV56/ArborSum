//! Buffered headerless CSV serialization and strict prediction parsing.
//!
//! Shared CSV wire format for LightGBM (`header=false label_column=0`) and
//! `xgb_oracle` (`--train-csv` / `--test-csv`):
//!
//! - Headerless lines of `label,f0,f1,...,f_{F-1}\n`
//! - `f32::NAN` encoded as `"NaN"`
//! - `-0.0_f32` canonicalized to `"0"`
//! - Finite non-zero `f32` values formatted via Rust's exact Ryū `Display`
//! - Non-finite `±inf` feature values and non-finite labels rejected explicitly

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use arborsum_core::{ArborError, Result, SyntheticDataset};

/// Default write buffer capacity (`1 MiB`) for streaming dataset CSV files.
pub const CSV_WRITE_BUF_BYTES: usize = 1024 * 1024;

/// Parsed dataset recovered from a headerless `label,f0,...,f_{F-1}` CSV stream.
#[derive(Clone, Debug)]
pub struct ParsedCsvDataset {
    /// Number of rows parsed.
    pub n_rows: usize,
    /// Number of feature columns per row (excluding the label column).
    pub n_cols: usize,
    /// Target vector of length `n_rows`.
    pub targets: Vec<f32>,
    /// Row-major `n_rows * n_cols` feature values (`f32::NAN` for missing tokens).
    pub features: Vec<f32>,
}

/// Writes `dataset` in headerless `label,f0,...,f_{F-1}` CSV format into `writer`.
///
/// Rejects empty datasets, shape mismatches, non-finite targets, and `±inf` feature values.
pub fn write_dataset_csv<W: Write>(dataset: &SyntheticDataset, mut writer: W) -> Result<u64> {
    if dataset.n_rows == 0 {
        return Err(ArborError::InvalidData {
            context: "write_dataset_csv",
            reason: "dataset has zero rows".to_string(),
        });
    }
    if dataset.n_cols == 0 {
        return Err(ArborError::InvalidData {
            context: "write_dataset_csv",
            reason: "dataset has zero feature columns".to_string(),
        });
    }
    let expected_cells =
        dataset
            .n_rows
            .checked_mul(dataset.n_cols)
            .ok_or_else(|| ArborError::InvalidData {
                context: "write_dataset_csv",
                reason: "n_rows * n_cols overflows usize".to_string(),
            })?;
    if dataset.features.len() != expected_cells {
        return Err(ArborError::ShapeMismatch {
            context: "write_dataset_csv::features",
            expected: expected_cells,
            actual: dataset.features.len(),
        });
    }
    if dataset.targets.len() != dataset.n_rows {
        return Err(ArborError::ShapeMismatch {
            context: "write_dataset_csv::targets",
            expected: dataset.n_rows,
            actual: dataset.targets.len(),
        });
    }

    let mut line_buf = String::with_capacity(dataset.n_cols.saturating_mul(16).max(64));
    let mut bytes_written: u64 = 0;

    for row in 0..dataset.n_rows {
        line_buf.clear();
        let target = dataset.targets[row];
        if !target.is_finite() {
            return Err(ArborError::InvalidFloat {
                context: "write_dataset_csv::targets",
                index: row,
                value: f64::from(target),
            });
        }
        push_clean_f32(&mut line_buf, target);

        let row_offset = row * dataset.n_cols;
        let row_features = &dataset.features[row_offset..row_offset + dataset.n_cols];
        for (col, &val) in row_features.iter().enumerate() {
            line_buf.push(',');
            if val.is_nan() {
                line_buf.push_str("NaN");
            } else if val.is_infinite() {
                return Err(ArborError::InvalidFloat {
                    context: "write_dataset_csv::features",
                    index: row_offset + col,
                    value: f64::from(val),
                });
            } else {
                push_clean_f32(&mut line_buf, val);
            }
        }
        line_buf.push('\n');

        let bytes = line_buf.as_bytes();
        writer.write_all(bytes).map_err(|err| ArborError::Io {
            context: "write_dataset_csv",
            message: format!("failed writing row {row}: {err}"),
        })?;
        bytes_written = bytes_written.saturating_add(bytes.len() as u64);
    }

    writer.flush().map_err(|err| ArborError::Io {
        context: "write_dataset_csv",
        message: format!("failed flushing CSV writer: {err}"),
    })?;

    Ok(bytes_written)
}

/// Writes `dataset` to `path` using a `1 MiB` buffered writer.
pub fn write_dataset_csv_file(dataset: &SyntheticDataset, path: &Path) -> Result<u64> {
    let file = File::create(path).map_err(|err| ArborError::Io {
        context: "write_dataset_csv_file",
        message: format!("failed to create '{}': {err}", path.display()),
    })?;
    let writer = BufWriter::with_capacity(CSV_WRITE_BUF_BYTES, file);
    write_dataset_csv(dataset, writer)
}

/// Parses a headerless `label,f0,...,f_{F-1}` CSV text buffer back into `f32` buffers.
///
/// Rejects empty inputs, blank lines, inconsistent column counts, non-finite targets,
/// `±inf` feature values, and malformed tokens with exact `(row, col)` diagnostics.
pub fn parse_dataset_csv(text: &str) -> Result<ParsedCsvDataset> {
    let mut n_rows: usize = 0;
    let mut n_cols: Option<usize> = None;
    let mut targets = Vec::new();
    let mut features = Vec::new();

    for (row_idx, raw_line) in text.lines().enumerate() {
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        if line.is_empty() {
            return Err(ArborError::InvalidData {
                context: "parse_dataset_csv",
                reason: format!("row {row_idx}: unexpected empty line"),
            });
        }

        let mut fields = line.split(',');
        let label_tok = fields.next().ok_or_else(|| ArborError::InvalidData {
            context: "parse_dataset_csv",
            reason: format!("row {row_idx}: missing label column"),
        })?;

        let label = parse_csv_f32_token(label_tok, false, row_idx, 0)?;
        targets.push(label);

        let mut row_feature_count: usize = 0;
        for (feat_idx, tok) in fields.enumerate() {
            let val = parse_csv_f32_token(tok, true, row_idx, feat_idx + 1)?;
            features.push(val);
            row_feature_count += 1;
        }

        if row_feature_count == 0 {
            return Err(ArborError::InvalidData {
                context: "parse_dataset_csv",
                reason: format!("row {row_idx}: expected at least 1 feature column, got 0"),
            });
        }

        match n_cols {
            None => n_cols = Some(row_feature_count),
            Some(expected) if expected != row_feature_count => {
                return Err(ArborError::ShapeMismatch {
                    context: "parse_dataset_csv::columns",
                    expected,
                    actual: row_feature_count,
                });
            }
            Some(_) => {}
        }

        n_rows += 1;
    }

    let n_cols = n_cols.ok_or_else(|| ArborError::InvalidData {
        context: "parse_dataset_csv",
        reason: "CSV input contains zero rows".to_string(),
    })?;

    Ok(ParsedCsvDataset {
        n_rows,
        n_cols,
        targets,
        features,
    })
}

/// Strictly parses whitespace- or tab-separated prediction output emitted by tree oracles.
///
/// Validates exact `expected_rows` and `num_cols` per row, rejects empty inputs, blank lines,
/// malformed tokens, and (when `reject_non_finite` is `true`) any `NaN` or `±inf` prediction
/// with exact `(row, col)` diagnostics.
pub fn parse_predictions(
    text: &str,
    expected_rows: usize,
    num_cols: usize,
    reject_non_finite: bool,
) -> Result<Vec<f64>> {
    if expected_rows == 0 {
        return Err(ArborError::InvalidConfig {
            field: "expected_rows",
            reason: "must be >= 1, got 0".to_string(),
        });
    }
    if num_cols == 0 {
        return Err(ArborError::InvalidConfig {
            field: "num_cols",
            reason: "must be >= 1, got 0".to_string(),
        });
    }
    let total_elems =
        expected_rows
            .checked_mul(num_cols)
            .ok_or_else(|| ArborError::InvalidConfig {
                field: "expected_rows",
                reason: format!(
                    "expected_rows ({expected_rows}) * num_cols ({num_cols}) overflows"
                ),
            })?;

    let mut out = Vec::with_capacity(total_elems);
    let mut observed_rows: usize = 0;

    for (row_idx, raw_line) in text.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() {
            return Err(ArborError::InvalidData {
                context: "parse_predictions",
                reason: format!("row {row_idx}: unexpected blank line"),
            });
        }

        let mut observed_cols: usize = 0;
        for (col_idx, tok) in line.split_whitespace().enumerate() {
            if observed_cols >= num_cols {
                let actual_cols = line.split_whitespace().count();
                return Err(ArborError::InvalidData {
                    context: "parse_predictions",
                    reason: format!(
                        "row {row_idx}, col {col_idx}: expected {num_cols} column(s), got {actual_cols}"
                    ),
                });
            }

            let val: f64 = tok.parse().map_err(|err| ArborError::InvalidData {
                context: "parse_predictions",
                reason: format!(
                    "row {row_idx}, col {col_idx}: malformed float token '{tok}' ({err})"
                ),
            })?;

            if reject_non_finite && !val.is_finite() {
                return Err(ArborError::InvalidData {
                    context: "parse_predictions",
                    reason: format!(
                        "row {row_idx}, col {col_idx}: non-finite prediction '{tok}' ({val})"
                    ),
                });
            }

            out.push(if val == 0.0 { 0.0 } else { val });
            observed_cols += 1;
        }

        if observed_cols != num_cols {
            return Err(ArborError::InvalidData {
                context: "parse_predictions",
                reason: format!(
                    "row {row_idx}, col {observed_cols}: expected {num_cols} column(s), got {observed_cols}"
                ),
            });
        }

        observed_rows += 1;
    }

    if observed_rows == 0 {
        return Err(ArborError::InvalidData {
            context: "parse_predictions",
            reason: "prediction output is empty (0 rows)".to_string(),
        });
    }
    if observed_rows != expected_rows {
        return Err(ArborError::ShapeMismatch {
            context: "parse_predictions::rows",
            expected: expected_rows,
            actual: observed_rows,
        });
    }

    Ok(out)
}

/// Reads and strictly parses a prediction file from disk.
pub fn read_predictions_file(
    path: &Path,
    expected_rows: usize,
    num_cols: usize,
    reject_non_finite: bool,
) -> Result<Vec<f64>> {
    let text = std::fs::read_to_string(path).map_err(|err| ArborError::Io {
        context: "read_predictions_file",
        message: format!("failed to read '{}': {err}", path.display()),
    })?;
    parse_predictions(&text, expected_rows, num_cols, reject_non_finite)
}

#[inline]
fn push_clean_f32(buf: &mut String, val: f32) {
    use std::fmt::Write as _;
    if val == 0.0 {
        buf.push('0');
    } else {
        let _ = write!(buf, "{val}");
    }
}

fn parse_csv_f32_token(
    raw_token: &str,
    allow_missing: bool,
    row_idx: usize,
    col_idx: usize,
) -> Result<f32> {
    let tok = raw_token.trim();
    if tok.is_empty() {
        if allow_missing {
            return Ok(f32::NAN);
        }
        return Err(ArborError::InvalidData {
            context: "parse_dataset_csv",
            reason: format!("row {row_idx}, col {col_idx}: empty token not allowed"),
        });
    }

    if tok.eq_ignore_ascii_case("nan") {
        if allow_missing {
            return Ok(f32::NAN);
        }
        return Err(ArborError::InvalidData {
            context: "parse_dataset_csv",
            reason: format!("row {row_idx}, col {col_idx}: NaN not allowed"),
        });
    }

    let val: f32 = tok.parse().map_err(|err| ArborError::InvalidData {
        context: "parse_dataset_csv",
        reason: format!("row {row_idx}, col {col_idx}: malformed float token '{tok}' ({err})"),
    })?;

    if !val.is_finite() {
        return Err(ArborError::InvalidData {
            context: "parse_dataset_csv",
            reason: format!("row {row_idx}, col {col_idx}: non-finite value '{tok}' rejected"),
        });
    }

    Ok(if val == 0.0 { 0.0 } else { val })
}
