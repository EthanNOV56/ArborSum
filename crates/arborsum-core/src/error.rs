//! Structured error types for ArborSum.

use core::fmt;

/// Structured failure modes across ArborSum configuration, ingestion, and execution.
#[derive(Debug, Clone, PartialEq)]
pub enum ArborError {
    /// Invalid hyperparameter or configuration invariant violation.
    InvalidConfig {
        /// Configuration field name that failed validation.
        field: &'static str,
        /// Human-readable explanation of the invariant violation.
        reason: String,
    },
    /// Dimension or length mismatch between matrix, targets, weights, or group bounds.
    ShapeMismatch {
        /// Operation or structure where the mismatch occurred.
        context: &'static str,
        /// Expected length or dimension.
        expected: usize,
        /// Observed length or dimension.
        actual: usize,
    },
    /// Non-finite (`NaN` where forbidden, or `±inf`) or out-of-domain numeric input.
    InvalidFloat {
        /// Operation or buffer where the invalid value was found.
        context: &'static str,
        /// Element index where the invalid value occurred.
        index: usize,
        /// Observed floating-point value.
        value: f64,
    },
    /// Degenerate or unsupported dataset state (e.g., 0 rows, 0 features, invalid category).
    InvalidData {
        /// Operation or structure where invalid data was encountered.
        context: &'static str,
        /// Human-readable explanation of the data issue.
        reason: String,
    },
    /// I/O or codec failure.
    Io {
        /// Operation or codec context where the failure occurred.
        context: &'static str,
        /// Human-readable diagnostic message.
        message: String,
    },
}

impl ArborError {
    /// Translate storage and tile failures at the operation that received the input.
    #[cold]
    pub(crate) fn matrix(context: &'static str, error: linearspan_core::Error) -> Self {
        match error {
            linearspan_core::Error::DimensionMismatch {
                expected, actual, ..
            } => Self::ShapeMismatch {
                context,
                expected,
                actual,
            },
            linearspan_core::Error::InvalidInput { detail } => Self::InvalidData {
                context,
                reason: detail,
            },
            other => Self::InvalidData {
                context,
                reason: other.to_string(),
            },
        }
    }
}

impl fmt::Display for ArborError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig { field, reason } => {
                write!(f, "invalid configuration for '{field}': {reason}")
            }
            Self::ShapeMismatch {
                context,
                expected,
                actual,
            } => write!(
                f,
                "shape mismatch in {context}: expected {expected}, got {actual}"
            ),
            Self::InvalidFloat {
                context,
                index,
                value,
            } => write!(f, "invalid float in {context} at index {index}: {value}"),
            Self::InvalidData { context, reason } => {
                write!(f, "invalid data in {context}: {reason}")
            }
            Self::Io { context, message } => write!(f, "I/O error in {context}: {message}"),
        }
    }
}

impl std::error::Error for ArborError {}

/// Convenience result alias using [`ArborError`].
pub type Result<T> = core::result::Result<T, ArborError>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_display_formats_structured_diagnostics() {
        let cfg = ArborError::InvalidConfig {
            field: "max_bin",
            reason: "must be >= 2".to_string(),
        };
        assert_eq!(
            cfg.to_string(),
            "invalid configuration for 'max_bin': must be >= 2"
        );

        let shape = ArborError::ShapeMismatch {
            context: "targets",
            expected: 10,
            actual: 8,
        };
        assert_eq!(
            shape.to_string(),
            "shape mismatch in targets: expected 10, got 8"
        );

        let flt = ArborError::InvalidFloat {
            context: "weights",
            index: 3,
            value: f64::INFINITY,
        };
        assert_eq!(flt.to_string(), "invalid float in weights at index 3: inf");

        let data = ArborError::InvalidData {
            context: "dataset",
            reason: "empty matrix".to_string(),
        };
        assert_eq!(data.to_string(), "invalid data in dataset: empty matrix");

        let io = ArborError::Io {
            context: "csv_writer",
            message: "permission denied".to_string(),
        };
        assert_eq!(io.to_string(), "I/O error in csv_writer: permission denied");

        // Verify std::error::Error trait object compatibility.
        let err_obj: &dyn std::error::Error = &cfg;
        assert!(err_obj.source().is_none());
    }

    #[test]
    fn error_variants_support_clone_and_structural_equality() {
        let a = ArborError::ShapeMismatch {
            context: "matrix",
            expected: 64,
            actual: 32,
        };
        let b = a.clone();
        assert_eq!(a, b);
        assert_ne!(
            a,
            ArborError::ShapeMismatch {
                context: "matrix",
                expected: 64,
                actual: 31,
            }
        );
    }
}
