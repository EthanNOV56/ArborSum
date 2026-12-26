//! Strict zero-dependency RFC-8259 JSON parser, deterministic writer, and native
//! [`TreeEnsemble`] JSON codec (`"arborsum.tree_ensemble.v3"`, with `0`-ULP backward-compatible
//! decode of `v1` and `v2` payloads).
//!
//! # Hardening Guarantees
//! - Bounded nesting depth ([`MAX_JSON_DEPTH`] = `64`) preventing stack exhaustion on adversarial
//!   inputs.
//! - Strict RFC-8259 number grammar (rejects leading `+`, leading zeros like `01`, dangling
//!   decimal points, empty exponents, `NaN`, `Infinity`, and non-finite `f64` overflow).
//! - Full RFC-8259 string decoding including UTF-16 high/low surrogate pairs, rejecting raw
//!   control characters (`0x00..=0x1F`) and lone/unpaired surrogates.
//! - `0`-ULP IEEE-754 `f64` round-trip formatting (`-0.0` preserved, `+inf` numerical split
//!   thresholds explicitly represented via `"threshold": null, "threshold_pos_inf": true`,
//!   64-bit categorical bitset words encoded as 16-char lowercase hex strings).

#![deny(unsafe_code)]

use core::fmt::Write as _;

use crate::error::{ArborError, Result};
use crate::tree::{
    EnsembleTrees, FlatTree, MAX_OBLIVIOUS_DEPTH, ObliviousLeafStat, ObliviousSplit, ObliviousTree,
    PostTransform, TreeEnsemble, TreeNode, TreeNodeStat,
};

/// Maximum allowed nesting depth of JSON arrays and objects (`ArborError::InvalidData` above 64).
pub const MAX_JSON_DEPTH: usize = 64;

/// Format tag emitted in native [`TreeEnsemble`] JSON root objects (`v3`).
pub const TREE_ENSEMBLE_JSON_FORMAT: &str = "arborsum.tree_ensemble.v3";

/// Format version emitted in native [`TreeEnsemble`] JSON root objects (`3`; `v1` and `v2`
/// payloads remain backward-compatible on decode).
pub const TREE_ENSEMBLE_JSON_VERSION: u32 = 3;

const TREE_ENSEMBLE_JSON_FORMAT_V1: &str = "arborsum.tree_ensemble.v1";
const TREE_ENSEMBLE_JSON_FORMAT_V2: &str = "arborsum.tree_ensemble.v2";
const TREE_ENSEMBLE_JSON_VERSION_V1: u32 = 1;
const TREE_ENSEMBLE_JSON_VERSION_V2: u32 = 2;

/// Parsed RFC-8259 JSON number preserving exact `i64` integers separately from IEEE-754 `f64`.
#[derive(Clone, Debug, PartialEq)]
pub enum JsonNumber {
    /// Exact signed 64-bit integer when token has no `.`, `e`, or `E` and fits in `i64`.
    Int(i64),
    /// Exact IEEE-754 finite `f64` parsed via `str::parse::<f64>()`.
    Float(f64),
}

impl JsonNumber {
    /// Returns this number as an `f64`.
    #[inline]
    pub const fn as_f64(&self) -> f64 {
        match *self {
            Self::Int(v) => v as f64,
            Self::Float(v) => v,
        }
    }

    /// Returns `Some(i64)` iff this token was parsed as an exact integer fitting in `i64`.
    #[inline]
    pub const fn as_i64(&self) -> Option<i64> {
        match *self {
            Self::Int(v) => Some(v),
            Self::Float(_) => None,
        }
    }

    /// Returns `Some(u64)` iff this token is a non-negative exact integer fitting in `u64`.
    #[inline]
    pub fn as_u64(&self) -> Option<u64> {
        self.as_i64().and_then(|v| u64::try_from(v).ok())
    }

    /// Returns `Some(usize)` iff this token is a non-negative exact integer fitting in `usize`.
    #[inline]
    pub fn as_usize(&self) -> Option<usize> {
        self.as_i64().and_then(|v| usize::try_from(v).ok())
    }

    /// Returns `Some(u32)` iff this token is a non-negative exact integer fitting in `u32`.
    #[inline]
    pub fn as_u32(&self) -> Option<u32> {
        self.as_i64().and_then(|v| u32::try_from(v).ok())
    }

    /// Returns `Some(u16)` iff this token is a non-negative exact integer fitting in `u16`.
    #[inline]
    pub fn as_u16(&self) -> Option<u16> {
        self.as_i64().and_then(|v| u16::try_from(v).ok())
    }

    /// Returns `Some(u8)` iff this token is a non-negative exact integer fitting in `u8`.
    #[inline]
    pub fn as_u8(&self) -> Option<u8> {
        self.as_i64().and_then(|v| u8::try_from(v).ok())
    }

    /// Returns `Some(i32)` iff this token is an exact integer fitting in `i32`.
    #[inline]
    pub fn as_i32(&self) -> Option<i32> {
        self.as_i64().and_then(|v| i32::try_from(v).ok())
    }
}

/// Deterministic zero-dependency RFC-8259 JSON AST.
#[derive(Clone, Debug, PartialEq)]
pub enum JsonValue {
    /// JSON `null`.
    Null,
    /// JSON `true` or `false`.
    Bool(bool),
    /// JSON number (`Int(i64)` or finite `Float(f64)`).
    Number(JsonNumber),
    /// Decoded UTF-8 JSON string.
    Str(String),
    /// Ordered JSON array.
    Array(Vec<JsonValue>),
    /// Deterministic insertion-ordered JSON object entries.
    Object(Vec<(String, JsonValue)>),
}

impl JsonValue {
    /// Returns `true` iff this value is `JsonValue::Null`.
    #[inline]
    pub const fn is_null(&self) -> bool {
        matches!(self, Self::Null)
    }

    /// Returns `Some(bool)` iff this value is `JsonValue::Bool`.
    #[inline]
    pub const fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(b) => Some(b),
            _ => None,
        }
    }

    /// Returns `Some(&JsonNumber)` iff this value is `JsonValue::Number`.
    #[inline]
    pub const fn as_number(&self) -> Option<&JsonNumber> {
        match self {
            Self::Number(n) => Some(n),
            _ => None,
        }
    }

    /// Returns `Some(f64)` iff this value is `JsonValue::Number`.
    #[inline]
    pub const fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Number(n) => Some(n.as_f64()),
            _ => None,
        }
    }

    /// Returns `Some(i64)` iff this value is an exact integer `JsonValue::Number`.
    #[inline]
    pub const fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Number(n) => n.as_i64(),
            _ => None,
        }
    }

    /// Returns `Some(u64)` iff this value is a non-negative exact integer `JsonValue::Number`.
    #[inline]
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Number(n) => n.as_u64(),
            _ => None,
        }
    }

    /// Returns `Some(&str)` iff this value is `JsonValue::Str`.
    #[inline]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    /// Returns `Some(&[JsonValue])` iff this value is `JsonValue::Array`.
    #[inline]
    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            Self::Array(arr) => Some(arr.as_slice()),
            _ => None,
        }
    }

    /// Returns `Some(&[(String, JsonValue)])` iff this value is `JsonValue::Object`.
    #[inline]
    pub fn as_object(&self) -> Option<&[(String, JsonValue)]> {
        match self {
            Self::Object(obj) => Some(obj.as_slice()),
            _ => None,
        }
    }

    /// Looks up `key` in a `JsonValue::Object` (last entry wins if duplicate keys exist).
    #[inline]
    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        let entries = self.as_object()?;
        entries.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v)
    }
}

struct JsonParser<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    const CTX: &'static str = "io::json::parse_json";

    #[inline]
    const fn new(src: &'a str) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
        }
    }

    #[inline]
    fn err(&self, reason: impl Into<String>) -> ArborError {
        ArborError::InvalidData {
            context: Self::CTX,
            reason: format!("at byte {}: {}", self.pos, reason.into()),
        }
    }

    #[inline]
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    #[inline]
    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            if matches!(b, b' ' | b'\t' | b'\n' | b'\r') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonValue> {
        self.skip_ws();
        let Some(b) = self.peek() else {
            return Err(self.err("unexpected end of JSON input"));
        };
        match b {
            b'n' => self.parse_literal(b"null", JsonValue::Null),
            b't' => self.parse_literal(b"true", JsonValue::Bool(true)),
            b'f' => self.parse_literal(b"false", JsonValue::Bool(false)),
            b'"' => self.parse_string().map(JsonValue::Str),
            b'[' => self.parse_array(depth),
            b'{' => self.parse_object(depth),
            b'-' | b'0'..=b'9' => self.parse_number().map(JsonValue::Number),
            other => Err(self.err(format!("unexpected byte 0x{other:02x}"))),
        }
    }

    fn parse_literal(&mut self, expected: &[u8], value: JsonValue) -> Result<JsonValue> {
        let end = self.pos.saturating_add(expected.len());
        if end > self.bytes.len() || &self.bytes[self.pos..end] != expected {
            return Err(self.err("invalid JSON literal"));
        }
        self.pos = end;
        Ok(value)
    }

    fn parse_array(&mut self, depth: usize) -> Result<JsonValue> {
        if depth >= MAX_JSON_DEPTH {
            return Err(self.err(format!(
                "JSON nesting depth exceeds maximum ({MAX_JSON_DEPTH})"
            )));
        }
        self.pos += 1; // consume '['
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value(depth + 1)?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(items));
                }
                Some(other) => {
                    return Err(self.err(format!(
                        "expected ',' or ']' in array, got byte 0x{other:02x}"
                    )));
                }
                None => return Err(self.err("unterminated JSON array")),
            }
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<JsonValue> {
        if depth >= MAX_JSON_DEPTH {
            return Err(self.err(format!(
                "JSON nesting depth exceeds maximum ({MAX_JSON_DEPTH})"
            )));
        }
        self.pos += 1; // consume '{'
        self.skip_ws();
        let mut entries = Vec::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(entries));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(self.err("expected string key in JSON object"));
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(self.err("expected ':' after JSON object key"));
            }
            self.pos += 1;
            let val = self.parse_value(depth + 1)?;
            entries.push((key, val));
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Object(entries));
                }
                Some(other) => {
                    return Err(self.err(format!(
                        "expected ',' or '}}' in object, got byte 0x{other:02x}"
                    )));
                }
                None => return Err(self.err("unterminated JSON object")),
            }
        }
    }

    fn parse_string(&mut self) -> Result<String> {
        self.pos += 1; // consume opening '"'
        let mut out = String::new();
        let mut chunk_start = self.pos;

        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            match b {
                b'"' => {
                    out.push_str(&self.src[chunk_start..self.pos]);
                    self.pos += 1;
                    return Ok(out);
                }
                b'\\' => {
                    out.push_str(&self.src[chunk_start..self.pos]);
                    self.pos += 1;
                    let Some(esc) = self.peek() else {
                        return Err(self.err("unterminated escape sequence in JSON string"));
                    };
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let code_unit = self.parse_hex4()?;
                            if (0xD800..=0xDBFF).contains(&code_unit) {
                                // High surrogate: must be immediately followed by `\uXXXX` low surrogate.
                                if self.pos + 2 > self.bytes.len()
                                    || self.bytes[self.pos] != b'\\'
                                    || self.bytes[self.pos + 1] != b'u'
                                {
                                    return Err(
                                        self.err("unpaired UTF-16 high surrogate in JSON string")
                                    );
                                }
                                self.pos += 2;
                                let low_unit = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&low_unit) {
                                    return Err(self.err(format!(
                                        "invalid UTF-16 low surrogate 0x{low_unit:04x} after high surrogate"
                                    )));
                                }
                                let cp = 0x10000_u32
                                    + ((u32::from(code_unit) - 0xD800) << 10)
                                    + (u32::from(low_unit) - 0xDC00);
                                let ch = char::from_u32(cp).ok_or_else(|| {
                                    self.err(format!("invalid Unicode scalar value 0x{cp:x}"))
                                })?;
                                out.push(ch);
                            } else if (0xDC00..=0xDFFF).contains(&code_unit) {
                                return Err(
                                    self.err("unpaired UTF-16 low surrogate in JSON string")
                                );
                            } else {
                                let ch = char::from_u32(u32::from(code_unit)).ok_or_else(|| {
                                    self.err(format!(
                                        "invalid Unicode scalar value 0x{code_unit:04x}"
                                    ))
                                })?;
                                out.push(ch);
                            }
                        }
                        other => {
                            return Err(self.err(format!("invalid escape character 0x{other:02x}")));
                        }
                    }
                    chunk_start = self.pos;
                }
                0x00..=0x1F => {
                    return Err(self.err(format!(
                        "unescaped control character 0x{b:02x} in JSON string"
                    )));
                }
                _ => {
                    self.pos += 1;
                }
            }
        }
        Err(self.err("unterminated JSON string"))
    }

    fn parse_hex4(&mut self) -> Result<u16> {
        if self.pos + 4 > self.bytes.len() {
            return Err(self.err("truncated \\uXXXX escape in JSON string"));
        }
        let mut val = 0u16;
        for _ in 0..4 {
            let b = self.bytes[self.pos];
            let digit = match b {
                b'0'..=b'9' => u16::from(b - b'0'),
                b'a'..=b'f' => u16::from(b - b'a' + 10),
                b'A'..=b'F' => u16::from(b - b'A' + 10),
                _ => {
                    return Err(self.err(format!("invalid hex digit 0x{b:02x} in \\uXXXX escape")));
                }
            };
            val = (val << 4) | digit;
            self.pos += 1;
        }
        Ok(val)
    }

    fn parse_number(&mut self) -> Result<JsonNumber> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }

        // Integer part: `0` or `[1-9][0-9]*`.
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
                if matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err(self.err("leading zeros are forbidden in RFC-8259 numbers"));
                }
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(self.err("expected digit in JSON number")),
        }

        // Optional fraction part: `. [0-9]+`.
        let mut has_frac_or_exp = false;
        if self.peek() == Some(b'.') {
            has_frac_or_exp = true;
            self.pos += 1;
            let frac_start = self.pos;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos == frac_start {
                return Err(self.err("expected digit after decimal point in JSON number"));
            }
        }

        // Optional exponent part: `(e|E) [+|-]? [0-9]+`.
        if matches!(self.peek(), Some(b'e' | b'E')) {
            has_frac_or_exp = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            let exp_start = self.pos;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos == exp_start {
                return Err(self.err("expected digit in JSON number exponent"));
            }
        }

        let token = &self.src[start..self.pos];
        if !has_frac_or_exp && let Ok(i) = token.parse::<i64>() {
            return Ok(JsonNumber::Int(i));
        }

        let f = token
            .parse::<f64>()
            .map_err(|_| self.err(format!("failed to parse JSON float '{token}'")))?;
        if !f.is_finite() {
            return Err(self.err(format!("JSON float overflowed finite f64 range: '{token}'")));
        }
        Ok(JsonNumber::Float(f))
    }
}

/// Parses a strict RFC-8259 JSON document into a [`JsonValue`].
///
/// Rejects trailing tokens, trailing commas, non-standard numbers (`NaN`, `Infinity`, `+1`,
/// `01`, `1.`, `.5`), lone UTF-16 surrogates, raw control characters, and nesting deeper than
/// [`MAX_JSON_DEPTH`] (`64`).
pub fn parse_json(input: &str) -> Result<JsonValue> {
    let mut parser = JsonParser::new(input);
    let value = parser.parse_value(0)?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(parser.err("unexpected trailing content after JSON root value"));
    }
    Ok(value)
}

/// Appends an RFC-8259 escaped JSON string literal (including surrounding quotes) to `out`.
pub fn write_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{0008}' => out.push_str("\\b"),
            '\u{000C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Appends a finite IEEE-754 `f64` to `out` in compact, RFC-8259 valid, `0`-ULP round-trip
/// decimal notation, preserving `-0.0` as `"-0.0"`.
///
/// Rejects `NaN` and `±inf` with [`ArborError::InvalidFloat`].
pub fn write_json_f64(out: &mut String, val: f64, context: &'static str) -> Result<()> {
    if !val.is_finite() {
        return Err(ArborError::InvalidFloat {
            context,
            index: 0,
            value: val,
        });
    }
    if val == 0.0 {
        if val.is_sign_negative() {
            out.push_str("-0.0");
        } else {
            out.push('0');
        }
        return Ok(());
    }
    let abs = val.abs();
    if !(1e-4..1e16).contains(&abs) {
        let _ = write!(out, "{val:e}");
    } else {
        let _ = write!(out, "{val}");
    }
    Ok(())
}

/// Appends a finite IEEE-754 `f32` to `out` in compact, RFC-8259 valid, `0`-ULP `f32`
/// round-trip decimal notation.
///
/// Rejects `NaN` and `±inf` with [`ArborError::InvalidFloat`].
pub fn write_json_f32(out: &mut String, val: f32, context: &'static str) -> Result<()> {
    if !val.is_finite() {
        return Err(ArborError::InvalidFloat {
            context,
            index: 0,
            value: f64::from(val),
        });
    }
    if val == 0.0 {
        if val.is_sign_negative() {
            out.push_str("-0.0");
        } else {
            out.push('0');
        }
        return Ok(());
    }
    let abs = val.abs();
    if !(1e-4_f32..1e7_f32).contains(&abs) {
        let _ = write!(out, "{val:e}");
    } else {
        let _ = write!(out, "{val}");
    }
    Ok(())
}

/// Serializes a [`JsonValue`] into a compact deterministic RFC-8259 JSON string.
pub fn write_json(value: &JsonValue) -> Result<String> {
    let mut out = String::new();
    write_json_to(&mut out, value)?;
    Ok(out)
}

/// Appends a serialized [`JsonValue`] in compact deterministic RFC-8259 JSON format to `out`.
pub fn write_json_to(out: &mut String, value: &JsonValue) -> Result<()> {
    write_json_depth(out, value, 0)
}

fn write_json_depth(out: &mut String, value: &JsonValue, depth: usize) -> Result<()> {
    match value {
        JsonValue::Null => out.push_str("null"),
        JsonValue::Bool(true) => out.push_str("true"),
        JsonValue::Bool(false) => out.push_str("false"),
        JsonValue::Number(JsonNumber::Int(i)) => {
            let _ = write!(out, "{i}");
        }
        JsonValue::Number(JsonNumber::Float(f)) => {
            write_json_f64(out, *f, "io::json::write_json")?;
        }
        JsonValue::Str(s) => write_json_str(out, s),
        JsonValue::Array(items) => {
            if depth >= MAX_JSON_DEPTH {
                return Err(ArborError::InvalidData {
                    context: "io::json::write_json",
                    reason: format!("JSON nesting depth exceeds maximum ({MAX_JSON_DEPTH})"),
                });
            }
            out.push('[');
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                write_json_depth(out, item, depth + 1)?;
            }
            out.push(']');
        }
        JsonValue::Object(entries) => {
            if depth >= MAX_JSON_DEPTH {
                return Err(ArborError::InvalidData {
                    context: "io::json::write_json",
                    reason: format!("JSON nesting depth exceeds maximum ({MAX_JSON_DEPTH})"),
                });
            }
            out.push('{');
            for (idx, (k, v)) in entries.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                write_json_str(out, k);
                out.push(':');
                write_json_depth(out, v, depth + 1)?;
            }
            out.push('}');
        }
    }
    Ok(())
}

#[inline]
const fn post_transform_to_str(pt: PostTransform) -> &'static str {
    match pt {
        PostTransform::Identity => "identity",
        PostTransform::Sigmoid => "sigmoid",
        PostTransform::Exp => "exp",
        PostTransform::Softmax => "softmax",
    }
}

#[inline]
fn post_transform_from_str(s: &str, context: &'static str) -> Result<PostTransform> {
    match s {
        "identity" => Ok(PostTransform::Identity),
        "sigmoid" => Ok(PostTransform::Sigmoid),
        "exp" => Ok(PostTransform::Exp),
        "softmax" => Ok(PostTransform::Softmax),
        other => Err(ArborError::InvalidData {
            context,
            reason: format!("unknown post_transform '{other}'"),
        }),
    }
}

/// Appends the native `"arborsum.tree_ensemble.v3"` JSON representation of `ensemble` to `out`.
///
/// Supports scalar and vector-leaf [`FlatTree`] and [`ObliviousTree`] ensembles (`0`-ULP
/// bit-exact IEEE-754 round-trip). Exposed for reuse by higher-level model serializers (such as
/// `GbdtModel` JSON).
pub fn write_tree_ensemble_json(out: &mut String, ensemble: &TreeEnsemble) -> Result<()> {
    const CTX: &str = "TreeEnsemble::to_json_string";
    let tree_type = if ensemble.is_oblivious() {
        "oblivious"
    } else {
        "flat"
    };
    out.push_str("{\"format\":");
    write_json_str(out, TREE_ENSEMBLE_JSON_FORMAT);
    let _ = write!(
        out,
        ",\"version\":{TREE_ENSEMBLE_JSON_VERSION},\"tree_type\":"
    );
    write_json_str(out, tree_type);
    let _ = write!(
        out,
        ",\"n_features\":{},\"num_outputs\":{},\"leaf_vector_dim\":{},\"post_transform\":",
        ensemble.n_features(),
        ensemble.num_outputs(),
        ensemble.leaf_vector_dim()
    );
    write_json_str(out, post_transform_to_str(ensemble.post_transform()));
    out.push_str(",\"base_scores\":[");
    for (idx, &score) in ensemble.base_scores().iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        write_json_f64(out, score, CTX)?;
    }
    out.push_str("],\"trees\":[");
    match ensemble.tree_storage() {
        EnsembleTrees::Flat(trees) => {
            for (t_idx, tree) in trees.iter().enumerate() {
                if t_idx > 0 {
                    out.push(',');
                }
                out.push_str("{\"nodes\":[");
                for (n_idx, node) in tree.nodes().iter().enumerate() {
                    if n_idx > 0 {
                        out.push(',');
                    }
                    out.push_str("{\"threshold\":");
                    if node.threshold_or_value == f64::INFINITY {
                        out.push_str("null,\"threshold_pos_inf\":true");
                    } else {
                        write_json_f64(out, node.threshold_or_value, CTX)?;
                    }
                    let _ = write!(
                        out,
                        ",\"left_child\":{},\"right_child_or_leaf_id\":{},\"feature\":{},\"cat_bitset_offset\":{},\"cat_bitset_words\":{},\"flags\":{},\"depth\":{},\"reserved\":{}}}",
                        node.left_child,
                        node.right_child_or_leaf_id,
                        node.feature,
                        node.cat_bitset_offset,
                        node.cat_bitset_words,
                        node.flags,
                        node.depth,
                        node.reserved
                    );
                }
                out.push_str("],\"leaf_values\":");
                if let Some(leaf_vals) = tree.leaf_values() {
                    out.push('[');
                    for (v_idx, &val) in leaf_vals.iter().enumerate() {
                        if v_idx > 0 {
                            out.push(',');
                        }
                        write_json_f64(out, val, CTX)?;
                    }
                    out.push(']');
                } else {
                    out.push_str("null");
                }
                out.push_str(",\"stats\":");
                if let Some(stats) = tree.stats() {
                    out.push('[');
                    for (s_idx, stat) in stats.iter().enumerate() {
                        if s_idx > 0 {
                            out.push(',');
                        }
                        out.push_str("{\"sum_hess\":");
                        write_json_f64(out, stat.sum_hess, CTX)?;
                        out.push_str(",\"base_value\":");
                        write_json_f64(out, stat.base_value, CTX)?;
                        out.push_str(",\"split_gain\":");
                        write_json_f64(out, stat.split_gain, CTX)?;
                        let _ = write!(
                            out,
                            ",\"sample_count\":{},\"parent\":{}}}",
                            stat.sample_count, stat.parent
                        );
                    }
                    out.push(']');
                } else {
                    out.push_str("null");
                }
                out.push_str(",\"cat_bitsets\":[");
                for (w_idx, &word) in tree.cat_bitsets().iter().enumerate() {
                    if w_idx > 0 {
                        out.push(',');
                    }
                    let _ = write!(out, "\"{word:016x}\"");
                }
                out.push_str("]}");
            }
        }
        EnsembleTrees::Oblivious(trees) => {
            for (t_idx, tree) in trees.iter().enumerate() {
                if t_idx > 0 {
                    out.push(',');
                }
                out.push_str("{\"splits\":[");
                for (s_idx, split) in tree.splits().iter().enumerate() {
                    if s_idx > 0 {
                        out.push(',');
                    }
                    out.push_str("{\"threshold\":");
                    if split.threshold == f64::INFINITY {
                        out.push_str("null,\"threshold_pos_inf\":true");
                    } else {
                        write_json_f64(out, split.threshold, CTX)?;
                    }
                    let _ = write!(
                        out,
                        ",\"feature\":{},\"cat_bitset_offset\":{},\"cat_bitset_words\":{},\"flags\":{}}}",
                        split.feature, split.cat_bitset_offset, split.cat_bitset_words, split.flags
                    );
                }
                out.push_str("],\"leaf_values\":[");
                for (v_idx, &val) in tree.leaf_values().iter().enumerate() {
                    if v_idx > 0 {
                        out.push(',');
                    }
                    write_json_f64(out, val, CTX)?;
                }
                out.push_str("],\"cat_bitsets\":[");
                for (w_idx, &word) in tree.cat_bitsets().iter().enumerate() {
                    if w_idx > 0 {
                        out.push(',');
                    }
                    let _ = write!(out, "\"{word:016x}\"");
                }
                out.push_str("],\"leaf_stats\":");
                if let Some(stats) = tree.leaf_stats() {
                    out.push('[');
                    for (s_idx, stat) in stats.iter().enumerate() {
                        if s_idx > 0 {
                            out.push(',');
                        }
                        out.push_str("{\"sum_hess\":");
                        write_json_f64(out, stat.sum_hess, CTX)?;
                        let _ = write!(out, ",\"sample_count\":{}}}", stat.sample_count);
                    }
                    out.push(']');
                } else {
                    out.push_str("null");
                }
                out.push_str(",\"level_split_gains\":");
                if let Some(gains) = tree.level_split_gains() {
                    out.push('[');
                    for (g_idx, &gain) in gains.iter().enumerate() {
                        if g_idx > 0 {
                            out.push(',');
                        }
                        write_json_f64(out, gain, CTX)?;
                    }
                    out.push(']');
                } else {
                    out.push_str("null");
                }
                out.push('}');
            }
        }
    }
    out.push_str("]}");
    Ok(())
}

fn req_field<'a>(obj: &'a JsonValue, key: &str, ctx: &'static str) -> Result<&'a JsonValue> {
    obj.get(key).ok_or_else(|| ArborError::InvalidData {
        context: ctx,
        reason: format!("missing required field '{key}'"),
    })
}

fn req_u32(obj: &JsonValue, key: &str, ctx: &'static str) -> Result<u32> {
    req_field(obj, key, ctx)?
        .as_number()
        .and_then(JsonNumber::as_u32)
        .ok_or_else(|| ArborError::InvalidData {
            context: ctx,
            reason: format!("field '{key}' must be a valid u32 integer"),
        })
}

fn req_u16(obj: &JsonValue, key: &str, ctx: &'static str) -> Result<u16> {
    req_field(obj, key, ctx)?
        .as_number()
        .and_then(JsonNumber::as_u16)
        .ok_or_else(|| ArborError::InvalidData {
            context: ctx,
            reason: format!("field '{key}' must be a valid u16 integer"),
        })
}

fn req_u8(obj: &JsonValue, key: &str, ctx: &'static str) -> Result<u8> {
    req_field(obj, key, ctx)?
        .as_number()
        .and_then(JsonNumber::as_u8)
        .ok_or_else(|| ArborError::InvalidData {
            context: ctx,
            reason: format!("field '{key}' must be a valid u8 integer"),
        })
}

fn req_f64(obj: &JsonValue, key: &str, ctx: &'static str) -> Result<f64> {
    req_field(obj, key, ctx)?
        .as_f64()
        .ok_or_else(|| ArborError::InvalidData {
            context: ctx,
            reason: format!("field '{key}' must be a finite JSON number"),
        })
}

fn parse_hex_u64(val: &JsonValue, ctx: &'static str) -> Result<u64> {
    let s = val.as_str().ok_or_else(|| ArborError::InvalidData {
        context: ctx,
        reason: "cat_bitsets entry must be a 16-character hex string".to_string(),
    })?;
    if s.len() != 16 || !s.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(ArborError::InvalidData {
            context: ctx,
            reason: format!("cat_bitsets entry '{s}' must be exactly 16 ASCII hex digits"),
        });
    }
    u64::from_str_radix(s, 16).map_err(|_| ArborError::InvalidData {
        context: ctx,
        reason: format!("invalid 64-bit hex word '{s}'"),
    })
}

fn parse_threshold_or_pos_inf(obj: &JsonValue, label: &str, ctx: &'static str) -> Result<f64> {
    let pos_inf = match obj.get("threshold_pos_inf") {
        None => false,
        Some(v) => v.as_bool().ok_or_else(|| ArborError::InvalidData {
            context: ctx,
            reason: format!("{label}.threshold_pos_inf must be a boolean"),
        })?,
    };
    let thresh_val = req_field(obj, "threshold", ctx)?;
    if pos_inf {
        if !thresh_val.is_null() {
            return Err(ArborError::InvalidData {
                context: ctx,
                reason: format!("{label} sets threshold_pos_inf=true so threshold must be null"),
            });
        }
        Ok(f64::INFINITY)
    } else {
        thresh_val.as_f64().ok_or_else(|| ArborError::InvalidData {
            context: ctx,
            reason: format!("{label}.threshold must be a finite number"),
        })
    }
}

fn parse_f64_vec(arr: &[JsonValue], label: &str, ctx: &'static str) -> Result<Vec<f64>> {
    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let v = item.as_f64().ok_or_else(|| ArborError::InvalidData {
            context: ctx,
            reason: format!("{label}[{idx}] must be a finite number"),
        })?;
        out.push(v);
    }
    Ok(out)
}

fn decode_flat_trees_json(
    trees_arr: &[JsonValue],
    n_features: usize,
    leaf_vector_dim: u32,
    ctx: &'static str,
) -> Result<Vec<FlatTree>> {
    let mut trees = Vec::with_capacity(trees_arr.len());
    for (t_idx, tree_val) in trees_arr.iter().enumerate() {
        if tree_val.as_object().is_none() {
            return Err(ArborError::InvalidData {
                context: ctx,
                reason: format!("trees[{t_idx}] must be an object"),
            });
        }
        let nodes_arr = req_field(tree_val, "nodes", ctx)?
            .as_array()
            .ok_or_else(|| ArborError::InvalidData {
                context: ctx,
                reason: format!("trees[{t_idx}].nodes must be an array"),
            })?;
        let mut nodes = Vec::with_capacity(nodes_arr.len());
        for (n_idx, node_val) in nodes_arr.iter().enumerate() {
            if node_val.as_object().is_none() {
                return Err(ArborError::InvalidData {
                    context: ctx,
                    reason: format!("trees[{t_idx}].nodes[{n_idx}] must be an object"),
                });
            }
            let threshold_or_value = parse_threshold_or_pos_inf(
                node_val,
                &format!("trees[{t_idx}].nodes[{n_idx}]"),
                ctx,
            )?;
            let left_child = req_u32(node_val, "left_child", ctx)?;
            let right_child_or_leaf_id = req_u32(node_val, "right_child_or_leaf_id", ctx)?;
            let feature = req_u32(node_val, "feature", ctx)?;
            let cat_bitset_offset = req_u32(node_val, "cat_bitset_offset", ctx)?;
            let cat_bitset_words = req_u16(node_val, "cat_bitset_words", ctx)?;
            let flags = req_u8(node_val, "flags", ctx)?;
            let depth = req_u8(node_val, "depth", ctx)?;
            let reserved = match node_val.get("reserved") {
                None => 0,
                Some(v) => v.as_number().and_then(JsonNumber::as_u32).ok_or_else(|| {
                    ArborError::InvalidData {
                        context: ctx,
                        reason: format!("trees[{t_idx}].nodes[{n_idx}].reserved must be a u32"),
                    }
                })?,
            };
            nodes.push(TreeNode {
                threshold_or_value,
                left_child,
                right_child_or_leaf_id,
                feature,
                cat_bitset_offset,
                cat_bitset_words,
                flags,
                depth,
                reserved,
            });
        }

        let leaf_values = if leaf_vector_dim == 1 {
            match tree_val.get("leaf_values") {
                None | Some(JsonValue::Null) => None,
                Some(_) => {
                    return Err(ArborError::InvalidData {
                        context: ctx,
                        reason: format!(
                            "trees[{t_idx}].leaf_values must be null or omitted when leaf_vector_dim == 1"
                        ),
                    });
                }
            }
        } else {
            let arr = req_field(tree_val, "leaf_values", ctx)?
                .as_array()
                .ok_or_else(|| ArborError::InvalidData {
                    context: ctx,
                    reason: format!(
                        "trees[{t_idx}].leaf_values must be an array when leaf_vector_dim == {leaf_vector_dim}"
                    ),
                })?;
            Some(parse_f64_vec(
                arr,
                &format!("trees[{t_idx}].leaf_values"),
                ctx,
            )?)
        };

        let stats = match tree_val.get("stats") {
            None | Some(JsonValue::Null) => None,
            Some(JsonValue::Array(stats_arr)) => {
                let mut v = Vec::with_capacity(stats_arr.len());
                for (s_idx, stat_val) in stats_arr.iter().enumerate() {
                    if stat_val.as_object().is_none() {
                        return Err(ArborError::InvalidData {
                            context: ctx,
                            reason: format!("trees[{t_idx}].stats[{s_idx}] must be an object"),
                        });
                    }
                    v.push(TreeNodeStat {
                        sum_hess: req_f64(stat_val, "sum_hess", ctx)?,
                        base_value: req_f64(stat_val, "base_value", ctx)?,
                        split_gain: req_f64(stat_val, "split_gain", ctx)?,
                        sample_count: req_u32(stat_val, "sample_count", ctx)?,
                        parent: req_u32(stat_val, "parent", ctx)?,
                    });
                }
                Some(v)
            }
            Some(_) => {
                return Err(ArborError::InvalidData {
                    context: ctx,
                    reason: format!("trees[{t_idx}].stats must be null or an array"),
                });
            }
        };

        let bitsets_arr = req_field(tree_val, "cat_bitsets", ctx)?
            .as_array()
            .ok_or_else(|| ArborError::InvalidData {
                context: ctx,
                reason: format!("trees[{t_idx}].cat_bitsets must be an array"),
            })?;
        let mut cat_bitsets = Vec::with_capacity(bitsets_arr.len());
        for word_val in bitsets_arr {
            cat_bitsets.push(parse_hex_u64(word_val, ctx)?);
        }

        trees.push(FlatTree::try_new_vector(
            n_features,
            &nodes,
            leaf_vector_dim,
            leaf_values.as_deref(),
            stats,
            cat_bitsets,
        )?);
    }
    Ok(trees)
}

fn decode_oblivious_trees_json(
    trees_arr: &[JsonValue],
    n_features: usize,
    leaf_vector_dim: u32,
    ctx: &'static str,
) -> Result<Vec<ObliviousTree>> {
    let leaf_dim_usize = usize::try_from(leaf_vector_dim).map_err(|_| ArborError::InvalidData {
        context: ctx,
        reason: format!("leaf_vector_dim ({leaf_vector_dim}) overflows usize"),
    })?;
    let mut trees = Vec::with_capacity(trees_arr.len());
    for (t_idx, tree_val) in trees_arr.iter().enumerate() {
        if tree_val.as_object().is_none() {
            return Err(ArborError::InvalidData {
                context: ctx,
                reason: format!("trees[{t_idx}] must be an object"),
            });
        }
        let splits_arr = req_field(tree_val, "splits", ctx)?
            .as_array()
            .ok_or_else(|| ArborError::InvalidData {
                context: ctx,
                reason: format!("trees[{t_idx}].splits must be an array"),
            })?;
        if splits_arr.len() > MAX_OBLIVIOUS_DEPTH {
            return Err(ArborError::InvalidData {
                context: ctx,
                reason: format!(
                    "trees[{t_idx}] oblivious depth ({}) exceeds MAX_OBLIVIOUS_DEPTH ({MAX_OBLIVIOUS_DEPTH})",
                    splits_arr.len()
                ),
            });
        }
        let depth = splits_arr.len();
        let num_leaves = 1usize << depth;
        let expected_leaf_vals =
            num_leaves
                .checked_mul(leaf_dim_usize)
                .ok_or_else(|| ArborError::InvalidData {
                    context: ctx,
                    reason: format!("trees[{t_idx}] leaf_values length overflow"),
                })?;

        let mut splits = Vec::with_capacity(depth);
        for (s_idx, split_val) in splits_arr.iter().enumerate() {
            if split_val.as_object().is_none() {
                return Err(ArborError::InvalidData {
                    context: ctx,
                    reason: format!("trees[{t_idx}].splits[{s_idx}] must be an object"),
                });
            }
            let threshold = parse_threshold_or_pos_inf(
                split_val,
                &format!("trees[{t_idx}].splits[{s_idx}]"),
                ctx,
            )?;
            let feature = req_u32(split_val, "feature", ctx)?;
            let cat_bitset_offset = req_u32(split_val, "cat_bitset_offset", ctx)?;
            let cat_bitset_words = req_u16(split_val, "cat_bitset_words", ctx)?;
            let flags = req_u8(split_val, "flags", ctx)?;
            let reserved = match split_val.get("reserved") {
                None => [0u8; 13],
                Some(v) => {
                    let arr = v.as_array().ok_or_else(|| ArborError::InvalidData {
                        context: ctx,
                        reason: format!(
                            "trees[{t_idx}].splits[{s_idx}].reserved must be an array of 13 bytes"
                        ),
                    })?;
                    if arr.len() != 13 {
                        return Err(ArborError::InvalidData {
                            context: ctx,
                            reason: format!(
                                "trees[{t_idx}].splits[{s_idx}].reserved must have length 13, got {}",
                                arr.len()
                            ),
                        });
                    }
                    let mut buf = [0u8; 13];
                    for (bi, bval) in arr.iter().enumerate() {
                        buf[bi] =
                            bval.as_number()
                                .and_then(JsonNumber::as_u8)
                                .ok_or_else(|| ArborError::InvalidData {
                                    context: ctx,
                                    reason: format!(
                                        "trees[{t_idx}].splits[{s_idx}].reserved[{bi}] must be a u8"
                                    ),
                                })?;
                    }
                    buf
                }
            };
            splits.push(ObliviousSplit {
                threshold,
                feature,
                cat_bitset_offset,
                cat_bitset_words,
                flags,
                reserved,
            });
        }

        let lv_arr = req_field(tree_val, "leaf_values", ctx)?
            .as_array()
            .ok_or_else(|| ArborError::InvalidData {
                context: ctx,
                reason: format!("trees[{t_idx}].leaf_values must be an array"),
            })?;
        if lv_arr.len() != expected_leaf_vals {
            return Err(ArborError::ShapeMismatch {
                context: "ObliviousTree::leaf_values",
                expected: expected_leaf_vals,
                actual: lv_arr.len(),
            });
        }
        let leaf_values = parse_f64_vec(lv_arr, &format!("trees[{t_idx}].leaf_values"), ctx)?;

        let bitsets_arr = req_field(tree_val, "cat_bitsets", ctx)?
            .as_array()
            .ok_or_else(|| ArborError::InvalidData {
                context: ctx,
                reason: format!("trees[{t_idx}].cat_bitsets must be an array"),
            })?;
        let mut cat_bitsets = Vec::with_capacity(bitsets_arr.len());
        for word_val in bitsets_arr {
            cat_bitsets.push(parse_hex_u64(word_val, ctx)?);
        }

        let leaf_stats = match tree_val.get("leaf_stats") {
            None | Some(JsonValue::Null) => None,
            Some(JsonValue::Array(stats_arr)) => {
                if stats_arr.len() != num_leaves {
                    return Err(ArborError::ShapeMismatch {
                        context: "ObliviousTree::leaf_stats",
                        expected: num_leaves,
                        actual: stats_arr.len(),
                    });
                }
                let mut v = Vec::with_capacity(stats_arr.len());
                for (s_idx, stat_val) in stats_arr.iter().enumerate() {
                    if stat_val.as_object().is_none() {
                        return Err(ArborError::InvalidData {
                            context: ctx,
                            reason: format!("trees[{t_idx}].leaf_stats[{s_idx}] must be an object"),
                        });
                    }
                    v.push(ObliviousLeafStat {
                        sum_hess: req_f64(stat_val, "sum_hess", ctx)?,
                        sample_count: req_u32(stat_val, "sample_count", ctx)?,
                    });
                }
                Some(v)
            }
            Some(_) => {
                return Err(ArborError::InvalidData {
                    context: ctx,
                    reason: format!("trees[{t_idx}].leaf_stats must be null or an array"),
                });
            }
        };

        let level_split_gains = match tree_val.get("level_split_gains") {
            None | Some(JsonValue::Null) => None,
            Some(JsonValue::Array(gains_arr)) => {
                if gains_arr.len() != depth {
                    return Err(ArborError::ShapeMismatch {
                        context: "ObliviousTree::level_split_gains",
                        expected: depth,
                        actual: gains_arr.len(),
                    });
                }
                Some(parse_f64_vec(
                    gains_arr,
                    &format!("trees[{t_idx}].level_split_gains"),
                    ctx,
                )?)
            }
            Some(_) => {
                return Err(ArborError::InvalidData {
                    context: ctx,
                    reason: format!("trees[{t_idx}].level_split_gains must be null or an array"),
                });
            }
        };

        trees.push(ObliviousTree::try_new(
            n_features,
            &splits,
            &leaf_values,
            leaf_vector_dim,
            cat_bitsets,
            leaf_stats,
            level_split_gains,
        )?);
    }
    Ok(trees)
}

/// Decodes and validates a [`TreeEnsemble`] from a parsed `"arborsum.tree_ensemble.v3"` (or
/// backward-compatible `"arborsum.tree_ensemble.v1"` / `"arborsum.tree_ensemble.v2"`)
/// [`JsonValue`] object.
///
/// Exposed for reuse by higher-level model deserializers (such as `GbdtModel` JSON).
pub fn tree_ensemble_from_json_value(root: &JsonValue) -> Result<TreeEnsemble> {
    const CTX: &str = "TreeEnsemble::from_json_str";

    if root.as_object().is_none() {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: "root JSON value must be an object".to_string(),
        });
    }

    let format =
        req_field(root, "format", CTX)?
            .as_str()
            .ok_or_else(|| ArborError::InvalidData {
                context: CTX,
                reason: "field 'format' must be a string".to_string(),
            })?;
    let version = req_u32(root, "version", CTX)?;

    let is_v3 = match (format, version) {
        (TREE_ENSEMBLE_JSON_FORMAT, TREE_ENSEMBLE_JSON_VERSION) => true,
        (TREE_ENSEMBLE_JSON_FORMAT_V1, TREE_ENSEMBLE_JSON_VERSION_V1)
        | (TREE_ENSEMBLE_JSON_FORMAT_V2, TREE_ENSEMBLE_JSON_VERSION_V2) => false,
        _ => {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "unsupported format/version pair ('{format}', {version}); expected ('{TREE_ENSEMBLE_JSON_FORMAT}', {TREE_ENSEMBLE_JSON_VERSION}) or legacy v1/v2"
                ),
            });
        }
    };

    let n_features = req_u32(root, "n_features", CTX)? as usize;
    let num_outputs = req_u32(root, "num_outputs", CTX)? as usize;
    let pt_str = req_field(root, "post_transform", CTX)?
        .as_str()
        .ok_or_else(|| ArborError::InvalidData {
            context: CTX,
            reason: "field 'post_transform' must be a string".to_string(),
        })?;
    let post_transform = post_transform_from_str(pt_str, CTX)?;

    let (is_oblivious, leaf_vector_dim) = if is_v3 {
        let tt_str =
            req_field(root, "tree_type", CTX)?
                .as_str()
                .ok_or_else(|| ArborError::InvalidData {
                    context: CTX,
                    reason: "field 'tree_type' must be a string".to_string(),
                })?;
        let is_obliv = match tt_str {
            "flat" => false,
            "oblivious" => true,
            other => {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!("unknown tree_type '{other}', expected 'flat' or 'oblivious'"),
                });
            }
        };
        let dim = req_u32(root, "leaf_vector_dim", CTX)?;
        if dim == 0 || (dim as usize != 1 && dim as usize != num_outputs) {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!("leaf_vector_dim ({dim}) must be 1 or num_outputs ({num_outputs})"),
            });
        }
        (is_obliv, dim)
    } else {
        if let Some(tt_val) = root.get("tree_type") {
            let tt = tt_val.as_str().ok_or_else(|| ArborError::InvalidData {
                context: CTX,
                reason: "field 'tree_type' must be a string".to_string(),
            })?;
            if tt != "flat" {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!("legacy JSON v{version} does not support tree_type '{tt}'"),
                });
            }
        }
        if let Some(dim_val) = root.get("leaf_vector_dim") {
            let dim = dim_val
                .as_number()
                .and_then(JsonNumber::as_u32)
                .ok_or_else(|| ArborError::InvalidData {
                    context: CTX,
                    reason: "field 'leaf_vector_dim' must be a valid u32 integer".to_string(),
                })?;
            if dim != 1 {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "legacy JSON v{version} does not support leaf_vector_dim={dim}"
                    ),
                });
            }
        }
        (false, 1u32)
    };

    let base_scores_arr = req_field(root, "base_scores", CTX)?
        .as_array()
        .ok_or_else(|| ArborError::InvalidData {
            context: CTX,
            reason: "field 'base_scores' must be an array".to_string(),
        })?;
    if base_scores_arr.len() != num_outputs {
        return Err(ArborError::ShapeMismatch {
            context: "TreeEnsemble::base_scores",
            expected: num_outputs,
            actual: base_scores_arr.len(),
        });
    }
    let base_scores = parse_f64_vec(base_scores_arr, "base_scores", CTX)?;

    let trees_arr =
        req_field(root, "trees", CTX)?
            .as_array()
            .ok_or_else(|| ArborError::InvalidData {
                context: CTX,
                reason: "field 'trees' must be an array".to_string(),
            })?;

    if is_oblivious {
        let trees = decode_oblivious_trees_json(trees_arr, n_features, leaf_vector_dim, CTX)?;
        TreeEnsemble::from_oblivious(
            n_features,
            base_scores,
            post_transform,
            leaf_vector_dim,
            trees,
        )
    } else {
        let trees = decode_flat_trees_json(trees_arr, n_features, leaf_vector_dim, CTX)?;
        TreeEnsemble::try_new_with_leaf_dim(
            n_features,
            base_scores,
            post_transform,
            leaf_vector_dim,
            trees,
        )
    }
}

impl TreeEnsemble {
    /// Serializes this [`TreeEnsemble`] to a strict RFC-8259 JSON string
    /// (`"arborsum.tree_ensemble.v3"`, `0`-ULP `f64` round-trip).
    pub fn to_json_string(&self) -> Result<String> {
        let mut out = String::new();
        write_tree_ensemble_json(&mut out, self)?;
        Ok(out)
    }

    /// Parses and validates a [`TreeEnsemble`] from a strict RFC-8259 JSON string
    /// (`"arborsum.tree_ensemble.v3"`, with `0`-ULP backward-compatible decode of `v1`/`v2`).
    pub fn from_json_str(json: &str) -> Result<Self> {
        let root = parse_json(json)?;
        tree_ensemble_from_json_value(&root)
    }
}
