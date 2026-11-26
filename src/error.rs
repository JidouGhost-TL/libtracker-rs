// SPDX-License-Identifier: MIT OR Apache-2.0

//! Error and result types for `libtracker`.

use core::fmt;

/// Crate-wide result type alias for `libtracker`.
pub type Result<T> = core::result::Result<T, Error>;

/// Errors returned by `libtracker` parsing and playback APIs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Error {
    /// Input buffer was shorter than required for a header, table, pattern, or sample payload.
    UnexpectedEof(&'static str),
    /// Input did not match a recognized XM, S3M, or MOD module signature.
    InvalidMagic,
    /// A module header field violated a structural invariant.
    InvalidHeader(&'static str),
    /// A pattern header or packed pattern stream was malformed.
    InvalidPattern(&'static str),
    /// An instrument header or envelope table was malformed.
    InvalidInstrument(&'static str),
    /// A sample header or sample payload extent was malformed.
    InvalidSample(&'static str),
    /// An offset, index, or length overflowed or exceeded input bounds.
    OutOfRange(&'static str),
    /// An invalid configuration or argument was supplied.
    InvalidArgument(&'static str),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnexpectedEof(ctx) => write!(f, "unexpected end of data: {ctx}"),
            Self::InvalidMagic => write!(f, "unrecognized tracker module signature"),
            Self::InvalidHeader(msg) => write!(f, "invalid header: {msg}"),
            Self::InvalidPattern(msg) => write!(f, "invalid pattern: {msg}"),
            Self::InvalidInstrument(msg) => write!(f, "invalid instrument: {msg}"),
            Self::InvalidSample(msg) => write!(f, "invalid sample: {msg}"),
            Self::OutOfRange(msg) => write!(f, "out of range: {msg}"),
            Self::InvalidArgument(msg) => write!(f, "invalid argument: {msg}"),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for Error {}
