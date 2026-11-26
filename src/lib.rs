// SPDX-License-Identifier: MIT OR Apache-2.0

#![cfg_attr(feature = "alloc", doc = include_str!("../README.md"))]
#![cfg_attr(
    not(feature = "alloc"),
    doc = "Hardware-neutral pure-Rust tracker module parser and playback engine for XM, S3M, and MOD.\n\n\
           Built without the `alloc` feature: exposes zero-allocation format detection (`detect`, `detect_xm`, \
           `detect_s3m`, `detect_mod`), header parsers (`parse_header`, `parse_xm_header`, `parse_s3m_header`, \
           `parse_mod_header`), magic constants, `Error`/`Result`, and the `ExternalSampleBank`/`VoiceSink` bridge \
           traits. Enable the `alloc` or `std` feature for full `Module` parsing and `TrackerPlayer`."
)]
#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]
#![warn(missing_docs)]

#[cfg(feature = "alloc")]
extern crate alloc;

pub mod bank;
pub mod error;
pub mod ir;
mod math;
pub mod mod_fmt;
#[cfg(feature = "alloc")]
pub mod player;
pub mod s3m;
pub mod xm;

pub use bank::{EmptySampleBank, ExternalSample, ExternalSampleBank, VoiceNoteOn, VoiceSink};
pub use error::{Error, Result};
pub use ir::{EnvelopePoint, Format, FrequencyMode, LoopMode, ModuleHeader, Note, PatternCell};
#[cfg(feature = "alloc")]
pub use ir::{Envelope, Instrument, Module, Pattern, Sample, SampleData};
pub use mod_fmt::{detect_mod, mod_channels_for_tag, parse_mod_header, MOD_MAGIC_OFFSET};
#[cfg(feature = "alloc")]
pub use mod_fmt::parse_mod;
#[cfg(feature = "alloc")]
pub use player::{
    ChannelSnapshot, RenderConfig, RenderResult, TrackerPlayer, DEFAULT_SAMPLE_RATE,
    MAX_SAMPLE_RATE,
};
pub use s3m::{detect_s3m, parse_s3m_header, S3M_MAGIC, S3M_MAGIC_OFFSET};
#[cfg(feature = "alloc")]
pub use s3m::parse_s3m;
pub use xm::{detect_xm, parse_xm_header, XM_MAGIC, XM_VERSION_SPARSE_PATTERNS};
#[cfg(feature = "alloc")]
pub use xm::parse_xm;

/// Detects whether `data` is a structurally valid `.XM`, `.S3M`, or `.MOD` module.
#[must_use]
pub fn detect(data: &[u8]) -> Option<Format> {
    if detect_xm(data) {
        Some(Format::Xm)
    } else if detect_s3m(data) {
        Some(Format::S3m)
    } else if detect_mod(data) {
        Some(Format::Mod)
    } else {
        None
    }
}

/// Parses the fixed module header for an `.XM`, `.S3M`, or `.MOD` buffer without heap allocation.
pub fn parse_header(data: &[u8]) -> Result<ModuleHeader> {
    if data.len() >= XM_MAGIC.len() && &data[..XM_MAGIC.len()] == XM_MAGIC {
        return parse_xm_header(data);
    }
    if data.len() >= S3M_MAGIC_OFFSET + 4
        && &data[S3M_MAGIC_OFFSET..S3M_MAGIC_OFFSET + 4] == S3M_MAGIC
    {
        return parse_s3m_header(data);
    }
    if data.len() >= MOD_MAGIC_OFFSET + 4 {
        let tag = [
            data[MOD_MAGIC_OFFSET],
            data[MOD_MAGIC_OFFSET + 1],
            data[MOD_MAGIC_OFFSET + 2],
            data[MOD_MAGIC_OFFSET + 3],
        ];
        if mod_channels_for_tag(&tag).is_some() {
            return parse_mod_header(data);
        }
    }
    Err(Error::InvalidMagic)
}

/// Auto-detects and parses an `.XM`, `.S3M`, or `.MOD` module into the unified [`Module`] IR.
#[cfg(feature = "alloc")]
pub fn parse(data: &[u8]) -> Result<Module> {
    if data.len() >= XM_MAGIC.len() && &data[..XM_MAGIC.len()] == XM_MAGIC {
        return parse_xm(data);
    }
    if data.len() >= S3M_MAGIC_OFFSET + 4
        && &data[S3M_MAGIC_OFFSET..S3M_MAGIC_OFFSET + 4] == S3M_MAGIC
    {
        return parse_s3m(data);
    }
    if data.len() >= MOD_MAGIC_OFFSET + 4 {
        let tag = [
            data[MOD_MAGIC_OFFSET],
            data[MOD_MAGIC_OFFSET + 1],
            data[MOD_MAGIC_OFFSET + 2],
            data[MOD_MAGIC_OFFSET + 3],
        ];
        if mod_channels_for_tag(&tag).is_some() {
            return parse_mod(data);
        }
    }
    Err(Error::InvalidMagic)
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Error>();
    assert_send_sync::<Format>();
    assert_send_sync::<FrequencyMode>();
    assert_send_sync::<LoopMode>();
    assert_send_sync::<ModuleHeader>();
    assert_send_sync::<EnvelopePoint>();
    assert_send_sync::<Note>();
    assert_send_sync::<PatternCell>();
    assert_send_sync::<EmptySampleBank>();
    assert_send_sync::<VoiceNoteOn>();
    #[cfg(feature = "alloc")]
    {
        assert_send_sync::<SampleData>();
        assert_send_sync::<Sample>();
        assert_send_sync::<Envelope>();
        assert_send_sync::<Instrument>();
        assert_send_sync::<Pattern>();
        assert_send_sync::<Module>();
        assert_send_sync::<RenderConfig>();
        assert_send_sync::<RenderResult>();
        assert_send_sync::<ChannelSnapshot>();
        assert_send_sync::<TrackerPlayer>();
    }
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_std_detect_and_header_reject_empty_and_junk() {
        assert_eq!(detect(&[]), None);
        assert_eq!(parse_header(&[]), Err(Error::InvalidMagic));
        assert_eq!(mod_channels_for_tag(b"M.K."), Some(4));
        assert_eq!(mod_channels_for_tag(b"6CHN"), Some(6));
        assert_eq!(mod_channels_for_tag(b"8CHN"), Some(8));
        assert_eq!(mod_channels_for_tag(b"FLT4"), Some(4));
        assert_eq!(mod_channels_for_tag(b"FLT8"), Some(8));
        assert_eq!(mod_channels_for_tag(b"NOPE"), None);
    }
}
