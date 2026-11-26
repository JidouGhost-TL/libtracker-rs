// SPDX-License-Identifier: MIT OR Apache-2.0

//! Unified intermediate representation (IR) for XM, S3M, and MOD tracker modules.

#[cfg(feature = "alloc")]
use alloc::{string::String, vec::Vec};
use core::fmt;

/// Recognized tracker module container format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Format {
    /// FastTracker II Extended Module (`.XM`), including sequence-only external-bank variants.
    Xm,
    /// Scream Tracker 3 Module (`.S3M`).
    S3m,
    /// ProTracker / NoiseTracker Module (`.MOD`).
    Mod,
}

impl fmt::Display for Format {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Xm => f.write_str("XM"),
            Self::S3m => f.write_str("S3M"),
            Self::Mod => f.write_str("MOD"),
        }
    }
}

/// Pitch-slide frequency model used by a module.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FrequencyMode {
    /// Classic Amiga period table (hyperbolic frequency/period relationship).
    Amiga,
    /// FastTracker II linear frequency table (exponential semitone steps).
    Linear,
}

/// Sample playback loop mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LoopMode {
    /// One-shot playback (stops at end of sample).
    None,
    /// Forward loop (`loop_start .. loop_start + loop_length`).
    Forward,
    /// Bidirectional ping-pong loop (`loop_start .. loop_start + loop_length`).
    PingPong,
}

/// Lightweight format-neutral header summary parsed without heap allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ModuleHeader {
    /// Detected module format.
    pub format: Format,
    /// Module format version word (`0` for MOD).
    pub version: u16,
    /// Number of playback channels (`1..=32`).
    pub channels: u8,
    /// Number of order-list entries.
    pub song_length: u16,
    /// Number of patterns stored in the module.
    pub pattern_count: u16,
    /// Number of instruments / sample slots declared in the module.
    pub instrument_count: u16,
    /// Default ticks per row (speed).
    pub default_speed: u8,
    /// Default beats per minute (BPM).
    pub default_bpm: u16,
}

/// Decoded waveform storage for a single [`Sample`].
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SampleData {
    /// Signed 8-bit mono PCM samples (`-128..=127`).
    Pcm8(Vec<i8>),
    /// Signed 16-bit mono PCM samples (`-32768..=32767`).
    Pcm16(Vec<i16>),
    /// No embedded PCM data; waveforms are supplied by an [`crate::ExternalSampleBank`].
    External,
}

/// Metadata and optional embedded PCM payload for a tracker sample.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Sample {
    /// Sample name (trimmed of trailing NULs).
    pub name: String,
    /// Length in sample frames (`0` when [`SampleData::External`]).
    pub length: u32,
    /// Loop start offset in sample frames.
    pub loop_start: u32,
    /// Loop length in sample frames.
    pub loop_length: u32,
    /// Loop playback mode.
    pub loop_mode: LoopMode,
    /// Default sample volume (`0..=64`).
    pub volume: u8,
    /// Finetune adjustment (`-128..=127`, where `128` = +1 semitone).
    pub finetune: i8,
    /// Default sample panning (`0` = full left, `128` = center, `255` = full right).
    pub panning: u8,
    /// Relative note offset in semitones relative to C-4.
    pub relative_note: i8,
    /// Reference C-4 (or S3M C-2) playback rate in Hz (typically `8363`).
    pub c4_speed: u32,
    /// `true` if the source format stored 16-bit samples.
    pub is_16bit: bool,
    /// Decoded PCM samples or [`SampleData::External`].
    pub data: SampleData,
}

#[cfg(feature = "alloc")]
impl Sample {
    /// Returns `true` if this sample carries no embedded PCM and relies on an external bank.
    #[inline]
    #[must_use]
    pub fn is_external(&self) -> bool {
        matches!(self.data, SampleData::External)
    }

    /// Number of embedded PCM frames stored in this sample (`0` for external samples).
    #[inline]
    #[must_use]
    pub fn frame_count(&self) -> usize {
        match &self.data {
            SampleData::Pcm8(v) => v.len(),
            SampleData::Pcm16(v) => v.len(),
            SampleData::External => 0,
        }
    }

    /// Embedded PCM byte length (`0` for external samples).
    #[inline]
    #[must_use]
    pub fn byte_len(&self) -> usize {
        match &self.data {
            SampleData::Pcm8(v) => v.len(),
            SampleData::Pcm16(v) => v.len().saturating_mul(2),
            SampleData::External => 0,
        }
    }

    /// Reads the normalized `[-1.0, 1.0]` sample value at `index`, or `0.0` if out of bounds.
    #[inline]
    #[must_use]
    pub fn sample_at(&self, index: usize) -> f32 {
        match &self.data {
            SampleData::Pcm8(v) => v.get(index).map_or(0.0, |&s| (s as f32) / 128.0),
            SampleData::Pcm16(v) => v.get(index).map_or(0.0, |&s| (s as f32) / 32768.0),
            SampleData::External => 0.0,
        }
    }
}

/// A single `(tick, value)` breakpoint in a volume or panning envelope.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct EnvelopePoint {
    /// Envelope tick position.
    pub tick: u16,
    /// Envelope level (`0..=64`).
    pub value: u16,
}

/// Breakpoint envelope for volume or panning modulation.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Envelope {
    /// Ordered breakpoints (typically up to 12 in XM).
    pub points: Vec<EnvelopePoint>,
    /// Optional sustain point index into `points`.
    pub sustain_point: Option<u8>,
    /// Optional loop start point index into `points`.
    pub loop_start: Option<u8>,
    /// Optional loop end point index into `points`.
    pub loop_end: Option<u8>,
    /// Whether this envelope is enabled.
    pub enabled: bool,
}

#[cfg(feature = "alloc")]
impl Envelope {
    /// Evaluates the envelope at `tick` in the raw `0.0..=64.0` domain.
    #[must_use]
    pub fn evaluate(&self, tick: u16) -> f32 {
        if !self.enabled || self.points.is_empty() {
            return 64.0;
        }
        if self.points.len() == 1 || tick <= self.points[0].tick {
            return self.points[0].value.min(64) as f32;
        }
        for pair in self.points.windows(2) {
            let a = pair[0];
            let b = pair[1];
            if tick <= b.tick {
                let dt = b.tick.saturating_sub(a.tick);
                if dt == 0 {
                    return b.value.min(64) as f32;
                }
                let frac = (tick.saturating_sub(a.tick) as f32) / (dt as f32);
                let va = a.value.min(64) as f32;
                let vb = b.value.min(64) as f32;
                return va + (vb - va) * frac;
            }
        }
        self.points
            .last()
            .map_or(64.0, |p| p.value.min(64) as f32)
    }
}

/// A tracker instrument owning envelopes, a note-to-sample map, and zero or more [`Sample`]s.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Instrument {
    /// Instrument name (trimmed of trailing NULs).
    pub name: String,
    /// Maps note index `0..96` (C-0..B-7) to an index into [`Self::samples`].
    pub note_sample_map: [u8; 96],
    /// Volume envelope.
    pub volume_envelope: Envelope,
    /// Panning envelope.
    pub panning_envelope: Envelope,
    /// Auto-vibrato waveform type.
    pub vibrato_type: u8,
    /// Auto-vibrato sweep duration.
    pub vibrato_sweep: u8,
    /// Auto-vibrato depth.
    pub vibrato_depth: u8,
    /// Auto-vibrato rate.
    pub vibrato_rate: u8,
    /// Volume fadeout rate on key-off (`0..=65535`).
    pub volume_fadeout: u16,
    /// Samples belonging to this instrument.
    pub samples: Vec<Sample>,
}

#[cfg(feature = "alloc")]
impl Instrument {
    /// Resolves the sample index for a 1-based tracker note (`1..=96`).
    #[inline]
    #[must_use]
    pub fn sample_index_for_note(&self, note: u8) -> Option<usize> {
        if self.samples.is_empty() {
            return None;
        }
        let idx = note
            .saturating_sub(1)
            .min(95) as usize;
        let mapped = self.note_sample_map[idx] as usize;
        if mapped < self.samples.len() {
            Some(mapped)
        } else {
            Some(0)
        }
    }
}

/// Note event in a [`PatternCell`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Note {
    /// No note change on this row.
    #[default]
    None,
    /// Pitched note (`1` = C-0, `49` = C-4, `96` = B-7).
    Pitch(u8),
    /// Key-off event (XM note `97`).
    KeyOff,
    /// Immediate note cut (S3M `0xFE`).
    NoteCut,
}

/// Single row/channel cell inside a [`Pattern`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct PatternCell {
    /// Note trigger or key-off / cut.
    pub note: Note,
    /// 1-based instrument index (`0` = no instrument specified).
    pub instrument: u8,
    /// XM-style volume column command (`0` = none, `0x10..=0x50` = set volume `0..=64`).
    pub volume: u8,
    /// Effect command number (`0..=35`, using XM/ProTracker numbering).
    pub effect: u8,
    /// Effect parameter byte.
    pub effect_param: u8,
}

/// A 2D grid of [`PatternCell`]s (`rows` × `channels`).
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pattern {
    /// Number of rows in this pattern (`1..=256`).
    pub rows: u16,
    /// Number of channels per row (`1..=32`).
    pub channels: u8,
    /// Row-major cell array of length `rows as usize * channels as usize`.
    pub cells: Vec<PatternCell>,
}

#[cfg(feature = "alloc")]
impl Pattern {
    /// Returns the cell at `(row, channel)`, or `None` if out of bounds.
    #[inline]
    #[must_use]
    pub fn cell(&self, row: usize, channel: usize) -> Option<&PatternCell> {
        if row >= self.rows as usize || channel >= self.channels as usize {
            return None;
        }
        self.cells.get(row * self.channels as usize + channel)
    }
}

/// Parsed, format-neutral tracker module (XM, S3M, or MOD).
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Module {
    /// Source container format.
    pub format: Format,
    /// Module title.
    pub title: String,
    /// Tracker/encoder identifier string (if present in container).
    pub tracker_name: String,
    /// Format version word (`0` for MOD).
    pub version: u16,
    /// Number of active channels (`1..=32`).
    pub channels: u8,
    /// Initial playback speed (ticks per row, `1..=255`).
    pub default_speed: u8,
    /// Initial playback tempo in BPM (`32..=255`).
    pub default_bpm: u16,
    /// Initial global volume (`0..=64`).
    pub global_volume: u8,
    /// Order-list index jumped to when the song loops.
    pub restart_position: u16,
    /// Frequency table mode (Amiga periods vs. linear frequencies).
    pub frequency_mode: FrequencyMode,
    /// Default per-channel panning (`0` = left, `128` = center, `255` = right).
    pub default_panning: Vec<u8>,
    /// Pattern playback order list (indices into [`Self::patterns`]).
    pub order_table: Vec<u8>,
    /// Decoded patterns.
    pub patterns: Vec<Pattern>,
    /// Decoded instruments and sample headers.
    pub instruments: Vec<Instrument>,
    /// `true` when all declared samples have no embedded PCM (e.g., sequence-only PS1 `.XM`).
    pub is_sequence_only: bool,
}

#[cfg(feature = "alloc")]
impl Module {
    /// Auto-detects and parses an XM, S3M, or MOD module from `data`.
    pub fn parse(data: &[u8]) -> crate::Result<Self> {
        crate::parse(data)
    }

    /// Total number of sample headers declared across all instruments.
    #[must_use]
    pub fn total_sample_count(&self) -> usize {
        self.instruments.iter().map(|i| i.samples.len()).sum()
    }

    /// Total embedded PCM byte size across all samples (`0` for sequence-only modules).
    #[must_use]
    pub fn total_audio_bytes(&self) -> usize {
        self.instruments
            .iter()
            .flat_map(|i| i.samples.iter())
            .map(Sample::byte_len)
            .sum()
    }
}

/// Decodes a fixed-width ASCII/Latin-1 byte slice, stopping at the first NUL and trimming spaces.
#[cfg(feature = "alloc")]
pub(crate) fn decode_padded_ascii(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    let mut s = String::with_capacity(end);
    for &b in &bytes[..end] {
        if (0x20..=0x7E).contains(&b) {
            s.push(b as char);
        } else {
            s.push(' ');
        }
    }
    let trimmed = s.trim_end();
    if trimmed.len() == s.len() {
        s
    } else {
        String::from(trimmed)
    }
}
