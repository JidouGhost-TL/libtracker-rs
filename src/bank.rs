// SPDX-License-Identifier: MIT OR Apache-2.0

//! Hardware-neutral external sample-bank and voice-sink bridge traits.
//!
//! Sequence-only tracker modules (such as console `.XM` files whose sample headers store
//! `length = 0` because waveforms live in an external SPU/VAB bank) can be rendered either:
//! - through [`TrackerPlayer`](crate::TrackerPlayer) by supplying an [`ExternalSampleBank`]
//!   that provides decoded mono 16-bit PCM frames on demand, or
//! - by driving a hardware synthesizer directly via [`VoiceSink`].

use crate::ir::LoopMode;

/// Borrowed mono 16-bit PCM sample supplied by an [`ExternalSampleBank`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExternalSample<'a> {
    /// Decoded signed 16-bit mono PCM frames.
    pub pcm: &'a [i16],
    /// Reference playback rate in Hz for note C-4 (e.g. `44100` or `8363`).
    pub sample_rate: u32,
    /// Loop start frame offset.
    pub loop_start: u32,
    /// Loop length in frames.
    pub loop_length: u32,
    /// Loop playback mode.
    pub loop_mode: LoopMode,
    /// Default volume override (`0..=64`), or `None` to keep the module sample's volume.
    pub volume: Option<u8>,
    /// Default panning override (`0..=255`), or `None` to keep the module sample's panning.
    pub panning: Option<u8>,
}

/// Trait for supplying external waveforms to sequence-only tracker modules.
///
/// Implement this trait in a hardware/console adapter (for example, decoding VAB/SPU-ADPCM
/// tones to PCM) to render sequence-only `.XM` modules through [`crate::TrackerPlayer`].
pub trait ExternalSampleBank {
    /// Resolves external PCM for `(instrument_index, sample_index)` (both 0-based) and
    /// the declared `sample_name` from the module's sample header.
    fn resolve_sample(
        &self,
        instrument_index: usize,
        sample_index: usize,
        sample_name: &str,
    ) -> Option<ExternalSample<'_>>;
}

/// No-op [`ExternalSampleBank`] that never provides external waveforms.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EmptySampleBank;

impl ExternalSampleBank for EmptySampleBank {
    #[inline]
    fn resolve_sample(
        &self,
        _instrument_index: usize,
        _sample_index: usize,
        _sample_name: &str,
    ) -> Option<ExternalSample<'_>> {
        None
    }
}

/// Note-on descriptor emitted to a hardware [`VoiceSink`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VoiceNoteOn {
    /// 0-based instrument index in [`crate::Module::instruments`].
    pub instrument_index: usize,
    /// 0-based sample index within that instrument.
    pub sample_index: usize,
    /// Triggered tracker note (`1` = C-0, `49` = C-4, `96` = B-7).
    pub note: u8,
    /// Playback frequency in Hz.
    pub frequency_hz: f32,
    /// Effective normalized volume (`0.0..=1.0`).
    pub volume: f32,
    /// Effective normalized panning (`0.0` = full left, `0.5` = center, `1.0` = full right).
    pub panning: f32,
    /// Sample start offset in frames (from effect `9xx`).
    pub sample_offset: u32,
}

/// Hardware-neutral voice event sink for driving external synthesizers (such as an SPU).
///
/// Adapters that wish to route tracker channels directly to hardware voices rather than
/// using the built-in software PCM mixer can implement this trait and advance playback
/// via [`crate::TrackerPlayer::step_tick_to_sink`].
pub trait VoiceSink {
    /// Starts or retriggers a note on `channel`.
    fn note_on(&mut self, channel: usize, event: VoiceNoteOn);
    /// Releases (`KeyOff`) the active note on `channel`.
    fn note_off(&mut self, channel: usize);
    /// Immediately silences (`NoteCut`) the active note on `channel`.
    fn note_cut(&mut self, channel: usize);
    /// Updates playback pitch in Hz for `channel`.
    fn set_pitch(&mut self, channel: usize, frequency_hz: f32);
    /// Updates effective volume (`0.0..=1.0`) and panning (`0.0..=1.0`) for `channel`.
    fn set_volume_pan(&mut self, channel: usize, volume: f32, panning: f32);
    /// Resets all voices to silence.
    fn reset(&mut self);
}
