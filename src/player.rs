// SPDX-License-Identifier: MIT OR Apache-2.0

//! Hardware-neutral tracker playback engine and software PCM mixer.

use alloc::vec::Vec;

use crate::bank::{EmptySampleBank, ExternalSampleBank, VoiceNoteOn, VoiceSink};
use crate::error::{Error, Result};
use crate::ir::{FrequencyMode, LoopMode, Module, Note, PatternCell, SampleData};
use crate::math::{ceil_usize, floor_nonneg_f64, pow2_f64, VIBRATO_SINE};

/// Default output sample rate in Hz (`44100`).
pub const DEFAULT_SAMPLE_RATE: u32 = 44_100;

/// Maximum supported output sample rate in Hz (`384000`).
pub const MAX_SAMPLE_RATE: u32 = 384_000;

/// Safe linear-mode semitone bounds (`-24.0` = C--2 .. `144.0` = C-12).
const MIN_SEMITONE: f64 = -24.0;
const MAX_SEMITONE: f64 = 144.0;

/// Safe Amiga period bounds (ProTracker 428-based units: ~4 octaves above C-4 to ~6 octaves below).
const MIN_AMIGA_PERIOD: f64 = 28.0;
const MAX_AMIGA_PERIOD: f64 = 27_392.0;

/// ProTracker C-2 / XM C-4 reference period.
const AMIGA_C4_PERIOD: f64 = 428.0;

/// Configuration for [`TrackerPlayer`] rendering and fade-out.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RenderConfig {
    /// Output PCM sample rate in Hz (`1..=384000`, default `44100`).
    pub sample_rate: u32,
    /// Full song loops to play before starting fade-out (`0` = play once, then tail).
    pub target_loops: u32,
    /// Linear fade-out duration in seconds (default `4.0`).
    pub fade_out_seconds: f64,
    /// Post-end decay tail in seconds (default `0.5`).
    pub tail_seconds: f64,
    /// Hard safety ceiling on total rendered duration in seconds (default `300.0`).
    pub max_seconds: f64,
    /// Master output gain scalar (default `1.0`).
    pub master_gain: f32,
    /// Enable linear interpolation when resampling waveforms (default `true`).
    pub linear_interpolation: bool,
}

impl RenderConfig {
    /// Standard BGM playback configuration (44.1 kHz, 1 loop, 4 s fade, 0.5 s tail).
    #[inline]
    #[must_use]
    pub const fn bgm_default() -> Self {
        Self {
            sample_rate: DEFAULT_SAMPLE_RATE,
            target_loops: 1,
            fade_out_seconds: 4.0,
            tail_seconds: 0.5,
            max_seconds: 300.0,
            master_gain: 1.0,
            linear_interpolation: true,
        }
    }

    fn validate(&self) -> Result<()> {
        if self.sample_rate == 0 || self.sample_rate > MAX_SAMPLE_RATE {
            return Err(Error::InvalidArgument(
                "sample_rate must be in 1..=384000",
            ));
        }
        if !self.fade_out_seconds.is_finite() || self.fade_out_seconds < 0.0 {
            return Err(Error::InvalidArgument(
                "fade_out_seconds must be non-negative and finite",
            ));
        }
        if !self.tail_seconds.is_finite() || self.tail_seconds < 0.0 {
            return Err(Error::InvalidArgument(
                "tail_seconds must be non-negative and finite",
            ));
        }
        if !self.max_seconds.is_finite() || self.max_seconds <= 0.0 {
            return Err(Error::InvalidArgument(
                "max_seconds must be positive and finite",
            ));
        }
        if !self.master_gain.is_finite() || self.master_gain < 0.0 {
            return Err(Error::InvalidArgument(
                "master_gain must be non-negative and finite",
            ));
        }
        Ok(())
    }
}

impl Default for RenderConfig {
    fn default() -> Self {
        Self::bgm_default()
    }
}

/// Interleaved stereo PCM and playback summary returned by [`TrackerPlayer::render_all`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenderResult {
    /// Rendered interleaved stereo 16-bit PCM (`[L0, R0, L1, R1, ...]`).
    pub samples: Vec<i16>,
    /// Output sample rate in Hz.
    pub sample_rate: u32,
    /// Total stereo frames rendered (`samples.len() / 2`).
    pub frames: usize,
    /// Number of completed song loops observed during playback.
    pub loops_completed: u32,
    /// `true` if playback completed a fade-out ramp.
    pub faded_out: bool,
    /// `true` if the song ended naturally before hitting `max_seconds`.
    pub ended_naturally: bool,
}

/// Live state snapshot of a single tracker playback channel.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChannelSnapshot {
    /// 0-based channel index.
    pub channel: usize,
    /// `true` if a voice is currently sounding on this channel.
    pub active: bool,
    /// Most recently triggered tracker note (`1..=96`), or `0` if none.
    pub note: u8,
    /// 1-based instrument index currently bound to this channel (`0` if none).
    pub instrument: u8,
    /// Current effective channel volume (`0.0..=1.0`).
    pub volume: f32,
    /// Current effective channel panning (`0.0` = left, `0.5` = center, `1.0` = right).
    pub panning: f32,
    /// Current playback frequency in Hz (`0.0` if inactive).
    pub frequency_hz: f32,
    /// `true` if this channel is muted.
    pub muted: bool,
}

#[derive(Debug, Clone)]
struct ChannelState {
    active: bool,
    key_off: bool,
    instrument: Option<usize>,
    sample: Option<usize>,
    note: u8,
    base_semitone: f64,
    target_semitone: f64,
    base_period: f64,
    target_period: f64,
    frequency_hz: f64,
    sample_pos: f64,
    ping_pong_reverse: bool,
    volume: i16,  // 0..=64
    panning: u8,  // 0..=255
    volume_from_sample: bool,
    panning_from_sample: bool,
    vol_env_tick: u16,
    pan_env_tick: u16,
    env_just_reset: bool,
    fadeout: u16, // 0..=32768
    vibrato_phase: u8,
    vibrato_speed: u8,
    vibrato_depth: u8,
    porta_up_mem: u8,
    porta_down_mem: u8,
    tone_porta_speed: u8,
    vol_slide_mem: u8,
    arpeggio_param: u8,
    effect: u8,
    effect_param: u8,
    vol_col: u8,
    muted: bool,
    // Pending sink actions for the current tick
    pending_note_on: Option<u32>, // Some(sample_offset)
    pending_note_off: bool,
    pending_note_cut: bool,
}

impl ChannelState {
    fn new(default_pan: u8) -> Self {
        Self {
            active: false,
            key_off: false,
            instrument: None,
            sample: None,
            note: 0,
            base_semitone: 48.0,
            target_semitone: 48.0,
            base_period: AMIGA_C4_PERIOD,
            target_period: AMIGA_C4_PERIOD,
            frequency_hz: 0.0,
            sample_pos: 0.0,
            ping_pong_reverse: false,
            volume: 64,
            panning: default_pan,
            volume_from_sample: true,
            panning_from_sample: false,
            vol_env_tick: 0,
            pan_env_tick: 0,
            env_just_reset: false,
            fadeout: 32768,
            vibrato_phase: 0,
            vibrato_speed: 0,
            vibrato_depth: 0,
            porta_up_mem: 0,
            porta_down_mem: 0,
            tone_porta_speed: 0,
            vol_slide_mem: 0,
            arpeggio_param: 0,
            effect: 0,
            effect_param: 0,
            vol_col: 0,
            muted: false,
            pending_note_on: None,
            pending_note_off: false,
            pending_note_cut: false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PlayPhase {
    Playing,
    FadingOut,
    Tail,
    Finished,
}

/// Pure-Rust tracker module playback engine and stereo software PCM mixer.
#[derive(Debug, Clone)]
pub struct TrackerPlayer {
    module: Module,
    config: RenderConfig,
    channels: Vec<ChannelState>,
    solo_channel: Option<usize>,
    order_idx: usize,
    row_idx: usize,
    tick: u8,
    speed: u8,
    bpm: u16,
    global_volume: u8,
    samples_until_tick: f64,
    sink_frame_accum: f64,
    total_frames_rendered: u64,
    max_frames: u64,
    loops_completed: u32,
    phase: PlayPhase,
    fade_total_frames: u64,
    fade_elapsed_frames: u64,
    tail_remaining_frames: u64,
    faded_out: bool,
    ended_naturally: bool,
    pending_jump_order: Option<usize>,
    pending_break_row: Option<usize>,
    started: bool,
}

impl TrackerPlayer {
    /// Creates a new [`TrackerPlayer`] for `module` using `config`.
    pub fn new(module: Module, config: RenderConfig) -> Result<Self> {
        config.validate()?;
        if module.channels == 0 {
            return Err(Error::InvalidHeader("module has zero channels"));
        }
        let sr = f64::from(config.sample_rate);
        let max_frames = ((config.max_seconds * sr) as u64).max(1);
        let fade_total_frames = (config.fade_out_seconds * sr) as u64;
        let tail_frames = (config.tail_seconds * sr) as u64;

        let mut channels = Vec::with_capacity(module.channels as usize);
        for ch in 0..(module.channels as usize) {
            let pan = module.default_panning.get(ch).copied().unwrap_or(128);
            channels.push(ChannelState::new(pan));
        }

        let speed = module.default_speed.max(1);
        let bpm = module.default_bpm.clamp(32, 255);
        let global_volume = module.global_volume.min(64);
        let phase = if module.order_table.is_empty() || module.patterns.is_empty() {
            PlayPhase::Finished
        } else {
            PlayPhase::Playing
        };

        Ok(Self {
            module,
            config,
            channels,
            solo_channel: None,
            order_idx: 0,
            row_idx: 0,
            tick: 0,
            speed,
            bpm,
            global_volume,
            samples_until_tick: 0.0,
            sink_frame_accum: 0.0,
            total_frames_rendered: 0,
            max_frames,
            loops_completed: 0,
            phase,
            fade_total_frames,
            fade_elapsed_frames: 0,
            tail_remaining_frames: tail_frames,
            faded_out: false,
            ended_naturally: phase == PlayPhase::Finished,
            pending_jump_order: None,
            pending_break_row: None,
            started: false,
        })
    }

    /// Returns a reference to the loaded [`Module`].
    #[inline]
    #[must_use]
    pub fn module(&self) -> &Module {
        &self.module
    }

    /// Returns the active [`RenderConfig`].
    #[inline]
    #[must_use]
    pub const fn config(&self) -> RenderConfig {
        self.config
    }

    /// Resets playback deterministically to the beginning of the module.
    pub fn reset(&mut self) {
        for (idx, ch) in self.channels.iter_mut().enumerate() {
            let pan = self.module.default_panning.get(idx).copied().unwrap_or(128);
            let muted = ch.muted;
            *ch = ChannelState::new(pan);
            ch.muted = muted;
        }
        self.order_idx = 0;
        self.row_idx = 0;
        self.tick = 0;
        self.speed = self.module.default_speed.max(1);
        self.bpm = self.module.default_bpm.clamp(32, 255);
        self.global_volume = self.module.global_volume.min(64);
        self.samples_until_tick = 0.0;
        self.sink_frame_accum = 0.0;
        self.total_frames_rendered = 0;
        self.loops_completed = 0;
        self.phase = if self.module.order_table.is_empty() || self.module.patterns.is_empty() {
            PlayPhase::Finished
        } else {
            PlayPhase::Playing
        };
        self.fade_elapsed_frames = 0;
        self.tail_remaining_frames =
            (self.config.tail_seconds * f64::from(self.config.sample_rate)) as u64;
        self.faded_out = false;
        self.ended_naturally = self.phase == PlayPhase::Finished;
        self.pending_jump_order = None;
        self.pending_break_row = None;
        self.started = false;
    }

    /// Mutes or unmutes a channel (`0`-based).
    pub fn set_channel_mute(&mut self, channel: usize, muted: bool) {
        if let Some(ch) = self.channels.get_mut(channel) {
            ch.muted = muted;
        }
    }

    /// Solos a single channel (`Some(ch)`), or clears solo (`None`).
    pub fn set_solo_channel(&mut self, channel: Option<usize>) {
        self.solo_channel = channel;
    }

    /// Returns the number of playback channels in the loaded module.
    #[inline]
    #[must_use]
    pub fn channel_count(&self) -> usize {
        self.channels.len()
    }

    /// Returns the current order-table index.
    #[inline]
    #[must_use]
    pub fn current_order(&self) -> usize {
        self.order_idx
    }

    /// Returns the current row within the active pattern.
    #[inline]
    #[must_use]
    pub fn current_row(&self) -> usize {
        self.row_idx
    }

    /// Returns the current playback speed (ticks per row).
    #[inline]
    #[must_use]
    pub fn current_speed(&self) -> u8 {
        self.speed
    }

    /// Returns the current playback tempo in BPM.
    #[inline]
    #[must_use]
    pub fn current_bpm(&self) -> u16 {
        self.bpm
    }

    /// Returns the number of completed song loops so far.
    #[inline]
    #[must_use]
    pub const fn loops_completed(&self) -> u32 {
        self.loops_completed
    }

    /// Returns `true` once playback has finished (naturally, after fade-out/tail, or at `max_seconds`).
    #[inline]
    #[must_use]
    pub fn is_finished(&self) -> bool {
        self.phase == PlayPhase::Finished
    }

    /// Returns `true` while the player is actively ramping down during fade-out.
    #[inline]
    #[must_use]
    pub fn is_fading(&self) -> bool {
        self.phase == PlayPhase::FadingOut
    }

    /// Returns elapsed playback time in seconds (`frames_rendered / sample_rate`).
    #[inline]
    #[must_use]
    pub fn elapsed_seconds(&self) -> f64 {
        (self.total_frames_rendered as f64) / f64::from(self.config.sample_rate)
    }

    /// Returns cumulative stereo frames rendered so far.
    #[inline]
    #[must_use]
    pub const fn frames_rendered(&self) -> u64 {
        self.total_frames_rendered
    }

    /// Manually triggers a linear fade-out over [`RenderConfig::fade_out_seconds`].
    pub fn start_fade_out(&mut self) {
        if self.phase == PlayPhase::Playing {
            if self.fade_total_frames == 0 {
                self.faded_out = true;
                self.phase = if self.tail_remaining_frames == 0 {
                    PlayPhase::Finished
                } else {
                    PlayPhase::Tail
                };
            } else {
                self.phase = PlayPhase::FadingOut;
                self.fade_elapsed_frames = 0;
            }
        }
    }

    /// Returns a zero-allocation snapshot of a single channel's state, or `None` if out of range.
    #[must_use]
    pub fn channel_snapshot(&self, channel: usize) -> Option<ChannelSnapshot> {
        let ch = self.channels.get(channel)?;
        let (vol, pan) = self.effective_vol_pan(ch, None, None);
        Some(ChannelSnapshot {
            channel,
            active: ch.active,
            note: ch.note,
            instrument: ch.instrument.map_or(0, |idx| (idx + 1) as u8),
            volume: vol,
            panning: pan,
            frequency_hz: if ch.active { ch.frequency_hz as f32 } else { 0.0 },
            muted: self.is_channel_silenced(channel, ch),
        })
    }

    /// Captures a snapshot of all channels' current playback state.
    #[must_use]
    pub fn channel_snapshots(&self) -> Vec<ChannelSnapshot> {
        (0..self.channels.len())
            .filter_map(|i| self.channel_snapshot(i))
            .collect()
    }

    /// Advances the sequencer by one tracker tick, emitting voice events to `sink`,
    /// and returns the duration of this tick in output samples (`sample_rate * 2.5 / bpm`).
    ///
    /// Advances fade-out, tail, and `max_seconds` frame counters so songs with fade-out or
    /// tail durations terminate cleanly at [`Self::is_finished`].
    pub fn step_tick_to_sink<S: VoiceSink>(&mut self, sink: &mut S) -> f64 {
        if self.phase == PlayPhase::Finished {
            return 0.0;
        }
        if self.total_frames_rendered >= self.max_frames {
            self.phase = PlayPhase::Finished;
            return 0.0;
        }

        if matches!(self.phase, PlayPhase::Playing | PlayPhase::FadingOut) {
            self.process_tick();
        }

        let dt = self.samples_per_tick();
        self.sink_frame_accum += dt;
        let whole = self.sink_frame_accum as u64;
        self.sink_frame_accum -= whole as f64;
        let tick_frames = whole.max(1);

        let fade_gain = match self.phase {
            PlayPhase::Playing => 1.0_f32,
            PlayPhase::FadingOut => {
                if self.fade_total_frames == 0 {
                    self.faded_out = true;
                    self.phase = if self.tail_remaining_frames == 0 {
                        PlayPhase::Finished
                    } else {
                        PlayPhase::Tail
                    };
                    0.0
                } else {
                    let rem = self.fade_total_frames.saturating_sub(self.fade_elapsed_frames);
                    let gain = (rem as f32) / (self.fade_total_frames as f32);
                    self.fade_elapsed_frames =
                        self.fade_elapsed_frames.saturating_add(tick_frames);
                    if self.fade_elapsed_frames >= self.fade_total_frames {
                        self.faded_out = true;
                        self.phase = if self.tail_remaining_frames == 0 {
                            PlayPhase::Finished
                        } else {
                            PlayPhase::Tail
                        };
                    }
                    gain
                }
            }
            PlayPhase::Tail => {
                if self.tail_remaining_frames == 0 {
                    self.phase = PlayPhase::Finished;
                    return 0.0;
                }
                self.tail_remaining_frames =
                    self.tail_remaining_frames.saturating_sub(tick_frames);
                if self.tail_remaining_frames == 0 {
                    self.phase = PlayPhase::Finished;
                }
                if self.faded_out {
                    0.0
                } else {
                    1.0
                }
            }
            PlayPhase::Finished => return 0.0,
        };

        for i in 0..self.channels.len() {
            let (note_on, note_off, note_cut) = {
                let ch = &mut self.channels[i];
                (
                    ch.pending_note_on.take(),
                    core::mem::take(&mut ch.pending_note_off),
                    core::mem::take(&mut ch.pending_note_cut),
                )
            };

            let ch = &self.channels[i];
            let has_vol_env = ch
                .instrument
                .and_then(|idx| self.module.instruments.get(idx))
                .is_some_and(|ins| ins.volume_envelope.enabled);
            let released_without_vol_env = ch.key_off && !has_vol_env;

            let (vol, pan) = self.effective_vol_pan(ch, None, None);
            let silenced = self.is_channel_silenced(i, ch);
            let eff_vol = if silenced { 0.0 } else { vol * fade_gain };

            if note_cut {
                sink.note_cut(i);
            } else if note_off {
                sink.note_off(i);
            }

            if let Some(sample_offset) = note_on {
                if let (Some(inst_idx), Some(samp_idx)) = (ch.instrument, ch.sample) {
                    sink.note_on(
                        i,
                        VoiceNoteOn {
                            instrument_index: inst_idx,
                            sample_index: samp_idx,
                            note: ch.note,
                            frequency_hz: ch.frequency_hz as f32,
                            volume: eff_vol,
                            panning: pan,
                            sample_offset,
                        },
                    );
                }
            } else if ch.active && !note_cut {
                sink.set_pitch(i, ch.frequency_hz as f32);
                // Do not clobber hardware ADSR release with a zero-volume write immediately
                // after note_off when the instrument has no software volume envelope.
                if !released_without_vol_env {
                    sink.set_volume_pan(i, eff_vol, pan);
                }
            }
        }

        self.total_frames_rendered = self.total_frames_rendered.saturating_add(tick_frames);
        if self.total_frames_rendered >= self.max_frames {
            self.phase = PlayPhase::Finished;
        }

        dt
    }

    /// Renders stereo planar `f32` audio using only embedded module samples.
    pub fn render_f32_planar(&mut self, left: &mut [f32], right: &mut [f32]) -> usize {
        self.render_f32_planar_with_bank(left, right, &EmptySampleBank)
    }

    /// Renders stereo planar `f32` audio, resolving any [`SampleData::External`] waveforms
    /// through `bank`.
    pub fn render_f32_planar_with_bank<B: ExternalSampleBank>(
        &mut self,
        left: &mut [f32],
        right: &mut [f32],
        bank: &B,
    ) -> usize {
        let frames = left.len().min(right.len());
        let mut produced = 0usize;
        let ch_scale = 1.0_f32 / ((self.channels.len().max(1) as f32) * 0.5).max(1.0);
        let master_gain = self.config.master_gain * ch_scale;

        while produced < frames && self.phase != PlayPhase::Finished {
            let max_rem = self.max_frames.saturating_sub(self.total_frames_rendered);
            if max_rem == 0 {
                self.phase = PlayPhase::Finished;
                break;
            }

            if self.samples_until_tick <= 0.0 {
                if matches!(self.phase, PlayPhase::Playing | PlayPhase::FadingOut) {
                    self.process_tick();
                }
                self.samples_until_tick += self.samples_per_tick();
            }

            if self.phase == PlayPhase::FadingOut && self.fade_total_frames == 0 {
                self.faded_out = true;
                self.phase = PlayPhase::Tail;
            }
            if self.phase == PlayPhase::Tail && self.tail_remaining_frames == 0 {
                self.phase = PlayPhase::Finished;
                break;
            }

            let tick_rem = ceil_usize(self.samples_until_tick).max(1);
            let phase_rem = match self.phase {
                PlayPhase::Playing => u64::MAX,
                PlayPhase::FadingOut => self
                    .fade_total_frames
                    .saturating_sub(self.fade_elapsed_frames),
                PlayPhase::Tail => self.tail_remaining_frames,
                PlayPhase::Finished => 0,
            };

            let block_len = (frames - produced)
                .min(tick_rem)
                .min(max_rem.min(usize::MAX as u64) as usize)
                .min(phase_rem.min(usize::MAX as u64) as usize);
            if block_len == 0 {
                break;
            }

            let out_l = &mut left[produced..produced + block_len];
            let out_r = &mut right[produced..produced + block_len];
            out_l.fill(0.0);
            out_r.fill(0.0);

            self.mix_block(out_l, out_r, bank);

            match self.phase {
                PlayPhase::Playing => {
                    for i in 0..block_len {
                        out_l[i] = (out_l[i] * master_gain).clamp(-1.0, 1.0);
                        out_r[i] = (out_r[i] * master_gain).clamp(-1.0, 1.0);
                    }
                }
                PlayPhase::FadingOut => {
                    let inv_fade = master_gain / (self.fade_total_frames as f32);
                    let start_rem = self
                        .fade_total_frames
                        .saturating_sub(self.fade_elapsed_frames);
                    for i in 0..block_len {
                        let rem = start_rem.saturating_sub(i as u64);
                        let scale = (rem as f32) * inv_fade;
                        out_l[i] = (out_l[i] * scale).clamp(-1.0, 1.0);
                        out_r[i] = (out_r[i] * scale).clamp(-1.0, 1.0);
                    }
                    self.fade_elapsed_frames =
                        self.fade_elapsed_frames.saturating_add(block_len as u64);
                    if self.fade_elapsed_frames >= self.fade_total_frames {
                        self.faded_out = true;
                        self.phase = PlayPhase::Tail;
                    }
                }
                PlayPhase::Tail => {
                    let scale = if self.faded_out { 0.0 } else { master_gain };
                    if scale == 0.0 {
                        out_l.fill(0.0);
                        out_r.fill(0.0);
                    } else {
                        for i in 0..block_len {
                            out_l[i] = (out_l[i] * scale).clamp(-1.0, 1.0);
                            out_r[i] = (out_r[i] * scale).clamp(-1.0, 1.0);
                        }
                    }
                    self.tail_remaining_frames =
                        self.tail_remaining_frames.saturating_sub(block_len as u64);
                    if self.tail_remaining_frames == 0 {
                        self.phase = PlayPhase::Finished;
                    }
                }
                PlayPhase::Finished => {}
            }

            self.samples_until_tick -= block_len as f64;
            self.total_frames_rendered =
                self.total_frames_rendered.saturating_add(block_len as u64);
            produced += block_len;
        }

        produced
    }

    /// Renders interleaved stereo `f32` audio (`[L0, R0, ...]`) using embedded samples.
    pub fn render_f32_interleaved(&mut self, out: &mut [f32]) -> usize {
        self.render_f32_interleaved_with_bank(out, &EmptySampleBank)
    }

    /// Renders interleaved stereo `f32` audio (`[L0, R0, ...]`) using `bank` for external samples.
    pub fn render_f32_interleaved_with_bank<B: ExternalSampleBank>(
        &mut self,
        out: &mut [f32],
        bank: &B,
    ) -> usize {
        let frames = out.len() / 2;
        let mut lbuf = [0.0f32; 256];
        let mut rbuf = [0.0f32; 256];
        let mut done = 0usize;
        while done < frames && !self.is_finished() {
            let chunk = (frames - done).min(256);
            let n = self.render_f32_planar_with_bank(&mut lbuf[..chunk], &mut rbuf[..chunk], bank);
            if n == 0 {
                break;
            }
            for i in 0..n {
                out[(done + i) * 2] = lbuf[i];
                out[(done + i) * 2 + 1] = rbuf[i];
            }
            done += n;
        }
        done
    }

    /// Renders interleaved stereo 16-bit PCM (`[L0, R0, ...]`) using embedded samples.
    pub fn render_i16(&mut self, out: &mut [i16]) -> usize {
        self.render_i16_with_bank(out, &EmptySampleBank)
    }

    /// Renders interleaved stereo 16-bit PCM (`[L0, R0, ...]`) using `bank` for external samples.
    pub fn render_i16_with_bank<B: ExternalSampleBank>(
        &mut self,
        out: &mut [i16],
        bank: &B,
    ) -> usize {
        let frames = out.len() / 2;
        let mut lbuf = [0.0f32; 256];
        let mut rbuf = [0.0f32; 256];
        let mut done = 0usize;
        while done < frames && !self.is_finished() {
            let chunk = (frames - done).min(256);
            let n = self.render_f32_planar_with_bank(&mut lbuf[..chunk], &mut rbuf[..chunk], bank);
            if n == 0 {
                break;
            }
            for i in 0..n {
                out[(done + i) * 2] = (lbuf[i] * 32767.0).clamp(-32768.0, 32767.0) as i16;
                out[(done + i) * 2 + 1] = (rbuf[i] * 32767.0).clamp(-32768.0, 32767.0) as i16;
            }
            done += n;
        }
        done
    }

    /// Renders the entire module to interleaved stereo `i16` PCM until completion or `max_seconds`.
    pub fn render_all(&mut self) -> Result<RenderResult> {
        self.render_all_with_bank(&EmptySampleBank)
    }

    /// Renders the entire module using `bank` for any external samples.
    pub fn render_all_with_bank<B: ExternalSampleBank>(&mut self, bank: &B) -> Result<RenderResult> {
        let mut samples = Vec::new();
        let mut chunk = [0i16; 1024];
        while !self.is_finished() {
            let n = self.render_i16_with_bank(&mut chunk, bank);
            if n == 0 {
                break;
            }
            samples.extend_from_slice(&chunk[..n * 2]);
        }
        let frames = samples.len() / 2;
        Ok(RenderResult {
            samples,
            sample_rate: self.config.sample_rate,
            frames,
            loops_completed: self.loops_completed,
            faded_out: self.faded_out,
            ended_naturally: self.ended_naturally,
        })
    }

    #[inline]
    fn samples_per_tick(&self) -> f64 {
        f64::from(self.config.sample_rate) * 2.5 / f64::from(self.bpm.max(32))
    }

    #[inline]
    fn is_channel_silenced(&self, idx: usize, ch: &ChannelState) -> bool {
        if let Some(solo) = self.solo_channel {
            solo != idx
        } else {
            ch.muted
        }
    }

    fn effective_vol_pan(
        &self,
        ch: &ChannelState,
        ext_default_vol: Option<u8>,
        ext_default_pan: Option<u8>,
    ) -> (f32, f32) {
        let raw_vol = if ch.volume_from_sample {
            ext_default_vol.map_or(ch.volume, |v| i16::from(v.min(64)))
        } else {
            ch.volume
        };
        let raw_pan = if ch.panning_from_sample {
            ext_default_pan.unwrap_or(ch.panning)
        } else {
            ch.panning
        };

        let mut vol = (raw_vol.clamp(0, 64) as f32) / 64.0;
        vol *= (self.global_volume.min(64) as f32) / 64.0;
        vol *= (ch.fadeout as f32) / 32768.0;

        let mut pan = (raw_pan as f32) / 255.0;

        if let Some(inst_idx) = ch.instrument {
            if let Some(inst) = self.module.instruments.get(inst_idx) {
                if inst.volume_envelope.enabled {
                    vol *= inst.volume_envelope.evaluate(ch.vol_env_tick) / 64.0;
                }
                if inst.panning_envelope.enabled {
                    let env_pan = inst.panning_envelope.evaluate(ch.pan_env_tick);
                    let delta = (env_pan - 32.0) / 32.0;
                    pan = (pan + delta * (0.5 - (pan - 0.5).abs())).clamp(0.0, 1.0);
                }
            }
        }
        (vol.clamp(0.0, 1.0), pan.clamp(0.0, 1.0))
    }

    fn process_tick(&mut self) {
        if !self.started {
            self.started = true;
            self.tick = 0;
            self.process_row();
            // Clear env_just_reset flags without advancing tick-0 envelopes on Row 0.
            for ch in &mut self.channels {
                ch.env_just_reset = false;
            }
            return;
        }

        self.tick += 1;
        if self.tick >= self.speed {
            self.tick = 0;
            self.advance_row();
            if matches!(self.phase, PlayPhase::Playing | PlayPhase::FadingOut) {
                self.process_row();
            }
        } else {
            self.process_subtick_effects();
        }
        self.advance_envelopes();
    }

    fn advance_row(&mut self) {
        if let Some(jump_ord) = self.pending_jump_order.take() {
            let break_row = self.pending_break_row.take().unwrap_or(0);
            if jump_ord <= self.order_idx {
                self.on_song_loop();
            }
            if jump_ord < self.module.order_table.len() {
                self.order_idx = jump_ord;
                self.row_idx = break_row;
            } else {
                self.on_song_end();
            }
            return;
        }

        if let Some(break_row) = self.pending_break_row.take() {
            self.order_idx += 1;
            self.row_idx = break_row;
            if self.order_idx >= self.module.order_table.len() {
                self.on_song_end();
            }
            return;
        }

        let pat_rows = self
            .module
            .order_table
            .get(self.order_idx)
            .and_then(|&p| self.module.patterns.get(p as usize))
            .map_or(64usize, |p| p.rows as usize);

        self.row_idx += 1;
        if self.row_idx >= pat_rows {
            self.row_idx = 0;
            self.order_idx += 1;
            if self.order_idx >= self.module.order_table.len() {
                self.on_song_end();
            }
        }
    }

    fn on_song_end(&mut self) {
        self.loops_completed += 1;
        if self.loops_completed > self.config.target_loops {
            self.ended_naturally = true;
            if self.config.target_loops == 0 || self.fade_total_frames == 0 {
                self.phase = PlayPhase::Tail;
            } else {
                self.phase = PlayPhase::FadingOut;
            }
        } else {
            let restart = (self.module.restart_position as usize)
                .min(self.module.order_table.len().saturating_sub(1));
            self.order_idx = restart;
            self.row_idx = 0;
        }
    }

    fn on_song_loop(&mut self) {
        self.loops_completed += 1;
        if self.loops_completed > self.config.target_loops && self.phase == PlayPhase::Playing {
            self.ended_naturally = true;
            if self.fade_total_frames > 0 {
                self.phase = PlayPhase::FadingOut;
            } else {
                self.phase = PlayPhase::Tail;
            }
        }
    }

    fn process_row(&mut self) {
        let Some(&pat_idx) = self.module.order_table.get(self.order_idx) else {
            return;
        };
        let (row, num_ch) = {
            let Some(pat) = self.module.patterns.get(pat_idx as usize) else {
                return;
            };
            (
                self.row_idx.min((pat.rows as usize).saturating_sub(1)),
                self.channels.len().min(pat.channels as usize),
            )
        };

        for ch_idx in 0..num_ch {
            let cell = self.module.patterns[pat_idx as usize]
                .cell(row, ch_idx)
                .copied()
                .unwrap_or_default();
            self.apply_row_cell(ch_idx, cell);
        }
    }

    fn apply_row_cell(&mut self, ch_idx: usize, cell: PatternCell) {
        let is_tone_porta = cell.effect == 0x03 || cell.effect == 0x05;
        let freq_mode = self.module.frequency_mode;

        // Restore base pitch when an arpeggio (0xy) or vibrato (4xy/6xy) was active on the
        // previous row, so pitch never stays permanently detuned after the effect ends.
        let prev_fx = self.channels[ch_idx].effect;
        let prev_param = self.channels[ch_idx].effect_param;
        let prev_pitch_mod =
            (prev_fx == 0x00 && prev_param != 0) || prev_fx == 0x04 || prev_fx == 0x06;
        if prev_pitch_mod && self.channels[ch_idx].active {
            let note = self.channels[ch_idx].note;
            let (_, _, c4) = self.current_sample_tuning(ch_idx, note);
            let ch = &mut self.channels[ch_idx];
            ch.frequency_hz = channel_base_hz(ch, freq_mode, c4);
        }

        // 1. Instrument change (or note-without-instrument sample-map update for multi-sample XM)
        if cell.instrument > 0 {
            let inst_idx = (cell.instrument as usize).saturating_sub(1);
            if let Some(inst) = self.module.instruments.get(inst_idx) {
                let ch = &mut self.channels[ch_idx];
                ch.instrument = Some(inst_idx);
                let note_for_map = match cell.note {
                    Note::Pitch(n) => n,
                    _ => {
                        if ch.note == 0 {
                            49
                        } else {
                            ch.note
                        }
                    }
                };
                if let Some(s_idx) = inst.sample_index_for_note(note_for_map) {
                    ch.sample = Some(s_idx);
                    if let Some(s) = inst.samples.get(s_idx) {
                        ch.volume = i16::from(s.volume.min(64));
                        ch.volume_from_sample = true;
                        if self.module.format == crate::ir::Format::Xm {
                            ch.panning = s.panning;
                            ch.panning_from_sample = true;
                        }
                    }
                }
                ch.vol_env_tick = 0;
                ch.pan_env_tick = 0;
                ch.env_just_reset = true;
                ch.fadeout = 32768;
                ch.key_off = false;
            }
        } else if let Note::Pitch(n) = cell.note {
            if let Some(inst_idx) = self.channels[ch_idx].instrument {
                if let Some(inst) = self.module.instruments.get(inst_idx) {
                    if let Some(s_idx) = inst.sample_index_for_note(n) {
                        self.channels[ch_idx].sample = Some(s_idx);
                    }
                }
            }
        }

        // 2. Note trigger / key-off / note-cut
        match cell.note {
            Note::Pitch(n) => {
                let (rel_note, finetune, c4_speed) = self.current_sample_tuning(ch_idx, n);
                let semi = ((f64::from(n) - 1.0)
                    + f64::from(rel_note)
                    + f64::from(finetune) / 128.0)
                    .clamp(MIN_SEMITONE, MAX_SEMITONE);
                let period = semitone_to_amiga_period(semi);
                let ch = &mut self.channels[ch_idx];
                ch.note = n;
                if is_tone_porta && ch.active {
                    ch.target_semitone = semi;
                    ch.target_period = period;
                } else {
                    ch.base_semitone = semi;
                    ch.target_semitone = semi;
                    ch.base_period = period;
                    ch.target_period = period;
                    ch.frequency_hz = channel_base_hz(ch, freq_mode, c4_speed);
                    let offset = if cell.effect == 0x09 {
                        u32::from(cell.effect_param) * 256
                    } else {
                        0
                    };
                    ch.sample_pos = f64::from(offset);
                    ch.ping_pong_reverse = false;
                    ch.active = true;
                    ch.key_off = false;
                    ch.vol_env_tick = 0;
                    ch.pan_env_tick = 0;
                    ch.env_just_reset = true;
                    ch.fadeout = 32768;
                    ch.pending_note_on = Some(offset);
                }
            }
            Note::KeyOff => {
                let ch = &mut self.channels[ch_idx];
                ch.key_off = true;
                ch.pending_note_off = true;
                let has_vol_env = ch
                    .instrument
                    .and_then(|i| self.module.instruments.get(i))
                    .is_some_and(|ins| ins.volume_envelope.enabled);
                if !has_vol_env {
                    ch.volume = 0;
                    ch.volume_from_sample = false;
                }
            }
            Note::NoteCut => {
                let ch = &mut self.channels[ch_idx];
                ch.active = false;
                ch.volume = 0;
                ch.volume_from_sample = false;
                ch.pending_note_cut = true;
            }
            Note::None => {}
        }

        // 3. Volume column (XM)
        let ch = &mut self.channels[ch_idx];
        ch.vol_col = cell.volume;
        match cell.volume {
            0x10..=0x50 => {
                ch.volume = i16::from(cell.volume - 0x10);
                ch.volume_from_sample = false;
            }
            0x80..=0x8F => {
                ch.volume = (ch.volume - i16::from(cell.volume & 0x0F)).max(0);
                ch.volume_from_sample = false;
            }
            0x90..=0x9F => {
                ch.volume = (ch.volume + i16::from(cell.volume & 0x0F)).min(64);
                ch.volume_from_sample = false;
            }
            0xC0..=0xCF => {
                ch.panning = (cell.volume & 0x0F) * 17;
                ch.panning_from_sample = false;
            }
            _ => {}
        }

        // 4. Effect command (tick-0 effects + parameter memory)
        ch.effect = cell.effect;
        ch.effect_param = cell.effect_param;
        let param = cell.effect_param;
        match cell.effect {
            0x00 => {
                ch.arpeggio_param = param;
            }
            0x01 => {
                if param > 0 {
                    ch.porta_up_mem = param;
                }
            }
            0x02 => {
                if param > 0 {
                    ch.porta_down_mem = param;
                }
            }
            0x03 => {
                if param > 0 {
                    ch.tone_porta_speed = param;
                }
            }
            0x04 => {
                if (param >> 4) > 0 {
                    ch.vibrato_speed = param >> 4;
                }
                if (param & 0x0F) > 0 {
                    ch.vibrato_depth = param & 0x0F;
                }
            }
            0x05 | 0x06 | 0x0A => {
                if param > 0 {
                    ch.vol_slide_mem = param;
                }
            }
            0x08 => {
                ch.panning = param;
                ch.panning_from_sample = false;
            }
            0x0B => {
                self.pending_jump_order = Some(param as usize);
            }
            0x0C => {
                ch.volume = i16::from(param.min(64));
                ch.volume_from_sample = false;
            }
            0x0D => {
                let bcd_row = ((param >> 4) as usize) * 10 + ((param & 0x0F) as usize);
                self.pending_break_row = Some(bcd_row);
            }
            0x0E => {
                let sub = param >> 4;
                let val = param & 0x0F;
                match sub {
                    0x1 => {
                        let note = self.channels[ch_idx].note;
                        let (_, _, c4) = self.current_sample_tuning(ch_idx, note);
                        slide_pitch_up(&mut self.channels[ch_idx], freq_mode, f64::from(val), c4);
                    }
                    0x2 => {
                        let note = self.channels[ch_idx].note;
                        let (_, _, c4) = self.current_sample_tuning(ch_idx, note);
                        slide_pitch_down(
                            &mut self.channels[ch_idx],
                            freq_mode,
                            f64::from(val),
                            c4,
                        );
                    }
                    0xA => {
                        ch.volume = (ch.volume + i16::from(val)).min(64);
                        ch.volume_from_sample = false;
                    }
                    0xB => {
                        ch.volume = (ch.volume - i16::from(val)).max(0);
                        ch.volume_from_sample = false;
                    }
                    0xC if val == 0 => {
                        ch.volume = 0;
                        ch.volume_from_sample = false;
                        ch.pending_note_cut = true;
                    }
                    _ => {}
                }
            }
            0x0F => {
                if param > 0 && param < 0x20 {
                    self.speed = param;
                } else if param >= 0x20 {
                    self.bpm = u16::from(param);
                }
            }
            0x10 => {
                // XM 'Gxx': Set global volume
                self.global_volume = param.min(64);
            }
            0x21 => {
                // XM 'X1x'/'X2x' & S3M 'FEx'/'EEx': Extra-fine portamento (1/4 unit)
                let sub = param >> 4;
                let val = param & 0x0F;
                match sub {
                    0x1 => {
                        let note = self.channels[ch_idx].note;
                        let (_, _, c4) = self.current_sample_tuning(ch_idx, note);
                        slide_pitch_up(
                            &mut self.channels[ch_idx],
                            freq_mode,
                            f64::from(val) * 0.25,
                            c4,
                        );
                    }
                    0x2 => {
                        let note = self.channels[ch_idx].note;
                        let (_, _, c4) = self.current_sample_tuning(ch_idx, note);
                        slide_pitch_down(
                            &mut self.channels[ch_idx],
                            freq_mode,
                            f64::from(val) * 0.25,
                            c4,
                        );
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }

    fn process_subtick_effects(&mut self) {
        let num_ch = self.channels.len();
        let freq_mode = self.module.frequency_mode;

        for ch_idx in 0..num_ch {
            let (vol_col, fx, param, note) = {
                let ch = &self.channels[ch_idx];
                (ch.vol_col, ch.effect, ch.effect_param, ch.note)
            };

            // Volume column slides
            match vol_col {
                0x60..=0x6F => {
                    let ch = &mut self.channels[ch_idx];
                    ch.volume = (ch.volume - i16::from(vol_col & 0x0F)).max(0);
                    ch.volume_from_sample = false;
                }
                0x70..=0x7F => {
                    let ch = &mut self.channels[ch_idx];
                    ch.volume = (ch.volume + i16::from(vol_col & 0x0F)).min(64);
                    ch.volume_from_sample = false;
                }
                _ => {}
            }

            let needs_tuning =
                (fx == 0x00 && param != 0) || matches!(fx, 0x01..=0x06);
            let c4 = if needs_tuning {
                self.current_sample_tuning(ch_idx, note).2
            } else {
                8363
            };

            let ch = &mut self.channels[ch_idx];
            match fx {
                0x00 if param != 0 => {
                    let offset = match self.tick % 3 {
                        1 => f64::from(ch.arpeggio_param >> 4),
                        2 => f64::from(ch.arpeggio_param & 0x0F),
                        _ => 0.0,
                    };
                    ch.frequency_hz = match freq_mode {
                        FrequencyMode::Linear => semitone_to_hz(ch.base_semitone + offset, c4),
                        FrequencyMode::Amiga => {
                            amiga_period_to_hz(ch.base_period, c4) * pow2_f64(offset / 12.0)
                        }
                    };
                }
                0x01 => {
                    slide_pitch_up(ch, freq_mode, f64::from(ch.porta_up_mem), c4);
                }
                0x02 => {
                    slide_pitch_down(ch, freq_mode, f64::from(ch.porta_down_mem), c4);
                }
                0x03 => {
                    apply_tone_porta(ch, freq_mode, c4);
                }
                0x04 => {
                    apply_vibrato(ch, freq_mode, c4);
                }
                0x05 => {
                    apply_tone_porta(ch, freq_mode, c4);
                    apply_vol_slide(ch);
                }
                0x06 => {
                    apply_vibrato(ch, freq_mode, c4);
                    apply_vol_slide(ch);
                }
                0x0A => {
                    apply_vol_slide(ch);
                }
                0x0E => {
                    let sub = param >> 4;
                    let val = param & 0x0F;
                    if sub == 0xC && self.tick == val {
                        ch.volume = 0;
                        ch.volume_from_sample = false;
                        ch.pending_note_cut = true;
                    }
                }
                0x22 => {
                    // S3M T0x (tempo slide down) / T1x (tempo slide up), clamped to 32..=255.
                    let sub = param >> 4;
                    let val = u16::from(param & 0x0F);
                    if sub == 0 {
                        self.bpm = self.bpm.saturating_sub(val).max(32);
                    } else if sub == 1 {
                        self.bpm = self.bpm.saturating_add(val).min(255);
                    }
                }
                _ => {}
            }
        }
    }

    fn advance_envelopes(&mut self) {
        for ch in &mut self.channels {
            if ch.env_just_reset {
                ch.env_just_reset = false;
                continue;
            }
            if !ch.active {
                continue;
            }
            let Some(inst_idx) = ch.instrument else {
                continue;
            };
            let Some(inst) = self.module.instruments.get(inst_idx) else {
                continue;
            };

            if ch.key_off && inst.volume_fadeout > 0 {
                ch.fadeout = ch.fadeout.saturating_sub(inst.volume_fadeout);
            }

            if inst.volume_envelope.enabled {
                advance_env_tick(&inst.volume_envelope, &mut ch.vol_env_tick, ch.key_off);
            }
            if inst.panning_envelope.enabled {
                advance_env_tick(&inst.panning_envelope, &mut ch.pan_env_tick, ch.key_off);
            }
        }
    }

    fn current_sample_tuning(&self, ch_idx: usize, note: u8) -> (i8, i8, u32) {
        let ch = &self.channels[ch_idx];
        let Some(inst_idx) = ch.instrument else {
            return (0, 0, 8363);
        };
        let Some(inst) = self.module.instruments.get(inst_idx) else {
            return (0, 0, 8363);
        };
        let samp_idx = ch
            .sample
            .or_else(|| inst.sample_index_for_note(note.max(1)))
            .unwrap_or(0);
        if let Some(s) = inst.samples.get(samp_idx) {
            (s.relative_note, s.finetune, s.c4_speed.max(1000))
        } else {
            (0, 0, 8363)
        }
    }

    /// Mixes a tick-bounded sub-block in a channel-outer, sample-inner loop.
    ///
    /// Resolves instruments, samples, external sample banks, envelopes, gains, and
    /// resampling step once per channel per block rather than once per output sample.
    fn mix_block<B: ExternalSampleBank>(&mut self, out_l: &mut [f32], out_r: &mut [f32], bank: &B) {
        let block_len = out_l.len();
        let sr = f64::from(self.config.sample_rate);
        let interp = self.config.linear_interpolation;

        for ch_idx in 0..self.channels.len() {
            if !self.channels[ch_idx].active {
                continue;
            }
            let (inst_idx, samp_idx) = match (
                self.channels[ch_idx].instrument,
                self.channels[ch_idx].sample,
            ) {
                (Some(i), Some(s)) => (i, s),
                _ => continue,
            };
            let Some(sample) = self
                .module
                .instruments
                .get(inst_idx)
                .and_then(|ins| ins.samples.get(samp_idx))
            else {
                continue;
            };

            let silenced = self.is_channel_silenced(ch_idx, &self.channels[ch_idx]);
            let base_step = self.channels[ch_idx].frequency_hz / sr;

            match &sample.data {
                SampleData::External => {
                    if let Some(ext) = bank.resolve_sample(inst_idx, samp_idx, &sample.name) {
                        let (vol, pan) =
                            self.effective_vol_pan(&self.channels[ch_idx], ext.volume, ext.panning);
                        let (gain_l, gain_r) = if silenced {
                            (0.0, 0.0)
                        } else {
                            (vol * (1.0 - pan), vol * pan)
                        };
                        let ext_step = if ext.sample_rate > 0 && sample.c4_speed > 0 {
                            base_step * f64::from(ext.sample_rate) / f64::from(sample.c4_speed)
                        } else {
                            base_step
                        };
                        let ch = &mut self.channels[ch_idx];
                        mix_pcm_block(
                            ext.pcm,
                            ext.loop_start as usize,
                            ext.loop_length as usize,
                            ext.loop_mode,
                            &mut ch.sample_pos,
                            &mut ch.ping_pong_reverse,
                            &mut ch.active,
                            ext_step,
                            interp,
                            gain_l,
                            gain_r,
                            out_l,
                            out_r,
                            block_len,
                        );
                    }
                }
                SampleData::Pcm8(pcm) => {
                    let (vol, pan) = self.effective_vol_pan(&self.channels[ch_idx], None, None);
                    let (gain_l, gain_r) = if silenced {
                        (0.0, 0.0)
                    } else {
                        (vol * (1.0 - pan), vol * pan)
                    };
                    let ch = &mut self.channels[ch_idx];
                    mix_pcm_block(
                        pcm,
                        sample.loop_start as usize,
                        sample.loop_length as usize,
                        sample.loop_mode,
                        &mut ch.sample_pos,
                        &mut ch.ping_pong_reverse,
                        &mut ch.active,
                        base_step,
                        interp,
                        gain_l,
                        gain_r,
                        out_l,
                        out_r,
                        block_len,
                    );
                }
                SampleData::Pcm16(pcm) => {
                    let (vol, pan) = self.effective_vol_pan(&self.channels[ch_idx], None, None);
                    let (gain_l, gain_r) = if silenced {
                        (0.0, 0.0)
                    } else {
                        (vol * (1.0 - pan), vol * pan)
                    };
                    let ch = &mut self.channels[ch_idx];
                    mix_pcm_block(
                        pcm,
                        sample.loop_start as usize,
                        sample.loop_length as usize,
                        sample.loop_mode,
                        &mut ch.sample_pos,
                        &mut ch.ping_pong_reverse,
                        &mut ch.active,
                        base_step,
                        interp,
                        gain_l,
                        gain_r,
                        out_l,
                        out_r,
                        block_len,
                    );
                }
            }
        }
    }
}

fn advance_env_tick(env: &crate::ir::Envelope, tick: &mut u16, key_off: bool) {
    if !key_off {
        if let Some(sus) = env.sustain_point {
            if let Some(pt) = env.points.get(sus as usize) {
                if *tick == pt.tick {
                    return;
                }
            }
        }
    }
    *tick = tick.saturating_add(1);
    if let (Some(ls), Some(le)) = (env.loop_start, env.loop_end) {
        if let (Some(start_pt), Some(end_pt)) =
            (env.points.get(ls as usize), env.points.get(le as usize))
        {
            if *tick >= end_pt.tick {
                *tick = start_pt.tick;
            }
        }
    }
}

#[inline]
fn semitone_to_hz(semitone: f64, c4_speed: u32) -> f64 {
    let s = semitone.clamp(MIN_SEMITONE, MAX_SEMITONE);
    // Note 49 (semitone index 48.0) is C-4 -> c4_speed Hz.
    f64::from(c4_speed) * pow2_f64((s - 48.0) / 12.0)
}

#[inline]
fn semitone_to_amiga_period(semitone: f64) -> f64 {
    let s = semitone.clamp(MIN_SEMITONE, MAX_SEMITONE);
    (AMIGA_C4_PERIOD * pow2_f64((48.0 - s) / 12.0)).clamp(MIN_AMIGA_PERIOD, MAX_AMIGA_PERIOD)
}

#[inline]
fn amiga_period_to_hz(period: f64, c4_speed: u32) -> f64 {
    let p = period.clamp(MIN_AMIGA_PERIOD, MAX_AMIGA_PERIOD);
    (AMIGA_C4_PERIOD * f64::from(c4_speed)) / p
}

#[inline]
fn channel_base_hz(ch: &ChannelState, mode: FrequencyMode, c4_speed: u32) -> f64 {
    match mode {
        FrequencyMode::Linear => semitone_to_hz(ch.base_semitone, c4_speed),
        FrequencyMode::Amiga => amiga_period_to_hz(ch.base_period, c4_speed),
    }
}

#[inline]
fn slide_pitch_up(ch: &mut ChannelState, mode: FrequencyMode, units: f64, c4_speed: u32) {
    match mode {
        FrequencyMode::Linear => {
            ch.base_semitone = (ch.base_semitone + units / 16.0).clamp(MIN_SEMITONE, MAX_SEMITONE);
            ch.frequency_hz = semitone_to_hz(ch.base_semitone, c4_speed);
        }
        FrequencyMode::Amiga => {
            ch.base_period = (ch.base_period - units).clamp(MIN_AMIGA_PERIOD, MAX_AMIGA_PERIOD);
            ch.frequency_hz = amiga_period_to_hz(ch.base_period, c4_speed);
        }
    }
}

#[inline]
fn slide_pitch_down(ch: &mut ChannelState, mode: FrequencyMode, units: f64, c4_speed: u32) {
    match mode {
        FrequencyMode::Linear => {
            ch.base_semitone = (ch.base_semitone - units / 16.0).clamp(MIN_SEMITONE, MAX_SEMITONE);
            ch.frequency_hz = semitone_to_hz(ch.base_semitone, c4_speed);
        }
        FrequencyMode::Amiga => {
            ch.base_period = (ch.base_period + units).clamp(MIN_AMIGA_PERIOD, MAX_AMIGA_PERIOD);
            ch.frequency_hz = amiga_period_to_hz(ch.base_period, c4_speed);
        }
    }
}

#[inline]
fn apply_tone_porta(ch: &mut ChannelState, mode: FrequencyMode, c4_speed: u32) {
    match mode {
        FrequencyMode::Linear => {
            let step = f64::from(ch.tone_porta_speed) / 16.0;
            if ch.base_semitone < ch.target_semitone {
                ch.base_semitone = (ch.base_semitone + step).min(ch.target_semitone);
            } else if ch.base_semitone > ch.target_semitone {
                ch.base_semitone = (ch.base_semitone - step).max(ch.target_semitone);
            }
            ch.base_semitone = ch.base_semitone.clamp(MIN_SEMITONE, MAX_SEMITONE);
            ch.frequency_hz = semitone_to_hz(ch.base_semitone, c4_speed);
        }
        FrequencyMode::Amiga => {
            let step = f64::from(ch.tone_porta_speed);
            if ch.base_period < ch.target_period {
                ch.base_period = (ch.base_period + step).min(ch.target_period);
            } else if ch.base_period > ch.target_period {
                ch.base_period = (ch.base_period - step).max(ch.target_period);
            }
            ch.base_period = ch.base_period.clamp(MIN_AMIGA_PERIOD, MAX_AMIGA_PERIOD);
            ch.frequency_hz = amiga_period_to_hz(ch.base_period, c4_speed);
        }
    }
}

#[inline]
fn apply_vibrato(ch: &mut ChannelState, mode: FrequencyMode, c4_speed: u32) {
    let idx = (ch.vibrato_phase & 31) as usize;
    let amp = f64::from(VIBRATO_SINE[idx]) / 255.0;
    let sign = if (ch.vibrato_phase & 32) != 0 {
        -1.0
    } else {
        1.0
    };
    match mode {
        FrequencyMode::Linear => {
            let delta = sign * amp * f64::from(ch.vibrato_depth) / 8.0;
            ch.frequency_hz = semitone_to_hz(ch.base_semitone + delta, c4_speed);
        }
        FrequencyMode::Amiga => {
            let delta_period = sign * amp * f64::from(ch.vibrato_depth) * 2.0;
            ch.frequency_hz = amiga_period_to_hz(ch.base_period + delta_period, c4_speed);
        }
    }
    ch.vibrato_phase = ch.vibrato_phase.wrapping_add(ch.vibrato_speed);
}

#[inline]
fn apply_vol_slide(ch: &mut ChannelState) {
    let up = i16::from(ch.vol_slide_mem >> 4);
    let down = i16::from(ch.vol_slide_mem & 0x0F);
    if up > 0 {
        ch.volume = (ch.volume + up).min(64);
    } else {
        ch.volume = (ch.volume - down).max(0);
    }
    ch.volume_from_sample = false;
}

trait PcmSample: Copy {
    fn to_norm_f32(self) -> f32;
}

impl PcmSample for i8 {
    #[inline]
    fn to_norm_f32(self) -> f32 {
        f32::from(self) * (1.0 / 128.0)
    }
}

impl PcmSample for i16 {
    #[inline]
    fn to_norm_f32(self) -> f32 {
        f32::from(self) * (1.0 / 32768.0)
    }
}

#[allow(clippy::too_many_arguments)]
fn mix_pcm_block<T: PcmSample>(
    pcm: &[T],
    loop_start: usize,
    loop_len: usize,
    loop_mode: LoopMode,
    pos: &mut f64,
    reverse: &mut bool,
    active: &mut bool,
    step: f64,
    interp: bool,
    gain_l: f32,
    gain_r: f32,
    out_l: &mut [f32],
    out_r: &mut [f32],
    block_len: usize,
) {
    let len = pcm.len();
    if len == 0 {
        *active = false;
        return;
    }

    let has_loop = loop_mode != LoopMode::None
        && loop_len > 0
        && loop_start < len
        && loop_start.saturating_add(loop_len) <= len;
    let loop_end = if has_loop { loop_start + loop_len } else { len };
    let silent = gain_l == 0.0 && gain_r == 0.0;

    for i in 0..block_len {
        let idx = (*pos) as usize;
        if idx >= len {
            *active = false;
            return;
        }
        if !silent {
            let s0 = pcm[idx].to_norm_f32();
            let sample_val = if interp {
                let next_idx = if has_loop && idx >= loop_start && idx < loop_end {
                    if idx + 1 < loop_end {
                        idx + 1
                    } else if loop_mode == LoopMode::Forward {
                        loop_start
                    } else {
                        // PingPong: reflect at loop_end - 1 without reading past loop_end.
                        idx
                    }
                } else if idx + 1 < len {
                    idx + 1
                } else {
                    idx
                };
                let s1 = pcm[next_idx].to_norm_f32();
                let frac = (*pos - (idx as f64)) as f32;
                s0 + (s1 - s0) * frac
            } else {
                s0
            };
            out_l[i] += sample_val * gain_l;
            out_r[i] += sample_val * gain_r;
        }
        advance_sample_pos(
            len,
            loop_start,
            loop_len,
            loop_mode,
            has_loop,
            pos,
            reverse,
            active,
            step,
        );
        if !*active {
            return;
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn advance_sample_pos(
    len: usize,
    loop_start: usize,
    loop_len: usize,
    loop_mode: LoopMode,
    has_loop: bool,
    pos: &mut f64,
    reverse: &mut bool,
    active: &mut bool,
    step: f64,
) {
    if !step.is_finite() || step <= 0.0 {
        return;
    }
    if !has_loop {
        *pos += step;
        if *pos >= (len as f64) {
            *active = false;
        }
        return;
    }

    let ls = loop_start as f64;
    let le = (loop_start + loop_len) as f64;
    let ll = loop_len as f64;

    match loop_mode {
        LoopMode::Forward => {
            *pos += step;
            if *pos >= le {
                let over = *pos - ls;
                let rem = over - floor_nonneg_f64(over / ll) * ll;
                *pos = ls + rem;
                // Guard against FP rounding leaving *pos at or past le.
                if *pos >= le || *pos < ls {
                    *pos = ls;
                }
            }
        }
        LoopMode::PingPong => {
            if loop_len <= 1 {
                *pos = ls;
                *reverse = false;
                return;
            }
            if !*reverse && *pos < ls {
                *pos += step;
                if *pos < le - 1.0 {
                    return;
                }
            }
            // O(1) triangle-wave reflection over [ls, le - 1.0] for arbitrary step sizes.
            let span = (loop_len - 1) as f64;
            let period = 2.0 * span;
            let mut phase = if *reverse {
                (period - (*pos - ls).clamp(0.0, span)) + step
            } else {
                (*pos - ls) + step
            };
            if phase >= period {
                phase -= floor_nonneg_f64(phase / period) * period;
            }
            if phase < 0.0 || !phase.is_finite() {
                phase = 0.0;
            }
            if phase <= span {
                *pos = ls + phase;
                *reverse = false;
            } else {
                *pos = ls + (period - phase);
                *reverse = true;
            }
            if *pos < ls {
                *pos = ls;
            } else if *pos >= le {
                *pos = le - 1.0;
            }
        }
        LoopMode::None => {}
    }
}
