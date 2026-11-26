// SPDX-License-Identifier: MIT OR Apache-2.0

//! Hardware-neutral tracker playback engine and software PCM mixer.

use alloc::vec::Vec;

use crate::bank::{EmptySampleBank, ExternalSampleBank, VoiceNoteOn, VoiceSink};
use crate::error::{Error, Result};
use crate::ir::{LoopMode, Module, Note, PatternCell, SampleData};
use crate::math::{pow2_f64, VIBRATO_SINE};

/// Default output sample rate in Hz (`44100`).
pub const DEFAULT_SAMPLE_RATE: u32 = 44_100;

/// Configuration for [`TrackerPlayer`] rendering and fade-out.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RenderConfig {
    /// Output PCM sample rate in Hz (default `44100`).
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
        if self.sample_rate == 0 {
            return Err(Error::InvalidArgument("sample_rate must be non-zero"));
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
    frequency_hz: f64,
    sample_pos: f64,
    ping_pong_reverse: bool,
    volume: i16,  // 0..=64
    panning: u8,  // 0..=255
    vol_env_tick: u16,
    pan_env_tick: u16,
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
            frequency_hz: 0.0,
            sample_pos: 0.0,
            ping_pong_reverse: false,
            volume: 64,
            panning: default_pan,
            vol_env_tick: 0,
            pan_env_tick: 0,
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
    total_frames_rendered: usize,
    max_frames: usize,
    loops_completed: u32,
    phase: PlayPhase,
    fade_total_frames: usize,
    fade_elapsed_frames: usize,
    tail_remaining_frames: usize,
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
        let max_frames = (config.max_seconds * config.sample_rate as f64) as usize;
        let fade_total_frames = (config.fade_out_seconds * config.sample_rate as f64) as usize;
        let tail_frames = (config.tail_seconds * config.sample_rate as f64) as usize;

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
            total_frames_rendered: 0,
            max_frames: max_frames.max(1),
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
    pub fn config(&self) -> RenderConfig {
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
        self.total_frames_rendered = 0;
        self.loops_completed = 0;
        self.phase = if self.module.order_table.is_empty() || self.module.patterns.is_empty() {
            PlayPhase::Finished
        } else {
            PlayPhase::Playing
        };
        self.fade_elapsed_frames = 0;
        self.tail_remaining_frames =
            (self.config.tail_seconds * self.config.sample_rate as f64) as usize;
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
    pub fn loops_completed(&self) -> u32 {
        self.loops_completed
    }

    /// Returns `true` once playback has finished (naturally, after fade-out/tail, or at `max_seconds`).
    #[inline]
    #[must_use]
    pub fn is_finished(&self) -> bool {
        self.phase == PlayPhase::Finished
    }

    /// Captures a snapshot of all channels' current playback state.
    #[must_use]
    pub fn channel_snapshots(&self) -> Vec<ChannelSnapshot> {
        self.channels
            .iter()
            .enumerate()
            .map(|(i, ch)| {
                let (vol, pan) = self.effective_vol_pan(ch);
                ChannelSnapshot {
                    channel: i,
                    active: ch.active,
                    note: ch.note,
                    instrument: ch.instrument.map_or(0, |idx| (idx + 1) as u8),
                    volume: vol,
                    panning: pan,
                    frequency_hz: if ch.active { ch.frequency_hz as f32 } else { 0.0 },
                    muted: self.is_channel_silenced(i, ch),
                }
            })
            .collect()
    }

    /// Advances the sequencer by one tracker tick, emitting voice events to `sink`,
    /// and returns the duration of this tick in output samples (`sample_rate * 2.5 / bpm`).
    pub fn step_tick_to_sink<S: VoiceSink>(&mut self, sink: &mut S) -> f64 {
        if self.phase == PlayPhase::Finished {
            return 0.0;
        }
        self.process_tick();
        for i in 0..self.channels.len() {
            let ch = &mut self.channels[i];
            let note_on = ch.pending_note_on.take();
            let note_off = core::mem::take(&mut ch.pending_note_off);
            let note_cut = core::mem::take(&mut ch.pending_note_cut);

            let (vol, pan) = self.effective_vol_pan_raw(i);
            let silenced = self.is_channel_silenced(i, &self.channels[i]);
            let eff_vol = if silenced { 0.0 } else { vol };

            if note_cut {
                sink.note_cut(i);
            } else if note_off {
                sink.note_off(i);
            }

            if let Some(sample_offset) = note_on {
                let ch = &self.channels[i];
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
            } else if self.channels[i].active {
                sink.set_pitch(i, self.channels[i].frequency_hz as f32);
                sink.set_volume_pan(i, eff_vol, pan);
            }
        }
        self.samples_per_tick()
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
        let gain = self.config.master_gain * ch_scale;

        while produced < frames && self.phase != PlayPhase::Finished {
            if self.total_frames_rendered >= self.max_frames {
                self.phase = PlayPhase::Finished;
                break;
            }
            if self.samples_until_tick <= 0.0 {
                if matches!(self.phase, PlayPhase::Playing | PlayPhase::FadingOut) {
                    self.process_tick();
                }
                self.samples_until_tick += self.samples_per_tick();
            }

            let fade_gain = match self.phase {
                PlayPhase::Playing => 1.0_f32,
                PlayPhase::FadingOut => {
                    if self.fade_total_frames == 0 {
                        self.faded_out = true;
                        self.phase = PlayPhase::Tail;
                        0.0
                    } else {
                        let rem = self.fade_total_frames.saturating_sub(self.fade_elapsed_frames);
                        self.fade_elapsed_frames += 1;
                        if self.fade_elapsed_frames >= self.fade_total_frames {
                            self.faded_out = true;
                            self.phase = PlayPhase::Tail;
                        }
                        (rem as f32) / (self.fade_total_frames as f32)
                    }
                }
                PlayPhase::Tail => {
                    if self.tail_remaining_frames == 0 {
                        self.phase = PlayPhase::Finished;
                        break;
                    }
                    self.tail_remaining_frames -= 1;
                    if self.faded_out {
                        0.0
                    } else {
                        1.0
                    }
                }
                PlayPhase::Finished => break,
            };

            let (l, r) = self.mix_frame(bank);
            let scale = gain * fade_gain;
            left[produced] = (l * scale).clamp(-1.0, 1.0);
            right[produced] = (r * scale).clamp(-1.0, 1.0);

            self.samples_until_tick -= 1.0;
            self.total_frames_rendered += 1;
            produced += 1;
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
        (self.config.sample_rate as f64) * 2.5 / (self.bpm.max(32) as f64)
    }

    #[inline]
    fn is_channel_silenced(&self, idx: usize, ch: &ChannelState) -> bool {
        if let Some(solo) = self.solo_channel {
            solo != idx
        } else {
            ch.muted
        }
    }

    fn effective_vol_pan_raw(&self, ch_idx: usize) -> (f32, f32) {
        self.effective_vol_pan(&self.channels[ch_idx])
    }

    fn effective_vol_pan(&self, ch: &ChannelState) -> (f32, f32) {
        let mut vol = (ch.volume.clamp(0, 64) as f32) / 64.0;
        vol *= (self.global_volume.min(64) as f32) / 64.0;
        vol *= (ch.fadeout as f32) / 32768.0;

        let mut pan = (ch.panning as f32) / 255.0;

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

        // 1. Instrument change
        if cell.instrument > 0 {
            let inst_idx = (cell.instrument as usize).saturating_sub(1);
            if let Some(inst) = self.module.instruments.get(inst_idx) {
                let ch = &mut self.channels[ch_idx];
                ch.instrument = Some(inst_idx);
                let note_for_map = match cell.note {
                    Note::Pitch(n) => n,
                    _ => ch.note.max(49),
                };
                if let Some(s_idx) = inst.sample_index_for_note(note_for_map) {
                    ch.sample = Some(s_idx);
                    if let Some(s) = inst.samples.get(s_idx) {
                        ch.volume = s.volume.min(64) as i16;
                        if self.module.format == crate::ir::Format::Xm {
                            ch.panning = s.panning;
                        }
                    }
                }
                ch.vol_env_tick = 0;
                ch.pan_env_tick = 0;
                ch.fadeout = 32768;
                ch.key_off = false;
            }
        }

        // 2. Note trigger / key-off / note-cut
        match cell.note {
            Note::Pitch(n) => {
                let (rel_note, finetune, c4_speed) = self.current_sample_tuning(ch_idx, n);
                let semi = (n as f64 - 1.0) + (rel_note as f64) + (finetune as f64) / 128.0;
                let ch = &mut self.channels[ch_idx];
                ch.note = n;
                if is_tone_porta && ch.active {
                    ch.target_semitone = semi;
                } else {
                    ch.base_semitone = semi;
                    ch.target_semitone = semi;
                    ch.frequency_hz = semitone_to_hz(semi, c4_speed);
                    let offset = if cell.effect == 0x09 {
                        (cell.effect_param as u32) * 256
                    } else {
                        0
                    };
                    ch.sample_pos = offset as f64;
                    ch.ping_pong_reverse = false;
                    ch.active = true;
                    ch.key_off = false;
                    ch.vol_env_tick = 0;
                    ch.pan_env_tick = 0;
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
                }
            }
            Note::NoteCut => {
                let ch = &mut self.channels[ch_idx];
                ch.active = false;
                ch.volume = 0;
                ch.pending_note_cut = true;
            }
            Note::None => {}
        }

        // 3. Volume column (XM)
        let ch = &mut self.channels[ch_idx];
        ch.vol_col = cell.volume;
        match cell.volume {
            0x10..=0x50 => ch.volume = (cell.volume - 0x10) as i16,
            0x80..=0x8F => ch.volume = (ch.volume - (cell.volume & 0x0F) as i16).max(0),
            0x90..=0x9F => ch.volume = (ch.volume + (cell.volume & 0x0F) as i16).min(64),
            0xC0..=0xCF => ch.panning = (cell.volume & 0x0F) * 17,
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
            0x08 => {
                ch.panning = param;
            }
            0x0A => {
                if param > 0 {
                    ch.vol_slide_mem = param;
                }
            }
            0x0B => {
                self.pending_jump_order = Some(param as usize);
            }
            0x0C => {
                ch.volume = (param.min(64)) as i16;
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
                        ch.base_semitone += (val as f64) / 16.0;
                        let (_, _, c4) = self.current_sample_tuning(ch_idx, self.channels[ch_idx].note);
                        self.channels[ch_idx].frequency_hz =
                            semitone_to_hz(self.channels[ch_idx].base_semitone, c4);
                    }
                    0x2 => {
                        ch.base_semitone -= (val as f64) / 16.0;
                        let (_, _, c4) = self.current_sample_tuning(ch_idx, self.channels[ch_idx].note);
                        self.channels[ch_idx].frequency_hz =
                            semitone_to_hz(self.channels[ch_idx].base_semitone, c4);
                    }
                    0xA => {
                        ch.volume = (ch.volume + val as i16).min(64);
                    }
                    0xB => {
                        ch.volume = (ch.volume - val as i16).max(0);
                    }
                    0xC if val == 0 => {
                        ch.volume = 0;
                        ch.pending_note_cut = true;
                    }
                    _ => {}
                }
            }
            0x0F => {
                if param > 0 && param < 0x20 {
                    self.speed = param;
                } else if param >= 0x20 {
                    self.bpm = param as u16;
                }
            }
            0x10 => {
                // XM 'Gxx': Set global volume
                self.global_volume = param.min(64);
            }
            _ => {}
        }
    }

    fn process_subtick_effects(&mut self) {
        let num_ch = self.channels.len();
        for ch_idx in 0..num_ch {
            let (vol_col, fx, param, note) = {
                let ch = &self.channels[ch_idx];
                (ch.vol_col, ch.effect, ch.effect_param, ch.note)
            };
            let (_, _, c4) = self.current_sample_tuning(ch_idx, note);
            let ch = &mut self.channels[ch_idx];

            // Volume column slides
            match vol_col {
                0x60..=0x6F => ch.volume = (ch.volume - (vol_col & 0x0F) as i16).max(0),
                0x70..=0x7F => ch.volume = (ch.volume + (vol_col & 0x0F) as i16).min(64),
                _ => {}
            }

            match fx {
                0x00 if param != 0 => {
                    let offset = match self.tick % 3 {
                        1 => (ch.arpeggio_param >> 4) as f64,
                        2 => (ch.arpeggio_param & 0x0F) as f64,
                        _ => 0.0,
                    };
                    ch.frequency_hz = semitone_to_hz(ch.base_semitone + offset, c4);
                }
                0x01 => {
                    ch.base_semitone += (ch.porta_up_mem as f64) / 16.0;
                    ch.frequency_hz = semitone_to_hz(ch.base_semitone, c4);
                }
                0x02 => {
                    ch.base_semitone -= (ch.porta_down_mem as f64) / 16.0;
                    ch.frequency_hz = semitone_to_hz(ch.base_semitone, c4);
                }
                0x03 => {
                    let step = (ch.tone_porta_speed as f64) / 16.0;
                    if ch.base_semitone < ch.target_semitone {
                        ch.base_semitone = (ch.base_semitone + step).min(ch.target_semitone);
                    } else if ch.base_semitone > ch.target_semitone {
                        ch.base_semitone = (ch.base_semitone - step).max(ch.target_semitone);
                    }
                    ch.frequency_hz = semitone_to_hz(ch.base_semitone, c4);
                }
                0x04 => {
                    let idx = (ch.vibrato_phase & 31) as usize;
                    let amp = (VIBRATO_SINE[idx] as f64) / 255.0;
                    let sign = if (ch.vibrato_phase & 32) != 0 { -1.0 } else { 1.0 };
                    let delta = sign * amp * (ch.vibrato_depth as f64) / 8.0;
                    ch.frequency_hz = semitone_to_hz(ch.base_semitone + delta, c4);
                    ch.vibrato_phase = ch.vibrato_phase.wrapping_add(ch.vibrato_speed);
                }
                0x0A => {
                    let up = (ch.vol_slide_mem >> 4) as i16;
                    let down = (ch.vol_slide_mem & 0x0F) as i16;
                    if up > 0 {
                        ch.volume = (ch.volume + up).min(64);
                    } else {
                        ch.volume = (ch.volume - down).max(0);
                    }
                }
                0x0E => {
                    let sub = param >> 4;
                    let val = param & 0x0F;
                    if sub == 0xC && self.tick == val {
                        ch.volume = 0;
                        ch.pending_note_cut = true;
                    }
                }
                _ => {}
            }
        }
    }

    fn advance_envelopes(&mut self) {
        for ch in &mut self.channels {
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

    fn mix_frame<B: ExternalSampleBank>(&mut self, bank: &B) -> (f32, f32) {
        let mut out_l = 0.0_f32;
        let mut out_r = 0.0_f32;
        let sr = self.config.sample_rate as f64;
        let interp = self.config.linear_interpolation;

        for ch_idx in 0..self.channels.len() {
            if !self.channels[ch_idx].active {
                continue;
            }
            let silenced = self.is_channel_silenced(ch_idx, &self.channels[ch_idx]);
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

            let (mut vol, mut pan) = self.effective_vol_pan(&self.channels[ch_idx]);
            let ch = &mut self.channels[ch_idx];
            let step = ch.frequency_hz / sr;

            let sample_val = match &sample.data {
                SampleData::External => {
                    if let Some(ext) = bank.resolve_sample(inst_idx, samp_idx, &sample.name) {
                        if let Some(v) = ext.volume {
                            vol = (v.min(64) as f32) / 64.0
                                * (self.global_volume.min(64) as f32)
                                / 64.0;
                        }
                        if let Some(p) = ext.panning {
                            pan = (p as f32) / 255.0;
                        }
                        let ext_step = if ext.sample_rate > 0 && sample.c4_speed > 0 {
                            step * (ext.sample_rate as f64) / (sample.c4_speed as f64)
                        } else {
                            step
                        };
                        read_and_advance_i16(
                            ext.pcm,
                            ext.loop_start as usize,
                            ext.loop_length as usize,
                            ext.loop_mode,
                            &mut ch.sample_pos,
                            &mut ch.ping_pong_reverse,
                            &mut ch.active,
                            ext_step,
                            interp,
                        )
                    } else {
                        0.0
                    }
                }
                SampleData::Pcm8(pcm) => read_and_advance_i8(
                    pcm,
                    sample.loop_start as usize,
                    sample.loop_length as usize,
                    sample.loop_mode,
                    &mut ch.sample_pos,
                    &mut ch.ping_pong_reverse,
                    &mut ch.active,
                    step,
                    interp,
                ),
                SampleData::Pcm16(pcm) => read_and_advance_i16(
                    pcm,
                    sample.loop_start as usize,
                    sample.loop_length as usize,
                    sample.loop_mode,
                    &mut ch.sample_pos,
                    &mut ch.ping_pong_reverse,
                    &mut ch.active,
                    step,
                    interp,
                ),
            };

            if !silenced {
                let s = sample_val * vol;
                out_l += s * (1.0 - pan);
                out_r += s * pan;
            }
        }

        (out_l, out_r)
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
    // Note 49 (semitone index 48.0) is C-4 -> c4_speed Hz.
    (c4_speed as f64) * pow2_f64((semitone - 48.0) / 12.0)
}

#[allow(clippy::too_many_arguments)]
fn read_and_advance_i8(
    pcm: &[i8],
    loop_start: usize,
    loop_len: usize,
    loop_mode: LoopMode,
    pos: &mut f64,
    reverse: &mut bool,
    active: &mut bool,
    step: f64,
    interp: bool,
) -> f32 {
    if pcm.is_empty() {
        *active = false;
        return 0.0;
    }
    let idx = (*pos) as usize;
    if idx >= pcm.len() {
        *active = false;
        return 0.0;
    }
    let s0 = (pcm[idx] as f32) / 128.0;
    let out = if interp && idx + 1 < pcm.len() {
        let s1 = (pcm[idx + 1] as f32) / 128.0;
        let frac = (*pos - (idx as f64)) as f32;
        s0 + (s1 - s0) * frac
    } else {
        s0
    };
    advance_sample_pos(pcm.len(), loop_start, loop_len, loop_mode, pos, reverse, active, step);
    out
}

#[allow(clippy::too_many_arguments)]
fn read_and_advance_i16(
    pcm: &[i16],
    loop_start: usize,
    loop_len: usize,
    loop_mode: LoopMode,
    pos: &mut f64,
    reverse: &mut bool,
    active: &mut bool,
    step: f64,
    interp: bool,
) -> f32 {
    if pcm.is_empty() {
        *active = false;
        return 0.0;
    }
    let idx = (*pos) as usize;
    if idx >= pcm.len() {
        *active = false;
        return 0.0;
    }
    let s0 = (pcm[idx] as f32) / 32768.0;
    let out = if interp && idx + 1 < pcm.len() {
        let s1 = (pcm[idx + 1] as f32) / 32768.0;
        let frac = (*pos - (idx as f64)) as f32;
        s0 + (s1 - s0) * frac
    } else {
        s0
    };
    advance_sample_pos(pcm.len(), loop_start, loop_len, loop_mode, pos, reverse, active, step);
    out
}

#[allow(clippy::too_many_arguments)]
fn advance_sample_pos(
    len: usize,
    loop_start: usize,
    loop_len: usize,
    loop_mode: LoopMode,
    pos: &mut f64,
    reverse: &mut bool,
    active: &mut bool,
    step: f64,
) {
    let has_loop = loop_mode != LoopMode::None && loop_len > 0 && loop_start + loop_len <= len;
    if !has_loop {
        *pos += step;
        if (*pos) as usize >= len {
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
                *pos = ls + (over - ((over / ll) as u64 as f64) * ll);
            }
        }
        LoopMode::PingPong => {
            if *reverse {
                *pos -= step;
                if *pos < ls {
                    *pos = ls + (ls - *pos).min(ll - 1.0).max(0.0);
                    *reverse = false;
                }
            } else {
                *pos += step;
                if *pos >= le {
                    *pos = (le - 1.0 - (*pos - le)).max(ls);
                    *reverse = true;
                }
            }
        }
        LoopMode::None => {}
    }
}
