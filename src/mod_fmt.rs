// SPDX-License-Identifier: MIT OR Apache-2.0

//! ProTracker / NoiseTracker (`.MOD`) module parser.

#[cfg(feature = "alloc")]
use alloc::{vec, vec::Vec};

use crate::error::{Error, Result};
use crate::ir::{Format, ModuleHeader};
#[cfg(feature = "alloc")]
use crate::ir::{
    decode_padded_ascii, Envelope, FrequencyMode, Instrument, LoopMode, Module, Note, Pattern,
    PatternCell, Sample, SampleData,
};

/// Offset of the 4-byte ProTracker `.MOD` format tag (`0x438`).
pub const MOD_MAGIC_OFFSET: usize = 0x438;

const MOD_HEADER_LEN: usize = 1084;
const MOD_SAMPLE_COUNT: usize = 31;

/// Returns the channel count for a recognized 4-byte ProTracker `.MOD` tag at offset `0x438`.
#[inline]
#[must_use]
pub fn mod_channels_for_tag(tag: &[u8; 4]) -> Option<u8> {
    match tag {
        b"M.K." | b"M!K!" | b"FLT4" | b"4CHN" => Some(4),
        b"6CHN" => Some(6),
        b"8CHN" | b"FLT8" => Some(8),
        _ => None,
    }
}

#[inline]
fn read_u16_be(data: &[u8], off: usize) -> Result<u16> {
    let end = off.checked_add(2).ok_or(Error::OutOfRange("mod u16"))?;
    let b = data
        .get(off..end)
        .ok_or(Error::UnexpectedEof("mod u16"))?;
    Ok(u16::from_be_bytes([b[0], b[1]]))
}

/// Validates and parses the fixed ProTracker `.MOD` header without heap allocation.
pub fn parse_mod_header(data: &[u8]) -> Result<ModuleHeader> {
    if data.len() < MOD_HEADER_LEN {
        return Err(Error::UnexpectedEof("mod header"));
    }
    let tag: [u8; 4] = [
        data[MOD_MAGIC_OFFSET],
        data[MOD_MAGIC_OFFSET + 1],
        data[MOD_MAGIC_OFFSET + 2],
        data[MOD_MAGIC_OFFSET + 3],
    ];
    let channels = mod_channels_for_tag(&tag).ok_or(Error::InvalidMagic)?;

    let song_length = data[950];
    if song_length == 0 || song_length > 128 {
        return Err(Error::InvalidHeader("mod song_length out of range 1..=128"));
    }

    let mut total_sample_bytes = 0usize;
    for i in 0..MOD_SAMPLE_COUNT {
        let off = 20 + i * 30;
        let len_words = read_u16_be(data, off + 22)? as usize;
        let finetune = data[off + 24];
        let volume = data[off + 25];
        if finetune > 15 {
            return Err(Error::InvalidSample("mod sample finetune > 15"));
        }
        if volume > 64 {
            return Err(Error::InvalidSample("mod sample volume > 64"));
        }
        total_sample_bytes = total_sample_bytes
            .checked_add(len_words * 2)
            .ok_or(Error::OutOfRange("mod sample byte sum"))?;
    }

    let mut max_pat = 0u8;
    for &p in &data[952..1080] {
        if p > max_pat {
            max_pat = p;
        }
    }
    let pattern_count = (max_pat as usize) + 1;
    if pattern_count > 128 {
        return Err(Error::InvalidHeader("mod pattern_count > 128"));
    }

    let pattern_bytes = pattern_count
        .checked_mul(64)
        .and_then(|v| v.checked_mul(channels as usize))
        .and_then(|v| v.checked_mul(4))
        .ok_or(Error::OutOfRange("mod pattern byte size"))?;
    let required = MOD_HEADER_LEN
        .checked_add(pattern_bytes)
        .and_then(|v| v.checked_add(total_sample_bytes))
        .ok_or(Error::OutOfRange("mod total size"))?;
    if required > data.len() {
        return Err(Error::UnexpectedEof("mod pattern/sample payload"));
    }

    Ok(ModuleHeader {
        format: Format::Mod,
        version: 0,
        channels,
        song_length: song_length as u16,
        pattern_count: pattern_count as u16,
        instrument_count: MOD_SAMPLE_COUNT as u16,
        default_speed: 6,
        default_bpm: 125,
    })
}

/// Performs a zero-allocation structural validation of a ProTracker `.MOD` buffer.
#[must_use]
pub fn detect_mod(data: &[u8]) -> bool {
    parse_mod_header(data).is_ok()
}

/// Parses a ProTracker `.MOD` module into the unified [`Module`] IR.
#[cfg(feature = "alloc")]
pub fn parse_mod(data: &[u8]) -> Result<Module> {
    let hdr = parse_mod_header(data)?;
    let title = decode_padded_ascii(&data[0..20]);
    let tag_str = decode_padded_ascii(&data[MOD_MAGIC_OFFSET..MOD_MAGIC_OFFSET + 4]);
    let order_table = data[952..952 + hdr.song_length as usize].to_vec();

    // Parse pattern data.
    let pat_bytes_each = 64 * (hdr.channels as usize) * 4;
    let mut pos = MOD_HEADER_LEN;
    let mut patterns = Vec::with_capacity(hdr.pattern_count as usize);
    for _ in 0..hdr.pattern_count {
        let mut cells = Vec::with_capacity(64 * hdr.channels as usize);
        for _ in 0..(64 * hdr.channels as usize) {
            let b0 = data[pos];
            let b1 = data[pos + 1];
            let b2 = data[pos + 2];
            let b3 = data[pos + 3];
            pos += 4;

            let period = (((b0 & 0x0F) as u16) << 8) | (b1 as u16);
            let instrument = (b0 & 0xF0) | (b2 >> 4);
            let effect = b2 & 0x0F;
            let effect_param = b3;
            let note = if period == 0 {
                Note::None
            } else {
                amiga_period_to_note(period).map_or(Note::None, Note::Pitch)
            };
            cells.push(PatternCell {
                note,
                instrument,
                volume: 0,
                effect,
                effect_param,
            });
        }
        debug_assert_eq!(cells.len(), pat_bytes_each / 4);
        patterns.push(Pattern {
            rows: 64,
            channels: hdr.channels,
            cells,
        });
    }

    // Parse 31 sample headers + signed 8-bit PCM payloads.
    let mut instruments = Vec::with_capacity(MOD_SAMPLE_COUNT);
    for i in 0..MOD_SAMPLE_COUNT {
        let off = 20 + i * 30;
        let name = decode_padded_ascii(&data[off..off + 22]);
        let len_bytes = (read_u16_be(data, off + 22)? as usize) * 2;
        let ft_nibble = data[off + 24] & 0x0F;
        let ft_signed: i8 = if ft_nibble >= 8 {
            (ft_nibble as i8) - 16
        } else {
            ft_nibble as i8
        };
        let finetune = ft_signed.saturating_mul(16);
        let volume = data[off + 25].min(64);
        let loop_start = (read_u16_be(data, off + 26)? as u32) * 2;
        let loop_len_words = read_u16_be(data, off + 28)? as u32;
        let loop_length = if loop_len_words > 1 {
            loop_len_words * 2
        } else {
            0
        };

        let sample_data = if len_bytes == 0 {
            SampleData::External
        } else {
            let end = pos
                .checked_add(len_bytes)
                .ok_or(Error::OutOfRange("mod sample end"))?;
            let pcm: Vec<i8> = data[pos..end].iter().map(|&b| b as i8).collect();
            pos = end;
            SampleData::Pcm8(pcm)
        };

        let clamped_ls = loop_start.min(len_bytes as u32);
        let clamped_ll = loop_length.min((len_bytes as u32).saturating_sub(clamped_ls));
        let loop_mode = if clamped_ll > 0 {
            LoopMode::Forward
        } else {
            LoopMode::None
        };

        let sample = Sample {
            name: name.clone(),
            length: len_bytes as u32,
            loop_start: clamped_ls,
            loop_length: clamped_ll,
            loop_mode,
            volume,
            finetune,
            panning: 128,
            relative_note: 0,
            c4_speed: 8287,
            is_16bit: false,
            data: sample_data,
        };

        instruments.push(Instrument {
            name,
            note_sample_map: [0u8; 96],
            volume_envelope: Envelope::default(),
            panning_envelope: Envelope::default(),
            vibrato_type: 0,
            vibrato_sweep: 0,
            vibrato_depth: 0,
            vibrato_rate: 0,
            volume_fadeout: 0,
            samples: vec![sample],
        });
    }

    // Classic Amiga LRRL panning pattern.
    let mut default_panning = Vec::with_capacity(hdr.channels as usize);
    for ch in 0..(hdr.channels as usize) {
        let pan = match ch % 4 {
            0 | 3 => 64u8,
            _ => 192u8,
        };
        default_panning.push(pan);
    }

    let total_samples: usize = instruments.iter().map(|i| i.samples.len()).sum();
    let total_bytes: usize = instruments
        .iter()
        .flat_map(|i| i.samples.iter())
        .map(Sample::byte_len)
        .sum();
    let is_sequence_only = total_samples > 0 && total_bytes == 0;

    Ok(Module {
        format: Format::Mod,
        title,
        tracker_name: tag_str,
        version: 0,
        channels: hdr.channels,
        default_speed: hdr.default_speed,
        default_bpm: hdr.default_bpm,
        global_volume: 64,
        restart_position: 0,
        frequency_mode: FrequencyMode::Amiga,
        default_panning,
        order_table,
        patterns,
        instruments,
        is_sequence_only,
    })
}

/// Standard ProTracker Finetune-0 period table (36 notes: C-1 .. B-3, mapped to XM C-3 .. B-5).
#[cfg(feature = "alloc")]
const MOD_PERIODS: [u16; 60] = [
    // Octave 0 (C-0 .. B-0, extended)
    1712, 1616, 1524, 1440, 1356, 1280, 1208, 1140, 1076, 1016, 960, 907,
    // Octave 1 (C-1 .. B-1)
    856, 808, 762, 720, 678, 640, 604, 570, 538, 508, 480, 453,
    // Octave 2 (C-2 .. B-2)
    428, 404, 381, 360, 339, 320, 302, 285, 269, 254, 240, 226,
    // Octave 3 (C-3 .. B-3)
    214, 202, 190, 180, 170, 160, 151, 143, 135, 127, 120, 113,
    // Octave 4 (C-4 .. B-4, extended)
    107, 101, 95, 90, 85, 80, 75, 71, 67, 63, 60, 56,
];

#[cfg(feature = "alloc")]
fn amiga_period_to_note(period: u16) -> Option<u8> {
    if period == 0 {
        return None;
    }
    let mut best_idx = 0usize;
    let mut best_diff = u16::MAX;
    for (idx, &p) in MOD_PERIODS.iter().enumerate() {
        let diff = p.abs_diff(period);
        if diff < best_diff {
            best_diff = diff;
            best_idx = idx;
        }
    }
    // MOD C-2 (period 428, idx 24) corresponds to XM C-4 (note 49).
    let xm_note = (best_idx as i32) + 25;
    if (1..=96).contains(&xm_note) {
        Some(xm_note as u8)
    } else {
        None
    }
}
