// SPDX-License-Identifier: MIT OR Apache-2.0

//! FastTracker II Extended Module (`.XM`) parser, including sequence-only console variants.

#[cfg(feature = "alloc")]
use alloc::{vec, vec::Vec};

use crate::error::{Error, Result};
use crate::ir::{Format, ModuleHeader};
#[cfg(feature = "alloc")]
use crate::ir::{
    decode_padded_ascii, Envelope, EnvelopePoint, FrequencyMode, Instrument, LoopMode, Module,
    Note, Pattern, PatternCell, Sample, SampleData,
};

/// 17-byte FastTracker II Extended Module file signature.
pub const XM_MAGIC: &[u8; 17] = b"Extended Module: ";

/// Console `.XM` version word that uses sparse channel-prefixed, `0xFF`-row-terminated patterns.
pub const XM_VERSION_SPARSE_PATTERNS: u16 = 0xDDBA;

const SEPARATOR_OFFSET: usize = 37;
const VERSION_OFFSET: usize = 58;
const HEADER_SIZE_OFFSET: usize = 60;
const SONG_LEN_OFFSET: usize = 64;
const ORDER_TABLE_OFFSET: usize = 80;
const MIN_HEADER_SIZE: usize = 20;
const MAX_SONG_LENGTH: usize = 256;
const MAX_CHANNELS: usize = 32;
const MAX_PATTERNS: usize = 256;
const MAX_INSTRUMENTS: usize = 128;
const MAX_SAMPLES_PER_INSTRUMENT: usize = 128;
const MAX_ROWS: usize = 256;

/// Cumulative decoded PCM byte limit across all samples in a single XM module (64 MiB).
const MAX_TOTAL_SAMPLE_BYTES: usize = 64 * 1024 * 1024;

#[inline]
fn read_u8(data: &[u8], off: usize) -> Result<u8> {
    data.get(off)
        .copied()
        .ok_or(Error::UnexpectedEof("xm byte"))
}

#[inline]
fn read_u16_le(data: &[u8], off: usize) -> Result<u16> {
    let end = off.checked_add(2).ok_or(Error::OutOfRange("u16 offset"))?;
    let b = data
        .get(off..end)
        .ok_or(Error::UnexpectedEof("xm u16"))?;
    Ok(u16::from_le_bytes([b[0], b[1]]))
}

#[inline]
fn read_u32_le(data: &[u8], off: usize) -> Result<u32> {
    let end = off.checked_add(4).ok_or(Error::OutOfRange("u32 offset"))?;
    let b = data
        .get(off..end)
        .ok_or(Error::UnexpectedEof("xm u32"))?;
    Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

/// Validates and parses the fixed XM header without heap allocation.
pub fn parse_xm_header(data: &[u8]) -> Result<ModuleHeader> {
    if data.len() < ORDER_TABLE_OFFSET {
        return Err(Error::UnexpectedEof("xm header"));
    }
    if &data[0..XM_MAGIC.len()] != XM_MAGIC {
        return Err(Error::InvalidMagic);
    }
    if read_u8(data, SEPARATOR_OFFSET)? != 0x1A {
        return Err(Error::InvalidHeader("missing 0x1A separator"));
    }

    let version = read_u16_le(data, VERSION_OFFSET)?;
    let header_size = read_u32_le(data, HEADER_SIZE_OFFSET)? as usize;
    if header_size < MIN_HEADER_SIZE {
        return Err(Error::InvalidHeader("xm header_size too small"));
    }
    let patterns_start = HEADER_SIZE_OFFSET
        .checked_add(header_size)
        .ok_or(Error::OutOfRange("xm patterns_start overflow"))?;
    if patterns_start > data.len() {
        return Err(Error::UnexpectedEof("xm header extends past EOF"));
    }

    let song_length = read_u16_le(data, SONG_LEN_OFFSET)?;
    let restart_position = read_u16_le(data, SONG_LEN_OFFSET + 2)?;
    let channels = read_u16_le(data, SONG_LEN_OFFSET + 4)?;
    let pattern_count = read_u16_le(data, SONG_LEN_OFFSET + 6)?;
    let instrument_count = read_u16_le(data, SONG_LEN_OFFSET + 8)?;
    let flags = read_u16_le(data, SONG_LEN_OFFSET + 10)?;
    let default_speed = read_u16_le(data, SONG_LEN_OFFSET + 12)?;
    let default_bpm = read_u16_le(data, SONG_LEN_OFFSET + 14)?;

    if song_length == 0 || (song_length as usize) > MAX_SONG_LENGTH {
        return Err(Error::InvalidHeader("xm song_length out of range 1..=256"));
    }
    if restart_position >= song_length {
        return Err(Error::InvalidHeader("xm restart_position >= song_length"));
    }
    if channels == 0 || (channels as usize) > MAX_CHANNELS {
        return Err(Error::InvalidHeader("xm channel count out of range 1..=32"));
    }
    if pattern_count == 0 || (pattern_count as usize) > MAX_PATTERNS {
        return Err(Error::InvalidHeader("xm pattern_count out of range 1..=256"));
    }
    if instrument_count == 0 || (instrument_count as usize) > MAX_INSTRUMENTS {
        return Err(Error::InvalidHeader(
            "xm instrument_count out of range 1..=128",
        ));
    }
    if flags > 1 {
        return Err(Error::InvalidHeader("xm flags reserved bits set"));
    }
    if default_speed == 0 || default_speed > 255 {
        return Err(Error::InvalidHeader("xm default_speed out of range 1..=255"));
    }
    if !(32..=255).contains(&default_bpm) {
        return Err(Error::InvalidHeader("xm default_bpm out of range 32..=255"));
    }

    let order_avail = patterns_start.saturating_sub(ORDER_TABLE_OFFSET);
    if order_avail < song_length as usize {
        return Err(Error::InvalidHeader("xm order table truncated"));
    }
    for i in 0..(song_length as usize) {
        let pat_idx = read_u8(data, ORDER_TABLE_OFFSET + i)? as u16;
        if pat_idx >= pattern_count {
            return Err(Error::InvalidHeader("xm order entry >= pattern_count"));
        }
    }

    Ok(ModuleHeader {
        format: Format::Xm,
        version,
        channels: channels as u8,
        song_length,
        pattern_count,
        instrument_count,
        default_speed: default_speed as u8,
        default_bpm,
    })
}

/// Performs a complete, zero-allocation structural validation of an `.XM` buffer.
#[must_use]
pub fn detect_xm(data: &[u8]) -> bool {
    validate_xm_structure(data).is_ok()
}

fn validate_xm_structure(data: &[u8]) -> Result<()> {
    let hdr = parse_xm_header(data)?;
    let header_size = read_u32_le(data, HEADER_SIZE_OFFSET)? as usize;
    let mut pos = HEADER_SIZE_OFFSET
        .checked_add(header_size)
        .ok_or(Error::OutOfRange("xm patterns_start"))?;

    for _ in 0..hdr.pattern_count {
        let block_len = read_u32_le(data, pos)? as usize;
        let packing = read_u8(data, pos.checked_add(4).ok_or(Error::OutOfRange("pat"))?)?;
        let rows = read_u16_le(data, pos.checked_add(5).ok_or(Error::OutOfRange("pat"))?)? as usize;
        let packed_size =
            read_u16_le(data, pos.checked_add(7).ok_or(Error::OutOfRange("pat"))?)? as usize;
        if block_len < 9 {
            return Err(Error::InvalidPattern("xm pattern header < 9 bytes"));
        }
        if packing != 0 {
            return Err(Error::InvalidPattern("xm unsupported pattern packing"));
        }
        if rows == 0 || rows > MAX_ROWS {
            return Err(Error::InvalidPattern("xm pattern rows out of range 1..=256"));
        }
        pos = pos
            .checked_add(block_len)
            .and_then(|p| p.checked_add(packed_size))
            .ok_or(Error::OutOfRange("xm pattern advance"))?;
        if pos > data.len() {
            return Err(Error::UnexpectedEof("xm pattern payload"));
        }
    }

    let mut total_sample_bytes = 0usize;
    for _ in 0..hdr.instrument_count {
        let block_len = read_u32_le(data, pos)? as usize;
        if block_len < 29 {
            return Err(Error::InvalidInstrument("xm instrument header < 29 bytes"));
        }
        let sample_count = read_u16_le(
            data,
            pos.checked_add(27).ok_or(Error::OutOfRange("inst"))?,
        )? as usize;
        if sample_count > MAX_SAMPLES_PER_INSTRUMENT {
            return Err(Error::InvalidInstrument("xm sample_count > 128"));
        }
        let shdr_start = pos
            .checked_add(block_len)
            .ok_or(Error::OutOfRange("xm instrument block"))?;
        let shdr_bytes = sample_count
            .checked_mul(40)
            .ok_or(Error::OutOfRange("xm sample headers"))?;
        let mut cursor = shdr_start
            .checked_add(shdr_bytes)
            .ok_or(Error::OutOfRange("xm sample headers end"))?;
        if cursor > data.len() {
            return Err(Error::UnexpectedEof("xm sample headers"));
        }

        for s in 0..sample_count {
            let off = shdr_start + s * 40;
            let sample_len_bytes = read_u32_le(data, off)? as usize;
            let volume = read_u8(data, off + 12)?;
            let sample_type = read_u8(data, off + 14)?;
            if volume > 64 {
                return Err(Error::InvalidSample("xm sample volume > 64"));
            }
            let is_16bit = (sample_type & 0x10) != 0;
            if is_16bit && (sample_len_bytes & 1) != 0 {
                return Err(Error::InvalidSample("xm 16-bit sample byte length is odd"));
            }
            total_sample_bytes = total_sample_bytes
                .checked_add(sample_len_bytes)
                .ok_or(Error::OutOfRange("xm total sample bytes"))?;
            if total_sample_bytes > MAX_TOTAL_SAMPLE_BYTES {
                return Err(Error::OutOfRange(
                    "xm total sample bytes exceed 64 MiB limit",
                ));
            }
            cursor = cursor
                .checked_add(sample_len_bytes)
                .ok_or(Error::OutOfRange("xm sample payload"))?;
            if cursor > data.len() {
                return Err(Error::UnexpectedEof("xm sample payload"));
            }
        }
        pos = cursor;
    }

    Ok(())
}

/// Parses a FastTracker II `.XM` module (standard embedded-PCM or sequence-only variant).
#[cfg(feature = "alloc")]
pub fn parse_xm(data: &[u8]) -> Result<Module> {
    let hdr = parse_xm_header(data)?;
    let title = decode_padded_ascii(&data[17..37]);
    let tracker_name = decode_padded_ascii(&data[38..58]);
    let header_size = read_u32_le(data, HEADER_SIZE_OFFSET)? as usize;
    let restart_position = read_u16_le(data, SONG_LEN_OFFSET + 2)?;
    let flags = read_u16_le(data, SONG_LEN_OFFSET + 10)?;
    let frequency_mode = if (flags & 1) != 0 {
        FrequencyMode::Linear
    } else {
        FrequencyMode::Amiga
    };

    let order_end = ORDER_TABLE_OFFSET + hdr.song_length as usize;
    let order_table = data[ORDER_TABLE_OFFSET..order_end].to_vec();

    let mut pos = HEADER_SIZE_OFFSET
        .checked_add(header_size)
        .ok_or(Error::OutOfRange("xm patterns_start"))?;

    let mut patterns = Vec::with_capacity(hdr.pattern_count as usize);
    for _ in 0..hdr.pattern_count {
        let block_len = read_u32_le(data, pos)? as usize;
        let packing = read_u8(data, pos.checked_add(4).ok_or(Error::OutOfRange("pat"))?)?;
        let rows = read_u16_le(data, pos.checked_add(5).ok_or(Error::OutOfRange("pat"))?)?;
        let packed_size =
            read_u16_le(data, pos.checked_add(7).ok_or(Error::OutOfRange("pat"))?)? as usize;

        if block_len < 9 {
            return Err(Error::InvalidPattern("xm pattern header < 9 bytes"));
        }
        if packing != 0 {
            return Err(Error::InvalidPattern("xm unsupported pattern packing"));
        }
        if rows == 0 || (rows as usize) > MAX_ROWS {
            return Err(Error::InvalidPattern("xm pattern rows out of range 1..=256"));
        }

        let payload_start = pos
            .checked_add(block_len)
            .ok_or(Error::OutOfRange("xm pattern payload start"))?;
        let payload_end = payload_start
            .checked_add(packed_size)
            .ok_or(Error::OutOfRange("xm pattern payload end"))?;
        if payload_end > data.len() {
            return Err(Error::UnexpectedEof("xm pattern payload"));
        }

        let cells = if hdr.version == XM_VERSION_SPARSE_PATTERNS {
            unpack_xm_pattern_sparse(&data[payload_start..payload_end], rows, hdr.channels)?
        } else {
            unpack_xm_pattern(&data[payload_start..payload_end], rows, hdr.channels)?
        };
        patterns.push(Pattern {
            rows,
            channels: hdr.channels,
            cells,
        });
        pos = payload_end;
    }

    let mut instruments = Vec::with_capacity(hdr.instrument_count as usize);
    let mut total_sample_bytes = 0usize;
    for _ in 0..hdr.instrument_count {
        let block_len = read_u32_le(data, pos)? as usize;
        if block_len < 29 {
            return Err(Error::InvalidInstrument("xm instrument header < 29 bytes"));
        }
        let block_end = pos
            .checked_add(block_len)
            .ok_or(Error::OutOfRange("xm instrument block"))?;
        if block_end > data.len() {
            return Err(Error::UnexpectedEof("xm instrument header"));
        }

        let inst_name = decode_padded_ascii(&data[pos + 4..pos + 26]);
        let sample_count = read_u16_le(data, pos + 27)? as usize;
        if sample_count > MAX_SAMPLES_PER_INSTRUMENT {
            return Err(Error::InvalidInstrument("xm sample_count > 128"));
        }

        let mut note_sample_map = [0u8; 96];
        let mut volume_envelope = Envelope::default();
        let mut panning_envelope = Envelope::default();
        let mut vibrato_type = 0u8;
        let mut vibrato_sweep = 0u8;
        let mut vibrato_depth = 0u8;
        let mut vibrato_rate = 0u8;
        let mut volume_fadeout = 0u16;

        if sample_count > 0 && block_len >= 241 {
            // Offset +29: sample header size (u32), +33: 96-byte note-to-sample map
            note_sample_map.copy_from_slice(&data[pos + 33..pos + 129]);
            let vol_pts_count = (data[pos + 225] as usize).min(12);
            let pan_pts_count = (data[pos + 226] as usize).min(12);
            let vol_sustain = data[pos + 227];
            let vol_loop_start = data[pos + 228];
            let vol_loop_end = data[pos + 229];
            let pan_sustain = data[pos + 230];
            let pan_loop_start = data[pos + 231];
            let pan_loop_end = data[pos + 232];
            let vol_type = data[pos + 233];
            let pan_type = data[pos + 234];
            vibrato_type = data[pos + 235];
            vibrato_sweep = data[pos + 236];
            vibrato_depth = data[pos + 237];
            vibrato_rate = data[pos + 238];
            volume_fadeout = read_u16_le(data, pos + 239)?;

            volume_envelope = parse_xm_envelope(
                &data[pos + 129..pos + 177],
                vol_pts_count,
                vol_type,
                vol_sustain,
                vol_loop_start,
                vol_loop_end,
            );
            panning_envelope = parse_xm_envelope(
                &data[pos + 177..pos + 225],
                pan_pts_count,
                pan_type,
                pan_sustain,
                pan_loop_start,
                pan_loop_end,
            );
        }

        let shdr_bytes = sample_count
            .checked_mul(40)
            .ok_or(Error::OutOfRange("xm sample headers"))?;
        let shdr_end = block_end
            .checked_add(shdr_bytes)
            .ok_or(Error::OutOfRange("xm sample headers end"))?;
        if shdr_end > data.len() {
            return Err(Error::UnexpectedEof("xm sample headers"));
        }

        let mut raw_headers = Vec::with_capacity(sample_count);
        for s in 0..sample_count {
            let off = block_end + s * 40;
            let len_bytes = read_u32_le(data, off)?;
            let loop_start_bytes = read_u32_le(data, off + 4)?;
            let loop_len_bytes = read_u32_le(data, off + 8)?;
            let volume = read_u8(data, off + 12)?;
            if volume > 64 {
                return Err(Error::InvalidSample("xm sample volume > 64"));
            }
            let finetune = read_u8(data, off + 13)? as i8;
            let stype = read_u8(data, off + 14)?;
            let panning = read_u8(data, off + 15)?;
            let relative_note = read_u8(data, off + 16)? as i8;
            let name = decode_padded_ascii(&data[off + 18..off + 40]);

            let is_16bit = (stype & 0x10) != 0;
            if is_16bit && (len_bytes & 1) != 0 {
                return Err(Error::InvalidSample("xm 16-bit sample byte length is odd"));
            }
            let loop_mode = match stype & 0x03 {
                1 => LoopMode::Forward,
                2 | 3 => LoopMode::PingPong,
                _ => LoopMode::None,
            };

            raw_headers.push((
                name,
                len_bytes,
                loop_start_bytes,
                loop_len_bytes,
                loop_mode,
                volume,
                finetune,
                panning,
                relative_note,
                is_16bit,
            ));
        }

        let mut cursor = shdr_end;
        let mut samples = Vec::with_capacity(sample_count);
        for (
            name,
            len_bytes,
            loop_start_bytes,
            loop_len_bytes,
            loop_mode,
            volume,
            finetune,
            panning,
            relative_note,
            is_16bit,
        ) in raw_headers
        {
            total_sample_bytes = total_sample_bytes
                .checked_add(len_bytes as usize)
                .ok_or(Error::OutOfRange("xm total sample bytes"))?;
            if total_sample_bytes > MAX_TOTAL_SAMPLE_BYTES {
                return Err(Error::OutOfRange(
                    "xm total sample bytes exceed 64 MiB limit",
                ));
            }
            let end = cursor
                .checked_add(len_bytes as usize)
                .ok_or(Error::OutOfRange("xm sample payload"))?;
            if end > data.len() {
                return Err(Error::UnexpectedEof("xm sample payload"));
            }
            let raw = &data[cursor..end];
            cursor = end;

            let (length, loop_start, loop_length, sample_data) = if len_bytes == 0 {
                (0, 0, 0, SampleData::External)
            } else if is_16bit {
                let frames = (len_bytes / 2) as usize;
                let mut pcm = Vec::with_capacity(frames);
                let mut acc: i16 = 0;
                for chunk in raw.chunks_exact(2) {
                    let delta = i16::from_le_bytes([chunk[0], chunk[1]]);
                    acc = acc.wrapping_add(delta);
                    pcm.push(acc);
                }
                let ls = (loop_start_bytes / 2).min(frames as u32);
                let ll = (loop_len_bytes / 2).min((frames as u32).saturating_sub(ls));
                (frames as u32, ls, ll, SampleData::Pcm16(pcm))
            } else {
                let frames = len_bytes as usize;
                let mut pcm = Vec::with_capacity(frames);
                let mut acc: i8 = 0;
                for &b in raw {
                    acc = acc.wrapping_add(b as i8);
                    pcm.push(acc);
                }
                let ls = loop_start_bytes.min(frames as u32);
                let ll = loop_len_bytes.min((frames as u32).saturating_sub(ls));
                (frames as u32, ls, ll, SampleData::Pcm8(pcm))
            };

            let effective_loop_mode = if loop_length == 0 {
                LoopMode::None
            } else {
                loop_mode
            };

            samples.push(Sample {
                name,
                length,
                loop_start,
                loop_length,
                loop_mode: effective_loop_mode,
                volume,
                finetune,
                panning,
                relative_note,
                c4_speed: 8363,
                is_16bit,
                data: sample_data,
            });
        }

        instruments.push(Instrument {
            name: inst_name,
            note_sample_map,
            volume_envelope,
            panning_envelope,
            vibrato_type,
            vibrato_sweep,
            vibrato_depth,
            vibrato_rate,
            volume_fadeout,
            samples,
        });
        pos = cursor;
    }

    let total_samples: usize = instruments.iter().map(|i| i.samples.len()).sum();
    let total_bytes: usize = instruments
        .iter()
        .flat_map(|i| i.samples.iter())
        .map(Sample::byte_len)
        .sum();
    let is_sequence_only = total_samples > 0 && total_bytes == 0;

    Ok(Module {
        format: Format::Xm,
        title,
        tracker_name,
        version: hdr.version,
        channels: hdr.channels,
        default_speed: hdr.default_speed,
        default_bpm: hdr.default_bpm,
        global_volume: 64,
        restart_position,
        frequency_mode,
        default_panning: vec![128u8; hdr.channels as usize],
        order_table,
        patterns,
        instruments,
        is_sequence_only,
    })
}

#[cfg(feature = "alloc")]
fn parse_xm_envelope(
    raw: &[u8],
    count: usize,
    flags: u8,
    sustain: u8,
    loop_start: u8,
    loop_end: u8,
) -> Envelope {
    let mut points = Vec::with_capacity(count);
    for i in 0..count {
        let off = i * 4;
        if off + 4 > raw.len() {
            break;
        }
        let tick = u16::from_le_bytes([raw[off], raw[off + 1]]);
        let value = u16::from_le_bytes([raw[off + 2], raw[off + 3]]).min(64);
        points.push(EnvelopePoint { tick, value });
    }
    let enabled = (flags & 1) != 0 && !points.is_empty();
    let sustain_point = if (flags & 2) != 0 && (sustain as usize) < points.len() {
        Some(sustain)
    } else {
        None
    };
    let (ls, le) = if (flags & 4) != 0
        && (loop_start as usize) < points.len()
        && (loop_end as usize) < points.len()
        && loop_start <= loop_end
    {
        (Some(loop_start), Some(loop_end))
    } else {
        (None, None)
    };
    Envelope {
        points,
        sustain_point,
        loop_start: ls,
        loop_end: le,
        enabled,
    }
}

#[cfg(feature = "alloc")]
fn unpack_xm_pattern(packed: &[u8], rows: u16, channels: u8) -> Result<Vec<PatternCell>> {
    let total_cells = (rows as usize)
        .checked_mul(channels as usize)
        .ok_or(Error::OutOfRange("xm pattern cell count"))?;
    let mut cells = vec![PatternCell::default(); total_cells];
    if packed.is_empty() {
        return Ok(cells);
    }

    let mut pos = 0usize;
    for cell in &mut cells {
        if pos >= packed.len() {
            break;
        }
        let lead = packed[pos];
        pos += 1;
        let (note_raw, inst, vol, fx, param) = if (lead & 0x80) != 0 {
            let mut n = 0u8;
            let mut i = 0u8;
            let mut v = 0u8;
            let mut f = 0u8;
            let mut p = 0u8;
            if (lead & 0x01) != 0 {
                if pos >= packed.len() {
                    return Err(Error::InvalidPattern("xm truncated packed note"));
                }
                n = packed[pos];
                pos += 1;
            }
            if (lead & 0x02) != 0 {
                if pos >= packed.len() {
                    return Err(Error::InvalidPattern("xm truncated packed instrument"));
                }
                i = packed[pos];
                pos += 1;
            }
            if (lead & 0x04) != 0 {
                if pos >= packed.len() {
                    return Err(Error::InvalidPattern("xm truncated packed volume"));
                }
                v = packed[pos];
                pos += 1;
            }
            if (lead & 0x08) != 0 {
                if pos >= packed.len() {
                    return Err(Error::InvalidPattern("xm truncated packed effect"));
                }
                f = packed[pos];
                pos += 1;
            }
            if (lead & 0x10) != 0 {
                if pos >= packed.len() {
                    return Err(Error::InvalidPattern("xm truncated packed param"));
                }
                p = packed[pos];
                pos += 1;
            }
            (n, i, v, f, p)
        } else {
            if pos + 4 > packed.len() {
                return Err(Error::InvalidPattern("xm truncated unpacked cell"));
            }
            let i = packed[pos];
            let v = packed[pos + 1];
            let f = packed[pos + 2];
            let p = packed[pos + 3];
            pos += 4;
            (lead, i, v, f, p)
        };

        let note = match note_raw {
            0 => Note::None,
            1..=96 => Note::Pitch(note_raw),
            97 => Note::KeyOff,
            _ => Note::None,
        };
        *cell = PatternCell {
            note,
            instrument: inst,
            volume: vol,
            effect: fx,
            effect_param: param,
        };
    }

    Ok(cells)
}

/// Unpacks console `0xDDBA` sparse XM patterns: each active cell is prefixed by its 0-based
/// channel byte (`0..channels`) followed by a standard XM packed/unpacked cell; `0xFF` ends
/// the current row.
#[cfg(feature = "alloc")]
fn unpack_xm_pattern_sparse(packed: &[u8], rows: u16, channels: u8) -> Result<Vec<PatternCell>> {
    let total_cells = (rows as usize)
        .checked_mul(channels as usize)
        .ok_or(Error::OutOfRange("xm sparse pattern cell count"))?;
    let mut cells = vec![PatternCell::default(); total_cells];
    if packed.is_empty() {
        return Ok(cells);
    }

    let mut row = 0usize;
    let mut pos = 0usize;
    while row < rows as usize && pos < packed.len() {
        let tag = packed[pos];
        pos += 1;
        if tag == 0xFF {
            row += 1;
            continue;
        }
        if tag >= channels {
            return Err(Error::InvalidPattern("xm sparse channel index out of range"));
        }
        if pos >= packed.len() {
            return Err(Error::InvalidPattern("xm sparse truncated cell header"));
        }
        let lead = packed[pos];
        pos += 1;
        let (note_raw, inst, vol, fx, param) = if (lead & 0x80) != 0 {
            let mut n = 0u8;
            let mut i = 0u8;
            let mut v = 0u8;
            let mut f = 0u8;
            let mut p = 0u8;
            if (lead & 0x01) != 0 {
                if pos >= packed.len() {
                    return Err(Error::InvalidPattern("xm sparse truncated packed note"));
                }
                n = packed[pos];
                pos += 1;
            }
            if (lead & 0x02) != 0 {
                if pos >= packed.len() {
                    return Err(Error::InvalidPattern("xm sparse truncated packed instrument"));
                }
                i = packed[pos];
                pos += 1;
            }
            if (lead & 0x04) != 0 {
                if pos >= packed.len() {
                    return Err(Error::InvalidPattern("xm sparse truncated packed volume"));
                }
                v = packed[pos];
                pos += 1;
            }
            if (lead & 0x08) != 0 {
                if pos >= packed.len() {
                    return Err(Error::InvalidPattern("xm sparse truncated packed effect"));
                }
                f = packed[pos];
                pos += 1;
            }
            if (lead & 0x10) != 0 {
                if pos >= packed.len() {
                    return Err(Error::InvalidPattern("xm sparse truncated packed param"));
                }
                p = packed[pos];
                pos += 1;
            }
            (n, i, v, f, p)
        } else {
            if pos + 4 > packed.len() {
                return Err(Error::InvalidPattern("xm sparse truncated unpacked cell"));
            }
            let i = packed[pos];
            let v = packed[pos + 1];
            let f = packed[pos + 2];
            let p = packed[pos + 3];
            pos += 4;
            (lead, i, v, f, p)
        };

        let note = match note_raw {
            0 => Note::None,
            1..=96 => Note::Pitch(note_raw),
            97 => Note::KeyOff,
            _ => Note::None,
        };
        cells[row * channels as usize + tag as usize] = PatternCell {
            note,
            instrument: inst,
            volume: vol,
            effect: fx,
            effect_param: param,
        };
    }

    Ok(cells)
}
