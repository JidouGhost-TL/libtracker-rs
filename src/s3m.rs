// SPDX-License-Identifier: MIT OR Apache-2.0

//! Scream Tracker 3 (`.S3M`) module parser.

#[cfg(feature = "alloc")]
use alloc::{string::String, vec, vec::Vec};

use crate::error::{Error, Result};
use crate::ir::{Format, ModuleHeader};
#[cfg(feature = "alloc")]
use crate::ir::{
    decode_padded_ascii, Envelope, FrequencyMode, Instrument, LoopMode, Module, Note, Pattern,
    PatternCell, Sample, SampleData,
};

/// 4-byte Scream Tracker 3 magic tag located at offset `0x2C`.
pub const S3M_MAGIC: &[u8; 4] = b"SCRM";

/// Offset of [`S3M_MAGIC`] within an `.S3M` file.
pub const S3M_MAGIC_OFFSET: usize = 0x2C;

const S3M_HEADER_LEN: usize = 0x60;

/// Cumulative decoded PCM byte limit across all samples in a single S3M module (64 MiB).
///
/// Guards against S3M parapointer aliasing bombs where up to 255 instrument headers point
/// at the same sample payload offset.
const MAX_TOTAL_SAMPLE_BYTES: usize = 64 * 1024 * 1024;

#[inline]
fn read_u8(data: &[u8], off: usize) -> Result<u8> {
    data.get(off)
        .copied()
        .ok_or(Error::UnexpectedEof("s3m byte"))
}

#[inline]
fn read_u16_le(data: &[u8], off: usize) -> Result<u16> {
    let end = off.checked_add(2).ok_or(Error::OutOfRange("s3m u16"))?;
    let b = data
        .get(off..end)
        .ok_or(Error::UnexpectedEof("s3m u16"))?;
    Ok(u16::from_le_bytes([b[0], b[1]]))
}

#[inline]
fn read_u32_le(data: &[u8], off: usize) -> Result<u32> {
    let end = off.checked_add(4).ok_or(Error::OutOfRange("s3m u32"))?;
    let b = data
        .get(off..end)
        .ok_or(Error::UnexpectedEof("s3m u32"))?;
    Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

/// Validates and parses the fixed S3M header without heap allocation.
pub fn parse_s3m_header(data: &[u8]) -> Result<ModuleHeader> {
    if data.len() < S3M_HEADER_LEN {
        return Err(Error::UnexpectedEof("s3m header"));
    }
    if &data[S3M_MAGIC_OFFSET..S3M_MAGIC_OFFSET + 4] != S3M_MAGIC {
        return Err(Error::InvalidMagic);
    }
    if data[0x1C] != 0x1A {
        return Err(Error::InvalidHeader("s3m missing 0x1A byte at 0x1C"));
    }
    if data[0x1D] != 0x10 {
        return Err(Error::InvalidHeader("s3m unsupported module type (expected 0x10)"));
    }

    let ord_num = read_u16_le(data, 0x20)?;
    let ins_num = read_u16_le(data, 0x22)?;
    let pat_num = read_u16_le(data, 0x24)?;
    let cwtv = read_u16_le(data, 0x28)?;
    let ffi = read_u16_le(data, 0x2A)?;
    let initial_speed = read_u8(data, 0x31)?;
    let initial_tempo = read_u8(data, 0x32)?;

    if ord_num == 0 || ord_num > 256 {
        return Err(Error::InvalidHeader("s3m ord_num out of range 1..=256"));
    }
    if ins_num > 255 {
        return Err(Error::InvalidHeader("s3m ins_num > 255"));
    }
    if pat_num > 255 {
        return Err(Error::InvalidHeader("s3m pat_num > 255"));
    }
    if ffi != 1 && ffi != 2 {
        return Err(Error::InvalidHeader("s3m invalid sample format (expected 1 or 2)"));
    }

    let mut active_channels = 0u8;
    for ch in 0..32 {
        let setting = data[0x40 + ch];
        if setting < 16 {
            active_channels += 1;
        }
    }
    if active_channels == 0 {
        return Err(Error::InvalidHeader("s3m has zero active PCM channels"));
    }

    let tables_end = S3M_HEADER_LEN
        .checked_add(ord_num as usize)
        .and_then(|v| v.checked_add((ins_num as usize) * 2))
        .and_then(|v| v.checked_add((pat_num as usize) * 2))
        .ok_or(Error::OutOfRange("s3m header tables"))?;
    if tables_end > data.len() {
        return Err(Error::UnexpectedEof("s3m header tables"));
    }

    Ok(ModuleHeader {
        format: Format::S3m,
        version: cwtv,
        channels: active_channels,
        song_length: ord_num,
        pattern_count: pat_num,
        instrument_count: ins_num,
        default_speed: if initial_speed == 0 { 6 } else { initial_speed },
        default_bpm: if initial_tempo < 32 {
            125
        } else {
            initial_tempo as u16
        },
    })
}

/// Performs a zero-allocation structural validation of an `.S3M` buffer.
#[must_use]
pub fn detect_s3m(data: &[u8]) -> bool {
    validate_s3m_structure(data).is_ok()
}

fn validate_s3m_structure(data: &[u8]) -> Result<()> {
    let hdr = parse_s3m_header(data)?;
    let ord_num = hdr.song_length as usize;
    let ins_num = hdr.instrument_count as usize;
    let pat_num = hdr.pattern_count as usize;

    let ins_table_off = S3M_HEADER_LEN + ord_num;
    let pat_table_off = ins_table_off + ins_num * 2;

    let mut total_decoded_bytes = 0usize;
    for i in 0..ins_num {
        let para = read_u16_le(data, ins_table_off + i * 2)? as usize;
        if para == 0 {
            continue;
        }
        let off = para.checked_mul(16).ok_or(Error::OutOfRange("s3m ins para"))?;
        if off.checked_add(80).ok_or(Error::OutOfRange("s3m ins end"))? > data.len() {
            return Err(Error::UnexpectedEof("s3m instrument header"));
        }
        let itype = data[off];
        if itype == 1 {
            if &data[off + 0x4C..off + 0x50] != b"SCRS" {
                return Err(Error::InvalidInstrument("s3m PCM sample missing SCRS tag"));
            }
            let seg_hi = data[off + 0x0D] as usize;
            let seg_lo = read_u16_le(data, off + 0x0E)? as usize;
            let sample_off = ((seg_hi << 16) | seg_lo)
                .checked_mul(16)
                .ok_or(Error::OutOfRange("s3m sample offset"))?;
            let length = read_u32_le(data, off + 0x10)? as usize;
            let flags = data[off + 0x1F];
            let bytes_per_frame = if (flags & 0x04) != 0 { 2usize } else { 1usize };
            let channels_mult = if (flags & 0x02) != 0 { 2usize } else { 1usize };
            let decoded_bytes = length
                .checked_mul(bytes_per_frame)
                .ok_or(Error::OutOfRange("s3m decoded sample len"))?;
            total_decoded_bytes = total_decoded_bytes
                .checked_add(decoded_bytes)
                .ok_or(Error::OutOfRange("s3m total decoded sample bytes"))?;
            if total_decoded_bytes > MAX_TOTAL_SAMPLE_BYTES {
                return Err(Error::OutOfRange(
                    "s3m total decoded sample bytes exceed 64 MiB limit",
                ));
            }
            let byte_len = decoded_bytes
                .checked_mul(channels_mult)
                .ok_or(Error::OutOfRange("s3m sample len"))?;
            if length > 0 && sample_off.checked_add(byte_len).map_or(true, |e| e > data.len()) {
                return Err(Error::UnexpectedEof("s3m sample payload"));
            }
        }
    }

    for i in 0..pat_num {
        let para = read_u16_le(data, pat_table_off + i * 2)? as usize;
        if para == 0 {
            continue;
        }
        let off = para.checked_mul(16).ok_or(Error::OutOfRange("s3m pat para"))?;
        let packed_len = read_u16_le(data, off)? as usize;
        if packed_len < 2 {
            return Err(Error::InvalidPattern("s3m pattern packed_len < 2"));
        }
        if off.checked_add(packed_len).map_or(true, |e| e > data.len()) {
            return Err(Error::UnexpectedEof("s3m pattern payload"));
        }
    }

    Ok(())
}

/// Parses a Scream Tracker 3 `.S3M` module into the unified [`Module`] IR.
#[cfg(feature = "alloc")]
pub fn parse_s3m(data: &[u8]) -> Result<Module> {
    let hdr = parse_s3m_header(data)?;
    let title = decode_padded_ascii(&data[0..28]);
    let ord_num = hdr.song_length as usize;
    let ins_num = hdr.instrument_count as usize;
    let pat_num = hdr.pattern_count as usize;
    let ffi = read_u16_le(data, 0x2A)?;
    let global_volume = read_u8(data, 0x30)?.min(64);
    let dp = read_u8(data, 0x35)?;

    // Build compact channel remap table (S3M 32-slot -> 0..active_channels).
    let mut ch_remap = [None::<u8>; 32];
    let mut default_panning = Vec::with_capacity(hdr.channels as usize);
    let mut next_ch = 0u8;
    for (s3m_ch, slot) in ch_remap.iter_mut().enumerate() {
        let setting = data[0x40 + s3m_ch];
        if setting < 16 {
            *slot = Some(next_ch);
            next_ch += 1;
            // S3M default stereo panning: 0..7 = left (0x3 -> ~51), 8..15 = right (0xC -> ~204)
            let pan = if setting < 8 { 51u8 } else { 204u8 };
            default_panning.push(pan);
        }
    }

    // Order list: stop at 0xFF, skip 0xFE, and build a remap table so Bxx position jumps
    // land on the exact compacted order index.
    let mut order_table = Vec::new();
    let mut order_remap = [None::<u8>; 256];
    for i in 0..ord_num {
        let entry = data[S3M_HEADER_LEN + i];
        if entry == 0xFF {
            break;
        }
        if entry == 0xFE {
            order_remap[i] = Some(order_table.len().min(255) as u8);
            continue;
        }
        if (entry as usize) < pat_num {
            order_remap[i] = Some(order_table.len().min(255) as u8);
            order_table.push(entry);
        }
    }
    if order_table.is_empty() && pat_num > 0 {
        order_table.push(0);
    }

    let ins_table_off = S3M_HEADER_LEN + ord_num;
    let pat_table_off = ins_table_off + ins_num * 2;
    let pan_table_off = pat_table_off + pat_num * 2;

    if dp == 0xFC && pan_table_off + 32 <= data.len() {
        for (s3m_ch, slot) in ch_remap.iter().enumerate() {
            if let Some(ch) = *slot {
                let p = data[pan_table_off + s3m_ch];
                if (p & 0x20) != 0 {
                    default_panning[ch as usize] = (p & 0x0F) * 17;
                }
            }
        }
    }

    // Parse instruments.
    let mut instruments = Vec::with_capacity(ins_num);
    let mut total_decoded_bytes = 0usize;
    for i in 0..ins_num {
        let para = read_u16_le(data, ins_table_off + i * 2)? as usize;
        if para == 0 {
            instruments.push(empty_s3m_instrument());
            continue;
        }
        let off = para.checked_mul(16).ok_or(Error::OutOfRange("s3m ins para"))?;
        if off.checked_add(80).ok_or(Error::OutOfRange("s3m ins end"))? > data.len() {
            return Err(Error::UnexpectedEof("s3m instrument header"));
        }
        let itype = data[off];
        let name = decode_padded_ascii(&data[off + 0x30..off + 0x4C]);
        if itype != 1 {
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
                samples: Vec::new(),
            });
            continue;
        }
        if &data[off + 0x4C..off + 0x50] != b"SCRS" {
            return Err(Error::InvalidInstrument("s3m PCM sample missing SCRS tag"));
        }

        let seg_hi = data[off + 0x0D] as usize;
        let seg_lo = read_u16_le(data, off + 0x0E)? as usize;
        let sample_off = ((seg_hi << 16) | seg_lo)
            .checked_mul(16)
            .ok_or(Error::OutOfRange("s3m sample offset"))?;
        let length = read_u32_le(data, off + 0x10)?;
        let loop_beg = read_u32_le(data, off + 0x14)?;
        let loop_end = read_u32_le(data, off + 0x18)?;
        let volume = data[off + 0x1C].min(64);
        let flags = data[off + 0x1F];
        let c2spd = read_u32_le(data, off + 0x20)?.clamp(1000, 192_000);

        let is_loop = (flags & 0x01) != 0 && loop_end > loop_beg && loop_beg < length;
        let is_stereo = (flags & 0x02) != 0;
        let is_16bit = (flags & 0x04) != 0;

        let frames = length as usize;
        let bytes_per_frame = if is_16bit { 2usize } else { 1usize };
        let channels_mult = if is_stereo { 2usize } else { 1usize };
        let decoded_bytes = frames
            .checked_mul(bytes_per_frame)
            .ok_or(Error::OutOfRange("s3m decoded sample len"))?;
        total_decoded_bytes = total_decoded_bytes
            .checked_add(decoded_bytes)
            .ok_or(Error::OutOfRange("s3m total decoded sample bytes"))?;
        if total_decoded_bytes > MAX_TOTAL_SAMPLE_BYTES {
            return Err(Error::OutOfRange(
                "s3m total decoded sample bytes exceed 64 MiB limit",
            ));
        }
        let byte_len = decoded_bytes
            .checked_mul(channels_mult)
            .ok_or(Error::OutOfRange("s3m sample len"))?;

        let sample_data = if frames == 0 {
            SampleData::External
        } else {
            let end = sample_off
                .checked_add(byte_len)
                .ok_or(Error::OutOfRange("s3m sample end"))?;
            if end > data.len() {
                return Err(Error::UnexpectedEof("s3m sample payload"));
            }
            let raw = &data[sample_off..end];
            let unsigned = ffi == 2;
            if is_16bit {
                let mut pcm = Vec::with_capacity(frames);
                for f in 0..frames {
                    let s = u16::from_le_bytes([raw[f * 2], raw[f * 2 + 1]]);
                    let signed = if unsigned {
                        s.wrapping_sub(32768) as i16
                    } else {
                        s as i16
                    };
                    pcm.push(signed);
                }
                SampleData::Pcm16(pcm)
            } else {
                let mut pcm = Vec::with_capacity(frames);
                for &b in &raw[..frames] {
                    let signed = if unsigned {
                        b.wrapping_sub(128) as i8
                    } else {
                        b as i8
                    };
                    pcm.push(signed);
                }
                SampleData::Pcm8(pcm)
            }
        };

        let loop_start = if is_loop { loop_beg.min(length) } else { 0 };
        let loop_length = if is_loop {
            loop_end.min(length).saturating_sub(loop_start)
        } else {
            0
        };

        let sample = Sample {
            name: name.clone(),
            length,
            loop_start,
            loop_length,
            loop_mode: if loop_length > 0 {
                LoopMode::Forward
            } else {
                LoopMode::None
            },
            volume,
            finetune: 0,
            panning: 128,
            relative_note: 0,
            c4_speed: c2spd,
            is_16bit,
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

    // Parse patterns (always 64 rows).
    let mut patterns = Vec::with_capacity(pat_num);
    for i in 0..pat_num {
        let para = read_u16_le(data, pat_table_off + i * 2)? as usize;
        if para == 0 {
            patterns.push(Pattern {
                rows: 64,
                channels: hdr.channels,
                cells: vec![PatternCell::default(); 64 * hdr.channels as usize],
            });
            continue;
        }
        let off = para.checked_mul(16).ok_or(Error::OutOfRange("s3m pat para"))?;
        let packed_len = read_u16_le(data, off)? as usize;
        if packed_len < 2 {
            return Err(Error::InvalidPattern("s3m pattern packed_len < 2"));
        }
        let end = off
            .checked_add(packed_len)
            .ok_or(Error::OutOfRange("s3m pattern end"))?;
        if end > data.len() {
            return Err(Error::UnexpectedEof("s3m pattern payload"));
        }
        let cells = unpack_s3m_pattern(
            &data[off + 2..end],
            hdr.channels,
            &ch_remap,
            &order_remap,
            order_table.len(),
        )?;
        patterns.push(Pattern {
            rows: 64,
            channels: hdr.channels,
            cells,
        });
    }

    let total_samples: usize = instruments.iter().map(|i| i.samples.len()).sum();
    let total_bytes: usize = instruments
        .iter()
        .flat_map(|i| i.samples.iter())
        .map(Sample::byte_len)
        .sum();
    let is_sequence_only = total_samples > 0 && total_bytes == 0;

    Ok(Module {
        format: Format::S3m,
        title,
        tracker_name: String::from("Scream Tracker 3"),
        version: hdr.version,
        channels: hdr.channels,
        default_speed: hdr.default_speed,
        default_bpm: hdr.default_bpm,
        global_volume,
        restart_position: 0,
        frequency_mode: FrequencyMode::Amiga,
        default_panning,
        order_table,
        patterns,
        instruments,
        is_sequence_only,
    })
}

#[cfg(feature = "alloc")]
fn empty_s3m_instrument() -> Instrument {
    Instrument {
        name: String::new(),
        note_sample_map: [0u8; 96],
        volume_envelope: Envelope::default(),
        panning_envelope: Envelope::default(),
        vibrato_type: 0,
        vibrato_sweep: 0,
        vibrato_depth: 0,
        vibrato_rate: 0,
        volume_fadeout: 0,
        samples: Vec::new(),
    }
}

#[cfg(feature = "alloc")]
fn unpack_s3m_pattern(
    packed: &[u8],
    channels: u8,
    ch_remap: &[Option<u8>; 32],
    order_remap: &[Option<u8>; 256],
    order_len: usize,
) -> Result<Vec<PatternCell>> {
    let mut cells = vec![PatternCell::default(); 64 * channels as usize];
    let mut row = 0usize;
    let mut pos = 0usize;

    while row < 64 && pos < packed.len() {
        let what = packed[pos];
        pos += 1;
        if what == 0 {
            row += 1;
            continue;
        }
        let s3m_ch = (what & 0x1F) as usize;
        let mut note = Note::None;
        let mut instrument = 0u8;
        let mut volume = 0u8;
        let mut effect = 0u8;
        let mut effect_param = 0u8;

        if (what & 0x20) != 0 {
            if pos + 2 > packed.len() {
                return Err(Error::InvalidPattern("s3m truncated note/instrument"));
            }
            let raw_note = packed[pos];
            instrument = packed[pos + 1];
            pos += 2;
            note = match raw_note {
                0xFF => Note::None,
                0xFE => Note::NoteCut,
                n => {
                    let oct = (n >> 4) as u16;
                    let semi = (n & 0x0F) as u16;
                    let xm_note = oct * 12 + semi + 1;
                    if (1..=96).contains(&xm_note) {
                        Note::Pitch(xm_note as u8)
                    } else {
                        Note::None
                    }
                }
            };
        }

        if (what & 0x40) != 0 {
            if pos >= packed.len() {
                return Err(Error::InvalidPattern("s3m truncated volume"));
            }
            let v = packed[pos];
            pos += 1;
            if v <= 64 {
                volume = 0x10 + v;
            }
        }

        if (what & 0x80) != 0 {
            if pos + 2 > packed.len() {
                return Err(Error::InvalidPattern("s3m truncated effect"));
            }
            let cmd = packed[pos];
            let info = packed[pos + 1];
            pos += 2;
            let (fx, prm) = map_s3m_effect(cmd, info, order_remap, order_len);
            effect = fx;
            effect_param = prm;
        }

        if let Some(ch) = ch_remap[s3m_ch] {
            cells[row * channels as usize + ch as usize] = PatternCell {
                note,
                instrument,
                volume,
                effect,
                effect_param,
            };
        }
    }

    Ok(cells)
}

/// Maps S3M letter commands (1='A' .. 26='Z') onto XM/ProTracker effect numbers.
#[cfg(feature = "alloc")]
fn map_s3m_effect(
    cmd: u8,
    info: u8,
    order_remap: &[Option<u8>; 256],
    order_len: usize,
) -> (u8, u8) {
    match cmd {
        1 => (0x0F, info.min(0x1F)), // Axx: Set Speed
        2 => {
            // Bxx: Position Jump (remapped across skipped 0xFE markers)
            let target = order_remap[info as usize].unwrap_or(order_len.min(255) as u8);
            (0x0B, target)
        }
        3 => (0x0D, info), // Cxx: Pattern Break
        4 => {
            // Dxy: Volume Slide / Fine Volume Slide (DxF = fine up, DFy = fine down)
            let hi = info >> 4;
            let lo = info & 0x0F;
            if lo == 0x0F && hi > 0 {
                (0x0E, 0xA0 | hi)
            } else if hi == 0x0F && lo > 0 {
                (0x0E, 0xB0 | lo)
            } else {
                (0x0A, info)
            }
        }
        5 => {
            // Exx: Portamento Down (EFx = fine, EEx = extra-fine)
            if info >= 0xF0 {
                (0x0E, 0x20 | (info & 0x0F))
            } else if info >= 0xE0 {
                (0x21, 0x20 | (info & 0x0F))
            } else {
                (0x02, info)
            }
        }
        6 => {
            // Fxx: Portamento Up (FFx = fine, FEx = extra-fine)
            if info >= 0xF0 {
                (0x0E, 0x10 | (info & 0x0F))
            } else if info >= 0xE0 {
                (0x21, 0x10 | (info & 0x0F))
            } else {
                (0x01, info)
            }
        }
        7 => (0x03, info),  // Gxx: Tone Portamento
        8 => (0x04, info),  // Hxy: Vibrato
        10 => (0x00, info), // Jxy: Arpeggio
        15 => (0x09, info), // Oxx: Sample Offset
        20 => {
            // Txx: Set Tempo (>= 0x20) or Tempo Slide (0x01..=0x1F: T0x down, T1x up)
            if info >= 0x20 {
                (0x0F, info)
            } else if info > 0 {
                (0x22, info)
            } else {
                (0, 0)
            }
        }
        22 => (0x10, info.min(64)),            // Vxx: Set Global Volume (XM 'G' = 16)
        24 => (0x08, info.saturating_mul(2)),  // Xxx: Set Panning (0..128 -> 0..255)
        _ => (0, 0),
    }
}
