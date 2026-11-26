// SPDX-License-Identifier: MIT OR Apache-2.0

//! Synthetic unit and integration test suite for `libtracker`.

use libtracker::{
    detect, detect_mod, detect_s3m, detect_xm, parse, parse_header, parse_mod, parse_s3m, parse_xm,
    EmptySampleBank, Error, ExternalSample, ExternalSampleBank, Format, FrequencyMode, LoopMode,
    Module, Note, RenderConfig, SampleData, TrackerPlayer, VoiceNoteOn, VoiceSink,
};

// ---------------------------------------------------------------------------
// Synthetic binary builders (100% clean-room, zero external/game bytes)
// ---------------------------------------------------------------------------

fn build_xm_standard(use_16bit: bool, ping_pong: bool) -> Vec<u8> {
    let mut xm = vec![0u8; 60 + 276];
    xm[0..17].copy_from_slice(b"Extended Module: ");
    xm[17..28].copy_from_slice(b"SynthXMTest");
    xm[37] = 0x1A;
    xm[38..52].copy_from_slice(b"FastTracker v2");
    xm[58..60].copy_from_slice(&0x0104u16.to_le_bytes());
    xm[60..64].copy_from_slice(&276u32.to_le_bytes());
    xm[64..66].copy_from_slice(&2u16.to_le_bytes()); // song_length = 2
    xm[66..68].copy_from_slice(&0u16.to_le_bytes()); // restart = 0
    xm[68..70].copy_from_slice(&2u16.to_le_bytes()); // 2 channels
    xm[70..72].copy_from_slice(&1u16.to_le_bytes()); // 1 pattern
    xm[72..74].copy_from_slice(&1u16.to_le_bytes()); // 1 instrument
    xm[74..76].copy_from_slice(&1u16.to_le_bytes()); // linear freq
    xm[76..78].copy_from_slice(&4u16.to_le_bytes()); // speed = 4
    xm[78..80].copy_from_slice(&140u16.to_le_bytes()); // bpm = 140
    xm[80] = 0;
    xm[81] = 0;

    // Pattern 0: 8 rows x 2 channels
    // Row 0 ch0: C-4 (49), ins 1, vol 0x50 (64), fx 4 (vibrato) 0x42
    // Row 0 ch1: E-4 (53), ins 1, vol 0x40 (48), fx 8 (pan) 0xC0
    // Row 4 ch0: KeyOff (97)
    // Row 6 ch1: G-4 (56), ins 1, fx 0x0C (set vol) 0x20
    let mut pat = Vec::new();
    // Row 0 ch0: unpacked (note=49)
    pat.extend_from_slice(&[49, 1, 0x50, 0x04, 0x42]);
    // Row 0 ch1: unpacked (note=53)
    pat.extend_from_slice(&[53, 1, 0x40, 0x08, 0xC0]);
    // Rows 1..3: empty packed cells (0x80)
    pat.extend_from_slice(&[0x80; 6]);
    // Row 4 ch0: packed note=97 (KeyOff)
    pat.extend_from_slice(&[0x81, 97]);
    // Row 4 ch1: empty
    pat.push(0x80);
    // Row 5: empty
    pat.extend_from_slice(&[0x80, 0x80]);
    // Row 6 ch0: empty
    pat.push(0x80);
    // Row 6 ch1: packed note + ins + fx + param
    pat.extend_from_slice(&[0x80 | 0x01 | 0x02 | 0x08 | 0x10, 56, 1, 0x0C, 0x20]);
    // Row 7: empty
    pat.extend_from_slice(&[0x80, 0x80]);

    xm.extend_from_slice(&9u32.to_le_bytes());
    xm.push(0); // packing
    xm.extend_from_slice(&8u16.to_le_bytes()); // rows
    xm.extend_from_slice(&(pat.len() as u16).to_le_bytes());
    xm.extend_from_slice(&pat);

    // Instrument 1: 263-byte header with volume envelope
    let mut ihdr = vec![0u8; 263];
    ihdr[0..4].copy_from_slice(&263u32.to_le_bytes());
    ihdr[4..13].copy_from_slice(b"LeadSynth");
    ihdr[27..29].copy_from_slice(&1u16.to_le_bytes()); // 1 sample
    ihdr[29..33].copy_from_slice(&40u32.to_le_bytes()); // sample header size
    // Volume envelope: 3 points (0->64, 4->48, 12->0), enabled + sustain at point 1
    ihdr[129..133].copy_from_slice(&[0, 0, 64, 0]);
    ihdr[133..137].copy_from_slice(&[4, 0, 48, 0]);
    ihdr[137..141].copy_from_slice(&[12, 0, 0, 0]);
    ihdr[225] = 3; // vol_pts_count
    ihdr[227] = 1; // vol_sustain
    ihdr[233] = 0x03; // enabled | sustain
    ihdr[239..241].copy_from_slice(&512u16.to_le_bytes()); // volume_fadeout
    xm.extend_from_slice(&ihdr);

    // Sample header (40 bytes) + delta-encoded square wave (64 frames)
    let frames = 64usize;
    let byte_len = if use_16bit { frames * 2 } else { frames };
    let mut shdr = [0u8; 40];
    shdr[0..4].copy_from_slice(&(byte_len as u32).to_le_bytes());
    shdr[4..8].copy_from_slice(&0u32.to_le_bytes()); // loop_start
    shdr[8..12].copy_from_slice(&(byte_len as u32).to_le_bytes()); // loop_len
    shdr[12] = 64; // volume
    shdr[13] = 0; // finetune
    let loop_bits = if ping_pong { 0x02 } else { 0x01 };
    shdr[14] = loop_bits | if use_16bit { 0x10 } else { 0x00 };
    shdr[15] = 128; // pan
    shdr[16] = 0; // rel_note
    shdr[18..24].copy_from_slice(b"square");
    xm.extend_from_slice(&shdr);

    if use_16bit {
        let mut prev: i16 = 0;
        for i in 0..frames {
            let target: i16 = if i < frames / 2 { 16000 } else { -16000 };
            let delta = target.wrapping_sub(prev);
            prev = target;
            xm.extend_from_slice(&delta.to_le_bytes());
        }
    } else {
        let mut prev: i8 = 0;
        for i in 0..frames {
            let target: i8 = if i < frames / 2 { 96 } else { -96 };
            let delta = target.wrapping_sub(prev);
            prev = target;
            xm.push(delta as u8);
        }
    }

    xm
}

fn build_xm_sequence_only() -> Vec<u8> {
    let mut xm = vec![0u8; 60 + 276];
    xm[0..17].copy_from_slice(b"Extended Module: ");
    xm[17..26].copy_from_slice(b"SeqOnlyXM");
    xm[37] = 0x1A;
    xm[58..60].copy_from_slice(&0xDDBAu16.to_le_bytes()); // non-standard console version
    xm[60..64].copy_from_slice(&276u32.to_le_bytes());
    xm[64..66].copy_from_slice(&1u16.to_le_bytes());
    xm[66..68].copy_from_slice(&0u16.to_le_bytes());
    xm[68..70].copy_from_slice(&2u16.to_le_bytes());
    xm[70..72].copy_from_slice(&1u16.to_le_bytes());
    xm[72..74].copy_from_slice(&2u16.to_le_bytes()); // 2 instruments: one with N=1, one with N=0
    xm[74..76].copy_from_slice(&1u16.to_le_bytes());
    xm[76..78].copy_from_slice(&6u16.to_le_bytes());
    xm[78..80].copy_from_slice(&125u16.to_le_bytes());

    // Pattern 0 (0xDDBA sparse channel-prefixed, 0xFF row-terminated):
    // Row 0: ch0 C-4 (49) ins 1; Row 1: empty; Row 2: ch0 E-4 (53) ins 1; Row 3: empty
    let pat = [0x00u8, 0x83, 49, 1, 0xFF, 0xFF, 0x00, 0x83, 53, 1, 0xFF, 0xFF];
    xm.extend_from_slice(&9u32.to_le_bytes());
    xm.push(0);
    xm.extend_from_slice(&4u16.to_le_bytes());
    xm.extend_from_slice(&(pat.len() as u16).to_le_bytes());
    xm.extend_from_slice(&pat);

    // Instrument 1: S=263, N=1, 40-byte sample header with len=0
    let mut i1 = vec![0u8; 263];
    i1[0..4].copy_from_slice(&263u32.to_le_bytes());
    i1[4..11].copy_from_slice(b"ExtTone");
    i1[27..29].copy_from_slice(&1u16.to_le_bytes());
    xm.extend_from_slice(&i1);

    let mut shdr = [0u8; 40];
    shdr[12] = 64;
    shdr[15] = 128;
    shdr[18..28].copy_from_slice(b"ext_01.wav");
    xm.extend_from_slice(&shdr);

    // Instrument 2: S=33, N=0
    let mut i2 = vec![0u8; 33];
    i2[0..4].copy_from_slice(&33u32.to_le_bytes());
    i2[4..9].copy_from_slice(b"Empty");
    xm.extend_from_slice(&i2);

    // Trailing 8-byte alignment pad (must be ignored gracefully)
    xm.extend_from_slice(&[0u8; 8]);
    xm
}

fn build_s3m_synthetic(unsigned_pcm: bool) -> Vec<u8> {
    let mut s3m = vec![0u8; 0x60];
    s3m[0..10].copy_from_slice(b"SynthS3M01");
    s3m[0x1C] = 0x1A;
    s3m[0x1D] = 0x10;
    s3m[0x20..0x22].copy_from_slice(&3u16.to_le_bytes()); // ord_num = 3 (0, 0xFE, 0xFF)
    s3m[0x22..0x24].copy_from_slice(&1u16.to_le_bytes()); // ins_num = 1
    s3m[0x24..0x26].copy_from_slice(&1u16.to_le_bytes()); // pat_num = 1
    s3m[0x28..0x2A].copy_from_slice(&0x1320u16.to_le_bytes()); // ST3.20
    s3m[0x2A..0x2C].copy_from_slice(&(if unsigned_pcm { 2u16 } else { 1u16 }).to_le_bytes());
    s3m[0x2C..0x30].copy_from_slice(b"SCRM");
    s3m[0x30] = 64; // global volume
    s3m[0x31] = 4; // speed
    s3m[0x32] = 130; // bpm
    s3m[0x35] = 0xFC; // default pan table present

    // Enable 2 channels (0 = left, 8 = right), disable rest (0xFF)
    for ch in 0..32 {
        s3m[0x40 + ch] = match ch {
            0 => 0,
            1 => 8,
            _ => 0xFF,
        };
    }

    // Order table (3 bytes): pattern 0, skip (0xFE), end (0xFF)
    s3m.extend_from_slice(&[0x00, 0xFE, 0xFF]);
    // Placeholder parapointer slots: 1 instrument (2B), 1 pattern (2B)
    let ins_para_off = s3m.len();
    s3m.extend_from_slice(&[0u8; 2]);
    let pat_para_off = s3m.len();
    s3m.extend_from_slice(&[0u8; 2]);
    // Default pan table (32 bytes)
    let mut pan_tbl = [0u8; 32];
    pan_tbl[0] = 0x20 | 0x04;
    pan_tbl[1] = 0x20 | 0x0B;
    s3m.extend_from_slice(&pan_tbl);

    // Align to 16-byte paragraph for instrument header
    while s3m.len() % 16 != 0 {
        s3m.push(0);
    }
    let ins_off = s3m.len();
    let ins_para = (ins_off / 16) as u16;
    s3m[ins_para_off..ins_para_off + 2].copy_from_slice(&ins_para.to_le_bytes());

    let mut ins = vec![0u8; 80];
    ins[0] = 1; // PCM sample
    ins[0x10..0x14].copy_from_slice(&64u32.to_le_bytes()); // length = 64
    ins[0x14..0x18].copy_from_slice(&0u32.to_le_bytes()); // loop_beg
    ins[0x18..0x1C].copy_from_slice(&64u32.to_le_bytes()); // loop_end
    ins[0x1C] = 64; // volume
    ins[0x1F] = 0x01; // loop enabled, 8-bit mono
    ins[0x20..0x24].copy_from_slice(&8363u32.to_le_bytes()); // c2spd
    ins[0x30..0x38].copy_from_slice(b"S3MWave1");
    ins[0x4C..0x50].copy_from_slice(b"SCRS");
    s3m.extend_from_slice(&ins);

    // Align to 16 bytes for sample payload
    while s3m.len() % 16 != 0 {
        s3m.push(0);
    }
    let samp_off = s3m.len();
    let samp_para = samp_off / 16;
    s3m[ins_off + 0x0D] = ((samp_para >> 16) & 0xFF) as u8;
    s3m[ins_off + 0x0E..ins_off + 0x10].copy_from_slice(&((samp_para & 0xFFFF) as u16).to_le_bytes());
    for i in 0..64 {
        let signed: i8 = if i < 32 { 80 } else { -80 };
        let byte = if unsigned_pcm {
            (signed as u8).wrapping_add(128)
        } else {
            signed as u8
        };
        s3m.push(byte);
    }

    // Align to 16 bytes for pattern 0
    while s3m.len() % 16 != 0 {
        s3m.push(0);
    }
    let pat_off = s3m.len();
    let pat_para = (pat_off / 16) as u16;
    s3m[pat_para_off..pat_para_off + 2].copy_from_slice(&pat_para.to_le_bytes());

    let mut packed = Vec::new();
    // Row 0: ch0 note C-4 (0x40), ins 1, vol 60, cmd T (20) 135
    packed.extend_from_slice(&[0x20 | 0x40 | 0x80, 0x40, 1, 60, 20, 135]);
    packed.push(0); // end row 0
    // Row 1: ch1 note E-4 (0x44), ins 1, cmd X (24) 0x60
    packed.extend_from_slice(&[1 | 0x20 | 0x80, 0x44, 1, 24, 0x60]);
    packed.push(0); // end row 1
    // Row 2: ch0 note cut (0xFE)
    packed.extend_from_slice(&[0x20, 0xFE, 0]);
    packed.push(0);
    // Remaining 61 rows empty
    packed.extend(std::iter::repeat(0u8).take(61));

    let packed_len = (packed.len() + 2) as u16;
    s3m.extend_from_slice(&packed_len.to_le_bytes());
    s3m.extend_from_slice(&packed);
    s3m
}

fn build_mod_synthetic(tag: &[u8; 4], channels: usize) -> Vec<u8> {
    let mut mod_data = vec![0u8; 1084];
    mod_data[0..10].copy_from_slice(b"SynthMOD01");

    // Sample 1 at offset 20 (30 bytes): 32 words = 64 bytes, looping
    let s1 = 20;
    mod_data[s1..s1 + 8].copy_from_slice(b"ModBass1");
    mod_data[s1 + 22..s1 + 24].copy_from_slice(&32u16.to_be_bytes()); // len words
    mod_data[s1 + 24] = 0; // finetune
    mod_data[s1 + 25] = 64; // volume
    mod_data[s1 + 26..s1 + 28].copy_from_slice(&0u16.to_be_bytes()); // loop_start words
    mod_data[s1 + 28..s1 + 30].copy_from_slice(&32u16.to_be_bytes()); // loop_len words

    mod_data[950] = 1; // song_length = 1
    mod_data[951] = 127; // restart
    mod_data[952] = 0; // order[0] = pattern 0
    mod_data[0x438..0x43C].copy_from_slice(tag);

    // Pattern 0: 64 rows x channels x 4 bytes
    let mut pat = vec![0u8; 64 * channels * 4];
    // Row 0 ch 0: period 428 (C-2), sample 1, effect 0x0C vol 0x40
    let period: u16 = 428;
    let ins: u8 = 1;
    pat[0] = (ins & 0xF0) | ((period >> 8) as u8 & 0x0F);
    pat[1] = (period & 0xFF) as u8;
    pat[2] = ((ins & 0x0F) << 4) | 0x0C;
    pat[3] = 0x40;
    // Row 4 ch 1: period 339 (E-2), sample 1, effect 0x0D break to row 0
    let off = (4 * channels + 1) * 4;
    let period2: u16 = 339;
    pat[off] = (ins & 0xF0) | ((period2 >> 8) as u8 & 0x0F);
    pat[off + 1] = (period2 & 0xFF) as u8;
    pat[off + 2] = ((ins & 0x0F) << 4) | 0x0D;
    pat[off + 3] = 0x00;

    mod_data.extend_from_slice(&pat);
    // Sample 1 PCM: 64 signed 8-bit samples
    for i in 0..64 {
        let s: i8 = if i < 32 { 90 } else { -90 };
        mod_data.push(s as u8);
    }
    mod_data
}

struct SyntheticBank {
    pcm: Vec<i16>,
}

impl ExternalSampleBank for SyntheticBank {
    fn resolve_sample(
        &self,
        _instrument_index: usize,
        _sample_index: usize,
        _sample_name: &str,
    ) -> Option<ExternalSample<'_>> {
        Some(ExternalSample {
            pcm: &self.pcm,
            sample_rate: 8363,
            loop_start: 0,
            loop_length: self.pcm.len() as u32,
            loop_mode: LoopMode::Forward,
            volume: None,
            panning: None,
        })
    }
}

#[derive(Default)]
struct RecordingSink {
    note_ons: Vec<(usize, VoiceNoteOn)>,
    note_offs: Vec<usize>,
    note_cuts: Vec<usize>,
    pitch_updates: usize,
    vol_updates: usize,
}

impl VoiceSink for RecordingSink {
    fn note_on(&mut self, channel: usize, event: VoiceNoteOn) {
        self.note_ons.push((channel, event));
    }
    fn note_off(&mut self, channel: usize) {
        self.note_offs.push(channel);
    }
    fn note_cut(&mut self, channel: usize) {
        self.note_cuts.push(channel);
    }
    fn set_pitch(&mut self, _channel: usize, _frequency_hz: f32) {
        self.pitch_updates += 1;
    }
    fn set_volume_pan(&mut self, _channel: usize, _volume: f32, _panning: f32) {
        self.vol_updates += 1;
    }
    fn reset(&mut self) {
        self.note_ons.clear();
        self.note_offs.clear();
        self.note_cuts.clear();
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn xm_standard_8bit_and_16bit_parse_and_render() {
    for (use_16bit, ping_pong) in [(false, false), (true, true)] {
        let data = build_xm_standard(use_16bit, ping_pong);
        assert_eq!(detect(&data), Some(Format::Xm));
        assert!(detect_xm(&data));
        let hdr = parse_header(&data).unwrap();
        assert_eq!(hdr.format, Format::Xm);
        assert_eq!(hdr.channels, 2);

        let module = parse(&data).unwrap();
        assert_eq!(module.title, "SynthXMTest");
        assert_eq!(module.frequency_mode, FrequencyMode::Linear);
        assert!(!module.is_sequence_only);
        assert_eq!(module.total_sample_count(), 1);
        assert_eq!(module.total_audio_bytes(), if use_16bit { 128 } else { 64 });

        let s = &module.instruments[0].samples[0];
        assert_eq!(
            s.loop_mode,
            if ping_pong {
                LoopMode::PingPong
            } else {
                LoopMode::Forward
            }
        );
        match &s.data {
            SampleData::Pcm8(v) => {
                assert!(!use_16bit);
                assert_eq!(v[0], 96);
                assert_eq!(v[32], -96);
            }
            SampleData::Pcm16(v) => {
                assert!(use_16bit);
                assert_eq!(v[0], 16000);
                assert_eq!(v[32], -16000);
            }
            SampleData::External => panic!("expected embedded PCM"),
        }

        let cfg = RenderConfig {
            target_loops: 0,
            tail_seconds: 0.02,
            max_seconds: 2.0,
            ..Default::default()
        };
        let mut player = TrackerPlayer::new(module, cfg).unwrap();
        let res = player.render_all().unwrap();
        assert!(res.frames > 0);
        assert!(res.ended_naturally);
        assert!(res.samples.iter().any(|&x| x != 0));
    }
}

#[test]
fn xm_sequence_only_external_bank_and_voice_sink() {
    let data = build_xm_sequence_only();
    assert_eq!(detect(&data), Some(Format::Xm));

    let module = parse_xm(&data).unwrap();
    assert!(module.is_sequence_only);
    assert_eq!(module.version, 0xDDBA);
    assert_eq!(module.instruments.len(), 2);
    assert_eq!(module.instruments[0].samples.len(), 1);
    assert_eq!(module.instruments[0].samples[0].name, "ext_01.wav");
    assert!(module.instruments[0].samples[0].is_external());
    assert_eq!(module.instruments[1].samples.len(), 0);
    assert_eq!(module.total_audio_bytes(), 0);

    // Rendering with EmptySampleBank produces silence without panicking.
    let cfg = RenderConfig {
        target_loops: 0,
        tail_seconds: 0.01,
        max_seconds: 1.0,
        ..Default::default()
    };
    let mut player = TrackerPlayer::new(module.clone(), cfg).unwrap();
    let silent = player.render_all_with_bank(&EmptySampleBank).unwrap();
    assert!(silent.frames > 0);
    assert!(silent.samples.iter().all(|&x| x == 0));

    // Rendering with an ExternalSampleBank produces real stereo audio.
    let bank = SyntheticBank {
        pcm: (0..32)
            .map(|i| if i < 16 { 18000 } else { -18000 })
            .collect(),
    };
    player.reset();
    let rendered = player.render_all_with_bank(&bank).unwrap();
    assert!(rendered.samples.iter().any(|&x| x != 0));

    // Driving a hardware VoiceSink emits note_on events and accurate tick durations.
    let mut sink_player = TrackerPlayer::new(module, cfg).unwrap();
    let mut sink = RecordingSink::default();
    let mut total_ticks = 0;
    while !sink_player.is_finished() && total_ticks < 64 {
        let dt = sink_player.step_tick_to_sink(&mut sink);
        assert!(dt > 0.0 || sink_player.is_finished());
        total_ticks += 1;
    }
    assert_eq!(sink.note_ons.len(), 2);
    assert_eq!(sink.note_ons[0].0, 0);
    assert_eq!(sink.note_ons[0].1.note, 49);
    assert_eq!(sink.note_ons[1].1.note, 53);
}

#[test]
fn s3m_signed_and_unsigned_parse_and_render() {
    for unsigned_pcm in [true, false] {
        let data = build_s3m_synthetic(unsigned_pcm);
        assert_eq!(detect(&data), Some(Format::S3m));
        assert!(detect_s3m(&data));

        let module = parse_s3m(&data).unwrap();
        assert_eq!(module.format, Format::S3m);
        assert_eq!(module.title, "SynthS3M01");
        assert_eq!(module.channels, 2);
        assert_eq!(module.order_table, vec![0]);
        assert!(!module.is_sequence_only);
        assert_eq!(module.patterns[0].cell(2, 0).unwrap().note, Note::NoteCut);

        let cfg = RenderConfig {
            target_loops: 0,
            tail_seconds: 0.01,
            max_seconds: 0.5,
            ..Default::default()
        };
        let mut player = TrackerPlayer::new(module, cfg).unwrap();
        let res = player.render_all().unwrap();
        assert!(res.frames > 0);
        assert!(res.samples.iter().any(|&x| x != 0));
    }
}

#[test]
fn mod_all_tags_parse_and_render() {
    let tags: &[(&[u8; 4], usize)] = &[
        (b"M.K.", 4),
        (b"4CHN", 4),
        (b"FLT4", 4),
        (b"6CHN", 6),
        (b"8CHN", 8),
        (b"FLT8", 8),
    ];
    for &(tag, ch) in tags {
        let data = build_mod_synthetic(tag, ch);
        assert_eq!(detect(&data), Some(Format::Mod));
        assert!(detect_mod(&data));

        let module = parse_mod(&data).unwrap();
        assert_eq!(module.format, Format::Mod);
        assert_eq!(module.channels as usize, ch);
        assert_eq!(module.patterns[0].cell(0, 0).unwrap().note, Note::Pitch(49));

        let cfg = RenderConfig {
            target_loops: 0,
            tail_seconds: 0.01,
            max_seconds: 1.0,
            ..Default::default()
        };
        let mut player = TrackerPlayer::new(module, cfg).unwrap();
        let res = player.render_all().unwrap();
        assert!(res.frames > 0);
        assert!(res.samples.iter().any(|&x| x != 0));
    }
}

#[test]
fn player_mute_solo_reset_and_streaming_apis() {
    let module = Module::parse(&build_xm_standard(false, false)).unwrap();
    let cfg = RenderConfig {
        target_loops: 0,
        tail_seconds: 0.01,
        max_seconds: 1.0,
        ..Default::default()
    };
    let mut player = TrackerPlayer::new(module, cfg).unwrap();

    // Mute both channels -> output must be silent.
    player.set_channel_mute(0, true);
    player.set_channel_mute(1, true);
    let mut l = [0.0f32; 512];
    let mut r = [0.0f32; 512];
    let n = player.render_f32_planar(&mut l, &mut r);
    assert_eq!(n, 512);
    assert!(l.iter().all(|&x| x == 0.0));
    assert!(r.iter().all(|&x| x == 0.0));

    // Solo channel 0 overrides mute and renders non-silent audio.
    player.reset();
    player.set_solo_channel(Some(0));
    let mut inter = [0.0f32; 1024];
    let n2 = player.render_f32_interleaved(&mut inter);
    assert_eq!(n2, 512);
    assert!(inter.iter().any(|&x| x != 0.0));

    let snaps = player.channel_snapshots();
    assert_eq!(snaps.len(), 2);
    assert!(!snaps[0].muted);
    assert!(snaps[1].muted);

    // Deterministic reset check.
    player.set_solo_channel(None);
    player.set_channel_mute(0, false);
    player.set_channel_mute(1, false);
    player.reset();
    let mut run_a = [0i16; 1024];
    let mut run_b = [0i16; 1024];
    player.render_i16(&mut run_a);
    player.reset();
    player.render_i16(&mut run_b);
    assert_eq!(run_a, run_b);
}

#[test]
fn negative_and_adversarial_inputs_rejected_without_panic() {
    assert_eq!(detect(&[]), None);
    assert_eq!(parse(&[]), Err(Error::InvalidMagic));
    assert_eq!(detect(&vec![0u8; 4096]), None);
    assert_eq!(detect(&vec![0xFFu8; 4096]), None);

    // Truncated valid modules must fail cleanly.
    let valid_xm = build_xm_standard(true, false);
    for len in [0, 17, 60, 80, 336, valid_xm.len() - 1] {
        assert!(!detect_xm(&valid_xm[..len]));
        assert!(parse_xm(&valid_xm[..len]).is_err());
    }

    let valid_s3m = build_s3m_synthetic(true);
    for len in [0, 0x30, 0x60, valid_s3m.len() - 1] {
        assert!(!detect_s3m(&valid_s3m[..len]));
        assert!(parse_s3m(&valid_s3m[..len]).is_err());
    }

    let valid_mod = build_mod_synthetic(b"M.K.", 4);
    for len in [0, 0x438, 1084, valid_mod.len() - 1] {
        assert!(!detect_mod(&valid_mod[..len]));
        assert!(parse_mod(&valid_mod[..len]).is_err());
    }

    // Deterministic pseudo-random fuzz buffers: 0 false positives, 0 panics.
    let mut seed: u64 = 0x1234_5678_9ABC_DEF0;
    for size in [32usize, 128, 512, 1084, 2048, 8192] {
        let mut buf = vec![0u8; size];
        for b in &mut buf {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            *b = (seed >> 33) as u8;
        }
        assert_eq!(detect(&buf), None);
        assert!(parse(&buf).is_err());
    }
}
