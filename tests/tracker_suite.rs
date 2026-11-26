// SPDX-License-Identifier: MIT OR Apache-2.0

//! Synthetic unit and integration test suite for `libtracker`.

use libtracker::{
    detect, detect_mod, detect_s3m, detect_xm, parse, parse_header, parse_mod, parse_s3m, parse_xm,
    EmptySampleBank, Envelope, EnvelopePoint, Error, ExternalSample, ExternalSampleBank, Format,
    FrequencyMode, Instrument, LoopMode, Module, Note, Pattern, PatternCell, RenderConfig, Sample,
    SampleData, TrackerPlayer, VoiceNoteOn, VoiceSink, MAX_SAMPLE_RATE,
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

// ---------------------------------------------------------------------------
// P0 & P1 Regression & Parity Tests
// ---------------------------------------------------------------------------

fn make_simple_module(
    freq_mode: FrequencyMode,
    rows: u16,
    cells: Vec<PatternCell>,
    instruments: Vec<Instrument>,
) -> Module {
    Module {
        format: Format::Xm,
        title: String::from("UnitTest"),
        tracker_name: String::from("UnitTest"),
        version: 0x0104,
        channels: 1,
        default_speed: 4,
        default_bpm: 125,
        global_volume: 64,
        restart_position: 0,
        frequency_mode: freq_mode,
        default_panning: vec![128],
        order_table: vec![0],
        patterns: vec![Pattern {
            rows,
            channels: 1,
            cells,
        }],
        instruments,
        is_sequence_only: false,
    }
}

fn make_const_instrument(val: i16, len: usize, loop_mode: LoopMode, vol_env: Envelope) -> Instrument {
    Instrument {
        name: String::from("Const"),
        note_sample_map: [0u8; 96],
        volume_envelope: vol_env,
        panning_envelope: Envelope::default(),
        vibrato_type: 0,
        vibrato_sweep: 0,
        vibrato_depth: 0,
        vibrato_rate: 0,
        volume_fadeout: 0,
        samples: vec![Sample {
            name: String::from("const"),
            length: len as u32,
            loop_start: 0,
            loop_length: if loop_mode == LoopMode::None { 0 } else { len as u32 },
            loop_mode,
            volume: 64,
            finetune: 0,
            panning: 128,
            relative_note: 0,
            c4_speed: 8363,
            is_16bit: true,
            data: SampleData::Pcm16(vec![val; len]),
        }],
    }
}

#[derive(Default)]
struct DetailedSink {
    events: Vec<&'static str>,
    vol_history: Vec<f32>,
    zero_vol_after_note_off: bool,
    saw_note_off: bool,
}

impl VoiceSink for DetailedSink {
    fn note_on(&mut self, _channel: usize, event: VoiceNoteOn) {
        self.events.push("note_on");
        self.vol_history.push(event.volume);
    }
    fn note_off(&mut self, _channel: usize) {
        self.events.push("note_off");
        self.saw_note_off = true;
    }
    fn note_cut(&mut self, _channel: usize) {
        self.events.push("note_cut");
    }
    fn set_pitch(&mut self, _channel: usize, _frequency_hz: f32) {}
    fn set_volume_pan(&mut self, _channel: usize, volume: f32, _panning: f32) {
        if self.saw_note_off && volume == 0.0 {
            self.zero_vol_after_note_off = true;
        }
        self.vol_history.push(volume);
    }
    fn reset(&mut self) {}
}

#[test]
fn step_tick_to_sink_fade_tail_termination_and_adsr_release() {
    // 1) Song with KeyOff and NO volume envelope: must NOT emit set_volume_pan(0.0) after note_off.
    let cells = vec![
        PatternCell {
            note: Note::Pitch(49),
            instrument: 1,
            ..Default::default()
        },
        PatternCell {
            note: Note::KeyOff,
            ..Default::default()
        },
        PatternCell::default(),
        PatternCell::default(),
    ];
    let inst = make_const_instrument(16000, 32, LoopMode::Forward, Envelope::default());
    let module = make_simple_module(FrequencyMode::Linear, 4, cells, vec![inst]);

    let cfg = RenderConfig {
        target_loops: 1,
        fade_out_seconds: 0.15,
        tail_seconds: 0.05,
        max_seconds: 10.0,
        ..Default::default()
    };
    let mut player = TrackerPlayer::new(module, cfg).unwrap();
    let mut sink = DetailedSink::default();

    let mut ticks = 0usize;
    let mut saw_fading = false;
    while !player.is_finished() && ticks < 500 {
        let dt = player.step_tick_to_sink(&mut sink);
        if player.is_fading() {
            saw_fading = true;
        }
        if !player.is_finished() {
            assert!(dt > 0.0);
        }
        ticks += 1;
    }

    assert!(player.is_finished(), "step_tick_to_sink must terminate after fade+tail");
    assert!(ticks < 200, "should terminate well before safety cap (took {ticks} ticks)");
    assert!(saw_fading, "should enter FadingOut phase before finishing");
    assert!(player.frames_rendered() > 0);
    assert!(player.elapsed_seconds() > 0.0);
    assert!(sink.saw_note_off);
    assert!(
        !sink.zero_vol_after_note_off,
        "must not zero voice volume after note_off when no software volume envelope is enabled"
    );
}

#[test]
fn external_sample_volume_panning_preserve_modulation_and_hoist_calls() {
    use core::sync::atomic::{AtomicUsize, Ordering};

    struct CountingExtBank {
        pcm: Vec<i16>,
        calls: AtomicUsize,
    }
    impl ExternalSampleBank for CountingExtBank {
        fn resolve_sample(
            &self,
            _instrument_index: usize,
            _sample_index: usize,
            _sample_name: &str,
        ) -> Option<ExternalSample<'_>> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            Some(ExternalSample {
                pcm: &self.pcm,
                sample_rate: 16_726, // 2x default 8363 Hz
                loop_start: 0,
                loop_length: self.pcm.len() as u32,
                loop_mode: LoopMode::Forward,
                volume: Some(32),   // half default volume
                panning: Some(192), // 75% right
            })
        }
    }

    // Volume envelope ramps from 64 -> 0 over 4 ticks.
    let vol_env = Envelope {
        points: vec![
            EnvelopePoint { tick: 0, value: 64 },
            EnvelopePoint { tick: 4, value: 0 },
        ],
        sustain_point: None,
        loop_start: None,
        loop_end: None,
        enabled: true,
    };
    let inst = Instrument {
        name: String::from("Ext"),
        note_sample_map: [0u8; 96],
        volume_envelope: vol_env,
        panning_envelope: Envelope::default(),
        vibrato_type: 0,
        vibrato_sweep: 0,
        vibrato_depth: 0,
        vibrato_rate: 0,
        volume_fadeout: 0,
        samples: vec![Sample {
            name: String::from("ext.wav"),
            length: 0,
            loop_start: 0,
            loop_length: 0,
            loop_mode: LoopMode::None,
            volume: 64,
            finetune: 0,
            panning: 128,
            relative_note: 0,
            c4_speed: 8363,
            is_16bit: true,
            data: SampleData::External,
        }],
    };
    let cells = vec![
        PatternCell {
            note: Note::Pitch(49),
            instrument: 1,
            ..Default::default()
        },
        PatternCell::default(),
        PatternCell::default(),
        PatternCell::default(),
    ];
    let mut module = make_simple_module(FrequencyMode::Linear, 4, cells, vec![inst]);
    module.is_sequence_only = true;

    let bank = CountingExtBank {
        pcm: vec![16384i16; 32],
        calls: AtomicUsize::new(0),
    };

    let cfg = RenderConfig {
        sample_rate: 44_100,
        target_loops: 0,
        tail_seconds: 0.0,
        max_seconds: 1.0,
        ..Default::default()
    };
    let mut player = TrackerPlayer::new(module, cfg).unwrap();

    // Render 5 ticks (~4410 frames @ 44.1kHz, 125 BPM -> 882 samples/tick).
    let mut left = vec![0.0f32; 4410];
    let mut right = vec![0.0f32; 4410];
    let n = player.render_f32_planar_with_bank(&mut left, &mut right, &bank);
    assert_eq!(n, 4410);

    // Hot-path hoisting check: resolve_sample must be called once per tick (~5-7 times),
    // NOT once per output frame (4410 times)!
    let calls = bank.calls.load(Ordering::Relaxed);
    assert!(
        calls <= 16,
        "resolve_sample should be hoisted to once per tick/sub-block, got {calls} calls for 4410 frames"
    );

    // Tick 0 (frame 10): envelope = 64/64, ext.volume = 32/64 = 0.5, ext.panning = 192/255 > 0.5.
    assert!(right[10] > left[10], "ext.panning=192 should pan right");
    assert!(right[10] > 0.1, "tick 0 should be audible");

    // Tick 4 (frame 4000): envelope = 0/64 -> MUST be silent (ext.volume did NOT clobber envelope!).
    assert!(
        left[4000].abs() < 1e-5 && right[4000].abs() < 1e-5,
        "volume envelope reaching 0 must silence ExternalSample even when ext.volume=Some(32), got ({}, {})",
        left[4000],
        right[4000]
    );
}

#[test]
fn envelope_tick0_consistent_across_rows_and_sustain_release() {
    // Envelope starts at value 0 on tick 0 and rises to 64 on tick 2, sustains at point 1 (tick 2),
    // then drops to 0 on tick 4 after KeyOff.
    let vol_env = Envelope {
        points: vec![
            EnvelopePoint { tick: 0, value: 0 },
            EnvelopePoint { tick: 2, value: 64 },
            EnvelopePoint { tick: 4, value: 0 },
        ],
        sustain_point: Some(1),
        loop_start: None,
        loop_end: None,
        enabled: true,
    };
    let mut inst = make_const_instrument(20000, 32, LoopMode::Forward, vol_env);
    inst.volume_fadeout = 4096;

    // Speed = 4:
    // Row 0: trigger C-4 (tick 0 -> env=0, tick 1 -> env=32, tick 2 -> env=64 sustain, tick 3 -> env=64)
    // Row 1: trigger E-4 (tick 0 MUST ALSO be env=0, NOT env=32!)
    // Row 2: KeyOff (releases sustain + starts fadeout)
    let cells = vec![
        PatternCell {
            note: Note::Pitch(49),
            instrument: 1,
            ..Default::default()
        },
        PatternCell {
            note: Note::Pitch(53),
            instrument: 1,
            ..Default::default()
        },
        PatternCell {
            note: Note::KeyOff,
            ..Default::default()
        },
        PatternCell::default(),
    ];
    let module = make_simple_module(FrequencyMode::Linear, 4, cells, vec![inst]);
    let cfg = RenderConfig {
        target_loops: 0,
        tail_seconds: 0.0,
        max_seconds: 1.0,
        ..Default::default()
    };
    let mut player = TrackerPlayer::new(module, cfg).unwrap();
    let mut sink = DetailedSink::default();

    // Row 0, tick 0 -> vol must be 0.0
    player.step_tick_to_sink(&mut sink);
    assert_eq!(player.channel_snapshot(0).unwrap().volume, 0.0);
    // Row 0, tick 1 -> vol = 0.5
    player.step_tick_to_sink(&mut sink);
    assert!((player.channel_snapshot(0).unwrap().volume - 0.5).abs() < 1e-4);
    // Row 0, tick 2 -> vol = 1.0 (sustain)
    player.step_tick_to_sink(&mut sink);
    assert!((player.channel_snapshot(0).unwrap().volume - 1.0).abs() < 1e-4);
    // Row 0, tick 3 -> still sustained at 1.0
    player.step_tick_to_sink(&mut sink);
    assert!((player.channel_snapshot(0).unwrap().volume - 1.0).abs() < 1e-4);

    // Row 1, tick 0 (new note!) -> vol MUST be 0.0 (no tick-0 off-by-one!)
    player.step_tick_to_sink(&mut sink);
    assert_eq!(
        player.channel_snapshot(0).unwrap().volume,
        0.0,
        "Row 1 tick 0 must evaluate envelope at tick 0, not tick 1"
    );
    // Row 1, tick 1 -> 0.5, tick 2 -> 1.0, tick 3 -> 1.0
    player.step_tick_to_sink(&mut sink);
    player.step_tick_to_sink(&mut sink);
    player.step_tick_to_sink(&mut sink);
    assert!((player.channel_snapshot(0).unwrap().volume - 1.0).abs() < 1e-4);

    // Row 2, tick 0 (KeyOff) -> sustain released + fadeout applied -> volume drops below 1.0
    player.step_tick_to_sink(&mut sink);
    assert!(player.channel_snapshot(0).unwrap().volume < 0.95);
}

#[test]
fn loop_interpolation_continuity_forward_and_pingpong() {
    // 1) Forward loop: samples 0..16 are constant +16384, post-loop samples 16..32 are -32768.
    //    Linear interpolation at loop_end - 1 (idx 15) MUST wrap to idx 0 (+16384), NEVER read idx 16 (-32768)!
    let mut pcm = vec![16384i16; 16];
    pcm.extend_from_slice(&[-32768i16; 16]);
    let inst = Instrument {
        name: String::from("LoopTest"),
        note_sample_map: [0u8; 96],
        volume_envelope: Envelope::default(),
        panning_envelope: Envelope::default(),
        vibrato_type: 0,
        vibrato_sweep: 0,
        vibrato_depth: 0,
        vibrato_rate: 0,
        volume_fadeout: 0,
        samples: vec![Sample {
            name: String::from("fwd"),
            length: 32,
            loop_start: 0,
            loop_length: 16,
            loop_mode: LoopMode::Forward,
            volume: 64,
            finetune: 0,
            panning: 128,
            relative_note: 0,
            c4_speed: 8363,
            is_16bit: true,
            data: SampleData::Pcm16(pcm.clone()),
        }],
    };
    let cells = vec![
        PatternCell {
            note: Note::Pitch(49),
            instrument: 1,
            ..Default::default()
        },
        PatternCell::default(),
    ];
    let module = make_simple_module(FrequencyMode::Linear, 2, cells.clone(), vec![inst]);
    let cfg = RenderConfig {
        sample_rate: 44_100,
        target_loops: 0,
        tail_seconds: 0.0,
        max_seconds: 1.0,
        linear_interpolation: true,
        ..Default::default()
    };
    let mut player = TrackerPlayer::new(module, cfg).unwrap();
    let mut left = vec![0.0f32; 2048];
    let mut right = vec![0.0f32; 2048];
    let n = player.render_f32_planar(&mut left, &mut right);
    assert_eq!(n, 2048);
    assert!(
        left.iter().all(|&s| s > 0.1),
        "Forward loop interpolation must wrap to loop_start and never read post-loop -32768 spike"
    );
    assert!(player.channel_snapshot(0).unwrap().active);

    // 2) PingPong loop with huge step (note 96 + extreme porta up 1FF) must never die or read post-loop.
    let mut inst_pp = make_const_instrument(16384, 32, LoopMode::PingPong, Envelope::default());
    inst_pp.samples[0].loop_length = 4; // tiny 4-sample loop so step >> loop_len
    if let SampleData::Pcm16(ref mut v) = inst_pp.samples[0].data {
        for s in &mut v[4..] {
            *s = -32768;
        }
    }
    let cells_pp = vec![
        PatternCell {
            note: Note::Pitch(96), // B-7 (very high pitch -> large step > loop_len)
            instrument: 1,
            effect: 0x01,
            effect_param: 0xFF,
            ..Default::default()
        },
        PatternCell {
            effect: 0x01,
            effect_param: 0xFF,
            ..Default::default()
        },
    ];
    let module_pp = make_simple_module(FrequencyMode::Linear, 2, cells_pp, vec![inst_pp]);
    let mut player_pp = TrackerPlayer::new(module_pp, cfg).unwrap();
    let n_pp = player_pp.render_f32_planar(&mut left, &mut right);
    assert_eq!(n_pp, 2048);
    assert!(
        left.iter().all(|&s| s.is_finite() && s > 0.1),
        "PingPong loop with large step must stay within [loop_start, loop_end) and never read post-loop"
    );
    assert!(player_pp.channel_snapshot(0).unwrap().active);
}

#[test]
fn frequency_mode_amiga_period_slides_differ_from_linear() {
    // Trigger C-4 (note 49, Amiga period 428) then slide up 110 (16 units/tick) for 3 subticks = 48 period units.
    // Amiga period becomes 428 - 48 = 380 -> freq = 428 * 8363 / 380 = 9419.38 Hz.
    // Linear semitone becomes 48 + 48/16 = 51 -> freq = 8363 * 2^(3/12) = 9945.34 Hz.
    let cells = vec![
        PatternCell {
            note: Note::Pitch(49),
            instrument: 1,
            effect: 0x01,
            effect_param: 0x10,
            ..Default::default()
        },
        PatternCell::default(),
    ];
    let inst = make_const_instrument(10000, 32, LoopMode::Forward, Envelope::default());
    let mod_amiga = make_simple_module(FrequencyMode::Amiga, 2, cells.clone(), vec![inst.clone()]);
    let mod_linear = make_simple_module(FrequencyMode::Linear, 2, cells, vec![inst]);

    let cfg = RenderConfig::default();
    let mut p_amiga = TrackerPlayer::new(mod_amiga, cfg).unwrap();
    let mut p_linear = TrackerPlayer::new(mod_linear, cfg).unwrap();
    let mut sink = DetailedSink::default();

    // Advance 4 ticks (tick 0 + 3 subticks of row 0).
    for _ in 0..4 {
        p_amiga.step_tick_to_sink(&mut sink);
        p_linear.step_tick_to_sink(&mut sink);
    }

    let hz_amiga = p_amiga.channel_snapshot(0).unwrap().frequency_hz;
    let hz_linear = p_linear.channel_snapshot(0).unwrap().frequency_hz;
    let expected_amiga = (428.0_f32 * 8363.0) / 380.0;
    assert!(
        (hz_amiga - expected_amiga).abs() < 1.0,
        "expected Amiga freq ~{expected_amiga}, got {hz_amiga}"
    );
    assert!(
        (hz_linear - hz_amiga).abs() > 400.0,
        "Amiga and Linear frequency modes must produce distinct slide curves"
    );
}

#[test]
fn effects_arpeggio_vibrato_reset_5xy_and_multisample_xm() {
    // Two-sample instrument: notes 1..=48 map to sample 0 (rel_note=0), notes 49..=96 map to sample 1 (rel_note=+12).
    let mut map = [0u8; 96];
    for slot in &mut map[48..96] {
        *slot = 1;
    }
    let s0 = Sample {
        name: String::from("low"),
        length: 32,
        loop_start: 0,
        loop_length: 32,
        loop_mode: LoopMode::Forward,
        volume: 64,
        finetune: 0,
        panning: 128,
        relative_note: 0,
        c4_speed: 8363,
        is_16bit: true,
        data: SampleData::Pcm16(vec![10000; 32]),
    };
    let mut s1 = s0.clone();
    s1.name = String::from("high");
    s1.relative_note = 12;

    let inst = Instrument {
        name: String::from("Multi"),
        note_sample_map: map,
        volume_envelope: Envelope::default(),
        panning_envelope: Envelope::default(),
        vibrato_type: 0,
        vibrato_sweep: 0,
        vibrato_depth: 0,
        vibrato_rate: 0,
        volume_fadeout: 0,
        samples: vec![s0, s1],
    };

    // Row 0: C-3 (note 37, sample 0), ins 1, arpeggio 037
    // Row 1: empty cell -> arpeggio ends, pitch MUST reset to C-3 (4181.5 Hz)!
    // Row 2: instrument-only cell (note=None, ins=1) -> must keep note 37 (sample 0), NOT clamp to 49 (sample 1)!
    // Row 3: C-4 (note 49) WITHOUT instrument -> must switch to sample 1 (rel_note=+12 -> 16726 Hz * 2 = 16726 Hz)!
    // Row 4: C-5 (note 61) with 3xx (tone porta speed 0x10)
    // Row 5: 502 (tone porta + vol slide down 2/tick)
    let cells = vec![
        PatternCell {
            note: Note::Pitch(37),
            instrument: 1,
            effect: 0x00,
            effect_param: 0x37,
            ..Default::default()
        },
        PatternCell::default(),
        PatternCell {
            note: Note::None,
            instrument: 1,
            ..Default::default()
        },
        PatternCell {
            note: Note::Pitch(49),
            instrument: 0,
            ..Default::default()
        },
        PatternCell {
            note: Note::Pitch(61),
            instrument: 0,
            effect: 0x03,
            effect_param: 0x10,
            ..Default::default()
        },
        PatternCell {
            note: Note::None,
            instrument: 0,
            effect: 0x05,
            effect_param: 0x02,
            ..Default::default()
        },
    ];
    let module = make_simple_module(FrequencyMode::Linear, 6, cells, vec![inst]);
    let mut player = TrackerPlayer::new(module, RenderConfig::default()).unwrap();
    let mut sink = DetailedSink::default();

    // Row 0 (4 ticks): tick 0 = base C-3 (4181.5 Hz), tick 1 = +3 semi, tick 2 = +7 semi
    player.step_tick_to_sink(&mut sink);
    let base_c3 = player.channel_snapshot(0).unwrap().frequency_hz;
    assert!((base_c3 - 4181.5).abs() < 1.0);
    player.step_tick_to_sink(&mut sink);
    assert!(player.channel_snapshot(0).unwrap().frequency_hz > base_c3 * 1.15);
    player.step_tick_to_sink(&mut sink);
    player.step_tick_to_sink(&mut sink);

    // Row 1, tick 0: arpeggio ended -> pitch must be restored to base_c3!
    player.step_tick_to_sink(&mut sink);
    assert!(
        (player.channel_snapshot(0).unwrap().frequency_hz - base_c3).abs() < 1.0,
        "arpeggio pitch must reset when effect ends"
    );
    for _ in 0..3 {
        player.step_tick_to_sink(&mut sink);
    }

    // Row 2, tick 0: instrument-only cell must preserve note 37 (not clamp to 49)
    player.step_tick_to_sink(&mut sink);
    assert_eq!(player.channel_snapshot(0).unwrap().note, 37);
    for _ in 0..3 {
        player.step_tick_to_sink(&mut sink);
    }

    // Row 3, tick 0: note 49 without instrument -> switches to sample 1 (rel_note=+12 -> 16726 Hz)
    player.step_tick_to_sink(&mut sink);
    let c4_s1_hz = player.channel_snapshot(0).unwrap().frequency_hz;
    assert!(
        (c4_s1_hz - 16_726.0).abs() < 2.0,
        "note-without-instrument must update sample map (expected ~16726 Hz, got {c4_s1_hz})"
    );
    for _ in 0..3 {
        player.step_tick_to_sink(&mut sink);
    }

    // Row 4 (4 ticks): tone porta starts sliding toward note 61
    for _ in 0..4 {
        player.step_tick_to_sink(&mut sink);
    }
    let hz_before_5xy = player.channel_snapshot(0).unwrap().frequency_hz;
    let vol_before_5xy = player.channel_snapshot(0).unwrap().volume;

    // Row 5 (4 ticks): 502 slides BOTH pitch up AND volume down!
    for _ in 0..4 {
        player.step_tick_to_sink(&mut sink);
    }
    let hz_after_5xy = player.channel_snapshot(0).unwrap().frequency_hz;
    let vol_after_5xy = player.channel_snapshot(0).unwrap().volume;
    assert!(hz_after_5xy > hz_before_5xy, "5xy must continue tone portamento");
    assert!(vol_after_5xy < vol_before_5xy, "5xy must apply volume slide");
}

#[test]
fn s3m_parapointer_aliasing_dos_guard_and_effect_fixes() {
    // 1) Adversarial S3M parapointer aliasing bomb: 255 instruments all pointing at one 512 KiB sample
    //    (255 * 512 KiB = 127.5 MiB > 64 MiB limit). Must be rejected cleanly without OOM!
    let mut bomb = vec![0u8; 0x60];
    bomb[0x1C] = 0x1A;
    bomb[0x1D] = 0x10;
    bomb[0x20..0x22].copy_from_slice(&1u16.to_le_bytes()); // ord_num = 1
    bomb[0x22..0x24].copy_from_slice(&255u16.to_le_bytes()); // ins_num = 255
    bomb[0x24..0x26].copy_from_slice(&0u16.to_le_bytes()); // pat_num = 0
    bomb[0x2A..0x2C].copy_from_slice(&2u16.to_le_bytes()); // unsigned
    bomb[0x2C..0x30].copy_from_slice(b"SCRM");
    bomb[0x31] = 6;
    bomb[0x32] = 125;
    bomb[0x40] = 0;
    for ch in 1..32 {
        bomb[0x40 + ch] = 0xFF;
    }
    bomb.push(0xFF); // order[0]
    let ins_tbl_off = bomb.len();
    bomb.extend_from_slice(&vec![0u8; 255 * 2]);
    while bomb.len() % 16 != 0 {
        bomb.push(0);
    }
    let ins_hdr_off = bomb.len();
    let ins_para = (ins_hdr_off / 16) as u16;
    for i in 0..255 {
        bomb[ins_tbl_off + i * 2..ins_tbl_off + i * 2 + 2]
            .copy_from_slice(&ins_para.to_le_bytes());
    }
    let mut ins = vec![0u8; 80];
    ins[0] = 1; // PCM
    ins[0x10..0x14].copy_from_slice(&(512u32 * 1024).to_le_bytes()); // 512 KiB
    ins[0x1C] = 64;
    ins[0x20..0x24].copy_from_slice(&8363u32.to_le_bytes());
    ins[0x4C..0x50].copy_from_slice(b"SCRS");
    bomb.extend_from_slice(&ins);
    while bomb.len() % 16 != 0 {
        bomb.push(0);
    }
    let samp_para = bomb.len() / 16;
    bomb[ins_hdr_off + 0x0D] = ((samp_para >> 16) & 0xFF) as u8;
    bomb[ins_hdr_off + 0x0E..ins_hdr_off + 0x10]
        .copy_from_slice(&((samp_para & 0xFFFF) as u16).to_le_bytes());
    bomb.resize(bomb.len() + 512 * 1024, 128);

    assert!(!detect_s3m(&bomb), "parapointer aliasing bomb must fail detect_s3m");
    assert_eq!(
        parse_s3m(&bomb),
        Err(Error::OutOfRange(
            "s3m total decoded sample bytes exceed 64 MiB limit"
        ))
    );

    // 2) S3M 0xFE order compaction + Bxx jump target remapping + T0x/DFx/EFx/FFx effects.
    let mut s3m = vec![0u8; 0x60];
    s3m[0x1C] = 0x1A;
    s3m[0x1D] = 0x10;
    s3m[0x20..0x22].copy_from_slice(&5u16.to_le_bytes()); // ord_num = 5: [0, 0xFE, 0xFE, 1, 0xFF]
    s3m[0x22..0x24].copy_from_slice(&0u16.to_le_bytes());
    s3m[0x24..0x26].copy_from_slice(&2u16.to_le_bytes()); // 2 patterns
    s3m[0x2A..0x2C].copy_from_slice(&2u16.to_le_bytes());
    s3m[0x2C..0x30].copy_from_slice(b"SCRM");
    s3m[0x31] = 4;
    s3m[0x32] = 125;
    s3m[0x40] = 0;
    for ch in 1..32 {
        s3m[0x40 + ch] = 0xFF;
    }
    s3m.extend_from_slice(&[0x00, 0xFE, 0xFE, 0x01, 0xFF]);
    let pat_tbl_off = s3m.len();
    s3m.extend_from_slice(&[0u8; 4]);

    // Pattern 0:
    // Row 0: T02 (tempo slide down 2/tick) -> must NOT drop BPM to 32!
    // Row 1: DF2 (fine vol down 2 -> XM EB2)
    // Row 2: B03 (jump to raw order 3 -> compacted order 1!)
    while s3m.len() % 16 != 0 {
        s3m.push(0);
    }
    let p0_para = (s3m.len() / 16) as u16;
    s3m[pat_tbl_off..pat_tbl_off + 2].copy_from_slice(&p0_para.to_le_bytes());
    let mut p0 = Vec::new();
    p0.extend_from_slice(&[0x80, 20, 0x02, 0]); // row 0: T02
    p0.extend_from_slice(&[0x80, 4, 0xF2, 0]);  // row 1: DF2
    p0.extend_from_slice(&[0x80, 2, 0x03, 0]);  // row 2: B03
    p0.extend(std::iter::repeat(0u8).take(61));
    s3m.extend_from_slice(&((p0.len() + 2) as u16).to_le_bytes());
    s3m.extend_from_slice(&p0);

    // Pattern 1: empty
    while s3m.len() % 16 != 0 {
        s3m.push(0);
    }
    let p1_para = (s3m.len() / 16) as u16;
    s3m[pat_tbl_off + 2..pat_tbl_off + 4].copy_from_slice(&p1_para.to_le_bytes());
    let p1 = vec![0u8; 64];
    s3m.extend_from_slice(&((p1.len() + 2) as u16).to_le_bytes());
    s3m.extend_from_slice(&p1);

    let module = parse_s3m(&s3m).unwrap();
    assert_eq!(module.order_table, vec![0, 1]);
    // DF2 mapped to XM EB2
    let c1 = module.patterns[0].cell(1, 0).unwrap();
    assert_eq!((c1.effect, c1.effect_param), (0x0E, 0xB2));
    // B03 remapped across two 0xFE markers to compacted order 1
    let c2 = module.patterns[0].cell(2, 0).unwrap();
    assert_eq!((c2.effect, c2.effect_param), (0x0B, 1));

    // Verify T02 slides BPM down smoothly from 125 (125 - 3*2 = 119), NOT slamming to 32 BPM!
    let mut player = TrackerPlayer::new(module, RenderConfig::default()).unwrap();
    let mut sink = DetailedSink::default();
    for _ in 0..4 {
        player.step_tick_to_sink(&mut sink);
    }
    assert_eq!(player.current_bpm(), 119);
}

#[test]
fn sibling_player_api_parity_and_config_validation() {
    let module = Module::parse(&build_xm_standard(false, false)).unwrap();

    // Config validation failures
    for bad in [
        RenderConfig { sample_rate: 0, ..Default::default() },
        RenderConfig { sample_rate: MAX_SAMPLE_RATE + 1, ..Default::default() },
        RenderConfig { fade_out_seconds: -1.0, ..Default::default() },
        RenderConfig { fade_out_seconds: f64::NAN, ..Default::default() },
        RenderConfig { tail_seconds: f64::INFINITY, ..Default::default() },
        RenderConfig { max_seconds: 0.0, ..Default::default() },
        RenderConfig { max_seconds: -5.0, ..Default::default() },
        RenderConfig { master_gain: -0.1, ..Default::default() },
        RenderConfig { master_gain: f32::NAN, ..Default::default() },
    ] {
        assert!(matches!(
            TrackerPlayer::new(module.clone(), bad),
            Err(Error::InvalidArgument(_))
        ));
    }

    let cfg = RenderConfig {
        sample_rate: 44_100,
        target_loops: 10,
        fade_out_seconds: 0.05,
        tail_seconds: 0.01,
        max_seconds: 10.0,
        ..Default::default()
    };
    let mut player = TrackerPlayer::new(module, cfg).unwrap();
    assert_eq!(player.channel_count(), 2);
    assert_eq!(player.frames_rendered(), 0);
    assert_eq!(player.elapsed_seconds(), 0.0);
    assert!(!player.is_fading());
    assert!(player.channel_snapshot(0).is_some());
    assert!(player.channel_snapshot(1).is_some());
    assert!(player.channel_snapshot(2).is_none());

    // Render 441 frames (0.01 s) then trigger manual fade-out
    let mut l = [0.0f32; 441];
    let mut r = [0.0f32; 441];
    assert_eq!(player.render_f32_planar(&mut l, &mut r), 441);
    assert_eq!(player.frames_rendered(), 441);
    assert!((player.elapsed_seconds() - 0.01).abs() < 1e-6);

    player.start_fade_out();
    assert!(player.is_fading());
    let res = player.render_all().unwrap();
    assert!(res.faded_out);
    assert!(player.is_finished());
}
