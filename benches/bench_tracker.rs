// SPDX-License-Identifier: MIT OR Apache-2.0

//! Audio rendering throughput benchmark for `libtracker`.

use std::hint::black_box;
use std::time::Instant;

use libtracker::{Module, RenderConfig, TrackerPlayer};

/// Builds a synthetic 8-channel XM module with 16-bit looping waveforms, volume envelopes,
/// panning, and vibrato for steady-state mixer benchmarking.
fn build_bench_xm() -> Module {
    let channels: u16 = 8;
    let rows: u16 = 64;
    let mut xm = vec![0u8; 60 + 276];
    xm[0..17].copy_from_slice(b"Extended Module: ");
    xm[17..29].copy_from_slice(b"BenchXM8Chan");
    xm[37] = 0x1A;
    xm[38..52].copy_from_slice(b"FastTracker v2");
    xm[58..60].copy_from_slice(&0x0104u16.to_le_bytes());
    xm[60..64].copy_from_slice(&276u32.to_le_bytes());
    xm[64..66].copy_from_slice(&1u16.to_le_bytes()); // song_length = 1
    xm[66..68].copy_from_slice(&0u16.to_le_bytes()); // restart = 0
    xm[68..70].copy_from_slice(&channels.to_le_bytes());
    xm[70..72].copy_from_slice(&1u16.to_le_bytes()); // 1 pattern
    xm[72..74].copy_from_slice(&1u16.to_le_bytes()); // 1 instrument
    xm[74..76].copy_from_slice(&1u16.to_le_bytes()); // linear freq
    xm[76..78].copy_from_slice(&6u16.to_le_bytes()); // speed = 6
    xm[78..80].copy_from_slice(&125u16.to_le_bytes()); // bpm = 125
    xm[80] = 0;

    // Pattern 0: 64 rows x 8 channels, polyphonic chord + vibrato + panning.
    let notes = [37u8, 41, 44, 49, 53, 56, 61, 65];
    let mut pat = Vec::new();
    for row in 0..rows {
        for (ch, &base_note) in notes.iter().enumerate() {
            if row % 16 == 0 {
                let note = base_note + ((row / 16) as u8 * 2);
                let pan = ((ch * 32) + 16).min(255) as u8;
                // Unpacked cell: note, inst=1, vol=0x48, fx=8 (pan), param=pan
                pat.extend_from_slice(&[note, 1, 0x48, 0x08, pan]);
            } else if row % 4 == 2 {
                // Vibrato on all channels
                pat.extend_from_slice(&[0x80 | 0x08 | 0x10, 0x04, 0x43]);
            } else {
                pat.push(0x80);
            }
        }
    }

    xm.extend_from_slice(&9u32.to_le_bytes());
    xm.push(0);
    xm.extend_from_slice(&rows.to_le_bytes());
    xm.extend_from_slice(&(pat.len() as u16).to_le_bytes());
    xm.extend_from_slice(&pat);

    // Instrument 1: volume envelope + 16-bit 256-frame looping sawtooth wave.
    let mut ihdr = vec![0u8; 263];
    ihdr[0..4].copy_from_slice(&263u32.to_le_bytes());
    ihdr[4..13].copy_from_slice(b"BenchLead");
    ihdr[27..29].copy_from_slice(&1u16.to_le_bytes());
    ihdr[29..33].copy_from_slice(&40u32.to_le_bytes());
    ihdr[129..133].copy_from_slice(&[0, 0, 64, 0]);
    ihdr[133..137].copy_from_slice(&[8, 0, 52, 0]);
    ihdr[137..141].copy_from_slice(&[24, 0, 40, 0]);
    ihdr[225] = 3;
    ihdr[227] = 1;
    ihdr[233] = 0x03; // enabled | sustain
    ihdr[239..241].copy_from_slice(&256u16.to_le_bytes());
    xm.extend_from_slice(&ihdr);

    let frames = 256usize;
    let byte_len = frames * 2;
    let mut shdr = [0u8; 40];
    shdr[0..4].copy_from_slice(&(byte_len as u32).to_le_bytes());
    shdr[4..8].copy_from_slice(&0u32.to_le_bytes());
    shdr[8..12].copy_from_slice(&(byte_len as u32).to_le_bytes());
    shdr[12] = 64;
    shdr[14] = 0x01 | 0x10; // forward loop | 16-bit
    shdr[15] = 128;
    shdr[18..24].copy_from_slice(b"saw256");
    xm.extend_from_slice(&shdr);

    let mut prev: i16 = 0;
    for i in 0..frames {
        let target = (((i as i32) * 256) - 32768).clamp(-32768, 32767) as i16;
        let delta = target.wrapping_sub(prev);
        prev = target;
        xm.extend_from_slice(&delta.to_le_bytes());
    }

    Module::parse(&xm).unwrap()
}

fn main() {
    const TOTAL_FRAMES: usize = 44_100 * 10; // 10 seconds @ 44.1 kHz
    const CHUNK: usize = 1024;

    let module = build_bench_xm();
    let cfg = RenderConfig {
        target_loops: 1000,
        max_seconds: 600.0,
        ..RenderConfig::bgm_default()
    };

    // 1. Interleaved i16
    let mut player = TrackerPlayer::new(module, cfg).unwrap();
    let mut i16_buf = vec![0i16; CHUNK * 2];
    let t0 = Instant::now();
    let mut done = 0usize;
    while done < TOTAL_FRAMES {
        let n = (TOTAL_FRAMES - done).min(CHUNK);
        let got = player.render_i16(&mut i16_buf[..n * 2]);
        black_box(&i16_buf[..got * 2]);
        if got == 0 {
            player.reset();
        }
        done += got;
    }
    let dt_i16 = t0.elapsed().as_secs_f64();
    let rt_i16 = (TOTAL_FRAMES as f64 / 44_100.0) / dt_i16;
    let mfps_i16 = (TOTAL_FRAMES as f64 / dt_i16) / 1e6;

    // 2. Planar f32
    player.reset();
    let mut left = vec![0.0f32; CHUNK];
    let mut right = vec![0.0f32; CHUNK];
    let t1 = Instant::now();
    let mut done = 0usize;
    while done < TOTAL_FRAMES {
        let n = (TOTAL_FRAMES - done).min(CHUNK);
        let got = player.render_f32_planar(&mut left[..n], &mut right[..n]);
        black_box(&left[..got]);
        black_box(&right[..got]);
        if got == 0 {
            player.reset();
        }
        done += got;
    }
    let dt_planar = t1.elapsed().as_secs_f64();
    let rt_planar = (TOTAL_FRAMES as f64 / 44_100.0) / dt_planar;
    let mfps_planar = (TOTAL_FRAMES as f64 / dt_planar) / 1e6;

    println!(
        "bench_tracker (8-ch XM + vol env + vibrato, 10s @ 44.1kHz = {TOTAL_FRAMES} frames):\n\
         - render_i16:        {:.2} ms ({:.2} Mf/s, {:.1}x RT)\n\
         - render_f32_planar: {:.2} ms ({:.2} Mf/s, {:.1}x RT)",
        dt_i16 * 1000.0,
        mfps_i16,
        rt_i16,
        dt_planar * 1000.0,
        mfps_planar,
        rt_planar,
    );
}
