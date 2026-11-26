# libtracker

`libtracker` is a standalone, hardware-neutral, `#![no_std]` (`alloc`-compatible),
`#![forbid(unsafe_code)]`, zero-dependency pure-Rust tracker module parser and playback
engine supporting **FastTracker II `.XM`** (including console sequence-only external-bank
variants), **Scream Tracker 3 `.S3M`**, and **ProTracker `.MOD`**.

## Installation

Add `libtracker` to your `Cargo.toml` (zero dependencies, MSRV: **Rust 1.70**):

```toml
[dependencies]
libtracker = "0.1"
```

### Cargo Features

| Feature | Default | Description |
| :--- | :---: | :--- |
| `std` | Yes | Enables `alloc` and `std::error::Error` for `Error`. |
| `alloc` | via `std` | Enables full `Module` parsers (`parse`, `parse_xm`, `parse_s3m`, `parse_mod`) and `TrackerPlayer` in `#![no_std]` environments with an allocator. |
| *(none)* | — | Bare `#![no_std]` without `alloc`: exposes zero-allocation format detection (`detect`, `detect_xm`, `detect_s3m`, `detect_mod`), header parsers (`parse_header`), magic constants, `Error`/`Result`, and the `ExternalSampleBank`/`VoiceSink` bridge traits. |

## Supported Formats

| Format | Signature | Highlights |
| :--- | :--- | :--- |
| **FastTracker II `.XM`** | `"Extended Module: "` + `0x1A` at `0x25` | Standard 8-bit/16-bit delta-PCM modules AND console sequence-only `.XM` variants (where 40-byte sample headers follow the instrument block with `length = 0` because waveforms live in an external hardware sample bank; accepts non-standard version words such as `0xDDBA`). Full packed pattern decoding, 96-note sample maps, 12-point volume/panning envelopes with sustain & loop, vibrato, and fadeout. |
| **Scream Tracker 3 `.S3M`** | `"SCRM"` at `0x2C`, `0x1A 0x10` at `0x1C` | Parapointer instrument and 64-row packed pattern tables, 32-channel compact remapping, default pan table (`0xFC`), signed and unsigned 8/16-bit PCM (`ffi = 1 | 2`), and S3M effect translation. |
| **ProTracker `.MOD`** | `M.K.`, `M!K!`, `4CHN`, `6CHN`, `8CHN`, `FLT4`, `FLT8` at `0x438` | 31-sample header table, signed 8-bit PCM payloads, Amiga period-to-note conversion, and classic LRRL stereo panning. |

## External Sample-Bank & Hardware Voice Bridge

`libtracker` has zero hardware dependencies. Adapters for console sound hardware (such as
SPU/VAB sample banks) can bind sequence-only modules in either of two ways:

1. **`ExternalSampleBank`** — Supply decoded mono 16-bit PCM frames on demand to
   `TrackerPlayer::render_all_with_bank` / `render_i16_with_bank` / `render_f32_planar_with_bank`.
2. **`VoiceSink`** — Advance the sequencer one tick at a time via
   `TrackerPlayer::step_tick_to_sink` to emit `note_on`, `note_off`, `note_cut`, `set_pitch`,
   and `set_volume_pan` events directly to hardware voices.

## Quick Example

```rust
use libtracker::{
    EmptySampleBank, ExternalSample, ExternalSampleBank, LoopMode, Module, RenderConfig,
    TrackerPlayer,
};

// Build a minimal 1-channel, 1-pattern, 1-instrument sequence-only XM module.
let mut xm = vec![0u8; 60 + 276];
xm[0..17].copy_from_slice(b"Extended Module: ");
xm[17..21].copy_from_slice(b"Demo");
xm[37] = 0x1A;
xm[58..60].copy_from_slice(&0x0104u16.to_le_bytes());
xm[60..64].copy_from_slice(&276u32.to_le_bytes());
xm[64..66].copy_from_slice(&1u16.to_le_bytes());   // song length
xm[66..68].copy_from_slice(&0u16.to_le_bytes());   // restart pos
xm[68..70].copy_from_slice(&1u16.to_le_bytes());   // channels
xm[70..72].copy_from_slice(&1u16.to_le_bytes());   // patterns
xm[72..74].copy_from_slice(&1u16.to_le_bytes());   // instruments
xm[74..76].copy_from_slice(&1u16.to_le_bytes());   // linear freq
xm[76..78].copy_from_slice(&6u16.to_le_bytes());   // speed
xm[78..80].copy_from_slice(&125u16.to_le_bytes()); // bpm

// Pattern 0: 4 rows, row 0 plays C-4 (49) with instrument 1.
xm.extend_from_slice(&9u32.to_le_bytes());
xm.push(0);
xm.extend_from_slice(&4u16.to_le_bytes());
xm.extend_from_slice(&3u16.to_le_bytes());
xm.extend_from_slice(&[0x83, 49, 1]); // packed note + instrument

// Instrument 1: 29-byte header + 1 external (len = 0) 40-byte sample header.
xm.extend_from_slice(&29u32.to_le_bytes());
xm.extend_from_slice(&[0u8; 23]);
xm.extend_from_slice(&1u16.to_le_bytes());
let mut shdr = [0u8; 40];
shdr[12] = 64;  // volume
shdr[15] = 128; // pan
shdr[18..22].copy_from_slice(b"lead");
xm.extend_from_slice(&shdr);

let module = Module::parse(&xm).unwrap();
assert!(module.is_sequence_only);

struct ToneBank { pcm: Vec<i16> }
impl ExternalSampleBank for ToneBank {
    fn resolve_sample(&self, _i: usize, _s: usize, _name: &str) -> Option<ExternalSample<'_>> {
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

let bank = ToneBank { pcm: (0..32).map(|i| if i < 16 { 16000 } else { -16000 }).collect() };
let cfg = RenderConfig { target_loops: 0, tail_seconds: 0.01, max_seconds: 1.0, ..Default::default() };
let mut player = TrackerPlayer::new(module, cfg).unwrap();
let rendered = player.render_all_with_bank(&bank).unwrap();
assert!(rendered.samples.iter().any(|&s| s != 0));
```

## License

Dual-licensed under MIT (`LICENSE-MIT`) or Apache-2.0 (`LICENSE-APACHE`), at your option.
