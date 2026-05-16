# MuseGAN — Multi-Track Sequential GAN for Symbolic Music Generation

A production-ready PyTorch implementation of **MuseGAN** (Dong et al., AAAI 2018) for generating multi-track symbolic music from piano rolls.

## Architecture

The generator uses **four independent latent spaces** to control different musical attributes:

| Latent | Shape | Role |
|--------|-------|------|
| `z_chords` | `[B, Z_DIM]` | Shared harmonic content (same for all tracks) |
| `z_style` | `[B, Z_DIM]` | Global style (same bar, same track) |
| `z_melody` | `[B, N_TRACKS, Z_DIM]` | Per-track pitch content (varies across bars) |
| `z_groove` | `[B, N_TRACKS, Z_DIM]` | Per-track rhythmic feel (same across bars) |

**Output:** piano-roll tensor of shape `[B, N_BARS, N_STEPS_PER_BAR, N_PITCHES, N_TRACKS]`

## Hyper-parameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| `N_BARS` | 2 | Bars per sample |
| `N_STEPS_PER_BAR` | 16 | 16th-note resolution |
| `N_PITCHES` | 84 | MIDI pitch range (C2–C8) |
| `N_TRACKS` | 4 | Instrument tracks |
| `Z_DIM` | 32 | Latent vector dimension |
| `N_CRITIC` | 5 | Critic updates per generator step (WGAN-GP) |
| `LR_G / LR_D` | 1e-4 | Learning rates |

## Files

| File | Purpose |
|------|---------|
| `app.py` | Full MuseGAN implementation: model definitions, WGAN-GP training loop, checkpointing, inference |
| `generate_midi.py` | Export trained piano rolls to standard `.mid` files (multi-track) |

## Usage

### Quick smoke test

```bash
python app.py
```

Runs forward-pass checks, parameter counts, a 2-epoch dry-run on synthetic random data, checkpoint save/load, and MIDI generation.

### Generate MIDI from a trained checkpoint

```bash
python generate_midi.py
```

Loads `musegan_smoke_ckpt.pt` (created by `app.py`) and exports two `.mid` files that open in QuickTime Player (macOS).

### Full training

To train on real data, call the `train()` function with a tensor of real piano rolls:

```python
from app import train, MuseGANGenerator, MuseGANCritic

# real_data shape: [N_SAMPLES, 2, 16, 84, 4]
G, D = train(
    real_data,
    n_epochs=300,
    batch_size=64,
    compile_model=True,   # requires PyTorch ≥ 2.0
)
```

## Requirements

- Python ≥ 3.10
- PyTorch ≥ 2.0
- MIDIUtil (`pip install MIDIUtil` — installed automatically by `generate_midi.py`)
- bitsandbytes (optional, for 8-bit Adam on CUDA)

## References

- Dong et al., *"MuseGAN: Multi-track Sequential Generative Adversarial Networks for Symbolic Music Generation and Accompaniment"* (AAAI 2018)

## License

MIT