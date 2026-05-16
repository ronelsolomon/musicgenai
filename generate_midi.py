"""
generate_midi.py
================
Export MuseGAN piano-roll tensors to standard MIDI files.
Run after `python app.py` to hear the generated samples.
"""

import sys
import torch

# ── MIDI notes ───────────────────────────────────────────────────────────────
MIDI_OFFSET = 24          # lowest MIDI note in our 84-pitch range (C2)
TICKS_PER_BEAT = 480
BPM = 120

def piano_roll_to_midi(
    piano_roll: torch.Tensor,
    output_path: str = "generated.mid",
    bpm: int = BPM,
) -> None:
    """
    Convert a single piano-roll sample [N_BARS, N_STEPS_PER_BAR, N_PITCHES, N_TRACKS]
    to a multi-track MIDI file using the `midiutil` library.

    Install:  pip install MIDIUtil
    """
    try:
        from midiutil import MIDIFile
    except ImportError:
        print("Installing MIDIUtil …")
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "MIDIUtil"])
        from midiutil import MIDIFile

    # piano_roll shape: [N_BARS, N_STEPS_PER_BAR, N_PITCHES, N_TRACKS]
    n_bars, n_steps_per_bar, n_pitches, n_tracks = piano_roll.shape
    ticks_per_step = TICKS_PER_BEAT // 4   # 16th-note resolution

    mf = MIDIFile(n_tracks)
    track_names = ["Drums", "Piano", "Bass", "Pad"]

    for t in range(n_tracks):
        mf.addTrackName(t, 0, track_names[t] if t < len(track_names) else f"Track {t+1}")
        mf.addTempo(t, 0, bpm)
        # drums on track 0: channel 9 (MIDI drum channel)
        channel = 9 if t == 0 else t - 1
        program = 0 if t == 0 else [0, 32, 89][t - 1]  # Acoustic Grand, Synth Bass, Pad
        mf.addProgramChange(t, channel, 0, program)

        for bar in range(n_bars):
            for step in range(n_steps_per_bar):
                # Find the active pitch (argmax) at this timestep
                pitch_slice = piano_roll[bar, step, :, t]
                if pitch_slice.max() > 0:
                    # Get the pitch with highest activation (one-hot or continuous)
                    if pitch_slice.sum() > 0:
                        # For one-hot: argmax; for continuous: argmax
                        pitch_idx = pitch_slice.argmax().item()
                        midi_pitch = pitch_idx + MIDI_OFFSET

                        # Time in beats: bar * 4 beats + step * 0.25 beats
                        time = bar * 4.0 + step * 0.25
                        duration = 0.24  # roughly a 16th note
                        velocity = 80 + int(20 * torch.rand(1).item())

                        mf.addNote(t, channel, midi_pitch, time, duration, velocity)

    with open(output_path, "wb") as f:
        mf.writeFile(f)

    print(f"  MIDI saved → {output_path}")


def play_midi(midi_path: str) -> None:
    """Try to play MIDI on macOS using `open` (QuickTime Player)."""
    import subprocess, os
    if os.path.exists(midi_path):
        subprocess.run(["open", midi_path], check=False)
        print(f"  Playing: {midi_path}")


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Load the checkpoint trained by app.py and generate samples
    from app import load_checkpoint, generate, N_BARS, N_STEPS_PER_BAR, N_PITCHES, N_TRACKS

    device = torch.device("cpu")
    print("Loading trained MuseGAN from checkpoint …")
    try:
        G, D = load_checkpoint("musegan_smoke_ckpt.pt", device=device)
    except FileNotFoundError:
        print("  No checkpoint found. Run `python app.py` first.")
        sys.exit(1)

    n_samples = 2
    samples = generate(G, n_samples=n_samples, device=device, discrete=True)
    print(f"  Generated {n_samples} samples: {tuple(samples.shape)}")

    for i in range(n_samples):
        midi_path = f"generated_sample_{i}.mid"
        piano_roll_to_midi(samples[i], midi_path)
        play_midi(midi_path)