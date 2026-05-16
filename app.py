"""
musegan_pytorch.py
==================
Production-ready PyTorch implementation of MuseGAN
(Multi-Track Sequential Generative Adversarial Network)
for symbolic music generation from multi-track MIDI piano rolls.

Reference: Dong et al., "MuseGAN: Multi-track Sequential Generative Adversarial
           Networks for Symbolic Music Generation and Accompaniment" (AAAI 2018)

Piano-roll tensor convention throughout this file:
    [B, N_BARS, N_STEPS_PER_BAR, N_PITCHES, N_TRACKS]
     B  = batch size
     N_BARS            = number of bars per sample
     N_STEPS_PER_BAR   = time-steps inside one bar (16th-note resolution)
     N_PITCHES         = MIDI pitch range used
     N_TRACKS          = simultaneous instrument tracks
"""

import math
import warnings
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

# ── optional 8-bit Adam (bitsandbytes) ───────────────────────────────────────
try:
    import bitsandbytes as bnb
    _HAS_BNB = True
except ImportError:
    _HAS_BNB = False
    warnings.warn(
        "bitsandbytes not found – falling back to AdamW. "
        "Install with: pip install bitsandbytes",
        stacklevel=2,
    )

# ─────────────────────────────────────────────────────────────────────────────
# 1.  GLOBAL HYPER-PARAMETERS
# ─────────────────────────────────────────────────────────────────────────────

BATCH_SIZE      = 64
N_BARS          = 2
N_STEPS_PER_BAR = 16
N_PITCHES       = 84
N_TRACKS        = 4
Z_DIM           = 32          # dimension of every individual latent vector

# Training knobs
N_CRITIC        = 5           # critic updates per generator update (WGAN-GP)
LAMBDA_GP       = 10.0        # gradient-penalty coefficient
LR_G            = 1e-4
LR_D            = 1e-4
BETAS           = (0.5, 0.9)  # Adam β₁, β₂ (WGAN-GP paper recommendation)
N_EPOCHS        = 300
LOG_EVERY       = 50          # log every N batches


# ─────────────────────────────────────────────────────────────────────────────
# 2.  GENERATOR BUILDING BLOCKS
# ─────────────────────────────────────────────────────────────────────────────

class TemporalNetwork(nn.Module):
    """
    Maps a per-sample latent vector z ∈ ℝ^{Z_DIM} to a sequence of
    bar-level embeddings: ℝ^{Z_DIM} → ℝ^{N_BARS × Z_DIM}.

    We treat the output as a "1-D sequence image":
        input  view : [B, Z_DIM, 1, 1]   (spatial H=1, W=1)
        output view : [B, Z_DIM, N_BARS, 1]  then squeezed to [B, N_BARS, Z_DIM]

    Two transposed-conv steps double the time dimension each time:
        1×1  →  2×1  →  N_BARS×1   (works for N_BARS = 2 or any power of 2)
    """

    def __init__(self, z_dim: int = Z_DIM, n_bars: int = N_BARS):
        super().__init__()
        self.z_dim  = z_dim
        self.n_bars = n_bars

        # Number of up-sampling steps needed: n_bars = 2^n_steps
        n_steps = int(math.log2(n_bars))
        assert 2 ** n_steps == n_bars, "N_BARS must be a power of 2"

        layers = []
        for i in range(n_steps):
            in_ch  = z_dim if i == 0 else z_dim
            out_ch = z_dim
            # kernel (2,1) with stride (2,1): doubles temporal dim, keeps width=1
            layers += [
                nn.ConvTranspose2d(in_ch, out_ch, kernel_size=(2, 1), stride=(2, 1)),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            ]
        self.net = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        z : [B, Z_DIM]
        returns : [B, N_BARS, Z_DIM]
        """
        # [B, Z_DIM] → [B, Z_DIM, 1, 1]  (treat z as a 1×1 "feature map")
        x = z.unsqueeze(-1).unsqueeze(-1)
        # [B, Z_DIM, 1, 1] → [B, Z_DIM, N_BARS, 1]
        x = self.net(x)
        # [B, Z_DIM, N_BARS, 1] → [B, N_BARS, Z_DIM]
        x = x.squeeze(-1).permute(0, 2, 1)
        return x


# ─────────────────────────────────────────────────────────────────────────────

class BarGenerator(nn.Module):
    """
    Generates one bar for one track from a concatenated latent vector.

    Input  : z_bar ∈ ℝ^{Z_DIM*4}  (chords + style + melody + groove for one
                                    bar of one track)
    Output : [B, 1, N_STEPS_PER_BAR, N_PITCHES, 1]
              └ the leading/trailing 1s are bar-index and track-index slots;
                they let the master generator cat along those dims later.

    Architecture:
        Reshape into a small 2-D "seed" feature map, then progressively
        up-sample with ConvTranspose2d until we reach (N_STEPS_PER_BAR, N_PITCHES).
    """

    def __init__(
        self,
        z_dim:            int = Z_DIM,
        n_steps_per_bar:  int = N_STEPS_PER_BAR,
        n_pitches:        int = N_PITCHES,
        base_channels:    int = 512,
    ):
        super().__init__()
        self.z_dim           = z_dim
        self.n_steps_per_bar = n_steps_per_bar
        self.n_pitches       = n_pitches
        self.in_dim          = z_dim * 4   # chords | style | melody | groove

        # ── project latent → seed feature map ────────────────────────────────
        # We start from a (1, 1) spatial seed and up-sample to
        # (N_STEPS_PER_BAR, N_PITCHES) = (16, 84).
        # Chosen up-sampling schedule (approximate powers of 2):
        #   step  H×W      kernel  stride  pad
        #   0     1×1  →   (2,3)   (1,1)   0   → (2, 3)   H*2, W*3
        #   1     2×3  →   (2,2)   (2,2)   0   → (4, 7)   — slight mismatch handled by crop
        # Simpler: use linear projection into (base_ch × H0 × W0), then up-sample.
        # We pick H0=1, W0=1 and double both dims until we overshoot, then crop.

        self.linear = nn.Linear(self.in_dim, base_channels)

        # Up-sampling blocks: each doubles H and W
        # After 4 doubles: 1 → 2 → 4 → 8 → 16  (H OK for 16 steps)
        # After 4 doubles for W: 1 → 2 → 4 → 8 → 16, then crop to 84 in the final conv
        # We allow the final layer to map to exactly N_PITCHES via output_padding tricks
        # or an adaptive approach: up-sample to (16, 128) then crop to 84.
        channels = [base_channels, 256, 128, 64, 32]
        blocks   = []
        for i in range(len(channels) - 1):
            blocks += [
                nn.ConvTranspose2d(
                    channels[i], channels[i + 1],
                    kernel_size=4, stride=2, padding=1,  # exact 2× up-sample
                ),
                nn.BatchNorm2d(channels[i + 1]),
                nn.ReLU(inplace=True),
            ]
        self.blocks = nn.Sequential(*blocks)

        # Final conv: map 32 channels → 1 channel (the piano-roll "score"),
        # preserving spatial size.  We'll crop W to N_PITCHES afterwards.
        self.final_conv = nn.Conv2d(32, 1, kernel_size=1)
        self.activation = nn.Tanh()

        # Pre-compute spatial seed size so we can reshape cleanly
        # After 4 ConvTranspose (stride=2), spatial size = seed_h*16, seed_w*16
        # We need final H = 16, so seed_h = 1
        # We need final W ≥ 84, so seed_w = ceil(84/16) = 6  → final W = 96
        self._seed_h = 1
        self._seed_w = 6
        self._seed_ch = base_channels
        # Redefine linear to project into seed spatial map
        self.linear = nn.Linear(self.in_dim, self._seed_ch * self._seed_h * self._seed_w)

    def forward(self, z_bar: torch.Tensor) -> torch.Tensor:
        """
        z_bar : [B, Z_DIM * 4]
        returns : [B, 1, N_STEPS_PER_BAR, N_PITCHES, 1]
        """
        B = z_bar.size(0)

        # [B, Z_DIM*4] → [B, C*H0*W0] → [B, C, H0, W0]
        x = self.linear(z_bar)
        x = x.view(B, self._seed_ch, self._seed_h, self._seed_w)

        # [B, C, 1, 6] → up-sample → [B, 32, 16, 96]
        x = self.blocks(x)

        # [B, 32, 16, 96] → [B, 1, 16, 96]
        x = self.final_conv(x)

        # Crop width from 96 → N_PITCHES (84)
        x = x[:, :, :, : self.n_pitches]          # [B, 1, 16, 84]

        x = self.activation(x)

        # Add bar and track singleton dims:
        # [B, 1, 16, 84] → [B, 1, 16, 84, 1]
        x = x.unsqueeze(-1)
        return x


# ─────────────────────────────────────────────────────────────────────────────
# 3.  MASTER GENERATOR
# ─────────────────────────────────────────────────────────────────────────────

class MuseGANGenerator(nn.Module):
    """
    Orchestrates four independent latent spaces to produce a full multi-track,
    multi-bar piano roll.

    Latent inputs
    ─────────────
    z_chords  : [B, Z_DIM]           – shared harmonic content (same for all tracks)
    z_style   : [B, Z_DIM]           – global style (same bar, same track)
    z_melody  : [B, N_TRACKS, Z_DIM] – per-track pitch content, varies across bars
    z_groove  : [B, N_TRACKS, Z_DIM] – per-track rhythmic feel, same across bars

    Output
    ──────
    score : [B, N_BARS, N_STEPS_PER_BAR, N_PITCHES, N_TRACKS]
    """

    def __init__(
        self,
        z_dim:           int = Z_DIM,
        n_bars:          int = N_BARS,
        n_steps_per_bar: int = N_STEPS_PER_BAR,
        n_pitches:       int = N_PITCHES,
        n_tracks:        int = N_TRACKS,
    ):
        super().__init__()
        self.z_dim           = z_dim
        self.n_bars          = n_bars
        self.n_steps_per_bar = n_steps_per_bar
        self.n_pitches       = n_pitches
        self.n_tracks        = n_tracks

        # Shared temporal network for chords (one across all tracks)
        self.chords_temporal = TemporalNetwork(z_dim, n_bars)

        # Per-track temporal networks for melody (each track has its own)
        self.melody_temporals = nn.ModuleList(
            [TemporalNetwork(z_dim, n_bars) for _ in range(n_tracks)]
        )

        # Per-track BarGenerators (each track generates its own bars)
        self.bar_generators = nn.ModuleList(
            [BarGenerator(z_dim, n_steps_per_bar, n_pitches) for _ in range(n_tracks)]
        )

    def forward(
        self,
        z_chords: torch.Tensor,   # [B, Z_DIM]
        z_style:  torch.Tensor,   # [B, Z_DIM]
        z_melody: torch.Tensor,   # [B, N_TRACKS, Z_DIM]
        z_groove: torch.Tensor,   # [B, N_TRACKS, Z_DIM]
    ) -> torch.Tensor:
        """
        Returns the generated piano roll:
            [B, N_BARS, N_STEPS_PER_BAR, N_PITCHES, N_TRACKS]
        """
        B = z_chords.size(0)

        # ── Chord latent: expand over bars ───────────────────────────────────
        # [B, Z_DIM] → [B, N_BARS, Z_DIM]
        chords_bars = self.chords_temporal(z_chords)

        # ── Style latent: broadcast over bars (same style everywhere) ────────
        # [B, Z_DIM] → [B, 1, Z_DIM] → [B, N_BARS, Z_DIM]
        style_bars = z_style.unsqueeze(1).expand(-1, self.n_bars, -1)

        # Collect generated bars for all tracks
        track_bars = []  # will be N_TRACKS tensors of shape [B, N_BARS, steps, pitches, 1]

        for t in range(self.n_tracks):

            # ── Melody latent for track t: expand over bars ───────────────────
            # z_melody[:, t, :] : [B, Z_DIM]
            # → through track-t temporal network → [B, N_BARS, Z_DIM]
            melody_bars_t = self.melody_temporals[t](z_melody[:, t, :])

            # ── Groove latent for track t: broadcast over bars ────────────────
            # z_groove[:, t, :] : [B, Z_DIM]
            # → [B, 1, Z_DIM] → [B, N_BARS, Z_DIM]
            groove_bars_t = z_groove[:, t, :].unsqueeze(1).expand(-1, self.n_bars, -1)

            # ── Generate each bar for track t ─────────────────────────────────
            bar_list = []   # N_BARS tensors of [B, 1, steps, pitches, 1]
            for b in range(self.n_bars):
                # Concatenate all four latent streams for this (bar, track):
                # each slice is [B, Z_DIM]  →  cat → [B, Z_DIM * 4]
                z_bar = torch.cat(
                    [
                        chords_bars[:, b, :],   # shared harmonic
                        style_bars[:, b, :],    # global style
                        melody_bars_t[:, b, :], # track-specific pitch
                        groove_bars_t[:, b, :], # track-specific rhythm
                    ],
                    dim=-1,
                )  # [B, Z_DIM * 4]

                bar = self.bar_generators[t](z_bar)  # [B, 1, steps, pitches, 1]
                bar_list.append(bar)

            # Stack bars: list of N_BARS × [B, 1, steps, pitches, 1]
            #             → [B, N_BARS, steps, pitches, 1]
            track_bar = torch.cat(bar_list, dim=1)
            track_bars.append(track_bar)

        # Stack tracks: list of N_TRACKS × [B, N_BARS, steps, pitches, 1]
        #               → [B, N_BARS, steps, pitches, N_TRACKS]
        score = torch.cat(track_bars, dim=-1)
        return score


# ─────────────────────────────────────────────────────────────────────────────
# 4.  CRITIC  (no BatchNorm – required by WGAN-GP)
# ─────────────────────────────────────────────────────────────────────────────

class MuseGANCritic(nn.Module):
    """
    Collapses the 5-D piano-roll tensor to a scalar real/fake score.

    Input  : [B, N_BARS, N_STEPS_PER_BAR, N_PITCHES, N_TRACKS]
    We rearrange to treat N_TRACKS as channel dim for 3-D conv:
             [B, N_TRACKS, N_BARS, N_STEPS_PER_BAR, N_PITCHES]

    Three Conv3d blocks (LeakyReLU, NO BN) progressively downsample the
    (bars × steps × pitches) volume until a linear head produces the scalar.

    Batch Normalization is intentionally OMITTED – gradient penalty in
    WGAN-GP requires that the critic be a Lipschitz function, and BN
    breaks the per-sample Lipschitz constraint during the GP computation.
    """

    def __init__(
        self,
        n_bars:          int = N_BARS,
        n_steps_per_bar: int = N_STEPS_PER_BAR,
        n_pitches:       int = N_PITCHES,
        n_tracks:        int = N_TRACKS,
    ):
        super().__init__()
        self.n_tracks = n_tracks

        # ── Conv3d backbone ───────────────────────────────────────────────────
        # Input channels = N_TRACKS (each track is one "channel")
        # Spatial dims   = (N_BARS, N_STEPS_PER_BAR, N_PITCHES) = (2, 16, 84)
        def conv_block(in_ch, out_ch, kernel, stride, pad):
            return nn.Sequential(
                nn.Conv3d(in_ch, out_ch, kernel, stride=stride, padding=pad),
                nn.LeakyReLU(0.2, inplace=True),
                # LayerNorm over the spatial dims is WGAN-GP-safe; spectral norm
                # is another option.  We use neither here for clarity.
            )

        self.net = nn.Sequential(
            # [B, 4, 2, 16, 84] → [B, 64, 1, 8, 42]
            conv_block(n_tracks, 64,  kernel=(2, 2, 2), stride=(2, 2, 2), pad=0),
            # [B, 64, 1, 8, 42] → [B, 128, 1, 4, 21]
            conv_block(64,  128, kernel=(1, 2, 2), stride=(1, 2, 2), pad=0),
            # [B, 128, 1, 4, 21] → [B, 256, 1, 2, 10]
            conv_block(128, 256, kernel=(1, 2, 2), stride=(1, 2, 2), pad=0),
            # [B, 256, 1, 2, 10] → [B, 512, 1, 1, 5]
            conv_block(256, 512, kernel=(1, 2, 2), stride=(1, 2, 2), pad=0),
        )

        # Adaptive pool collapses whatever spatial remains to 1×1×1
        self.pool   = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.linear = nn.Linear(512, 1)

    def forward(self, score: torch.Tensor) -> torch.Tensor:
        """
        score : [B, N_BARS, N_STEPS_PER_BAR, N_PITCHES, N_TRACKS]
        returns : [B]  (un-activated Wasserstein score)
        """
        # [B, N_BARS, steps, pitches, N_TRACKS]
        # → permute → [B, N_TRACKS, N_BARS, steps, pitches]
        x = score.permute(0, 4, 1, 2, 3).contiguous()

        x = self.net(x)            # [B, 512, ?, ?, ?]
        x = self.pool(x)           # [B, 512, 1, 1, 1]
        x = x.view(x.size(0), -1) # [B, 512]
        x = self.linear(x)         # [B, 1]
        return x.squeeze(-1)       # [B]


# ─────────────────────────────────────────────────────────────────────────────
# 5.  WGAN-GP LOSS
# ─────────────────────────────────────────────────────────────────────────────

def gradient_penalty(
    critic:    nn.Module,
    real:      torch.Tensor,
    fake:      torch.Tensor,
    device:    torch.device,
    lambda_gp: float = LAMBDA_GP,
) -> torch.Tensor:
    """
    Computes the WGAN-GP gradient penalty term:

        GP = λ · E[ (‖∇_x̂ D(x̂)‖₂ − 1)² ]

    where x̂ = ε·x_real + (1−ε)·x_fake,  ε ~ Uniform(0,1).

    Args:
        critic : the discriminator / critic network
        real   : [B, N_BARS, steps, pitches, N_TRACKS]  real samples
        fake   : [B, N_BARS, steps, pitches, N_TRACKS]  generated samples
        device : torch device
        lambda_gp : penalty weight (default 10)
    """
    B = real.size(0)

    # Sample interpolation coefficients ε ∈ [0, 1] per sample
    # Shape: [B, 1, 1, 1, 1]  (broadcasts over all piano-roll dims)
    eps = torch.rand(B, 1, 1, 1, 1, device=device)

    # Interpolated samples x̂
    x_hat = (eps * real + (1.0 - eps) * fake.detach()).requires_grad_(True)

    # Critic score at interpolated points
    d_hat = critic(x_hat)  # [B]

    # Compute ∂D/∂x̂  via autograd
    gradients = torch.autograd.grad(
        outputs    = d_hat,
        inputs     = x_hat,
        grad_outputs = torch.ones_like(d_hat),   # dL/d(d_hat) = 1 for each sample
        create_graph = True,                     # we need to back-prop through GP itself
        retain_graph = True,
    )[0]  # [B, N_BARS, steps, pitches, N_TRACKS]

    # ‖∇‖₂ over all dims except batch
    grad_norm = gradients.reshape(B, -1).norm(p=2, dim=1)  # [B]

    # Penalty: (‖∇‖ − 1)²
    gp = lambda_gp * ((grad_norm - 1.0) ** 2).mean()
    return gp


# ─────────────────────────────────────────────────────────────────────────────
# 6.  OPTIMIZER FACTORY
# ─────────────────────────────────────────────────────────────────────────────

def make_optimizer(params, lr: float, use_8bit: bool = False):
    """
    Returns an 8-bit Adam optimizer when bitsandbytes is available and
    a CUDA device is present, otherwise falls back to AdamW.
    """
    if _HAS_BNB and use_8bit and torch.cuda.is_available():
        return bnb.optim.Adam8bit(params, lr=lr, betas=BETAS)
    return torch.optim.AdamW(params, lr=lr, betas=BETAS)


# ─────────────────────────────────────────────────────────────────────────────
# 7.  LATENT SAMPLING HELPER
# ─────────────────────────────────────────────────────────────────────────────

def sample_latents(batch_size: int, device: torch.device):
    """
    Draw i.i.d. Gaussian noise for the four latent spaces.

    Returns:
        z_chords : [B, Z_DIM]
        z_style  : [B, Z_DIM]
        z_melody : [B, N_TRACKS, Z_DIM]
        z_groove : [B, N_TRACKS, Z_DIM]
    """
    z_chords = torch.randn(batch_size, Z_DIM,              device=device)
    z_style  = torch.randn(batch_size, Z_DIM,              device=device)
    z_melody = torch.randn(batch_size, N_TRACKS, Z_DIM,    device=device)
    z_groove = torch.randn(batch_size, N_TRACKS, Z_DIM,    device=device)
    return z_chords, z_style, z_melody, z_groove


# ─────────────────────────────────────────────────────────────────────────────
# 8.  POST-PROCESSING – CONTINUOUS → DISCRETE PIANO ROLL
# ─────────────────────────────────────────────────────────────────────────────

def to_discrete_piano_roll(score: torch.Tensor) -> torch.Tensor:
    """
    Convert continuous generator output ∈ [−1, 1] to a discrete, one-hot
    piano roll where exactly one pitch is active per (timestep, track).

    Operation: argmax over the N_PITCHES dimension.

    Args:
        score : [B, N_BARS, N_STEPS_PER_BAR, N_PITCHES, N_TRACKS]
                values ∈ [−1, 1]

    Returns:
        discrete : [B, N_BARS, N_STEPS_PER_BAR, N_PITCHES, N_TRACKS]
                   one-hot, dtype=torch.float32
    """
    # argmax along the pitch dimension (dim=3) → [B, N_BARS, steps, N_TRACKS]
    pitch_indices = score.argmax(dim=3)

    # One-hot encode back to full pitch dimension
    # F.one_hot output: [B, N_BARS, steps, N_TRACKS, N_PITCHES]
    one_hot = F.one_hot(pitch_indices, num_classes=score.size(3)).float()

    # Permute to match original layout: [B, N_BARS, steps, N_PITCHES, N_TRACKS]
    discrete = one_hot.permute(0, 1, 2, 4, 3)
    return discrete


# ─────────────────────────────────────────────────────────────────────────────
# 9.  TRAINING LOOP
# ─────────────────────────────────────────────────────────────────────────────

def train(
    real_data:    torch.Tensor,
    n_epochs:     int           = N_EPOCHS,
    batch_size:   int           = BATCH_SIZE,
    n_critic:     int           = N_CRITIC,
    lambda_gp:    float         = LAMBDA_GP,
    compile_model: bool         = True,
    device:       Optional[torch.device] = None,
) -> Tuple[MuseGANGenerator, MuseGANCritic]:
    """
    Full WGAN-GP training loop for MuseGAN.

    Args:
        real_data     : tensor of real piano rolls
                        [N_SAMPLES, N_BARS, N_STEPS_PER_BAR, N_PITCHES, N_TRACKS]
        n_epochs      : number of full passes over the data set
        batch_size    : mini-batch size
        n_critic      : critic updates per generator update
        lambda_gp     : gradient-penalty weight
        compile_model : whether to apply torch.compile() (requires PyTorch ≥ 2.0)
        device        : torch.device; auto-detected if None

    Returns:
        (generator, critic) – trained models in eval() mode
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    use_amp = device.type == "cuda"
    print(f"[MuseGAN] device={device}  AMP={use_amp}  BNB={_HAS_BNB}")

    # ── instantiate models ────────────────────────────────────────────────────
    G = MuseGANGenerator().to(device)
    D = MuseGANCritic().to(device)

    # ── optional torch.compile() ──────────────────────────────────────────────
    if compile_model and hasattr(torch, "compile"):
        print("[MuseGAN] Compiling models with torch.compile() …")
        G = torch.compile(G)
        D = torch.compile(D)

    # ── optimizers ────────────────────────────────────────────────────────────
    opt_G = make_optimizer(G.parameters(), lr=LR_G)
    opt_D = make_optimizer(D.parameters(), lr=LR_D)

    # ── data loader ───────────────────────────────────────────────────────────
    dataset = TensorDataset(real_data)
    loader  = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)

    # AMP scaler (only meaningful on CUDA with float16; bfloat16 needs no scaler)
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    G.train()
    D.train()

    for epoch in range(1, n_epochs + 1):
        for batch_idx, (real_batch,) in enumerate(loader):
            real_batch = real_batch.to(device)
            B          = real_batch.size(0)

            # ════════════════════════════════════════════════════════════════
            # CRITIC UPDATE  (n_critic times per generator step)
            # ════════════════════════════════════════════════════════════════
            for _ in range(n_critic):
                opt_D.zero_grad(set_to_none=True)

                z = sample_latents(B, device)

                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16,
                                        enabled=use_amp):
                    fake_batch = G(*z).detach()           # stop gradients to G
                    d_real     = D(real_batch)             # [B]
                    d_fake     = D(fake_batch)             # [B]

                    # Wasserstein distance estimate (maximise → minimise negation)
                    w_dist = d_real.mean() - d_fake.mean()
                    gp     = gradient_penalty(D, real_batch, fake_batch, device, lambda_gp)
                    loss_D = -w_dist + gp                 # critic minimises this

                if scaler:
                    scaler.scale(loss_D).backward()
                    scaler.step(opt_D)
                    scaler.update()
                else:
                    loss_D.backward()
                    opt_D.step()

            # ════════════════════════════════════════════════════════════════
            # GENERATOR UPDATE  (once per n_critic critic steps)
            # ════════════════════════════════════════════════════════════════
            opt_G.zero_grad(set_to_none=True)

            z = sample_latents(B, device)

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16,
                                    enabled=use_amp):
                fake_batch = G(*z)
                d_fake_g   = D(fake_batch)
                loss_G     = -d_fake_g.mean()             # generator maximises D(fake)

            if scaler:
                scaler.scale(loss_G).backward()
                scaler.step(opt_G)
                scaler.update()
            else:
                loss_G.backward()
                opt_G.step()

            # ── logging ───────────────────────────────────────────────────────
            if batch_idx % LOG_EVERY == 0:
                w_est = (d_real.mean() - d_fake.mean()).item()
                print(
                    f"Epoch [{epoch:>4}/{n_epochs}]  "
                    f"Batch [{batch_idx:>4}]  "
                    f"Loss_D={loss_D.item():+.4f}  "
                    f"Loss_G={loss_G.item():+.4f}  "
                    f"W_dist={w_est:+.4f}"
                )

    G.eval()
    D.eval()
    return G, D


# ─────────────────────────────────────────────────────────────────────────────
# 10. CHECKPOINT UTILITIES
# ─────────────────────────────────────────────────────────────────────────────

def save_checkpoint(G: nn.Module, D: nn.Module, path: str = "musegan_ckpt.pt"):
    """Save generator + critic state dicts."""
    # If models were compiled, unwrap them first
    G_state = getattr(G, "_orig_mod", G).state_dict()
    D_state = getattr(D, "_orig_mod", D).state_dict()
    torch.save({"generator": G_state, "critic": D_state}, path)
    print(f"[MuseGAN] Checkpoint saved → {path}")


def load_checkpoint(path: str = "musegan_ckpt.pt", device: Optional[torch.device] = None):
    """Load generator + critic from a checkpoint file."""
    if device is None:
        device = torch.device("cpu")
    ckpt = torch.load(path, map_location=device)
    G = MuseGANGenerator().to(device)
    D = MuseGANCritic().to(device)
    G.load_state_dict(ckpt["generator"])
    D.load_state_dict(ckpt["critic"])
    return G, D


# ─────────────────────────────────────────────────────────────────────────────
# 11. INFERENCE HELPER
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def generate(
    G:          nn.Module,
    n_samples:  int = 4,
    device:     Optional[torch.device] = None,
    discrete:   bool = True,
) -> torch.Tensor:
    """
    Generate piano rolls from a trained generator.

    Args:
        G          : trained MuseGANGenerator (or compiled wrapper)
        n_samples  : number of samples to produce
        device     : torch device
        discrete   : if True, apply argmax post-processing

    Returns:
        piano_roll : [n_samples, N_BARS, N_STEPS_PER_BAR, N_PITCHES, N_TRACKS]
    """
    if device is None:
        device = next(G.parameters()).device

    G.eval()
    z = sample_latents(n_samples, device)
    score = G(*z)

    if discrete:
        score = to_discrete_piano_roll(score)

    return score.cpu()


# ─────────────────────────────────────────────────────────────────────────────
# 12. QUICK SMOKE-TEST  (run with: python musegan_pytorch.py)
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    print("=" * 60)
    print(" MuseGAN PyTorch — smoke test")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Using device : {device}")
    print(f"  PyTorch      : {torch.__version__}")

    # ── forward-pass sanity check ─────────────────────────────────────────────
    G = MuseGANGenerator().to(device)
    D = MuseGANCritic().to(device)

    B_test = 4
    z_chords, z_style, z_melody, z_groove = sample_latents(B_test, device)

    with torch.no_grad():
        fake = G(z_chords, z_style, z_melody, z_groove)

    expected = (B_test, N_BARS, N_STEPS_PER_BAR, N_PITCHES, N_TRACKS)
    assert fake.shape == expected, f"Generator output shape mismatch: {fake.shape} ≠ {expected}"
    print(f"  Generator output : {tuple(fake.shape)}  ✓")

    with torch.no_grad():
        score = D(fake)

    assert score.shape == (B_test,), f"Critic output shape mismatch: {score.shape}"
    print(f"  Critic   output : {tuple(score.shape)}  ✓")

    # ── discrete post-processing ──────────────────────────────────────────────
    discrete = to_discrete_piano_roll(fake.cpu())
    assert discrete.shape == expected
    # Each timestep/track should have exactly one pitch active
    assert (discrete.sum(dim=3) == 1).all(), "One-hot invariant violated"
    print(f"  Discrete roll   : {tuple(discrete.shape)}  ✓  (one-hot verified)")

    # ── parameter counts ──────────────────────────────────────────────────────
    n_G = sum(p.numel() for p in G.parameters() if p.requires_grad)
    n_D = sum(p.numel() for p in D.parameters() if p.requires_grad)
    print(f"  Generator params : {n_G:,}")
    print(f"  Critic    params : {n_D:,}")

    # ── mini training dry-run (2 epochs, tiny data) ───────────────────────────
    N_SAMPLES = BATCH_SIZE * 2
    fake_dataset = torch.randn(N_SAMPLES, N_BARS, N_STEPS_PER_BAR, N_PITCHES, N_TRACKS)
    print("\n  Running 2-epoch dry-run …")
    G_trained, D_trained = train(
        fake_dataset,
        n_epochs      = 2,
        batch_size    = BATCH_SIZE,
        compile_model = False,   # skip compile for speed in smoke test
        device        = device,
    )

    save_checkpoint(G_trained, D_trained, "musegan_smoke_ckpt.pt")
    G2, D2 = load_checkpoint("musegan_smoke_ckpt.pt", device=device)
    print("  Checkpoint save/load  ✓")

    samples = generate(G2, n_samples=2, device=device, discrete=True)
    print(f"  Generated samples : {tuple(samples.shape)}  ✓")
    print("\n  All checks passed. MuseGAN is ready for full training.")