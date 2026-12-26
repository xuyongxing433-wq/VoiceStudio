"""Mel-spectrogram extractor matching Seed-VC 22.05 kHz HiFT preprocessing."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from librosa.filters import mel as librosa_mel_fn


class MelSpectrogramExtractor(nn.Module):
    """Computes log-mel spectrograms matching Plachtaa/seed-vc modules/audio.py."""

    def __init__(
        self,
        n_fft: int = 1024,
        num_mels: int = 80,
        sampling_rate: int = 22050,
        hop_size: int = 256,
        win_size: int = 1024,
        fmin: float = 0.0,
        fmax: float | None = 8000.0,
    ):
        super().__init__()
        self.n_fft = int(n_fft)
        self.num_mels = int(num_mels)
        self.sampling_rate = int(sampling_rate)
        self.hop_size = int(hop_size)
        self.win_size = int(win_size)
        self.pad_amount = (self.n_fft - self.hop_size) // 2

        mel = librosa_mel_fn(
            sr=self.sampling_rate,
            n_fft=self.n_fft,
            n_mels=self.num_mels,
            fmin=fmin,
            fmax=fmax,
        )
        self.register_buffer("mel_basis", torch.from_numpy(mel).float(), persistent=False)
        self.register_buffer("hann_window", torch.hann_window(self.win_size).float(), persistent=False)

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        """Args: y [B, T] float32 -> returns [B, num_mels, T_mel]."""
        y = y.float()
        if y.size(-1) <= self.pad_amount:
            y = F.pad(y, (0, self.pad_amount + 1 - y.size(-1)), mode="constant")
        y = F.pad(y.unsqueeze(1), (self.pad_amount, self.pad_amount), mode="reflect").squeeze(1)

        spec = torch.view_as_real(
            torch.stft(
                y,
                self.n_fft,
                hop_length=self.hop_size,
                win_length=self.win_size,
                window=self.hann_window,
                center=False,
                pad_mode="reflect",
                normalized=False,
                onesided=True,
                return_complex=True,
            )
        )
        mag = torch.sqrt(spec.pow(2).sum(-1) + 1e-9)
        mel = torch.matmul(self.mel_basis, mag)
        return torch.log(torch.clamp(mel, min=1e-5))
