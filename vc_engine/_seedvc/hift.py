"""22.05 kHz HiFTNet vocoder matching CosyVoice / Seed-VC hift.pt (strict=True)."""
from __future__ import annotations

import warnings
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import get_window
from torch.distributions.uniform import Uniform
from torch.nn import Conv1d, ConvTranspose1d
from torch.nn.parameter import Parameter
from torch.nn.utils import remove_weight_norm, weight_norm


def _get_padding(kernel_size: int, dilation: int = 1) -> int:
    return int((kernel_size * dilation - dilation) / 2)


def _wn(module: nn.Module) -> nn.Module:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        return weight_norm(module)


class ConvRNNF0Predictor(nn.Module):
    def __init__(
        self,
        num_class: int = 1,
        in_channels: int = 80,
        cond_channels: int = 512,
    ):
        super().__init__()
        self.num_class = num_class
        self.condnet = nn.Sequential(
            _wn(Conv1d(in_channels, cond_channels, kernel_size=3, padding=1)),
            nn.ELU(),
            _wn(Conv1d(cond_channels, cond_channels, kernel_size=3, padding=1)),
            nn.ELU(),
            _wn(Conv1d(cond_channels, cond_channels, kernel_size=3, padding=1)),
            nn.ELU(),
            _wn(Conv1d(cond_channels, cond_channels, kernel_size=3, padding=1)),
            nn.ELU(),
            _wn(Conv1d(cond_channels, cond_channels, kernel_size=3, padding=1)),
            nn.ELU(),
        )
        self.classifier = nn.Linear(in_features=cond_channels, out_features=self.num_class)

    def remove_weight_norm(self) -> None:
        for layer in self.condnet:
            if isinstance(layer, Conv1d):
                remove_weight_norm(layer)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.condnet(x)
        x = x.transpose(1, 2)
        return torch.abs(self.classifier(x).squeeze(-1))


class Snake(nn.Module):
    def __init__(
        self,
        in_features: int,
        alpha: float = 1.0,
        alpha_trainable: bool = True,
        alpha_logscale: bool = False,
    ):
        super().__init__()
        self.in_features = in_features
        self.alpha_logscale = alpha_logscale
        if self.alpha_logscale:
            self.alpha = Parameter(torch.zeros(in_features) * alpha)
        else:
            self.alpha = Parameter(torch.ones(in_features) * alpha)
        self.alpha.requires_grad = alpha_trainable
        self.no_div_by_zero = 1e-9

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        alpha = self.alpha.unsqueeze(0).unsqueeze(-1)
        if self.alpha_logscale:
            alpha = torch.exp(alpha)
        return x + (1.0 / (alpha + self.no_div_by_zero)) * torch.pow(torch.sin(x * alpha), 2)


class ResBlock(nn.Module):
    def __init__(
        self,
        channels: int = 512,
        kernel_size: int = 3,
        dilations: List[int] | None = None,
    ):
        super().__init__()
        if dilations is None:
            dilations = [1, 3, 5]
        self.convs1 = nn.ModuleList()
        self.convs2 = nn.ModuleList()
        for dilation in dilations:
            self.convs1.append(
                _wn(
                    Conv1d(
                        channels,
                        channels,
                        kernel_size,
                        1,
                        dilation=dilation,
                        padding=_get_padding(kernel_size, dilation),
                    )
                )
            )
            self.convs2.append(
                _wn(
                    Conv1d(
                        channels,
                        channels,
                        kernel_size,
                        1,
                        dilation=1,
                        padding=_get_padding(kernel_size, 1),
                    )
                )
            )
        self.activations1 = nn.ModuleList(
            [Snake(channels, alpha_logscale=False) for _ in range(len(self.convs1))]
        )
        self.activations2 = nn.ModuleList(
            [Snake(channels, alpha_logscale=False) for _ in range(len(self.convs2))]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for idx in range(len(self.convs1)):
            xt = self.activations1[idx](x)
            xt = self.convs1[idx](xt)
            xt = self.activations2[idx](xt)
            xt = self.convs2[idx](xt)
            x = xt + x
        return x

    def remove_weight_norm(self) -> None:
        for idx in range(len(self.convs1)):
            remove_weight_norm(self.convs1[idx])
            remove_weight_norm(self.convs2[idx])


class SineGen(nn.Module):
    def __init__(
        self,
        samp_rate: int,
        harmonic_num: int = 0,
        sine_amp: float = 0.1,
        noise_std: float = 0.003,
        voiced_threshold: float = 0.0,
    ):
        super().__init__()
        self.sine_amp = sine_amp
        self.noise_std = noise_std
        self.harmonic_num = harmonic_num
        self.sampling_rate = samp_rate
        self.voiced_threshold = voiced_threshold

    def _f02uv(self, f0: torch.Tensor) -> torch.Tensor:
        return (f0 > self.voiced_threshold).type(torch.float32)

    @torch.no_grad()
    def forward(self, f0: torch.Tensor):
        f_mat = torch.zeros(
            (f0.size(0), self.harmonic_num + 1, f0.size(-1)),
            device=f0.device,
            dtype=torch.float32,
        )
        f0_f = f0.float()
        for i in range(self.harmonic_num + 1):
            f_mat[:, i : i + 1, :] = f0_f * (i + 1) / self.sampling_rate

        theta_mat = 2.0 * np.pi * (torch.cumsum(f_mat, dim=-1) % 1.0)
        u_dist = Uniform(low=-np.pi, high=np.pi)
        phase_vec = u_dist.sample(sample_shape=(f0.size(0), self.harmonic_num + 1, 1)).to(
            f_mat.device
        )
        phase_vec[:, 0, :] = 0.0

        sine_waves = self.sine_amp * torch.sin(theta_mat + phase_vec)
        uv = self._f02uv(f0_f)
        noise_amp = uv * self.noise_std + (1.0 - uv) * self.sine_amp / 3.0
        noise = noise_amp * torch.randn_like(sine_waves)
        sine_waves = sine_waves * uv + noise
        return sine_waves, uv, noise


class SourceModuleHnNSF(nn.Module):
    def __init__(
        self,
        sampling_rate: int,
        upsample_scale: int,
        harmonic_num: int = 0,
        sine_amp: float = 0.1,
        add_noise_std: float = 0.003,
        voiced_threshod: float = 0.0,
    ):
        super().__init__()
        self.sine_amp = sine_amp
        self.noise_std = add_noise_std
        self.l_sin_gen = SineGen(
            sampling_rate, harmonic_num, sine_amp, add_noise_std, voiced_threshod
        )
        self.l_linear = nn.Linear(harmonic_num + 1, 1)
        self.l_tanh = nn.Tanh()

    def forward(self, x: torch.Tensor):
        with torch.no_grad():
            sine_wavs, uv, _ = self.l_sin_gen(x.transpose(1, 2))
            sine_wavs = sine_wavs.transpose(1, 2)
            uv = uv.transpose(1, 2)
        sine_merge = self.l_tanh(self.l_linear(sine_wavs))
        noise = torch.randn_like(uv) * self.sine_amp / 3.0
        return sine_merge, noise, uv


class HiFTGenerator(nn.Module):
    """HiFTNet Generator (Neural Source Filter + iSTFTNet) matching hift.pt."""

    def __init__(
        self,
        in_channels: int = 80,
        base_channels: int = 512,
        nb_harmonics: int = 8,
        sampling_rate: int = 22050,
        nsf_alpha: float = 0.1,
        nsf_sigma: float = 0.003,
        nsf_voiced_threshold: float = 10.0,
        upsample_rates: List[int] | None = None,
        upsample_kernel_sizes: List[int] | None = None,
        istft_params: Dict[str, int] | None = None,
        resblock_kernel_sizes: List[int] | None = None,
        resblock_dilation_sizes: List[List[int]] | None = None,
        source_resblock_kernel_sizes: List[int] | None = None,
        source_resblock_dilation_sizes: List[List[int]] | None = None,
        lrelu_slope: float = 0.1,
        audio_limit: float = 0.99,
        f0_predictor: nn.Module | None = None,
    ):
        super().__init__()
        upsample_rates = upsample_rates or [8, 8]
        upsample_kernel_sizes = upsample_kernel_sizes or [16, 16]
        istft_params = istft_params or {"n_fft": 16, "hop_len": 4}
        resblock_kernel_sizes = resblock_kernel_sizes or [3, 7, 11]
        resblock_dilation_sizes = resblock_dilation_sizes or [[1, 3, 5], [1, 3, 5], [1, 3, 5]]
        source_resblock_kernel_sizes = source_resblock_kernel_sizes or [7, 11]
        source_resblock_dilation_sizes = source_resblock_dilation_sizes or [[1, 3, 5], [1, 3, 5]]

        self.out_channels = 1
        self.nb_harmonics = nb_harmonics
        self.sampling_rate = sampling_rate
        self.istft_params = istft_params
        self.lrelu_slope = lrelu_slope
        self.audio_limit = audio_limit
        self.num_kernels = len(resblock_kernel_sizes)
        self.num_upsamples = len(upsample_rates)

        upsample_scale = int(np.prod(upsample_rates)) * int(istft_params["hop_len"])
        self.m_source = SourceModuleHnNSF(
            sampling_rate=sampling_rate,
            upsample_scale=upsample_scale,
            harmonic_num=nb_harmonics,
            sine_amp=nsf_alpha,
            add_noise_std=nsf_sigma,
            voiced_threshod=nsf_voiced_threshold,
        )
        self.f0_upsamp = nn.Upsample(scale_factor=upsample_scale)

        self.conv_pre = _wn(Conv1d(in_channels, base_channels, 7, 1, padding=3))

        self.ups = nn.ModuleList()
        for i, (u, k) in enumerate(zip(upsample_rates, upsample_kernel_sizes)):
            self.ups.append(
                _wn(
                    ConvTranspose1d(
                        base_channels // (2**i),
                        base_channels // (2 ** (i + 1)),
                        k,
                        u,
                        padding=(k - u) // 2,
                    )
                )
            )

        self.source_downs = nn.ModuleList()
        self.source_resblocks = nn.ModuleList()
        downsample_rates = [1] + upsample_rates[::-1][:-1]
        downsample_cum_rates = np.cumprod(downsample_rates)
        for i, (u, k, d) in enumerate(
            zip(
                downsample_cum_rates[::-1],
                source_resblock_kernel_sizes,
                source_resblock_dilation_sizes,
            )
        ):
            u_int = int(u)
            ch_i = base_channels // (2 ** (i + 1))
            if u_int == 1:
                self.source_downs.append(Conv1d(istft_params["n_fft"] + 2, ch_i, 1, 1))
            else:
                self.source_downs.append(
                    Conv1d(istft_params["n_fft"] + 2, ch_i, u_int * 2, u_int, padding=u_int // 2)
                )
            self.source_resblocks.append(ResBlock(ch_i, k, d))

        self.resblocks = nn.ModuleList()
        ch = base_channels
        for i in range(len(self.ups)):
            ch = base_channels // (2 ** (i + 1))
            for k, d in zip(resblock_kernel_sizes, resblock_dilation_sizes):
                self.resblocks.append(ResBlock(ch, k, d))

        self.conv_post = _wn(Conv1d(ch, istft_params["n_fft"] + 2, 7, 1, padding=3))
        self.reflection_pad = nn.ReflectionPad1d((1, 0))
        window = torch.from_numpy(
            get_window("hann", istft_params["n_fft"], fftbins=True).astype(np.float32)
        )
        self.register_buffer("stft_window", window, persistent=False)
        self.f0_predictor = f0_predictor

    def _f02source(self, f0: torch.Tensor) -> torch.Tensor:
        f0_up = self.f0_upsamp(f0[:, None]).transpose(1, 2)
        har_source, _, _ = self.m_source(f0_up)
        return har_source.transpose(1, 2)

    def _stft(self, x: torch.Tensor):
        spec = torch.stft(
            x,
            self.istft_params["n_fft"],
            self.istft_params["hop_len"],
            self.istft_params["n_fft"],
            window=self.stft_window,
            return_complex=True,
        )
        spec = torch.view_as_real(spec)
        return spec[..., 0], spec[..., 1]

    def _istft(self, magnitude: torch.Tensor, phase: torch.Tensor) -> torch.Tensor:
        magnitude = torch.clip(magnitude, max=1e2)
        real = magnitude * torch.cos(phase)
        imag = magnitude * torch.sin(phase)
        return torch.istft(
            torch.complex(real, imag),
            self.istft_params["n_fft"],
            self.istft_params["hop_len"],
            self.istft_params["n_fft"],
            window=self.stft_window,
        )

    def forward(self, x: torch.Tensor, f0: torch.Tensor | None = None) -> torch.Tensor:
        if f0 is None:
            assert self.f0_predictor is not None
            f0 = self.f0_predictor(x)
        s = self._f02source(f0)

        s_stft_real, s_stft_imag = self._stft(s.squeeze(1))
        s_stft = torch.cat([s_stft_real, s_stft_imag], dim=1)

        x = self.conv_pre(x)
        for i in range(self.num_upsamples):
            x = F.leaky_relu(x, self.lrelu_slope)
            x = self.ups[i](x)
            if i == self.num_upsamples - 1:
                x = self.reflection_pad(x)

            si = self.source_downs[i](s_stft)
            si = self.source_resblocks[i](si)
            x = x + si

            xs = self.resblocks[i * self.num_kernels](x)
            for j in range(1, self.num_kernels):
                xs = xs + self.resblocks[i * self.num_kernels + j](x)
            x = xs / self.num_kernels

        x = F.leaky_relu(x)
        x = self.conv_post(x)
        n_half = self.istft_params["n_fft"] // 2 + 1
        magnitude = torch.exp(x[:, :n_half, :])
        phase = torch.sin(x[:, n_half:, :])

        x = self._istft(magnitude, phase)
        return torch.clamp(x, -self.audio_limit, self.audio_limit)

    def remove_weight_norm(self) -> None:
        remove_weight_norm(self.conv_pre)
        for layer in self.ups:
            remove_weight_norm(layer)
        for block in self.resblocks:
            block.remove_weight_norm()
        for block in self.source_resblocks:
            block.remove_weight_norm()
        remove_weight_norm(self.conv_post)
        if self.f0_predictor is not None and hasattr(self.f0_predictor, "remove_weight_norm"):
            self.f0_predictor.remove_weight_norm()

    @torch.inference_mode()
    def inference(self, mel: torch.Tensor, f0: torch.Tensor | None = None) -> torch.Tensor:
        return self.forward(mel.float(), f0=f0)
