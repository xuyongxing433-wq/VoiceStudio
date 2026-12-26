"""Self-contained RVC v2 / v1 real-time voice conversion backend (no fairseq)."""
from __future__ import annotations

import gc
import logging
import math
import warnings
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from librosa.filters import mel as librosa_mel
from torch.nn.utils import remove_weight_norm, weight_norm
from torchaudio.transforms import Resample
from transformers import HubertConfig, HubertModel

import roles
from .base import VCParams

logger = logging.getLogger(__name__)

LRELU_SLOPE = 0.1


# ---------------------------------------------------------------------------
# ContentVec 768 / 256 (HuggingFace HubertModel with optional final_proj)
# ---------------------------------------------------------------------------


class _HubertWithFinalProj(HubertModel):
    def __init__(self, config: HubertConfig):
        super().__init__(config)
        self.final_proj = nn.Linear(config.hidden_size, config.classifier_proj_size)


def _load_contentvec(folder: Path, device: torch.device, use_fp16: bool) -> _HubertWithFinalProj:
    cfg = HubertConfig.from_pretrained(str(folder), local_files_only=True)
    model = _HubertWithFinalProj(cfg)
    sd = torch.load(folder / "pytorch_model.bin", map_location="cpu", weights_only=True)
    # Remap legacy weight_norm keys when transformers uses parametrizations
    prefix = "encoder.pos_conv_embed.conv."
    if (
        prefix + "parametrizations.weight.original0" in model.state_dict()
        and prefix + "weight_g" in sd
    ):
        sd[prefix + "parametrizations.weight.original0"] = sd.pop(prefix + "weight_g")
        sd[prefix + "parametrizations.weight.original1"] = sd.pop(prefix + "weight_v")
    model.load_state_dict(sd, strict=True)
    model.eval()
    if use_fp16:
        model = model.half()
    return model.to(device)


# ---------------------------------------------------------------------------
# RMVPE F0 Extractor (exact match to pretrain/rvc/rmvpe.pt with strict=True)
# ---------------------------------------------------------------------------


class _RMVPEConvBlockRes(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, momentum: float = 0.01):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, (3, 3), (1, 1), (1, 1), bias=False),
            nn.BatchNorm2d(out_channels, momentum=momentum),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, (3, 3), (1, 1), (1, 1), bias=False),
            nn.BatchNorm2d(out_channels, momentum=momentum),
            nn.ReLU(),
        )
        if in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, (1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(self, "shortcut"):
            return self.conv(x) + self.shortcut(x)
        return self.conv(x) + x


class _RMVPEResEncoderBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: tuple[int, int] | None,
        n_blocks: int = 1,
        momentum: float = 0.01,
    ):
        super().__init__()
        self.conv = nn.ModuleList(
            [_RMVPEConvBlockRes(in_channels, out_channels, momentum)]
            + [_RMVPEConvBlockRes(out_channels, out_channels, momentum) for _ in range(n_blocks - 1)]
        )
        self.pool = nn.AvgPool2d(kernel_size=kernel_size) if kernel_size is not None else None

    def forward(self, x: torch.Tensor):
        for blk in self.conv:
            x = blk(x)
        if self.pool is not None:
            return x, self.pool(x)
        return x


class _RMVPEResDecoderBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: tuple[int, int],
        n_blocks: int = 1,
        momentum: float = 0.01,
    ):
        super().__init__()
        out_padding = (0, 1) if stride == (1, 2) else (1, 1)
        self.conv1 = nn.Sequential(
            nn.ConvTranspose2d(
                in_channels,
                out_channels,
                (3, 3),
                stride=stride,
                padding=(1, 1),
                output_padding=out_padding,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels, momentum=momentum),
            nn.ReLU(),
        )
        self.conv2 = nn.ModuleList(
            [_RMVPEConvBlockRes(out_channels * 2, out_channels, momentum)]
            + [_RMVPEConvBlockRes(out_channels, out_channels, momentum) for _ in range(n_blocks - 1)]
        )

    def forward(self, x: torch.Tensor, concat_tensor: torch.Tensor) -> torch.Tensor:
        x = torch.cat((self.conv1(x), concat_tensor), dim=1)
        for blk in self.conv2:
            x = blk(x)
        return x


class _RMVPEEncoder(nn.Module):
    def __init__(
        self,
        in_channels: int,
        in_size: int,
        n_encoders: int,
        kernel_size: tuple[int, int],
        n_blocks: int,
        out_channels: int = 16,
        momentum: float = 0.01,
    ):
        super().__init__()
        self.bn = nn.BatchNorm2d(in_channels, momentum=momentum)
        self.layers = nn.ModuleList()
        for _ in range(n_encoders):
            self.layers.append(
                _RMVPEResEncoderBlock(in_channels, out_channels, kernel_size, n_blocks, momentum)
            )
            in_channels = out_channels
            out_channels *= 2
            in_size //= 2
        self.out_channel = out_channels

    def forward(self, x: torch.Tensor):
        skips = []
        x = self.bn(x)
        for layer in self.layers:
            skip, x = layer(x)
            skips.append(skip)
        return x, skips


class _RMVPEIntermediate(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        n_inters: int,
        n_blocks: int,
        momentum: float = 0.01,
    ):
        super().__init__()
        self.layers = nn.ModuleList(
            [_RMVPEResEncoderBlock(in_channels, out_channels, None, n_blocks, momentum)]
            + [
                _RMVPEResEncoderBlock(out_channels, out_channels, None, n_blocks, momentum)
                for _ in range(n_inters - 1)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class _RMVPEDecoder(nn.Module):
    def __init__(
        self,
        in_channels: int,
        n_decoders: int,
        stride: tuple[int, int],
        n_blocks: int,
        momentum: float = 0.01,
    ):
        super().__init__()
        self.layers = nn.ModuleList()
        for _ in range(n_decoders):
            out_channels = in_channels // 2
            self.layers.append(
                _RMVPEResDecoderBlock(in_channels, out_channels, stride, n_blocks, momentum)
            )
            in_channels = out_channels

    def forward(self, x: torch.Tensor, skips: list[torch.Tensor]) -> torch.Tensor:
        for i, layer in enumerate(self.layers):
            x = layer(x, skips[-1 - i])
        return x


class _RMVPEDeepUnet(nn.Module):
    def __init__(
        self,
        kernel_size: tuple[int, int],
        n_blocks: int,
        en_de_layers: int = 5,
        inter_layers: int = 4,
        in_channels: int = 1,
        en_out_channels: int = 16,
    ):
        super().__init__()
        self.encoder = _RMVPEEncoder(
            in_channels, 128, en_de_layers, kernel_size, n_blocks, en_out_channels
        )
        self.intermediate = _RMVPEIntermediate(
            self.encoder.out_channel // 2, self.encoder.out_channel, inter_layers, n_blocks
        )
        self.decoder = _RMVPEDecoder(
            self.encoder.out_channel, en_de_layers, kernel_size, n_blocks
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, skips = self.encoder(x)
        x = self.intermediate(x)
        return self.decoder(x, skips)


class _RMVPEBiGRU(nn.Module):
    def __init__(self, input_features: int, hidden_features: int, num_layers: int):
        super().__init__()
        self.gru = nn.GRU(
            input_features,
            hidden_features,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.gru(x)[0]


class _RMVPEE2E(nn.Module):
    def __init__(
        self,
        n_blocks: int = 4,
        n_gru: int = 1,
        kernel_size: tuple[int, int] = (2, 2),
        en_de_layers: int = 5,
        inter_layers: int = 4,
        in_channels: int = 1,
        en_out_channels: int = 16,
    ):
        super().__init__()
        self.unet = _RMVPEDeepUnet(
            kernel_size, n_blocks, en_de_layers, inter_layers, in_channels, en_out_channels
        )
        self.cnn = nn.Conv2d(en_out_channels, 3, (3, 3), padding=(1, 1))
        self.fc = nn.Sequential(
            _RMVPEBiGRU(3 * 128, 256, n_gru),
            nn.Linear(512, 360),
            nn.Dropout(0.25),
            nn.Sigmoid(),
        )

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        mel = mel.transpose(-1, -2).unsqueeze(1)
        x = self.cnn(self.unet(mel)).transpose(1, 2).flatten(-2)
        return self.fc(x)


class RMVPEPitchExtractor:
    """Clean PyTorch RMVPE F0 extractor matching pretrain/rvc/rmvpe.pt."""

    def __init__(self, model_path: Path, device: torch.device, use_fp16: bool = True):
        self.device = device
        self.use_fp16 = use_fp16 and device.type == "cuda"
        self.model = _RMVPEE2E(4, 1, (2, 2))
        ckpt = torch.load(model_path, map_location="cpu", weights_only=True)
        if isinstance(ckpt, dict) and "model" in ckpt and isinstance(ckpt["model"], dict):
            ckpt = ckpt["model"]
        self.model.load_state_dict(ckpt, strict=True)
        self.model.eval()
        if self.use_fp16:
            self.model = self.model.half()
        self.model = self.model.to(device)

        mel_basis = librosa_mel(
            sr=16000, n_fft=1024, n_mels=128, fmin=30.0, fmax=8000.0, htk=True
        )
        self._mel_basis = torch.from_numpy(mel_basis).float().to(device)
        self._hann = torch.hann_window(1024, device=device, dtype=torch.float32)
        self._cents_map = torch.arange(360, device=device, dtype=torch.float32) * 20.0 + 1997.3794084376191

    @torch.inference_mode()
    def infer_from_wav16k(self, wav16k: torch.Tensor, thred: float = 0.03) -> np.ndarray:
        """Extract 100 Hz F0 (Hz, 0 for unvoiced) from [1, T] 16kHz float32 tensor."""
        x = wav16k.float()
        fft = torch.stft(
            x,
            n_fft=1024,
            hop_length=160,
            win_length=1024,
            window=self._hann,
            center=True,
            return_complex=True,
        )
        mag = torch.sqrt(fft.real.pow(2) + fft.imag.pow(2))
        mel = torch.log(torch.clamp(torch.matmul(self._mel_basis, mag), min=1e-5))

        n_frames = mel.shape[-1]
        pad_len = 32 * ((n_frames - 1) // 32 + 1) - n_frames
        if pad_len > 0:
            mel = F.pad(mel, (0, pad_len), mode="constant")
        if self.use_fp16:
            mel = mel.half()
        hidden = self.model(mel)[:, :n_frames].float()  # [1, T, 360]

        idx = torch.arange(360, device=hidden.device)[None, None, :]
        center = torch.argmax(hidden, dim=2, keepdim=True)
        start = torch.clamp(center - 4, min=0)
        end = torch.clamp(center + 5, max=360)
        mask = (idx >= start) & (idx < end)
        weights = hidden * mask
        w_sum = weights.sum(dim=2)
        cents = (weights * self._cents_map[None, None, :]).sum(dim=2) / torch.clamp(w_sum, min=1e-9)
        f0 = 10.0 * (2.0 ** (cents / 1200.0))
        uv = hidden.max(dim=2)[0] < thred
        f0 = torch.where(uv, torch.zeros_like(f0), f0)
        return f0.squeeze(0).cpu().numpy().astype(np.float32)


# ---------------------------------------------------------------------------
# RVC v2 / v1 Synthesizer Architecture (exact match to official RVC state_dict)
# ---------------------------------------------------------------------------


def _sequence_mask(length: torch.Tensor, max_length: int | None = None) -> torch.Tensor:
    if max_length is None:
        max_length = int(length.max().item())
    x = torch.arange(max_length, dtype=length.dtype, device=length.device)
    return x.unsqueeze(0) < length.unsqueeze(1)


def _get_padding(kernel_size: int, dilation: int = 1) -> int:
    return int((kernel_size * dilation - dilation) / 2)


def _fused_add_tanh_sigmoid_multiply(
    input_a: torch.Tensor, input_b: torch.Tensor, n_channels: int
) -> torch.Tensor:
    in_act = input_a + input_b
    t_act = torch.tanh(in_act[:, :n_channels, :])
    s_act = torch.sigmoid(in_act[:, n_channels:, :])
    return t_act * s_act


class _LayerNorm(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-5):
        super().__init__()
        self.channels = channels
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(channels))
        self.beta = nn.Parameter(torch.zeros(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, -1)
        x = F.layer_norm(x, (self.channels,), self.gamma, self.beta, self.eps)
        return x.transpose(1, -1)


class _MultiHeadAttention(nn.Module):
    def __init__(
        self,
        channels: int,
        out_channels: int,
        n_heads: int,
        p_dropout: float = 0.0,
        window_size: int | None = 10,
        heads_share: bool = True,
    ):
        super().__init__()
        assert channels % n_heads == 0
        self.channels = channels
        self.out_channels = out_channels
        self.n_heads = n_heads
        self.k_channels = channels // n_heads
        self.window_size = window_size
        self.heads_share = heads_share

        self.conv_q = nn.Conv1d(channels, channels, 1)
        self.conv_k = nn.Conv1d(channels, channels, 1)
        self.conv_v = nn.Conv1d(channels, channels, 1)
        self.conv_o = nn.Conv1d(channels, out_channels, 1)
        self.drop = nn.Dropout(p_dropout)

        if window_size is not None:
            n_heads_rel = 1 if heads_share else n_heads
            rel_stddev = self.k_channels ** -0.5
            self.emb_rel_k = nn.Parameter(
                torch.randn(n_heads_rel, window_size * 2 + 1, self.k_channels) * rel_stddev
            )
            self.emb_rel_v = nn.Parameter(
                torch.randn(n_heads_rel, window_size * 2 + 1, self.k_channels) * rel_stddev
            )

    def _get_relative_embeddings(self, rel_emb: torch.Tensor, length: int) -> torch.Tensor:
        assert self.window_size is not None
        pad_length = max(length - (self.window_size + 1), 0)
        slice_start = max((self.window_size + 1) - length, 0)
        slice_end = slice_start + 2 * length - 1
        if pad_length > 0:
            padded = F.pad(rel_emb, (0, 0, pad_length, pad_length, 0, 0))
        else:
            padded = rel_emb
        return padded[:, slice_start:slice_end]

    @staticmethod
    def _relative_to_absolute(x: torch.Tensor) -> torch.Tensor:
        batch, heads, length, _ = x.size()
        x = F.pad(x, (0, 1))
        x_flat = x.view(batch, heads, length * 2 * length)
        x_flat = F.pad(x_flat, (0, length - 1))
        return x_flat.view(batch, heads, length + 1, 2 * length - 1)[
            :, :, :length, length - 1 :
        ]

    @staticmethod
    def _absolute_to_relative(x: torch.Tensor) -> torch.Tensor:
        batch, heads, length, _ = x.size()
        x = F.pad(x, (0, length - 1))
        x_flat = x.view(batch, heads, length * length + length * (length - 1))
        x_flat = F.pad(x_flat, (length, 0))
        return x_flat.view(batch, heads, length, 2 * length)[:, :, :, 1:]

    def forward(
        self, x: torch.Tensor, c: torch.Tensor, attn_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        q = self.conv_q(x)
        k = self.conv_k(c)
        v = self.conv_v(c)

        b, d, t_s = k.size()
        t_t = q.size(2)
        query = q.view(b, self.n_heads, self.k_channels, t_t).transpose(2, 3)
        key = k.view(b, self.n_heads, self.k_channels, t_s).transpose(2, 3)
        value = v.view(b, self.n_heads, self.k_channels, t_s).transpose(2, 3)

        scale = math.sqrt(self.k_channels)
        scores = torch.matmul(query / scale, key.transpose(-2, -1))
        if self.window_size is not None:
            key_rel = self._get_relative_embeddings(self.emb_rel_k, t_s)
            rel_logits = torch.matmul(query / scale, key_rel.unsqueeze(0).transpose(-2, -1))
            scores = scores + self._relative_to_absolute(rel_logits)

        if attn_mask is not None:
            scores = scores.masked_fill(attn_mask == 0, -1e4)
        p_attn = self.drop(F.softmax(scores, dim=-1))
        output = torch.matmul(p_attn, value)

        if self.window_size is not None:
            rel_weights = self._absolute_to_relative(p_attn)
            val_rel = self._get_relative_embeddings(self.emb_rel_v, t_s)
            output = output + torch.matmul(rel_weights, val_rel.unsqueeze(0))

        output = output.transpose(2, 3).contiguous().view(b, d, t_t)
        return self.conv_o(output)


class _FFN(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        filter_channels: int,
        kernel_size: int,
        p_dropout: float = 0.0,
    ):
        super().__init__()
        self.kernel_size = kernel_size
        self.conv_1 = nn.Conv1d(in_channels, filter_channels, kernel_size)
        self.conv_2 = nn.Conv1d(filter_channels, out_channels, kernel_size)
        self.drop = nn.Dropout(p_dropout)

    def _same_pad(self, x: torch.Tensor) -> torch.Tensor:
        if self.kernel_size == 1:
            return x
        pad_l = (self.kernel_size - 1) // 2
        pad_r = self.kernel_size // 2
        return F.pad(x, (pad_l, pad_r))

    def forward(self, x: torch.Tensor, x_mask: torch.Tensor) -> torch.Tensor:
        x = self.conv_1(self._same_pad(x * x_mask))
        x = F.relu(x)
        x = self.drop(x)
        x = self.conv_2(self._same_pad(x * x_mask))
        return x * x_mask


class _Encoder(nn.Module):
    def __init__(
        self,
        hidden_channels: int,
        filter_channels: int,
        n_heads: int,
        n_layers: int,
        kernel_size: int = 1,
        p_dropout: float = 0.0,
        window_size: int = 10,
    ):
        super().__init__()
        self.n_layers = n_layers
        self.drop = nn.Dropout(p_dropout)
        self.attn_layers = nn.ModuleList()
        self.norm_layers_1 = nn.ModuleList()
        self.ffn_layers = nn.ModuleList()
        self.norm_layers_2 = nn.ModuleList()
        for _ in range(n_layers):
            self.attn_layers.append(
                _MultiHeadAttention(
                    hidden_channels,
                    hidden_channels,
                    n_heads,
                    p_dropout=p_dropout,
                    window_size=window_size,
                )
            )
            self.norm_layers_1.append(_LayerNorm(hidden_channels))
            self.ffn_layers.append(
                _FFN(
                    hidden_channels,
                    hidden_channels,
                    filter_channels,
                    kernel_size,
                    p_dropout=p_dropout,
                )
            )
            self.norm_layers_2.append(_LayerNorm(hidden_channels))

    def forward(self, x: torch.Tensor, x_mask: torch.Tensor) -> torch.Tensor:
        attn_mask = x_mask.unsqueeze(2) * x_mask.unsqueeze(-1)
        x = x * x_mask
        for i in range(self.n_layers):
            y = self.attn_layers[i](x, x, attn_mask)
            y = self.drop(y)
            x = self.norm_layers_1[i](x + y)
            y = self.ffn_layers[i](x, x_mask)
            y = self.drop(y)
            x = self.norm_layers_2[i](x + y)
        return x * x_mask


class _TextEncoder(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        hidden_channels: int,
        filter_channels: int,
        n_heads: int,
        n_layers: int,
        kernel_size: int,
        p_dropout: float,
        f0: bool = True,
    ):
        super().__init__()
        self.out_channels = out_channels
        self.hidden_channels = hidden_channels
        self.emb_phone = nn.Linear(in_channels, hidden_channels)
        self.lrelu = nn.LeakyReLU(0.1, inplace=True)
        if f0:
            self.emb_pitch = nn.Embedding(256, hidden_channels)
        self.encoder = _Encoder(
            hidden_channels,
            filter_channels,
            n_heads,
            n_layers,
            kernel_size,
            float(p_dropout),
        )
        self.proj = nn.Conv1d(hidden_channels, out_channels * 2, 1)

    def forward(
        self,
        phone: torch.Tensor,
        pitch: torch.Tensor | None,
        lengths: torch.Tensor,
        skip_head: int | None = None,
    ):
        if pitch is None:
            x = self.emb_phone(phone)
        else:
            x = self.emb_phone(phone) + self.emb_pitch(pitch)
        x = x * math.sqrt(self.hidden_channels)
        x = self.lrelu(x)
        x = x.transpose(1, -1)  # [B, H, T]
        x_mask = _sequence_mask(lengths, x.size(2)).unsqueeze(1).to(x.dtype)
        x = self.encoder(x * x_mask, x_mask)
        if skip_head is not None and skip_head > 0:
            x = x[:, :, skip_head:]
            x_mask = x_mask[:, :, skip_head:]
        stats = self.proj(x) * x_mask
        m, logs = torch.split(stats, self.out_channels, dim=1)
        return m, logs, x_mask


class _WN(nn.Module):
    def __init__(
        self,
        hidden_channels: int,
        kernel_size: int,
        dilation_rate: int,
        n_layers: int,
        gin_channels: int = 0,
        p_dropout: float = 0.0,
    ):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.n_layers = n_layers
        self.gin_channels = gin_channels
        self.drop = nn.Dropout(p_dropout)
        self.in_layers = nn.ModuleList()
        self.res_skip_layers = nn.ModuleList()

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            if gin_channels != 0:
                self.cond_layer = weight_norm(
                    nn.Conv1d(gin_channels, 2 * hidden_channels * n_layers, 1), name="weight"
                )
            for i in range(n_layers):
                dilation = dilation_rate ** i
                padding = int((kernel_size * dilation - dilation) / 2)
                self.in_layers.append(
                    weight_norm(
                        nn.Conv1d(
                            hidden_channels,
                            2 * hidden_channels,
                            kernel_size,
                            dilation=dilation,
                            padding=padding,
                        ),
                        name="weight",
                    )
                )
                res_skip_ch = hidden_channels if i == n_layers - 1 else 2 * hidden_channels
                self.res_skip_layers.append(
                    weight_norm(nn.Conv1d(hidden_channels, res_skip_ch, 1), name="weight")
                )

    def remove_weight_norm(self) -> None:
        if self.gin_channels != 0:
            remove_weight_norm(self.cond_layer)
        for layer in self.in_layers:
            remove_weight_norm(layer)
        for layer in self.res_skip_layers:
            remove_weight_norm(layer)

    def forward(
        self, x: torch.Tensor, x_mask: torch.Tensor, g: torch.Tensor | None = None
    ) -> torch.Tensor:
        output = torch.zeros_like(x)
        if g is not None:
            g = self.cond_layer(g)
        for i in range(self.n_layers):
            x_in = self.in_layers[i](x)
            if g is not None:
                cond_offset = i * 2 * self.hidden_channels
                g_l = g[:, cond_offset : cond_offset + 2 * self.hidden_channels, :]
            else:
                g_l = torch.zeros_like(x_in)
            acts = _fused_add_tanh_sigmoid_multiply(x_in, g_l, self.hidden_channels)
            acts = self.drop(acts)
            res_skip_acts = self.res_skip_layers[i](acts)
            if i < self.n_layers - 1:
                x = (x + res_skip_acts[:, : self.hidden_channels, :]) * x_mask
                output = output + res_skip_acts[:, self.hidden_channels :, :]
            else:
                output = output + res_skip_acts
        return output * x_mask


class _Flip(nn.Module):
    def forward(self, x: torch.Tensor, *args, reverse: bool = False, **kwargs):
        return torch.flip(x, [1])


class _ResidualCouplingLayer(nn.Module):
    def __init__(
        self,
        channels: int,
        hidden_channels: int,
        kernel_size: int,
        dilation_rate: int,
        n_layers: int,
        gin_channels: int = 0,
        mean_only: bool = True,
    ):
        super().__init__()
        self.half_channels = channels // 2
        self.mean_only = mean_only
        self.pre = nn.Conv1d(self.half_channels, hidden_channels, 1)
        self.enc = _WN(
            hidden_channels, kernel_size, dilation_rate, n_layers, gin_channels=gin_channels
        )
        self.post = nn.Conv1d(
            hidden_channels, self.half_channels * (1 if mean_only else 2), 1
        )

    def remove_weight_norm(self) -> None:
        self.enc.remove_weight_norm()

    def forward(
        self,
        x: torch.Tensor,
        x_mask: torch.Tensor,
        g: torch.Tensor | None = None,
        reverse: bool = False,
    ) -> torch.Tensor:
        x0, x1 = torch.split(x, [self.half_channels, self.half_channels], dim=1)
        h = self.pre(x0) * x_mask
        h = self.enc(h, x_mask, g=g)
        stats = self.post(h) * x_mask
        if self.mean_only:
            m = stats
            logs = torch.zeros_like(m)
        else:
            m, logs = torch.split(stats, [self.half_channels, self.half_channels], dim=1)
        if not reverse:
            x1 = m + x1 * torch.exp(logs) * x_mask
        else:
            x1 = (x1 - m) * torch.exp(-logs) * x_mask
        return torch.cat([x0, x1], dim=1)


class _ResidualCouplingBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        hidden_channels: int,
        kernel_size: int,
        dilation_rate: int,
        n_layers: int,
        n_flows: int = 4,
        gin_channels: int = 0,
    ):
        super().__init__()
        self.flows = nn.ModuleList()
        for _ in range(n_flows):
            self.flows.append(
                _ResidualCouplingLayer(
                    channels,
                    hidden_channels,
                    kernel_size,
                    dilation_rate,
                    n_layers,
                    gin_channels=gin_channels,
                    mean_only=True,
                )
            )
            self.flows.append(_Flip())

    def remove_weight_norm(self) -> None:
        for flow in self.flows:
            if hasattr(flow, "remove_weight_norm"):
                flow.remove_weight_norm()

    def forward(
        self,
        x: torch.Tensor,
        x_mask: torch.Tensor,
        g: torch.Tensor | None = None,
        reverse: bool = False,
    ) -> torch.Tensor:
        if not reverse:
            for flow in self.flows:
                x = flow(x, x_mask, g=g, reverse=False)
        else:
            for flow in reversed(self.flows):
                x = flow(x, x_mask, g=g, reverse=True)
        return x


class _ResBlock1(nn.Module):
    def __init__(
        self, channels: int, kernel_size: int = 3, dilation: tuple[int, ...] = (1, 3, 5)
    ):
        super().__init__()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            self.convs1 = nn.ModuleList(
                [
                    weight_norm(
                        nn.Conv1d(
                            channels,
                            channels,
                            kernel_size,
                            1,
                            dilation=d,
                            padding=_get_padding(kernel_size, d),
                        )
                    )
                    for d in dilation
                ]
            )
            self.convs2 = nn.ModuleList(
                [
                    weight_norm(
                        nn.Conv1d(
                            channels,
                            channels,
                            kernel_size,
                            1,
                            dilation=1,
                            padding=_get_padding(kernel_size, 1),
                        )
                    )
                    for _ in dilation
                ]
            )

    def remove_weight_norm(self) -> None:
        for c in self.convs1:
            remove_weight_norm(c)
        for c in self.convs2:
            remove_weight_norm(c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for c1, c2 in zip(self.convs1, self.convs2):
            xt = F.leaky_relu(x, LRELU_SLOPE)
            xt = c1(xt)
            xt = F.leaky_relu(xt, LRELU_SLOPE)
            xt = c2(xt)
            x = xt + x
        return x


class _ResBlock2(nn.Module):
    def __init__(
        self, channels: int, kernel_size: int = 3, dilation: tuple[int, ...] = (1, 3)
    ):
        super().__init__()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            self.convs = nn.ModuleList(
                [
                    weight_norm(
                        nn.Conv1d(
                            channels,
                            channels,
                            kernel_size,
                            1,
                            dilation=d,
                            padding=_get_padding(kernel_size, d),
                        )
                    )
                    for d in dilation
                ]
            )

    def remove_weight_norm(self) -> None:
        for c in self.convs:
            remove_weight_norm(c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for c in self.convs:
            xt = F.leaky_relu(x, LRELU_SLOPE)
            xt = c(xt)
            x = xt + x
        return x


class _SineGen(nn.Module):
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
        self.dim = harmonic_num + 1
        self.sampling_rate = float(samp_rate)
        self.voiced_threshold = voiced_threshold

    def forward(self, f0: torch.Tensor) -> torch.Tensor:
        """f0: [B, T_samples, 1] -> float32 sine wave excitation [B, T_samples, dim]."""
        with torch.no_grad():
            f0_f32 = f0.float()
            harm = torch.arange(1, self.dim + 1, device=f0.device, dtype=torch.float32)
            fn = f0_f32 * harm
            rad_values = (fn / self.sampling_rate) % 1.0
            rand_ini = torch.rand(f0.shape[0], self.dim, device=f0.device, dtype=torch.float32)
            rand_ini[:, 0] = 0.0
            rad_values[:, 0, :] = rad_values[:, 0, :] + rand_ini
            phase = torch.cumsum(rad_values, dim=1) * (2.0 * math.pi)
            sine_waves = torch.sin(phase) * self.sine_amp
            uv = (f0_f32 > self.voiced_threshold).float()
            noise_amp = uv * self.noise_std + (1.0 - uv) * self.sine_amp / 3.0
            noise = noise_amp * torch.randn_like(sine_waves)
            return sine_waves * uv + noise


class _SourceModuleHnNSF(nn.Module):
    def __init__(
        self,
        sampling_rate: int,
        harmonic_num: int = 0,
        sine_amp: float = 0.1,
        add_noise_std: float = 0.003,
        voiced_threshold: float = 0.0,
    ):
        super().__init__()
        self.l_sin_gen = _SineGen(
            sampling_rate, harmonic_num, sine_amp, add_noise_std, voiced_threshold
        )
        self.l_linear = nn.Linear(harmonic_num + 1, 1)
        self.l_tanh = nn.Tanh()

    def forward(self, f0: torch.Tensor) -> torch.Tensor:
        sine_wavs = self.l_sin_gen(f0)
        return self.l_tanh(self.l_linear(sine_wavs.to(self.l_linear.weight.dtype)))


class _GeneratorNSF(nn.Module):
    def __init__(
        self,
        initial_channel: int,
        resblock: str,
        resblock_kernel_sizes: list[int],
        resblock_dilation_sizes: list[list[int]],
        upsample_rates: list[int],
        upsample_initial_channel: int,
        upsample_kernel_sizes: list[int],
        gin_channels: int,
        sr: int,
    ):
        super().__init__()
        self.num_kernels = len(resblock_kernel_sizes)
        self.num_upsamples = len(upsample_rates)
        self.upp = int(np.prod(upsample_rates))
        self.f0_upsamp = nn.Upsample(scale_factor=self.upp)
        self.m_source = _SourceModuleHnNSF(sampling_rate=sr, harmonic_num=0)

        self.noise_convs = nn.ModuleList()
        self.conv_pre = nn.Conv1d(initial_channel, upsample_initial_channel, 7, 1, padding=3)
        resblock_cls = _ResBlock1 if str(resblock) == "1" else _ResBlock2

        self.ups = nn.ModuleList()
        self.resblocks = nn.ModuleList()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            for i, (u, k) in enumerate(zip(upsample_rates, upsample_kernel_sizes)):
                c_cur = upsample_initial_channel // (2 ** (i + 1))
                self.ups.append(
                    weight_norm(
                        nn.ConvTranspose1d(
                            upsample_initial_channel // (2 ** i),
                            c_cur,
                            k,
                            u,
                            padding=(k - u) // 2,
                        )
                    )
                )
                if i + 1 < len(upsample_rates):
                    stride_f0 = int(np.prod(upsample_rates[i + 1 :]))
                    self.noise_convs.append(
                        nn.Conv1d(
                            1, c_cur, kernel_size=stride_f0 * 2, stride=stride_f0, padding=stride_f0 // 2
                        )
                    )
                else:
                    self.noise_convs.append(nn.Conv1d(1, c_cur, kernel_size=1))

                for k_r, d_r in zip(resblock_kernel_sizes, resblock_dilation_sizes):
                    self.resblocks.append(resblock_cls(c_cur, k_r, tuple(d_r)))

        ch_final = upsample_initial_channel // (2 ** len(upsample_rates))
        self.conv_post = nn.Conv1d(ch_final, 1, 7, 1, padding=3, bias=False)
        if gin_channels != 0:
            self.cond = nn.Conv1d(gin_channels, upsample_initial_channel, 1)

    def remove_weight_norm(self) -> None:
        for up in self.ups:
            remove_weight_norm(up)
        for rb in self.resblocks:
            rb.remove_weight_norm()

    def forward(
        self, x: torch.Tensor, f0: torch.Tensor, g: torch.Tensor | None = None
    ) -> torch.Tensor:
        f0_up = self.f0_upsamp(f0[:, None]).transpose(1, 2)  # [B, T*upp, 1]
        har_source = self.m_source(f0_up).transpose(1, 2)  # [B, 1, T*upp]

        x = self.conv_pre(x)
        if g is not None and hasattr(self, "cond"):
            x = x + self.cond(g)

        for i in range(self.num_upsamples):
            x = F.leaky_relu(x, LRELU_SLOPE)
            x = self.ups[i](x)
            x_source = self.noise_convs[i](har_source)
            x = x + x_source
            xs = None
            for j in range(self.num_kernels):
                rb_out = self.resblocks[i * self.num_kernels + j](x)
                xs = rb_out if xs is None else (xs + rb_out)
            x = xs / self.num_kernels

        x = F.leaky_relu(x)
        x = self.conv_post(x)
        return torch.tanh(x)


class _GeneratorNoF0(nn.Module):
    def __init__(
        self,
        initial_channel: int,
        resblock: str,
        resblock_kernel_sizes: list[int],
        resblock_dilation_sizes: list[list[int]],
        upsample_rates: list[int],
        upsample_initial_channel: int,
        upsample_kernel_sizes: list[int],
        gin_channels: int,
    ):
        super().__init__()
        self.num_kernels = len(resblock_kernel_sizes)
        self.num_upsamples = len(upsample_rates)
        self.upp = int(np.prod(upsample_rates))
        self.conv_pre = nn.Conv1d(initial_channel, upsample_initial_channel, 7, 1, padding=3)
        resblock_cls = _ResBlock1 if str(resblock) == "1" else _ResBlock2

        self.ups = nn.ModuleList()
        self.resblocks = nn.ModuleList()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            for i, (u, k) in enumerate(zip(upsample_rates, upsample_kernel_sizes)):
                c_cur = upsample_initial_channel // (2 ** (i + 1))
                self.ups.append(
                    weight_norm(
                        nn.ConvTranspose1d(
                            upsample_initial_channel // (2 ** i),
                            c_cur,
                            k,
                            u,
                            padding=(k - u) // 2,
                        )
                    )
                )
                for k_r, d_r in zip(resblock_kernel_sizes, resblock_dilation_sizes):
                    self.resblocks.append(resblock_cls(c_cur, k_r, tuple(d_r)))

        ch_final = upsample_initial_channel // (2 ** len(upsample_rates))
        self.conv_post = nn.Conv1d(ch_final, 1, 7, 1, padding=3, bias=False)
        if gin_channels != 0:
            self.cond = nn.Conv1d(gin_channels, upsample_initial_channel, 1)

    def remove_weight_norm(self) -> None:
        for up in self.ups:
            remove_weight_norm(up)
        for rb in self.resblocks:
            rb.remove_weight_norm()

    def forward(self, x: torch.Tensor, g: torch.Tensor | None = None) -> torch.Tensor:
        x = self.conv_pre(x)
        if g is not None and hasattr(self, "cond"):
            x = x + self.cond(g)
        for i in range(self.num_upsamples):
            x = F.leaky_relu(x, LRELU_SLOPE)
            x = self.ups[i](x)
            xs = None
            for j in range(self.num_kernels):
                rb_out = self.resblocks[i * self.num_kernels + j](x)
                xs = rb_out if xs is None else (xs + rb_out)
            x = xs / self.num_kernels
        x = F.leaky_relu(x)
        x = self.conv_post(x)
        return torch.tanh(x)


class RVCSynthesizer(nn.Module):
    """Unified RVC v2 (768-dim) & v1 (256-dim), f0 / non-f0 inference synthesizer."""

    def __init__(
        self,
        spec_channels: int,
        segment_size: int,
        inter_channels: int,
        hidden_channels: int,
        filter_channels: int,
        n_heads: int,
        n_layers: int,
        kernel_size: int,
        p_dropout: float,
        resblock: str,
        resblock_kernel_sizes: list[int],
        resblock_dilation_sizes: list[list[int]],
        upsample_rates: list[int],
        upsample_initial_channel: int,
        upsample_kernel_sizes: list[int],
        spk_embed_dim: int,
        gin_channels: int,
        sr: int,
        *,
        in_channels: int = 768,
        use_f0: bool = True,
    ):
        super().__init__()
        self.use_f0 = use_f0
        self.sr = int(sr)
        self.upp = int(np.prod(upsample_rates))

        self.enc_p = _TextEncoder(
            in_channels,
            inter_channels,
            hidden_channels,
            filter_channels,
            n_heads,
            n_layers,
            kernel_size,
            p_dropout,
            f0=use_f0,
        )
        if use_f0:
            self.dec = _GeneratorNSF(
                inter_channels,
                resblock,
                resblock_kernel_sizes,
                resblock_dilation_sizes,
                upsample_rates,
                upsample_initial_channel,
                upsample_kernel_sizes,
                gin_channels=gin_channels,
                sr=sr,
            )
        else:
            self.dec = _GeneratorNoF0(
                inter_channels,
                resblock,
                resblock_kernel_sizes,
                resblock_dilation_sizes,
                upsample_rates,
                upsample_initial_channel,
                upsample_kernel_sizes,
                gin_channels=gin_channels,
            )
        self.flow = _ResidualCouplingBlock(
            inter_channels, hidden_channels, 5, 1, 3, gin_channels=gin_channels
        )
        self.emb_g = nn.Embedding(spk_embed_dim, gin_channels)

    def remove_weight_norm(self) -> None:
        self.dec.remove_weight_norm()
        self.flow.remove_weight_norm()

    @torch.inference_mode()
    def infer(
        self,
        phone: torch.Tensor,
        phone_lengths: torch.Tensor,
        pitch: torch.Tensor | None,
        nsff0: torch.Tensor | None,
        sid: torch.Tensor,
        skip_head: int | None = None,
    ) -> torch.Tensor:
        g = self.emb_g(sid).unsqueeze(-1)
        m_p, logs_p, x_mask = self.enc_p(
            phone, pitch if self.use_f0 else None, phone_lengths, skip_head=skip_head
        )
        z_p = (m_p + torch.exp(logs_p) * torch.randn_like(m_p) * 0.66666) * x_mask
        z = self.flow(z_p, x_mask, g=g, reverse=True)
        if self.use_f0:
            assert nsff0 is not None
            f0_tail = nsff0[:, skip_head:] if (skip_head is not None and skip_head > 0) else nsff0
            o = self.dec(z * x_mask, f0_tail, g=g)
        else:
            o = self.dec(z * x_mask, g=g)
        return o


# ---------------------------------------------------------------------------
# Helpers: SR parsing, coarse pitch, RMS envelope blending
# ---------------------------------------------------------------------------


def _parse_sr(raw: Any, fallback: int = 48000) -> int:
    if isinstance(raw, (int, np.integer)) and int(raw) > 0:
        return int(raw)
    if isinstance(raw, str):
        s = raw.strip().lower()
        if s.endswith("k"):
            try:
                return int(float(s[:-1]) * 1000)
            except ValueError:
                pass
        try:
            v = int(float(s))
            if v > 0:
                return v
        except ValueError:
            pass
    return int(fallback)


def _f0_to_coarse(f0: np.ndarray, f0_min: float = 50.0, f0_max: float = 1100.0) -> np.ndarray:
    f0_mel_min = 1127.0 * math.log(1.0 + f0_min / 700.0)
    f0_mel_max = 1127.0 * math.log(1.0 + f0_max / 700.0)
    f0_mel = 1127.0 * np.log(1.0 + np.maximum(f0, 0.0) / 700.0)
    voiced = f0_mel > 0.0
    f0_mel[voiced] = (f0_mel[voiced] - f0_mel_min) * 254.0 / (f0_mel_max - f0_mel_min) + 1.0
    f0_mel[f0_mel <= 1.0] = 1.0
    f0_mel[f0_mel > 255.0] = 255.0
    return np.rint(f0_mel).astype(np.int64)


def _frame_rms(wav: torch.Tensor, frame_len: int, hop_len: int) -> torch.Tensor:
    """Compute smooth framewise RMS for 1D tensor on current device."""
    pad = frame_len // 2
    mode = "reflect" if wav.numel() > pad else "replicate"
    x = F.pad(wav.view(1, 1, -1), (pad, pad), mode=mode)
    power = F.avg_pool1d(x * x, kernel_size=frame_len, stride=hop_len)
    return torch.sqrt(torch.clamp(power, min=0.0))  # [1, 1, T_frames]


def _blend_rms_envelope(
    src_tail: torch.Tensor,
    src_sr: int,
    out_wav: torch.Tensor,
    out_sr: int,
    rms_mix_rate: float,
) -> torch.Tensor:
    """Blend source RMS into generated waveform: target_rms = src_rms^(1-r) * out_rms^r."""
    r = float(np.clip(rms_mix_rate, 0.0, 1.0))
    if r >= 0.999 or src_tail.numel() == 0 or out_wav.numel() == 0:
        return out_wav
    hop1 = max(1, src_sr // 100)
    hop2 = max(1, out_sr // 100)
    rms1 = _frame_rms(src_tail.float(), hop1 * 4, hop1)
    rms2 = _frame_rms(out_wav.float(), hop2 * 4, hop2)
    n_out = out_wav.numel()
    rms1_up = F.interpolate(rms1, size=n_out, mode="linear", align_corners=False).view(-1)
    rms2_up = F.interpolate(rms2, size=n_out, mode="linear", align_corners=False).view(-1)
    gain = (torch.clamp(rms1_up, min=0.0) ** (1.0 - r)) * (
        torch.clamp(rms2_up, min=1e-6) ** (r - 1.0)
    )
    # Prevent extreme boosts on near-silent generated frames
    gain = torch.clamp(gain, min=0.0, max=4.0)
    return out_wav.float() * gain


# ---------------------------------------------------------------------------
# RVCBackend (implements vc_engine.base.VCBackend)
# ---------------------------------------------------------------------------


class RVCBackend:
    """Real-time RVC v2 / v1 voice conversion backend."""

    def __init__(self) -> None:
        self.sample_rate: int = 48000
        self._device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._use_fp16: bool = False
        self._version: str = "v2"
        self._use_f0: bool = True
        self._sid: int = 0

        self._net_g: RVCSynthesizer | None = None
        self._hubert: _HubertWithFinalProj | None = None
        self._fcpe: Any = None
        self._rmvpe: RMVPEPitchExtractor | None = None

        self._index: Any = None
        self._big_npy: np.ndarray | None = None
        self._resamplers: dict[tuple[int, int], Resample] = {}

    def _get_resampler(self, src_sr: int, dst_sr: int) -> Resample:
        key = (int(src_sr), int(dst_sr))
        resampler = self._resamplers.get(key)
        if resampler is None:
            resampler = Resample(src_sr, dst_sr, lowpass_filter_width=64).to(self._device)
            self._resamplers[key] = resampler
        return resampler

    def _ensure_fcpe(self) -> Any:
        if self._fcpe is None:
            from torchfcpe import spawn_bundled_infer_model

            self._fcpe = spawn_bundled_infer_model(device=str(self._device))
        return self._fcpe

    def _ensure_rmvpe(self) -> RMVPEPitchExtractor:
        if self._rmvpe is None:
            rmvpe_path = roles.ROOT / "pretrain/rvc/rmvpe.pt"
            if not rmvpe_path.is_file():
                raise FileNotFoundError(f"RMVPE weights not found: {rmvpe_path}")
            self._rmvpe = RMVPEPitchExtractor(
                rmvpe_path, device=self._device, use_fp16=self._use_fp16
            )
        return self._rmvpe

    def load(self, role: dict, device: str = "cuda") -> None:
        self.unload()

        self._device = torch.device(
            device if (device != "cuda" or torch.cuda.is_available()) else "cpu"
        )
        self._use_fp16 = self._device.type == "cuda"

        model_path = Path(role["model"])
        if not model_path.is_file():
            raise FileNotFoundError(f"RVC model checkpoint not found: {model_path}")

        cpt = torch.load(model_path, map_location="cpu", weights_only=True)
        if not isinstance(cpt, dict) or "weight" not in cpt or "config" not in cpt:
            raise ValueError(f"Invalid RVC checkpoint format: {model_path}")

        weight: dict[str, torch.Tensor] = cpt["weight"]
        cfg = list(cpt["config"])
        if "emb_g.weight" in weight:
            cfg[-3] = int(weight["emb_g.weight"].shape[0])

        # Auto-detect version, f0, and sample rate directly from checkpoint
        emb_phone = weight.get("enc_p.emb_phone.weight")
        in_ch = int(emb_phone.shape[-1]) if emb_phone is not None else 768
        ver = str(cpt.get("version") or ("v2" if in_ch == 768 else "v1")).lower()
        if ver not in ("v1", "v2"):
            ver = "v2" if in_ch == 768 else "v1"
        self._version = ver

        self._use_f0 = bool(int(cpt.get("f0", 1 if "enc_p.emb_pitch.weight" in weight else 0)))
        sr_from_cfg = int(cfg[-1]) if len(cfg) >= 18 else 48000
        self.sample_rate = _parse_sr(cpt.get("sr", sr_from_cfg), fallback=sr_from_cfg)
        cfg[-1] = self.sample_rate
        self._sid = int(role.get("sid", 0))

        net_g = RVCSynthesizer(*cfg, in_channels=in_ch, use_f0=self._use_f0)
        net_g.load_state_dict(weight, strict=True)
        net_g.remove_weight_norm()
        net_g.eval()
        if self._use_fp16:
            net_g = net_g.half()
        self._net_g = net_g.to(self._device)

        contentvec_dir = roles.DDSP / "pretrain/contentvec"
        self._hubert = _load_contentvec(contentvec_dir, self._device, use_fp16=self._use_fp16)

        idx_raw = role.get("index")
        if idx_raw:
            idx_path = Path(idx_raw)
            if idx_path.is_file():
                try:
                    index = faiss.read_index(str(idx_path))
                    if getattr(index, "d", in_ch) == in_ch and index.ntotal > 0:
                        self._index = index
                        try:
                            self._big_npy = index.reconstruct_n(0, index.ntotal)
                        except Exception:
                            index.make_direct_map()
                            self._big_npy = None
                    else:
                        logger.warning(
                            "Ignoring FAISS index %s: dim=%s expected %d",
                            idx_path,
                            getattr(index, "d", None),
                            in_ch,
                        )
                except Exception as exc:
                    logger.warning("Failed to load FAISS index %s: %s", idx_path, exc)

    def _extract_features(self, wav16k: torch.Tensor) -> torch.Tensor:
        """Extract [1, T_50, D] ContentVec features from [1, T_16k] audio."""
        assert self._hubert is not None
        x = wav16k.half() if self._use_fp16 else wav16k.float()
        if self._version == "v2":
            out = self._hubert(x, output_hidden_states=False)
            return out.last_hidden_state
        out = self._hubert(x, output_hidden_states=True)
        return self._hubert.final_proj(out.hidden_states[9])

    def _extract_f0(self, wav16k: torch.Tensor, f0_method: str) -> np.ndarray:
        """Extract 100 Hz F0 (Hz, 0 for unvoiced) from [1, T_16k] float32 audio."""
        method = (f0_method or "fcpe").lower()
        if method == "rmvpe":
            rmvpe = self._ensure_rmvpe()
            return rmvpe.infer_from_wav16k(wav16k)

        fcpe = self._ensure_fcpe()
        clamped = torch.clamp(wav16k.float(), -1.0, 1.0)
        f0 = fcpe.infer(
            clamped,
            sr=16000,
            decoder_mode="local_argmax",
            threshold=0.006,
            f0_min=50.0,
            f0_max=1100.0,
            interp_uv=False,
        )
        return f0.reshape(-1).float().cpu().numpy().astype(np.float32)

    def _apply_index(self, feats: torch.Tensor, index_rate: float) -> torch.Tensor:
        rate = float(np.clip(index_rate, 0.0, 1.0))
        if self._index is None or rate <= 0.0:
            return feats
        npy = feats[0].float().cpu().numpy().astype(np.float32, copy=False)
        k = min(8, int(self._index.ntotal))
        score, ix = self._index.search(npy, k=k)
        weight = np.square(1.0 / np.maximum(score, 1e-12))
        weight /= np.maximum(np.sum(weight, axis=1, keepdims=True), 1e-12)
        if self._big_npy is not None:
            retrieved = np.sum(self._big_npy[ix] * weight[:, :, None], axis=1)
        else:
            flat_vecs = self._index.reconstruct_batch(ix.reshape(-1)).reshape(ix.shape[0], k, -1)
            retrieved = np.sum(flat_vecs * weight[:, :, None], axis=1)
        ret_t = torch.from_numpy(retrieved).unsqueeze(0).to(device=feats.device, dtype=feats.dtype)
        return ret_t * rate + feats * (1.0 - rate)

    @torch.inference_mode()
    def convert_chunk(
        self, audio: np.ndarray, sr: int, params: VCParams, return_length: int
    ) -> np.ndarray:
        if self._net_g is None or self._hubert is None:
            raise RuntimeError("RVCBackend.load() must be called before convert_chunk()")

        ret_len = max(0, int(return_length))
        if ret_len == 0:
            return np.zeros(0, dtype=np.float32)

        arr = np.asarray(audio, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return np.zeros(ret_len, dtype=np.float32)

        wav_in = torch.from_numpy(arr).to(device=self._device, dtype=torch.float32)
        if sr != 16000:
            wav16k = self._get_resampler(sr, 16000)(wav_in).unsqueeze(0)
        else:
            wav16k = wav_in.unsqueeze(0)

        if wav16k.shape[-1] < 1024:
            wav16k = F.pad(wav16k, (0, 1024 - wav16k.shape[-1]))

        feats = self._extract_features(wav16k)  # [1, T_50, D]
        feats0 = feats.clone() if (self._index is not None and params.index_rate > 0.0) else None
        if feats0 is not None:
            feats = self._apply_index(feats, params.index_rate)

        # Upsample 50 Hz ContentVec frames -> 100 Hz RVC frame rate
        feats = F.interpolate(feats.permute(0, 2, 1), scale_factor=2).permute(0, 2, 1)
        if feats0 is not None:
            feats0 = F.interpolate(feats0.permute(0, 2, 1), scale_factor=2).permute(0, 2, 1)

        pitch_t: torch.Tensor | None = None
        nsff0_t: torch.Tensor | None = None
        if self._use_f0:
            f0 = self._extract_f0(wav16k, params.f0_method)
            if abs(float(params.pitch)) > 1e-6:
                f0 = f0 * (2.0 ** (float(params.pitch) / 12.0))
            p_len = min(int(feats.shape[1]), int(f0.shape[0]))
            if p_len <= 0:
                return np.zeros(ret_len, dtype=np.float32)
            feats = feats[:, :p_len, :]
            f0 = f0[:p_len]

            if feats0 is not None and 0.0 <= float(params.protect) < 0.5:
                feats0 = feats0[:, :p_len, :]
                protect = float(params.protect)
                pitchff = torch.from_numpy(f0).to(device=self._device, dtype=feats.dtype)
                pitchff = torch.where(
                    pitchff > 0.0,
                    torch.ones_like(pitchff),
                    torch.full_like(pitchff, protect),
                ).view(1, p_len, 1)
                feats = feats * pitchff + feats0 * (1.0 - pitchff)

            pitch_coarse = _f0_to_coarse(f0)
            pitch_t = torch.from_numpy(pitch_coarse).unsqueeze(0).to(self._device)
            nsff0_t = torch.from_numpy(f0).unsqueeze(0).to(device=self._device, dtype=torch.float32)
        else:
            p_len = int(feats.shape[1])
            if p_len <= 0:
                return np.zeros(ret_len, dtype=np.float32)

        # Keep full rolling context in enc_p, decode only tail frames (+ margin) in flow & NSF vocoder
        upp = self._net_g.upp
        need_frames = int(math.ceil(ret_len / float(upp))) + 8
        skip_head = max(0, p_len - need_frames)

        p_len_t = torch.tensor([p_len], dtype=torch.long, device=self._device)
        sid_t = torch.tensor([self._sid], dtype=torch.long, device=self._device)

        out = self._net_g.infer(feats, p_len_t, pitch_t, nsff0_t, sid_t, skip_head=skip_head)
        out_1d = out.view(-1).float()

        if out_1d.numel() >= ret_len:
            out_1d = out_1d[-ret_len:]
        else:
            out_1d = F.pad(out_1d, (ret_len - out_1d.numel(), 0))

        # RMS envelope mixing against corresponding input tail
        if float(params.rms_mix_rate) < 0.999:
            src_tail_len = max(1, int(round(ret_len * float(sr) / float(self.sample_rate))))
            src_tail = wav_in[-src_tail_len:] if wav_in.numel() >= src_tail_len else wav_in
            out_1d = _blend_rms_envelope(
                src_tail, sr, out_1d, self.sample_rate, float(params.rms_mix_rate)
            )

        res = out_1d.cpu().numpy().astype(np.float32, copy=False)
        if not np.all(np.isfinite(res)):
            res = np.nan_to_num(res, copy=True, nan=0.0, posinf=0.0, neginf=0.0)
        return res

    def unload(self) -> None:
        self._net_g = None
        self._hubert = None
        self._fcpe = None
        self._rmvpe = None
        self._index = None
        self._big_npy = None
        self._resamplers.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
