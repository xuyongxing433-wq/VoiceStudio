"""Seed-VC 22 kHz UViT-DiT, CFM ODE sampler, and InterpolateRegulator (strict=True)."""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.nn.utils import weight_norm


def sequence_mask(length: Tensor, max_length: int | None = None) -> Tensor:
    if max_length is None:
        max_length = int(length.max().item())
    x = torch.arange(max_length, dtype=length.dtype, device=length.device)
    return x.unsqueeze(0) < length.unsqueeze(1)


def find_multiple(n: int, k: int) -> int:
    if n % k == 0:
        return n
    return n + k - (n % k)


class InterpolateRegulator(nn.Module):
    """Exact match to Plachtaa/seed-vc modules/length_regulator.py."""

    def __init__(
        self,
        channels: int,
        sampling_ratios: Sequence[int],
        is_discrete: bool = False,
        in_channels: int | None = None,
        codebook_size: int = 1024,
        out_channels: int | None = None,
        groups: int = 1,
        n_codebooks: int = 1,
        quantizer_dropout: float = 0.0,
    ):
        super().__init__()
        self.sampling_ratios = list(sampling_ratios)
        out_channels = out_channels or channels
        layers: list[nn.Module] = []
        if len(self.sampling_ratios) > 0:
            self.interpolate = True
            for _ in self.sampling_ratios:
                layers.extend(
                    [
                        nn.Conv1d(channels, channels, 3, 1, 1),
                        nn.GroupNorm(groups, channels),
                        nn.Mish(),
                    ]
                )
        else:
            self.interpolate = False
        layers.append(nn.Conv1d(channels, out_channels, 1, 1))
        self.model = nn.Sequential(*layers)

        self.embedding = nn.Embedding(codebook_size, channels)
        self.is_discrete = is_discrete
        self.mask_token = nn.Parameter(torch.zeros(1, channels))
        self.n_codebooks = n_codebooks
        if n_codebooks > 1:
            self.extra_codebooks = nn.ModuleList(
                [nn.Embedding(codebook_size, channels) for _ in range(n_codebooks - 1)]
            )
            self.extra_codebook_mask_tokens = nn.ParameterList(
                [nn.Parameter(torch.zeros(1, channels)) for _ in range(n_codebooks - 1)]
            )
        self.quantizer_dropout = quantizer_dropout

        if not is_discrete:
            assert in_channels is not None
            self.content_in_proj = nn.Linear(in_channels, channels)

    def forward(self, x: Tensor, ylens: Tensor) -> tuple[Tensor, Tensor]:
        if self.is_discrete:
            x = self.embedding(x[:, 0] if x.ndim == 3 else x)
        else:
            x = self.content_in_proj(x)

        mask = sequence_mask(ylens).unsqueeze(-1)
        if self.interpolate:
            x = F.interpolate(
                x.transpose(1, 2).contiguous(),
                size=int(ylens.max().item()),
                mode="nearest",
            )
        else:
            x = x.transpose(1, 2).contiguous()
            mask = mask[:, : x.size(2), :]
            ylens = ylens.clamp(max=x.size(2)).long()
        out = self.model(x).transpose(1, 2).contiguous()
        return out * mask, ylens


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x: Tensor) -> Tensor:
        return x * torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + self.eps)

    def forward(self, x: Tensor) -> Tensor:
        output = self._norm(x.float()).type_as(x)
        return output * self.weight


class AdaptiveLayerNorm(nn.Module):
    def __init__(self, d_model: int, norm: nn.Module) -> None:
        super().__init__()
        self.project_layer = nn.Linear(d_model, 2 * d_model)
        self.norm = norm
        self.d_model = d_model
        self.eps = norm.eps

    def forward(self, x: Tensor, embedding: Optional[Tensor] = None) -> Tensor:
        if embedding is None:
            return self.norm(x)
        weight, bias = torch.split(
            self.project_layer(embedding),
            split_size_or_sections=self.d_model,
            dim=-1,
        )
        return weight * self.norm(x) + bias


@dataclass
class ModelArgs:
    block_size: int = 8192
    vocab_size: int = 1024
    n_layer: int = 9
    n_head: int = 6
    dim: int = 384
    intermediate_size: int | None = None
    n_local_heads: int = -1
    head_dim: int = 64
    rope_base: float = 10000.0
    norm_eps: float = 1e-5
    uvit_skip_connection: bool = True
    time_as_token: bool = True
    is_causal: bool = False

    def __post_init__(self) -> None:
        if self.n_local_heads == -1:
            self.n_local_heads = self.n_head
        if self.intermediate_size is None:
            hidden_dim = 4 * self.dim
            n_hidden = int(2 * hidden_dim / 3)
            self.intermediate_size = find_multiple(n_hidden, 256)


def precompute_freqs_cis(
    seq_len: int, n_elem: int, base: float = 10000.0, dtype: torch.dtype = torch.float32
) -> Tensor:
    freqs = 1.0 / (base ** (torch.arange(0, n_elem, 2)[: (n_elem // 2)].float() / n_elem))
    t = torch.arange(seq_len, device=freqs.device)
    freqs = torch.outer(t, freqs)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)
    cache = torch.stack([freqs_cis.real, freqs_cis.imag], dim=-1)
    return cache.to(dtype=dtype)


def apply_rotary_emb(x: Tensor, freqs_cis: Tensor) -> Tensor:
    xshaped = x.float().reshape(*x.shape[:-1], -1, 2)
    freqs_cis = freqs_cis.float().view(1, xshaped.size(1), 1, xshaped.size(3), 2)
    x_out2 = torch.stack(
        [
            xshaped[..., 0] * freqs_cis[..., 0] - xshaped[..., 1] * freqs_cis[..., 1],
            xshaped[..., 1] * freqs_cis[..., 0] + xshaped[..., 0] * freqs_cis[..., 1],
        ],
        -1,
    )
    return x_out2.flatten(3).type_as(x)


class Attention(nn.Module):
    def __init__(self, config: ModelArgs):
        super().__init__()
        assert config.dim % config.n_head == 0
        total_head_dim = (config.n_head + 2 * config.n_local_heads) * config.head_dim
        self.wqkv = nn.Linear(config.dim, total_head_dim, bias=False)
        self.wo = nn.Linear(config.head_dim * config.n_head, config.dim, bias=False)
        self.n_head = config.n_head
        self.head_dim = config.head_dim
        self.n_local_heads = config.n_local_heads
        self.dim = config.dim

    def forward(self, x: Tensor, freqs_cis: Tensor, mask: Optional[Tensor]) -> Tensor:
        bsz, seqlen, _ = x.shape
        kv_size = self.n_local_heads * self.head_dim
        q, k, v = self.wqkv(x).split([kv_size, kv_size, kv_size], dim=-1)

        q = q.view(bsz, seqlen, self.n_head, self.head_dim)
        k = k.view(bsz, seqlen, self.n_local_heads, self.head_dim)
        v = v.view(bsz, seqlen, self.n_local_heads, self.head_dim)

        q = apply_rotary_emb(q, freqs_cis)
        k = apply_rotary_emb(k, freqs_cis)

        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        if self.n_head != self.n_local_heads:
            rep = self.n_head // self.n_local_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)

        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0)
        y = y.transpose(1, 2).contiguous().view(bsz, seqlen, self.head_dim * self.n_head)
        return self.wo(y)


class FeedForward(nn.Module):
    def __init__(self, config: ModelArgs) -> None:
        super().__init__()
        self.w1 = nn.Linear(config.dim, config.intermediate_size, bias=False)
        self.w3 = nn.Linear(config.dim, config.intermediate_size, bias=False)
        self.w2 = nn.Linear(config.intermediate_size, config.dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelArgs) -> None:
        super().__init__()
        self.attention = Attention(config)
        self.feed_forward = FeedForward(config)
        self.ffn_norm = AdaptiveLayerNorm(config.dim, RMSNorm(config.dim, eps=config.norm_eps))
        self.attention_norm = AdaptiveLayerNorm(config.dim, RMSNorm(config.dim, eps=config.norm_eps))
        self.uvit_skip_connection = config.uvit_skip_connection
        if self.uvit_skip_connection:
            self.skip_in_linear = nn.Linear(config.dim * 2, config.dim)
        self.time_as_token = config.time_as_token

    def forward(
        self,
        x: Tensor,
        c: Optional[Tensor],
        freqs_cis: Tensor,
        mask: Optional[Tensor],
        skip_in_x: Optional[Tensor] = None,
    ) -> Tensor:
        c = None if self.time_as_token else c
        if self.uvit_skip_connection and skip_in_x is not None:
            x = self.skip_in_linear(torch.cat([x, skip_in_x], dim=-1))
        h = x + self.attention(self.attention_norm(x, c), freqs_cis, mask)
        return h + self.feed_forward(self.ffn_norm(h, c))


class Transformer(nn.Module):
    def __init__(self, config: ModelArgs) -> None:
        super().__init__()
        self.config = config
        self.layers = nn.ModuleList(TransformerBlock(config) for _ in range(config.n_layer))
        self.norm = AdaptiveLayerNorm(config.dim, RMSNorm(config.dim, eps=config.norm_eps))

        self.freqs_cis: Optional[Tensor] = None
        self.causal_mask: Optional[Tensor] = None
        self.max_batch_size = -1
        self.max_seq_length = -1
        self.uvit_skip_connection = config.uvit_skip_connection
        if self.uvit_skip_connection:
            self.layers_emit_skip = [i for i in range(config.n_layer) if i < config.n_layer // 2]
            self.layers_receive_skip = [i for i in range(config.n_layer) if i > config.n_layer // 2]
        else:
            self.layers_emit_skip = []
            self.layers_receive_skip = []

    def setup_caches(self, max_batch_size: int, max_seq_length: int) -> None:
        if self.max_seq_length >= max_seq_length and self.max_batch_size >= max_batch_size:
            return
        max_seq_length = find_multiple(max_seq_length, 8)
        self.max_seq_length = max_seq_length
        self.max_batch_size = max_batch_size
        device = self.norm.project_layer.weight.device
        self.freqs_cis = precompute_freqs_cis(
            self.config.block_size, self.config.head_dim, self.config.rope_base, torch.float32
        ).to(device)
        if self.config.is_causal:
            self.causal_mask = torch.tril(
                torch.ones(max_seq_length, max_seq_length, dtype=torch.bool, device=device)
            )
        else:
            self.causal_mask = None

    def forward(
        self,
        x: Tensor,
        c: Tensor,
        input_pos: Tensor,
        mask: Optional[Tensor] = None,
    ) -> Tensor:
        assert self.freqs_cis is not None, "Transformer caches must be initialized first"
        if mask is None and self.causal_mask is not None:
            mask = self.causal_mask[None, None, input_pos][..., input_pos]
        freqs_cis = self.freqs_cis[input_pos]
        skip_in_x_list: list[Tensor] = []
        for i, layer in enumerate(self.layers):
            skip_in_x = (
                skip_in_x_list.pop(-1)
                if (self.uvit_skip_connection and i in self.layers_receive_skip)
                else None
            )
            x = layer(x, c, freqs_cis, mask, skip_in_x)
            if self.uvit_skip_connection and i in self.layers_emit_skip:
                skip_in_x_list.append(x)
        return self.norm(x, c)


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size: int, frequency_embedding_size: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size
        self.max_period = 10000
        self.scale = 1000
        half = frequency_embedding_size // 2
        freqs = torch.exp(
            -math.log(self.max_period)
            * torch.arange(start=0, end=half, dtype=torch.float32)
            / half
        )
        # persistent=False keeps strict=True compatibility with DiT_uvit_tat_xlsr_ema.pth
        self.register_buffer("freqs", freqs, persistent=False)

    def timestep_embedding(self, t: Tensor) -> Tensor:
        args = self.scale * t[:, None].float() * self.freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if self.frequency_embedding_size % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t: Tensor) -> Tensor:
        return self.mlp(self.timestep_embedding(t))


class DiT(nn.Module):
    """Exact match to Plachtaa/seed-vc DiT UViT-tiny 22 kHz checkpoint."""

    def __init__(self, model_params: dict[str, Any]):
        super().__init__()
        dit_cfg = model_params["DiT"]
        style_dim = int(model_params["style_encoder"]["dim"])

        self.time_as_token = bool(dit_cfg.get("time_as_token", False))
        self.style_as_token = bool(dit_cfg.get("style_as_token", False))
        self.uvit_skip_connection = bool(dit_cfg.get("uvit_skip_connection", False))
        self.block_size = int(dit_cfg.get("block_size", 8192))
        self.is_causal = bool(dit_cfg.get("is_causal", False))

        hidden_dim = int(dit_cfg["hidden_dim"])
        num_heads = int(dit_cfg["num_heads"])
        depth = int(dit_cfg["depth"])
        in_channels = int(dit_cfg["in_channels"])
        content_dim = int(dit_cfg["content_dim"])
        content_codebook_size = int(dit_cfg["content_codebook_size"])

        model_args = ModelArgs(
            block_size=self.block_size,
            n_layer=depth,
            n_head=num_heads,
            dim=hidden_dim,
            head_dim=hidden_dim // num_heads,
            vocab_size=content_codebook_size,
            uvit_skip_connection=self.uvit_skip_connection,
            time_as_token=self.time_as_token,
            is_causal=self.is_causal,
        )
        self.transformer = Transformer(model_args)
        self.in_channels = in_channels
        self.out_channels = in_channels
        self.num_heads = num_heads

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            self.x_embedder = weight_norm(nn.Linear(in_channels, hidden_dim, bias=True))

        self.cond_embedder = nn.Embedding(content_codebook_size, hidden_dim)
        self.cond_projection = nn.Linear(content_dim, hidden_dim, bias=True)
        self.t_embedder = TimestepEmbedder(hidden_dim)
        self.register_buffer("input_pos", torch.arange(self.block_size, dtype=torch.int64))

        self.final_layer_type = str(dit_cfg.get("final_layer_type", "mlp"))
        if self.final_layer_type != "mlp":
            raise NotImplementedError(f"Unsupported final_layer_type: {self.final_layer_type}")
        self.final_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, in_channels),
        )

        self.transformer_style_condition = bool(dit_cfg.get("style_condition", True))
        self.class_dropout_prob = float(dit_cfg.get("class_dropout_prob", 0.1))
        self.content_mask_embedder = nn.Embedding(1, hidden_dim)
        self.long_skip_connection = bool(dit_cfg.get("long_skip_connection", False))
        self.skip_linear = nn.Linear(hidden_dim + in_channels, hidden_dim)

        merge_in_dim = (
            hidden_dim
            + in_channels * 2
            + style_dim * int(self.transformer_style_condition) * int(not self.style_as_token)
        )
        self.cond_x_merge_linear = nn.Linear(merge_in_dim, hidden_dim)
        if self.style_as_token:
            self.style_in = nn.Linear(style_dim, hidden_dim)

    def setup_caches(self, max_batch_size: int = 2, max_seq_length: int | None = None) -> None:
        self.transformer.setup_caches(
            max_batch_size=max_batch_size,
            max_seq_length=max_seq_length or self.block_size,
        )

    def forward(
        self,
        x: Tensor,
        prompt_x: Tensor,
        x_lens: Tensor,
        t: Tensor,
        style: Tensor,
        cond: Tensor,
        mask_content: bool = False,
    ) -> Tensor:
        class_dropout = (not self.training) and mask_content

        t1 = self.t_embedder(t)
        cond = self.cond_projection(cond)

        x = x.transpose(1, 2)
        prompt_x = prompt_x.transpose(1, 2)
        t_len = x.size(1)

        x_in = torch.cat([x, prompt_x, cond], dim=-1)
        if self.transformer_style_condition and not self.style_as_token:
            x_in = torch.cat([x_in, style[:, None, :].repeat(1, t_len, 1)], dim=-1)
        if class_dropout:
            x_in[..., self.in_channels :] = 0
        x_in = self.cond_x_merge_linear(x_in)

        if self.style_as_token:
            style_tok = self.style_in(style)
            if class_dropout:
                style_tok = torch.zeros_like(style_tok)
            x_in = torch.cat([style_tok.unsqueeze(1), x_in], dim=1)
        if self.time_as_token:
            x_in = torch.cat([t1.unsqueeze(1), x_in], dim=1)

        seq_len = x_in.size(1)
        x_mask = (
            sequence_mask(x_lens + int(self.style_as_token) + int(self.time_as_token), seq_len)
            .to(x.device)
            .unsqueeze(1)
        )
        input_pos = self.input_pos[:seq_len]
        x_mask_expanded = x_mask[:, None, :].expand(-1, 1, seq_len, seq_len) if not self.is_causal else None

        x_res = self.transformer(x_in, t1.unsqueeze(1), input_pos, x_mask_expanded)
        if self.time_as_token:
            x_res = x_res[:, 1:]
        if self.style_as_token:
            x_res = x_res[:, 1:]
        if self.long_skip_connection:
            x_res = self.skip_linear(torch.cat([x_res, x], dim=-1))

        return self.final_mlp(x_res).transpose(1, 2)


class CFM(nn.Module):
    """Conditional Flow Matching Euler ODE sampler wrapping DiT."""

    def __init__(self, model_params: dict[str, Any]):
        super().__init__()
        self.sigma_min = 1e-6
        self.in_channels = int(model_params["DiT"]["in_channels"])
        self.zero_prompt_speech_token = bool(
            model_params["DiT"].get("zero_prompt_speech_token", False)
        )
        self.estimator = DiT(model_params)

    @torch.inference_mode()
    def inference(
        self,
        mu: Tensor,
        x_lens: Tensor,
        prompt: Tensor,
        style: Tensor,
        n_timesteps: int,
        temperature: float = 1.0,
        inference_cfg_rate: float = 0.7,
    ) -> Tensor:
        bsz, t_len = mu.size(0), mu.size(1)
        z = torch.randn((bsz, self.in_channels, t_len), device=mu.device, dtype=mu.dtype) * temperature
        t_span = torch.linspace(0.0, 1.0, n_timesteps + 1, device=mu.device, dtype=torch.float32)
        return self.solve_euler(z, x_lens, prompt, mu, style, t_span, inference_cfg_rate)

    def solve_euler(
        self,
        x: Tensor,
        x_lens: Tensor,
        prompt: Tensor,
        mu: Tensor,
        style: Tensor,
        t_span: Tensor,
        inference_cfg_rate: float = 0.7,
    ) -> Tensor:
        t = t_span[0]
        prompt_len = prompt.size(-1)
        prompt_x = torch.zeros_like(x)
        prompt_x[..., :prompt_len] = prompt[..., :prompt_len]
        x[..., :prompt_len] = 0
        if self.zero_prompt_speech_token:
            mu = mu.clone()
            mu[:, :prompt_len, :] = 0

        use_cfg = inference_cfg_rate > 0.0
        if use_cfg:
            stacked_prompt_x = torch.cat([prompt_x, torch.zeros_like(prompt_x)], dim=0)
            stacked_style = torch.cat([style, torch.zeros_like(style)], dim=0)
            stacked_mu = torch.cat([mu, torch.zeros_like(mu)], dim=0)
        else:
            stacked_prompt_x = stacked_style = stacked_mu = None

        for step in range(1, len(t_span)):
            dt = t_span[step] - t_span[step - 1]
            if use_cfg:
                stacked_x = torch.cat([x, x], dim=0)
                stacked_t = torch.stack([t, t], dim=0)
                stacked_dphi_dt = self.estimator(
                    stacked_x,
                    stacked_prompt_x,
                    x_lens,
                    stacked_t,
                    stacked_style,
                    stacked_mu,
                )
                dphi_dt, cfg_dphi_dt = stacked_dphi_dt.chunk(2, dim=0)
                dphi_dt = (1.0 + inference_cfg_rate) * dphi_dt - inference_cfg_rate * cfg_dphi_dt
            else:
                dphi_dt = self.estimator(x, prompt_x, x_lens, t.unsqueeze(0), style, mu)

            x = x + dt * dphi_dt
            t = t + dt
            x[:, :, :prompt_len] = 0

        return x
