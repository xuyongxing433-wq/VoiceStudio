"""DDSP-SVC 6.3 and DDSP-SVC 6.1 live voice conversion backend wrapper."""
from __future__ import annotations

import gc
import logging
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torchaudio.transforms import Resample

import roles
from .base import VCParams

logger = logging.getLogger(__name__)

_DDSP_MODULE_PREFIXES = ("reflow", "ddsp", "nsf_hifigan", "encoder")


def _clear_ddsp_modules() -> None:
    for mod in list(sys.modules):
        if mod in _DDSP_MODULE_PREFIXES or mod.startswith(
            tuple(p + "." for p in _DDSP_MODULE_PREFIXES)
        ):
            sys.modules.pop(mod, None)


def _strip_ddsp_paths() -> None:
    ddsp_dirs = {str(roles.DDSP), str(roles.DDSP63)}
    sys.path[:] = [p for p in sys.path if p not in ddsp_dirs]


class DDSPBackend:
    """Real-time DDSP-SVC backend supporting variant='vc63' (6.3) and variant='vc' (6.1)."""

    def __init__(self, variant: str = "vc63") -> None:
        if variant not in ("vc63", "vc"):
            raise ValueError(f"Unsupported DDSP variant: {variant!r} (expected 'vc63' or 'vc')")
        self.variant: str = variant
        self.sample_rate: int = 44100

        self._ddsp_dir: Path = roles.DDSP63 if variant == "vc63" else roles.DDSP
        self._device: str = "cuda" if torch.cuda.is_available() else "cpu"

        self._reflow_model: Any = None
        self._vocoder: Any = None
        self._args: Any = None
        self._units_encoder: Any = None
        self._upsample_fn: Any = None
        self._f0_cls: Any = None
        self._vol_cls: Any = None
        self._f0_extractors: dict[tuple[str, int, float], Any] = {}
        self._rmvpe_fallback: Any = None
        self._rmvpe_resamplers: dict[int, Resample] = {}
        self._out_resamplers: dict[tuple[int, int], Resample] = {}

    def load(self, role: dict, device: str = "cuda") -> None:
        self.unload()

        self._device = device if (device != "cuda" or torch.cuda.is_available()) else "cpu"
        model_path = Path(role["model"]).resolve()
        if not model_path.is_file():
            raise FileNotFoundError(f"DDSP model checkpoint not found: {model_path}")

        _clear_ddsp_modules()
        _strip_ddsp_paths()
        root_str = str(roles.ROOT)
        if root_str not in sys.path:
            sys.path.append(root_str)
        sys.path.insert(0, str(self._ddsp_dir))

        old_cwd = Path.cwd()
        try:
            os.chdir(self._ddsp_dir)
            from ddsp.core import upsample
            from ddsp.vocoder import F0_Extractor, Units_Encoder, Volume_Extractor
            from reflow.vocoder import load_model_vocoder

            self._upsample_fn = upsample
            self._f0_cls = F0_Extractor
            self._vol_cls = Volume_Extractor

            self._reflow_model, self._vocoder, self._args = load_model_vocoder(
                str(model_path), device=self._device
            )
            self.sample_rate = int(self._args.data.sampling_rate)

            # Eagerly load NSF-HiFiGAN vocoder while cwd == ddsp_dir so relative paths always work
            voc_inner = getattr(self._vocoder, "vocoder", None)
            if voc_inner is not None and getattr(voc_inner, "model", None) is None:
                from nsf_hifigan.models import load_model as load_hifigan_model

                voc_path = Path(voc_inner.model_path)
                if not voc_path.is_absolute():
                    voc_path = (self._ddsp_dir / voc_path).resolve()
                voc_inner.model_path = str(voc_path)
                voc_inner.model, voc_inner.h = load_hifigan_model(
                    voc_inner.model_path, device=self._device
                )

            cnhubertsoft_gate = (
                self._args.data.cnhubertsoft_gate
                if self._args.data.encoder == "cnhubertsoftfish"
                else 10
            )
            self._units_encoder = Units_Encoder(
                self._args.data.encoder,
                self._args.data.encoder_ckpt,
                self._args.data.encoder_sample_rate,
                self._args.data.encoder_hop_size,
                cnhubertsoft_gate=cnhubertsoft_gate,
                device=self._device,
            )
        finally:
            os.chdir(old_cwd)

    def _extract_f0(
        self,
        audio: np.ndarray,
        sr: int,
        hop_size: float,
        f0_method: str,
        silence_front: float,
    ) -> np.ndarray:
        method = (f0_method or "fcpe").lower()
        f0_min = float(getattr(self._args.data, "f0_min", 50.0) or 50.0)
        f0_max = float(getattr(self._args.data, "f0_max", 1100.0) or 1100.0)

        # If RMVPE is requested and DDSP dir lacks pretrain/rmvpe/model.pt, reuse shared RMVPE
        if method == "rmvpe" and not (self._ddsp_dir / "pretrain/rmvpe/model.pt").is_file():
            return self._extract_f0_shared_rmvpe(
                audio, sr, hop_size, f0_min, f0_max, silence_front
            )

        key = (method, int(sr), round(float(hop_size), 4))
        extractor = self._f0_extractors.get(key)
        if extractor is None:
            old_cwd = Path.cwd()
            try:
                os.chdir(self._ddsp_dir)
                extractor = self._f0_cls(method, sr, hop_size, f0_min, f0_max)
            finally:
                os.chdir(old_cwd)
            self._f0_extractors[key] = extractor

        clamped = np.clip(audio, -1.0, 1.0).astype(np.float32, copy=False)
        return extractor.extract(
            clamped, uv_interp=True, device=self._device, silence_front=silence_front
        )

    def _extract_f0_shared_rmvpe(
        self,
        audio: np.ndarray,
        sr: int,
        hop_size: float,
        f0_min: float,
        f0_max: float,
        silence_front: float,
    ) -> np.ndarray:
        if self._rmvpe_fallback is None:
            from .rvc_backend import RMVPEPitchExtractor

            dev = torch.device(self._device)
            self._rmvpe_fallback = RMVPEPitchExtractor(
                roles.ROOT / "pretrain/rvc/rmvpe.pt",
                device=dev,
                use_fp16=(dev.type == "cuda"),
            )
        n_frames = int(len(audio) // hop_size) + 1
        start_frame = int(silence_front * sr / hop_size)
        real_silence_front = start_frame * hop_size / sr
        seg = audio[int(np.round(real_silence_front * sr)) :]
        wav = torch.from_numpy(seg).float().unsqueeze(0).to(self._device)
        if sr != 16000:
            res = self._rmvpe_resamplers.get(sr)
            if res is None:
                res = Resample(sr, 16000, lowpass_filter_width=64).to(self._device)
                self._rmvpe_resamplers[sr] = res
            wav = res(wav)
        f0 = self._rmvpe_fallback.infer_from_wav16k(wav)
        uv = f0 == 0
        if np.any(~uv):
            f0[uv] = np.interp(np.where(uv)[0], np.where(~uv)[0], f0[~uv])
        origin_t = 0.01 * np.arange(len(f0))
        target_t = (hop_size / sr) * np.arange(max(1, n_frames - start_frame))
        f0 = np.interp(target_t, origin_t, f0)
        uv_t = np.interp(target_t, origin_t, uv.astype(float)) > 0.5
        f0[uv_t] = 0.0
        f0 = np.pad(f0, (start_frame, 0))
        uv_all = f0 == 0
        if np.any(~uv_all):
            f0[uv_all] = np.interp(np.where(uv_all)[0], np.where(~uv_all)[0], f0[~uv_all])
        f0[f0 < f0_min] = f0_min
        return f0[:n_frames]

    @torch.inference_mode()
    def convert_chunk(
        self, audio: np.ndarray, sr: int, params: VCParams, return_length: int
    ) -> np.ndarray:
        if self._reflow_model is None or self._units_encoder is None:
            raise RuntimeError("DDSPBackend.load() must be called before convert_chunk()")

        ret_len = max(0, int(return_length))
        if ret_len == 0:
            return np.zeros(0, dtype=np.float32)

        arr = np.asarray(audio, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return np.zeros(ret_len, dtype=np.float32)

        model_sr = int(self._args.data.sampling_rate)
        block_size = int(self._args.data.block_size)
        hop_size = block_size * sr / float(model_sr)

        # Compute safe silence_front so Reflow ODE + NSF-HiFiGAN only run on the needed tail (+ margin)
        ret_sec = ret_len / float(self.sample_rate)
        total_sec = len(arr) / float(sr)
        silence_front = max(0.0, total_sec - ret_sec - 0.06)

        f0_np = self._extract_f0(arr, sr, hop_size, params.f0_method, silence_front)
        f0 = torch.from_numpy(f0_np).float().to(self._device).unsqueeze(-1).unsqueeze(0)
        if abs(float(params.pitch)) > 1e-6:
            f0 = f0 * (2.0 ** (float(params.pitch) / 12.0))

        formant_shift = torch.tensor(
            [[float(params.formant_shift)]], dtype=torch.float32, device=self._device
        )

        # Extract volume envelope and threshold mask (variant-specific Volume_Extractor signature)
        if self.variant == "vc63":
            vol_smooth = getattr(self._args.data, "volume_smooth_size", 2048)
            win_size = vol_smooth * sr / float(model_sr)
            volume = self._vol_cls(hop_size, win_size).extract(arr)
            mask = (volume > 10.0 ** (float(params.threshold_db) / 20.0)).astype(np.float32)
        else:
            volume = self._vol_cls(hop_size).extract(arr)
            mask = (volume > 10.0 ** (float(params.threshold_db) / 20.0)).astype(np.float32)
            mask_pad = np.pad(mask, (4, 4), constant_values=(mask[0], mask[-1]))
            mask = np.array(
                [np.max(mask_pad[n : n + 9]) for n in range(len(mask_pad) - 8)], dtype=np.float32
            )

        mask_t = torch.from_numpy(mask).float().to(self._device).unsqueeze(-1).unsqueeze(0)
        mask_t = self._upsample_fn(mask_t, block_size).squeeze(-1)
        volume_t = torch.from_numpy(volume).float().to(self._device).unsqueeze(-1).unsqueeze(0)

        audio_t = torch.from_numpy(arr).float().unsqueeze(0).to(self._device)
        units = self._units_encoder.encode(audio_t, sr, hop_size)

        spk_id = torch.tensor([[1]], dtype=torch.long, device=self._device)
        infer_step = max(1, int(params.infer_step)) if params.infer_step else 10
        t_start = float(np.clip(params.t_start, 0.0, 1.0))

        output = self._reflow_model(
            units,
            f0,
            volume_t,
            spk_id=spk_id,
            spk_mix_dict=None,
            aug_shift=formant_shift,
            vocoder=self._vocoder,
            infer=True,
            return_wav=True,
            infer_step=infer_step,
            method="euler",
            t_start=t_start,
            silence_front=silence_front,
            use_tqdm=False,
        )
        n_out = output.shape[-1]
        if mask_t.shape[-1] >= n_out:
            output = output * mask_t[:, -n_out:]
        else:
            pad_m = torch.nn.functional.pad(mask_t, (n_out - mask_t.shape[-1], 0))
            output = output * pad_m
        out_1d = output.view(-1).float()

        if model_sr != self.sample_rate:
            key = (model_sr, self.sample_rate)
            resampler = self._out_resamplers.get(key)
            if resampler is None:
                resampler = Resample(model_sr, self.sample_rate, lowpass_filter_width=64).to(
                    self._device
                )
                self._out_resamplers[key] = resampler
            out_1d = resampler(out_1d)

        if out_1d.numel() >= ret_len:
            out_1d = out_1d[-ret_len:]
        else:
            out_1d = torch.nn.functional.pad(out_1d, (ret_len - out_1d.numel(), 0))

        res = out_1d.cpu().numpy().astype(np.float32, copy=False)
        if not np.all(np.isfinite(res)):
            res = np.nan_to_num(res, copy=True, nan=0.0, posinf=0.0, neginf=0.0)
        return res

    def unload(self) -> None:
        self._reflow_model = None
        self._vocoder = None
        self._args = None
        self._units_encoder = None
        self._upsample_fn = None
        self._f0_cls = None
        self._vol_cls = None
        self._f0_extractors.clear()
        self._rmvpe_fallback = None
        self._rmvpe_resamplers.clear()
        self._out_resamplers.clear()
        _clear_ddsp_modules()
        _strip_ddsp_paths()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
