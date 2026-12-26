"""Zero-Shot Seed-VC 22.05 kHz HiFT real-time voice conversion backend (100% offline)."""
from __future__ import annotations

import gc
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torchaudio.compliance.kaldi as kaldi
import yaml
from torchaudio.transforms import Resample
from transformers import Wav2Vec2Config, Wav2Vec2Model

import roles
from ._seedvc.campplus import CAMPPlus
from ._seedvc.dit import CFM, InterpolateRegulator
from ._seedvc.hift import ConvRNNF0Predictor, HiFTGenerator
from ._seedvc.mel import MelSpectrogramExtractor
from .base import VCParams

logger = logging.getLogger(__name__)


def _strip_module_prefix(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {
        (k[len("module.") :] if k.startswith("module.") else k): v
        for k, v in state_dict.items()
    }


def _load_offline_xlsr(
    xlsr_dir: Path,
    output_layer: int,
    device: torch.device,
    use_fp16: bool,
) -> Wav2Vec2Model:
    """Load local wav2vec2-xls-r-300m strictly (remapping legacy pos_conv weight_norm)."""
    cfg = Wav2Vec2Config.from_pretrained(str(xlsr_dir), local_files_only=True)
    model = Wav2Vec2Model(cfg)

    raw_sd = torch.load(xlsr_dir / "pytorch_model.bin", map_location="cpu", weights_only=True)
    # Extract Wav2Vec2Model weights (exclude Wav2Vec2ForPreTraining quantizer/projection head)
    sd = {
        k[len("wav2vec2.") :]: v
        for k, v in raw_sd.items()
        if k.startswith("wav2vec2.")
    }

    # Remap legacy weight_norm keys when transformers>=4.38 / torch>=2.1 uses parametrizations
    prefix = "encoder.pos_conv_embed.conv."
    if (
        prefix + "parametrizations.weight.original0" in model.state_dict()
        and prefix + "weight_g" in sd
    ):
        sd[prefix + "parametrizations.weight.original0"] = sd.pop(prefix + "weight_g")
        sd[prefix + "parametrizations.weight.original1"] = sd.pop(prefix + "weight_v")

    model.load_state_dict(sd, strict=True)
    # Truncate encoder to Seed-VC configured layer (layer 12 of 24) before moving to GPU
    model.encoder.layers = model.encoder.layers[: int(output_layer)]
    model.eval()
    if use_fp16:
        model = model.half()
    return model.to(device)


class SeedVCBackend:
    """Zero-Shot Seed-VC 22.05 kHz HiFT VCBackend with cached reference prompts."""

    sample_rate: int = 22050
    MAX_REF_SECONDS: float = 15.0

    def __init__(self, assets_dir: Path | None = None):
        self._assets_dir = Path(assets_dir) if assets_dir is not None else (roles.ROOT / "pretrain" / "seedvc")
        self.cached_ref_path: str | None = None

        self._base_loaded: bool = False
        self._device: torch.device | None = None
        self._use_fp16: bool = False
        self._hop_length: int = 256
        self._block_size: int = 8192

        self._cfm: CFM | None = None
        self._dit: Any = None
        self._length_regulator: InterpolateRegulator | None = None
        self._hift: HiFTGenerator | None = None
        self._campplus: CAMPPlus | None = None
        self._xlsr: Wav2Vec2Model | None = None
        self._mel_extractor: MelSpectrogramExtractor | None = None
        self._resamplers: dict[tuple[int, int], Resample] = {}

        # Per-reference cached tensors on device
        self._prompt_mel: torch.Tensor | None = None
        self._prompt_style: torch.Tensor | None = None
        self._prompt_condition: torch.Tensor | None = None

    def _get_resampler(self, src_sr: int, dst_sr: int) -> Resample:
        assert self._device is not None
        key = (int(src_sr), int(dst_sr))
        resampler = self._resamplers.get(key)
        if resampler is None:
            resampler = Resample(orig_freq=key[0], new_freq=key[1], dtype=torch.float32).to(
                self._device
            )
            self._resamplers[key] = resampler
        return resampler

    def _resample_tensor(self, wav: torch.Tensor, src_sr: int, dst_sr: int) -> torch.Tensor:
        if int(src_sr) == int(dst_sr):
            return wav
        return self._get_resampler(int(src_sr), int(dst_sr))(wav)

    @torch.inference_mode()
    def _extract_semantic(self, wav_16k: torch.Tensor) -> torch.Tensor:
        """Extract 50 Hz XLSR layer-12 semantic features [1, T_sem, 1024] in float32."""
        assert self._xlsr is not None
        x = wav_16k.float()
        if x.ndim == 1:
            x = x.unsqueeze(0)
        # Match Wav2Vec2FeatureExtractor(do_normalize=True): zero-mean unit-variance per utterance
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        x = (x - mean) / torch.sqrt(var + 1e-7)
        if self._use_fp16:
            x = x.half()
        out = self._xlsr(x)
        return out.last_hidden_state.float()

    def _load_base_models(self, device: torch.device) -> None:
        self.unload()
        use_fp16 = device.type == "cuda"

        cfg_path = self._assets_dir / "config_dit_mel_seed_uvit_xlsr_tiny.yml"
        dit_ckpt_path = self._assets_dir / "DiT_uvit_tat_xlsr_ema.pth"
        hift_cfg_path = self._assets_dir / "hifigan.yml"
        hift_ckpt_path = self._assets_dir / "hift.pt"
        campplus_path = self._assets_dir / "campplus_cn_common.bin"
        xlsr_dir = self._assets_dir / "wav2vec2-xls-r-300m"

        for req in (cfg_path, dit_ckpt_path, hift_cfg_path, hift_ckpt_path, campplus_path, xlsr_dir):
            if not req.exists():
                raise FileNotFoundError(f"Missing Seed-VC offline asset: {req}")

        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        pp = cfg["preprocess_params"]
        sp = pp["spect_params"]
        mp = cfg["model_params"]

        self.sample_rate = int(pp["sr"])
        self._hop_length = int(sp["hop_length"])
        self._block_size = int(mp["DiT"].get("block_size", 8192))

        fmax_raw = sp.get("fmax", 8000)
        fmax = None if fmax_raw in (None, "None") else float(fmax_raw)
        mel_extractor = MelSpectrogramExtractor(
            n_fft=int(sp["n_fft"]),
            num_mels=int(sp["n_mels"]),
            sampling_rate=self.sample_rate,
            hop_size=self._hop_length,
            win_size=int(sp["win_length"]),
            fmin=float(sp.get("fmin", 0.0)),
            fmax=fmax,
        ).to(device)

        # Load DiT/CFM + InterpolateRegulator with strict=True
        lr_cfg = mp["length_regulator"]
        length_regulator = InterpolateRegulator(
            channels=int(lr_cfg["channels"]),
            sampling_ratios=list(lr_cfg["sampling_ratios"]),
            is_discrete=bool(lr_cfg["is_discrete"]),
            in_channels=int(lr_cfg["in_channels"]),
            codebook_size=int(lr_cfg["content_codebook_size"]),
            n_codebooks=int(lr_cfg.get("n_codebooks", 1)),
            quantizer_dropout=float(lr_cfg.get("quantizer_dropout", 0.0)),
        )
        cfm = CFM(mp)

        dit_state = torch.load(dit_ckpt_path, map_location="cpu", weights_only=False)
        net_sd = dit_state["net"]
        cfm.load_state_dict(_strip_module_prefix(net_sd["cfm"]), strict=True)
        length_regulator.load_state_dict(
            _strip_module_prefix(net_sd["length_regulator"]), strict=True
        )
        del dit_state, net_sd

        cfm.eval().to(device)
        cfm.estimator.setup_caches(max_batch_size=2, max_seq_length=self._block_size)
        length_regulator.eval().to(device)

        # Load HiFT 22 kHz vocoder with strict=True
        hift_cfg = yaml.safe_load(hift_cfg_path.read_text(encoding="utf-8"))
        f0_pred = ConvRNNF0Predictor(**hift_cfg["f0_predictor"])
        hift = HiFTGenerator(**hift_cfg["hift"], f0_predictor=f0_pred)
        hift_sd = torch.load(hift_ckpt_path, map_location="cpu", weights_only=True)
        hift.load_state_dict(hift_sd, strict=True)
        del hift_sd
        hift.remove_weight_norm()
        hift.eval().to(device)

        # Load CAMPPlus 192-dim speaker encoder with strict=True
        campplus = CAMPPlus(feat_dim=80, embedding_size=int(mp["style_encoder"]["dim"]))
        camp_sd = torch.load(campplus_path, map_location="cpu", weights_only=True)
        campplus.load_state_dict(camp_sd, strict=True)
        del camp_sd
        campplus.eval().to(device)

        # Load offline XLSR speech tokenizer with strict=True
        output_layer = int(mp["speech_tokenizer"].get("output_layer", 12))
        xlsr = _load_offline_xlsr(xlsr_dir, output_layer=output_layer, device=device, use_fp16=use_fp16)

        self._device = device
        self._use_fp16 = use_fp16
        self._mel_extractor = mel_extractor
        self._cfm = cfm
        self._dit = cfm.estimator
        self._length_regulator = length_regulator
        self._hift = hift
        self._campplus = campplus
        self._xlsr = xlsr
        self._base_loaded = True
        logger.info("Seed-VC 22kHz HiFT base models loaded on %s (fp16=%s)", device, use_fp16)

    @torch.inference_mode()
    def _prepare_reference(self, ref_path: Path) -> None:
        assert self._device is not None
        assert self._mel_extractor is not None
        assert self._campplus is not None
        assert self._length_regulator is not None

        wav_np, ref_sr = sf.read(str(ref_path), dtype="float32")
        if wav_np.ndim > 1:
            wav_np = np.mean(wav_np, axis=1, dtype=np.float32)
        wav_np = np.asarray(wav_np, dtype=np.float32).reshape(-1)
        if wav_np.size == 0 or not np.all(np.isfinite(wav_np)):
            raise ValueError(f"Reference audio is empty or non-finite: {ref_path}")

        # Clamp reference audio to max 15 seconds so VRAM & attention cost stay lean
        max_in_samples = int(round(ref_sr * self.MAX_REF_SECONDS))
        if len(wav_np) > max_in_samples:
            wav_np = wav_np[:max_in_samples]
        wav_np = np.clip(wav_np, -1.0, 1.0)

        wav_tensor = torch.from_numpy(wav_np).to(self._device)
        ref_22k = self._resample_tensor(wav_tensor, ref_sr, self.sample_rate)
        max_22k_samples = int(round(self.sample_rate * self.MAX_REF_SECONDS))
        if ref_22k.numel() > max_22k_samples:
            ref_22k = ref_22k[:max_22k_samples]

        ref_16k = self._resample_tensor(ref_22k, self.sample_rate, 16000)

        # 1. Semantic features via XLSR layer 12
        s_ori = self._extract_semantic(ref_16k)

        # 2. Speaker style embedding via CAMPPlus (Kaldi 80-bin fbank at 16 kHz, mean-normalized)
        feat = kaldi.fbank(
            ref_16k.unsqueeze(0).cpu(),
            num_mel_bins=80,
            dither=0.0,
            sample_frequency=16000,
        )
        feat = (feat - feat.mean(dim=0, keepdim=True)).to(self._device)
        style = self._campplus(feat.unsqueeze(0))

        # 3. Reference mel & length-regulated prompt condition
        prompt_mel = self._mel_extractor(ref_22k.unsqueeze(0))
        prompt_lens = torch.tensor([prompt_mel.size(2)], dtype=torch.long, device=self._device)
        prompt_condition, _ = self._length_regulator(s_ori, ylens=prompt_lens)

        self._prompt_mel = prompt_mel
        self._prompt_style = style
        self._prompt_condition = prompt_condition
        self.cached_ref_path = str(ref_path.resolve())

    def load(self, role: dict, device: str = "cuda") -> None:
        if "reference" not in role or not role["reference"]:
            raise ValueError("Seed-VC role must provide a 'reference' audio path")
        ref_path = Path(role["reference"])
        if not ref_path.is_file():
            raise FileNotFoundError(f"Seed-VC reference audio not found: {ref_path}")

        target_device = torch.device(
            device if (device != "cuda" or torch.cuda.is_available()) else "cpu"
        )
        if not self._base_loaded or self._device != target_device:
            self._load_base_models(target_device)

        resolved_ref = str(ref_path.resolve())
        if self.cached_ref_path != resolved_ref or self._prompt_mel is None:
            self._prepare_reference(ref_path)

    @torch.inference_mode()
    def convert_chunk(
        self, audio: np.ndarray, sr: int, params: VCParams, return_length: int
    ) -> np.ndarray:
        if not self._base_loaded or self._prompt_mel is None:
            raise RuntimeError("SeedVCBackend.load() must be called before convert_chunk()")
        if return_length <= 0:
            return np.zeros(0, dtype=np.float32)

        assert self._device is not None
        assert self._cfm is not None
        assert self._length_regulator is not None
        assert self._hift is not None
        assert self._prompt_style is not None
        assert self._prompt_condition is not None

        arr = np.asarray(audio, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return np.zeros(return_length, dtype=np.float32)
        if not np.all(np.isfinite(arr)):
            arr = np.nan_to_num(arr, copy=True, nan=0.0, posinf=0.0, neginf=0.0)

        wav_in = torch.from_numpy(arr).to(self._device)
        wav_16k = self._resample_tensor(wav_in, int(sr), 16000)

        # Ensure minimum length for Wav2Vec2 conv feature encoder (kernel=10, total stride=320)
        if wav_16k.numel() < 400:
            wav_16k = torch.nn.functional.pad(wav_16k, (0, 400 - wav_16k.numel()))

        s_alt = self._extract_semantic(wav_16k)

        n_samples_22k = max(1, int(round(len(arr) * self.sample_rate / float(sr))))
        target_mel_len = max(1, int(math.ceil(n_samples_22k / float(self._hop_length))))
        prompt_mel_len = int(self._prompt_mel.size(-1))
        max_target_len = max(1, self._block_size - prompt_mel_len - 2)
        if target_mel_len > max_target_len:
            target_mel_len = max_target_len

        target_lengths = torch.tensor([target_mel_len], dtype=torch.long, device=self._device)
        cond, _ = self._length_regulator(s_alt, ylens=target_lengths)
        cat_condition = torch.cat([self._prompt_condition, cond], dim=1)
        cat_lens = torch.tensor([cat_condition.size(1)], dtype=torch.long, device=self._device)

        steps = max(1, int(params.diffusion_steps))
        cfg_rate = max(0.0, float(params.inference_cfg_rate))

        if self._use_fp16:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                vc_target = self._cfm.inference(
                    cat_condition,
                    cat_lens,
                    self._prompt_mel,
                    self._prompt_style,
                    n_timesteps=steps,
                    inference_cfg_rate=cfg_rate,
                )
        else:
            vc_target = self._cfm.inference(
                cat_condition,
                cat_lens,
                self._prompt_mel,
                self._prompt_style,
                n_timesteps=steps,
                inference_cfg_rate=cfg_rate,
            )

        vc_target = vc_target[:, :, prompt_mel_len:]
        vc_wave = self._hift.inference(vc_target.float()).squeeze(0)

        out = vc_wave.detach().float().cpu().numpy().reshape(-1)
        if not np.all(np.isfinite(out)):
            out = np.nan_to_num(out, copy=True, nan=0.0, posinf=0.0, neginf=0.0)
        if len(out) > return_length:
            out = out[-return_length:]
        elif len(out) < return_length:
            out = np.pad(out, (return_length - len(out), 0), mode="constant")
        return np.clip(out, -1.0, 1.0).astype(np.float32, copy=False)

    def unload(self) -> None:
        self._cfm = None
        self._dit = None
        self._length_regulator = None
        self._hift = None
        self._campplus = None
        self._xlsr = None
        self._mel_extractor = None
        self._resamplers.clear()
        self._prompt_mel = None
        self._prompt_style = None
        self._prompt_condition = None
        self.cached_ref_path = None
        self._base_loaded = False
        self._device = None
        self._use_fp16 = False
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
