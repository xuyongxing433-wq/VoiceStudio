"""Base types, VCBackend protocol, and Windows audio device discovery."""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any, Protocol, runtime_checkable

import numpy as np
import sounddevice as sd


@dataclass
class VCParams:
    pitch: float = 0.0
    threshold_db: float = -45.0
    block_time: float = 0.16
    crossfade_time: float = 0.04
    extra_time: float = 1.0
    index_rate: float = 0.5
    rms_mix_rate: float = 0.25
    protect: float = 0.33
    f0_method: str = "fcpe"
    diffusion_steps: int = 6
    inference_cfg_rate: float = 0.7
    formant_shift: float = 0.0
    infer_step: int = 10
    t_start: float = 0.0

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "VCParams":
        if not d:
            return cls()
        defaults = cls()
        kwargs: dict[str, Any] = {}
        for f in fields(cls):
            if f.name in d and d[f.name] is not None:
                val = d[f.name]
                default_val = getattr(defaults, f.name)
                if isinstance(default_val, int) and not isinstance(default_val, bool):
                    kwargs[f.name] = int(val)
                elif isinstance(default_val, float):
                    kwargs[f.name] = float(val)
                elif isinstance(default_val, str):
                    kwargs[f.name] = str(val)
                else:
                    kwargs[f.name] = val
        return cls(**kwargs)


@dataclass
class TelemetrySnapshot:
    input_db: float = -90.0
    output_db: float = -90.0
    infer_ms: float = 0.0
    block_ms: float = 0.0
    xruns: int = 0
    state: str = "idle"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@runtime_checkable
class VCBackend(Protocol):
    sample_rate: int

    def load(self, role: dict, device: str = "cuda") -> None: ...

    def convert_chunk(
        self, audio: np.ndarray, sr: int, params: VCParams, return_length: int
    ) -> np.ndarray: ...

    def unload(self) -> None: ...


def _hostapi_priority(name: str) -> int:
    low = name.lower()
    if "wasapi" in low:
        return 0
    if low == "mme" or "mme" in low:
        return 1
    if "directsound" in low:
        return 2
    if "wdm-ks" in low:
        return 3
    return 4


def _is_cable_output_name(name: str) -> bool:
    low = name.lower()
    return "cable output" in low


def _is_standard_cable_input_name(name: str) -> bool:
    low = name.lower()
    return "cable input" in low and "16ch" not in low


def _is_any_cable_input_name(name: str) -> bool:
    low = name.lower()
    return "cable input" in low or "cable in" in low


def list_audio_devices() -> dict[str, Any]:
    """Discover audio devices on a single preferred host API (WASAPI > MME).

    Filters out VB-CABLE Output loopback from inputs to prevent feedback loops,
    and prefers standard VB-CABLE Input (excluding 16ch when standard exists)
    as the default output.
    """
    hostapis = list(sd.query_hostapis())
    devices = list(sd.query_devices())
    if not hostapis or not devices:
        return {
            "inputs": [],
            "outputs": [],
            "default_input": None,
            "default_output": None,
        }

    # Group devices by hostapi index
    api_groups: list[tuple[int, int, dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]] = []
    for api_idx, api in enumerate(hostapis):
        api_name = str(api.get("name", ""))
        ins: list[dict[str, Any]] = []
        outs: list[dict[str, Any]] = []
        for dev_idx, dev in enumerate(devices):
            if int(dev.get("hostapi", -1)) != api_idx:
                continue
            name = str(dev.get("name", ""))
            sr = int(round(float(dev.get("default_samplerate", 48000.0) or 48000.0)))
            in_ch = int(dev.get("max_input_channels", 0))
            out_ch = int(dev.get("max_output_channels", 0))
            is_c_out = _is_cable_output_name(name)
            if in_ch > 0 and not is_c_out:
                ins.append(
                    {
                        "id": dev_idx,
                        "name": name,
                        "hostapi": api_name,
                        "channels": in_ch,
                        "samplerate": sr,
                        "is_cable_input": False,
                        "is_cable_output": False,
                    }
                )
            if out_ch > 0:
                outs.append(
                    {
                        "id": dev_idx,
                        "name": name,
                        "hostapi": api_name,
                        "channels": out_ch,
                        "samplerate": sr,
                        "is_cable_input": False,
                        "is_cable_output": is_c_out,
                    }
                )
        api_groups.append((_hostapi_priority(api_name), api_idx, api, ins, outs))

    # Prefer highest-priority host API that has both usable inputs and outputs
    api_groups.sort(key=lambda item: (item[0], item[1]))
    chosen = None
    for grp in api_groups:
        if grp[3] and grp[4]:
            chosen = grp
            break
    if chosen is None:
        for grp in api_groups:
            if grp[3] or grp[4]:
                chosen = grp
                break
    if chosen is None:
        return {
            "inputs": [],
            "outputs": [],
            "default_input": None,
            "default_output": None,
        }

    _, _, api_info, inputs, outputs = chosen

    # Tag VB-CABLE Input on outputs (exclude 16ch when standard CABLE Input exists)
    has_standard_cable_in = any(_is_standard_cable_input_name(d["name"]) for d in outputs)
    for d in outputs:
        if has_standard_cable_in:
            d["is_cable_input"] = _is_standard_cable_input_name(d["name"])
        else:
            d["is_cable_input"] = _is_any_cable_input_name(d["name"])

    # Pick default_input (real mic, never CABLE Output)
    input_ids = {d["id"] for d in inputs}
    api_def_in = api_info.get("default_input_device", -1)
    if api_def_in in input_ids:
        default_input: int | None = int(api_def_in)
    elif inputs:
        default_input = int(inputs[0]["id"])
    else:
        default_input = None

    # Pick default_output (prefer CABLE Input if present)
    output_ids = {d["id"] for d in outputs}
    cable_ins = [d["id"] for d in outputs if d["is_cable_input"]]
    api_def_out = api_info.get("default_output_device", -1)
    if cable_ins:
        default_output: int | None = int(cable_ins[0])
    elif api_def_out in output_ids:
        default_output = int(api_def_out)
    elif outputs:
        default_output = int(outputs[0]["id"])
    else:
        default_output = None

    return {
        "inputs": inputs,
        "outputs": outputs,
        "default_input": default_input,
        "default_output": default_output,
    }
