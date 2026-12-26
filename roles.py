"""Local voice library. Only model data is copied from the selected folder."""
import uuid, json, os, re, shutil, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LIB = Path(os.environ.get('STUDIO_ROLES_LIB') or (ROOT / 'roles'))
SOURCE = ROOT.parent / 'AI朽木冬子'
GPT = ROOT / 'GPT-SoVITS-20240821v2'
DDSP = ROOT / 'DDSP-SVC-6.1'
DDSP63 = ROOT / 'DDSP-SVC-6.3'
BERT = ROOT/'BertVITS2pp'
BASE = BERT/'pretrained/BertVITS2pp/checkpoint.pt'
GSV5_WORK = ROOT/'GPT-SoVITS-V5'
GSV5_ROOT = GSV5_WORK/'GPT-SoVITS'
GSV5_DEPS = GSV5_WORK/'deps'
GSV5_BASE_S1 = GSV5_ROOT/'GPT_SoVITS/pretrained_models/s1v3.ckpt'
LANGS = {'中文':'chinese','日文':'japanese','英文':'english','韩文':'korean','自动混读':'auto'}
GSV5_LANGS = {'中文':'all_zh','日文':'all_ja','英文':'en','中英混合':'zh','日英混合':'ja','多语种混合':'auto'}
GSV5_REF_LANGS = {'中文':'all_zh','日文':'all_ja','英文':'en'}
LIVE_ENGINES = ('rvc', 'seedvc', 'vc63', 'vc')
FILES = {
    'gsv5': ('sovits.pth','reference.wav','gpt.ckpt'),
    'bert': ('reference.wav','checkpoint.pt'),
    'tts': ('gpt.ckpt', 'sovits.pth', 'reference.wav'),
    'vc': ('model.pt', 'config.yaml'),
    'vc63': ('model.pt', 'config.yaml'),
    'rvc': ('model.pth', 'added.index'),
    'seedvc': ('reference.wav',),
}
DEFAULT = {
    'engine':'tts',
    'vc_engine':'vc',
    'live_engine':'rvc',
    'gsv5':'猫姬 · Neco-Arc (e2)',
    'bert':'猫姬',
    'tts': '朽木冬子',
    'vc': '朽木冬子 · 2487 步',
    'vc63': '',
    'rvc': '',
    'seedvc': '',
}
VC_CONFIG_DEFAULTS = {
    'live_engine': 'rvc',
    'input_device': None,
    'output_device': None,
    'monitor_enabled': False,
    'monitor_device': None,
    'monitor_gain': 0.8,
    'hf_endpoint': '',
    'theme': 'dark',
    'minimize_to_tray': True,
    'quick_slots': [None, None, None, None],
}

def bert_available() -> bool:
    return (BERT / 'runtime/python/python.exe').is_file() and BASE.is_file()
GSV5_DEFAULTS = {
    'speed_factor': 1.0,
    'sample_steps': 32,
    'temperature': 1.0,
    'top_k': 15,
    'autoplay': True,
}
BERT_DEFAULTS = {
    'length_scale': 1.0,
    'noise_scale': 0.6,
    'noise_scale_w': 0.8,
    'sdp_ratio': 0.5,
    'sentence_pause': 0.2,
    'clause_pause': 0.1,
    'seed': '',
    'seed_locked': False,
    'autoplay': True,
    'quality_b': False,
    'exclude_languages': [],
    'speaker_id': 0,
}

def _coerce_float(val, default, lo, hi, name, strict=False):
    try:
        if isinstance(val, bool):
            raise ValueError
        v = float(val)
    except (TypeError, ValueError):
        if strict:
            raise ValueError(f'{name} 需为有效数字（{lo} ~ {hi}）。')
        return float(default)
    if not (lo <= v <= hi):
        if strict:
            raise ValueError(f'{name} 超出范围（{lo} ~ {hi}）。')
        return float(max(lo, min(hi, v)))
    return round(v, 3)

def _coerce_int(val, default, lo, hi, name, strict=False):
    try:
        if isinstance(val, bool):
            raise ValueError
        v = int(float(val))
    except (TypeError, ValueError):
        if strict:
            raise ValueError(f'{name} 需为整数（{lo} ~ {hi}）。')
        return int(default)
    if not (lo <= v <= hi):
        if strict:
            raise ValueError(f'{name} 超出范围（{lo} ~ {hi}）。')
        return int(max(lo, min(hi, v)))
    return v

def sanitize_bert_params(raw, base=None, strict=False):
    src = dict(BERT_DEFAULTS if base is None else base)
    if isinstance(raw, dict):
        src.update({k: raw[k] for k in BERT_DEFAULTS if k in raw})
    elif strict:
        raise ValueError('参数格式错误。')
    allowed_excl = {'chinese', 'japanese', 'english', 'korean'}
    excl = src.get('exclude_languages')
    excl_list = [c for c in excl if c in allowed_excl] if isinstance(excl, list) else []
    seed_raw = src.get('seed', '')
    seed_str = '' if seed_raw is None else str(seed_raw).strip()
    if strict and seed_str:
        try:
            int(seed_str)
        except ValueError:
            raise ValueError('随机种子须为整数。')
    return {
        'length_scale': _coerce_float(src.get('length_scale'), 1.0, 0.5, 2.0, 'length_scale', strict),
        'noise_scale': _coerce_float(src.get('noise_scale'), 0.6, 0.0, 1.5, 'noise_scale', strict),
        'noise_scale_w': _coerce_float(src.get('noise_scale_w'), 0.8, 0.0, 1.5, 'noise_scale_w', strict),
        'sdp_ratio': _coerce_float(src.get('sdp_ratio'), 0.5, 0.0, 1.0, 'sdp_ratio', strict),
        'sentence_pause': _coerce_float(src.get('sentence_pause'), 0.2, 0.0, 2.0, 'sentence_pause', strict),
        'clause_pause': _coerce_float(src.get('clause_pause'), 0.1, 0.0, 1.0, 'clause_pause', strict),
        'seed': seed_str,
        'seed_locked': bool(src.get('seed_locked', False)),
        'autoplay': bool(src.get('autoplay', True)),
        'quality_b': bool(src.get('quality_b', False)),
        'exclude_languages': excl_list,
        'speaker_id': _coerce_int(src.get('speaker_id', 0), 0, 0, 10000, 'speaker_id', strict),
    }

def sanitize_gsv5_params(raw, base=None, strict=False):
    src = dict(GSV5_DEFAULTS if base is None else base)
    if isinstance(raw, dict):
        src.update({k: raw[k] for k in GSV5_DEFAULTS if k in raw})
    elif strict:
        raise ValueError('参数格式错误。')
    return {
        'speed_factor': _coerce_float(src.get('speed_factor'), 1.0, 0.5, 2.0, 'speed_factor', strict),
        'sample_steps': _coerce_int(src.get('sample_steps'), 32, 8, 64, 'sample_steps', strict),
        'temperature': _coerce_float(src.get('temperature'), 1.0, 0.1, 1.5, 'temperature', strict),
        'top_k': _coerce_int(src.get('top_k'), 15, 1, 50, 'top_k', strict),
        'autoplay': bool(src.get('autoplay', True)),
    }

def load_bert_params():
    try:
        saved = json.loads((LIB / 'bert_params.json').read_text(encoding='utf8'))
    except (OSError, ValueError, TypeError):
        saved = {}
    return sanitize_bert_params(saved, strict=False)

def save_bert_params(params, strict=False):
    LIB.mkdir(exist_ok=True)
    payload = sanitize_bert_params(params, base=load_bert_params(), strict=strict)
    with tempfile.NamedTemporaryFile('w', dir=LIB, delete=False, encoding='utf8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    Path(f.name).replace(LIB / 'bert_params.json')

def load_gsv5_params():
    try:
        saved = json.loads((LIB / 'gsv5_params.json').read_text(encoding='utf8'))
    except (OSError, ValueError, TypeError):
        saved = {}
    return sanitize_gsv5_params(saved, strict=False)

def save_gsv5_params(params, strict=False):
    LIB.mkdir(exist_ok=True)
    payload = sanitize_gsv5_params(params, base=load_gsv5_params(), strict=strict)
    with tempfile.NamedTemporaryFile('w', dir=LIB, delete=False, encoding='utf8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    Path(f.name).replace(LIB / 'gsv5_params.json')

def _write_json_atomic(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False, encoding='utf8') as f:
            tmp_path = Path(f.name)
            json.dump(payload, f, ensure_ascii=False, indent=2)
        tmp_path.replace(path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass

def _sanitize_device(val):
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, str)):
        return val
    return None

def _sanitize_vc_config(raw, base=None) -> dict:
    src = dict(VC_CONFIG_DEFAULTS if base is None else base)
    src['quick_slots'] = list(src.get('quick_slots') or [None, None, None, None])
    if isinstance(raw, dict):
        src.update({k: raw[k] for k in VC_CONFIG_DEFAULTS if k in raw})
    live_engine = src.get('live_engine')
    if live_engine not in LIVE_ENGINES:
        live_engine = VC_CONFIG_DEFAULTS['live_engine']
    slots_raw = src.get('quick_slots')
    slots = list(slots_raw[:4]) if isinstance(slots_raw, list) else []
    while len(slots) < 4:
        slots.append(None)
    theme = src.get('theme')
    hf_ep = src.get('hf_endpoint')
    return {
        'live_engine': live_engine,
        'input_device': _sanitize_device(src.get('input_device')),
        'output_device': _sanitize_device(src.get('output_device')),
        'monitor_enabled': bool(src.get('monitor_enabled', False)),
        'monitor_device': _sanitize_device(src.get('monitor_device')),
        'monitor_gain': _coerce_float(src.get('monitor_gain'), 0.8, 0.0, 2.0, 'monitor_gain', strict=False),
        'hf_endpoint': hf_ep.strip() if isinstance(hf_ep, str) else '',
        'theme': theme if isinstance(theme, str) and theme in ('dark', 'light') else 'dark',
        'minimize_to_tray': bool(src.get('minimize_to_tray', True)),
        'quick_slots': slots,
    }

def load_vc_config() -> dict:
    try:
        saved = json.loads((LIB / 'vc_config.json').read_text(encoding='utf8'))
    except (OSError, ValueError, TypeError):
        saved = {}
    if not isinstance(saved, dict):
        saved = {}
    return _sanitize_vc_config(saved)

def save_vc_config(cfg: dict) -> dict:
    payload = _sanitize_vc_config(cfg, base=load_vc_config())
    _write_json_atomic(LIB / 'vc_config.json', payload)
    return payload

def load_vc_presets() -> dict:
    try:
        saved = json.loads((LIB / 'vc_presets.json').read_text(encoding='utf8'))
    except (OSError, ValueError, TypeError):
        return {}
    if not isinstance(saved, dict):
        return {}
    return {k: dict(v) for k, v in saved.items() if isinstance(k, str) and isinstance(v, dict)}

def get_vc_preset(engine: str, role: str) -> dict:
    presets = load_vc_presets()
    return dict(presets.get(f'{engine}::{role}', {}))

def save_vc_preset(engine: str, role: str, params: dict) -> dict:
    presets = load_vc_presets()
    key = f'{engine}::{role}'
    entry = dict(params) if isinstance(params, dict) else {}
    presets[key] = entry
    _write_json_atomic(LIB / 'vc_presets.json', presets)
    return dict(entry)

def catalog(kind):
    result = {}
    if kind == 'gsv5':
        builtins = (
            ('猫姬 · Neco-Arc (e2)', 'neco_arc_e2_s334_l32.pth', 'neco_0094.wav', '美女と猫は、少し謎めいてるぐらいが魅力的。'),
            ('猫姬 · Neco-Arc (e1)', 'neco_arc_e1_s167_l32.pth', 'neco_0031.wav', 'この目もくらむばかりのスポットライト。'),
        )
        for label, pth_name, clip_name, prompt in builtins:
            pth = GSV5_ROOT / 'SoVITS_weights_v5dev' / pth_name
            ref = GSV5_WORK / 'clips' / clip_name
            if pth.is_file() and ref.is_file() and GSV5_BASE_S1.is_file():
                result[label] = dict(gpt=GSV5_BASE_S1, sovits=pth, reference=ref, prompt=prompt, language='日文')
    elif kind=='bert':
        for name, tts in catalog('tts').items():
            result['参考音色 · '+name]=dict(checkpoint=BASE,reference=tts['reference'])
    elif kind == 'tts':
        base = SOURCE / 'GPT-SoVITS-v2'
        ref = next(base.glob('kto*.wav'), None)
        if ref:
            result[DEFAULT[kind]] = dict(gpt=base/'GPT_weights_v2/kto-e15.ckpt',
                sovits=base/'SoVITS_weights_v2/kto_e8_s3016.pth', reference=ref,
                prompt=ref.stem.split('参考音频')[-1].strip(), language='日文')
    elif kind == 'vc':
        base = SOURCE/'DDSP 6.1/2024-12-25-08-46-22'
        for step in (2487,1005,35,0):
            model = base/f'model_{step}.pt'
            if model.is_file():
                result[f'朽木冬子 · {step} 步'] = dict(model=model, config=base/'config.yaml', start=0.7)
    for info in sorted((LIB/kind).glob('*/role.json')):
        try:
            data = json.loads(info.read_text(encoding='utf8'))
            name = data['name']
            if kind=='bert':
                role = dict(checkpoint=BASE)
                for f in FILES[kind]:
                    if data.get(f):
                        role[Path(f).stem]=info.parent/f
                result.setdefault(name,role)
                continue
            if kind == 'gsv5':
                role = dict(
                    gpt=(info.parent / 'gpt.ckpt') if data.get('gpt.ckpt') else GSV5_BASE_S1,
                    sovits=info.parent / 'sovits.pth',
                    reference=info.parent / 'reference.wav',
                    prompt=data['prompt'],
                    language=data['language'],
                )
                result.setdefault(name, role)
                continue
            if kind == 'rvc':
                model_path = info.parent / 'model.pth'
                if not model_path.is_file():
                    continue
                role = dict(
                    model=model_path,
                    sr=data.get('sr', '48k'),
                    version=data.get('version', 'v2'),
                    f0=int(data.get('f0', 1)),
                )
                idx_path = info.parent / 'added.index'
                if idx_path.is_file():
                    role['index'] = idx_path
                result.setdefault(name, role)
                continue
            if kind == 'seedvc':
                ref_name = data.get('reference_file')
                if ref_name:
                    ref_path = info.parent / ref_name
                elif (info.parent / 'reference.wav').is_file():
                    ref_path = info.parent / 'reference.wav'
                else:
                    ref_path = info.parent / 'reference.flac'
                if ref_path.is_file():
                    result.setdefault(name, dict(reference=ref_path))
                continue
            if kind == 'tts':
                role = dict(prompt=data['prompt'], language=data['language'])
            else:
                role = dict(start=float(data['start']))
            role.update({Path(f).stem: info.parent/f for f in FILES[kind]})
            result.setdefault(name, role)
        except (ValueError, TypeError, KeyError, OSError):
            continue
    if kind == 'bert':
        outputs_dir = BERT / 'outputs'
        if outputs_dir.is_dir():
            for pt in sorted(outputs_dir.glob('*.pt')):
                result.setdefault(pt.stem, dict(checkpoint=pt))
    elif kind == 'seedvc':
        seen_refs = {Path(v['reference']).resolve() for v in result.values() if v.get('reference')}
        for src_kind in ('gsv5', 'tts', 'bert'):
            for src_name, item in catalog(src_kind).items():
                ref = item.get('reference')
                if not ref:
                    continue
                ref_path = Path(ref)
                if not ref_path.is_file():
                    continue
                resolved = ref_path.resolve()
                if resolved in seen_refs:
                    continue
                seen_refs.add(resolved)
                result.setdefault('参考 · ' + src_name, dict(reference=ref_path))
    return result

def delete_role(kind: str, name: str) -> bool:
    if kind not in FILES or not name:
        return False
    base = (LIB / kind).resolve()
    if not base.is_dir():
        return False
    for info in sorted(base.glob('*/role.json')):
        try:
            folder = info.parent.resolve()
            if folder.parent != base:
                continue
            data = json.loads(info.read_text(encoding='utf8'))
            if data.get('name') == name:
                shutil.rmtree(folder)
                return True
        except (OSError, ValueError, TypeError):
            continue
    return False

def selected(kind):
    try:
        return (LIB/(kind+'.txt')).read_text(encoding='utf8').strip()
    except OSError:
        return DEFAULT[kind]

def remember(kind, name):
    LIB.mkdir(exist_ok=True)
    with tempfile.NamedTemporaryFile('w',dir=LIB,delete=False,encoding='utf8') as f:
        f.write(name)
    Path(f.name).replace(LIB/(kind+'.txt'))

def validate_audio(folder):
    import soundfile as sf
    import numpy as np
    wav = folder/'reference.wav'
    info = sf.info(wav)
    if info.format not in ('WAV','WAVEX') or not 3 <= info.duration <= 10:
        raise ValueError('请选用时长 3 到 10 秒的 WAV 参考录音。')
    audio, _ = sf.read(wav,dtype='float32')
    if not np.isfinite(audio).all() or np.max(np.abs(audio))<0.0001:
        raise ValueError('参考录音为空或无效。')

def validate_tts(folder, data):
    import torch
    sys.path.insert(0, str(GPT/'GPT_SoVITS'))
    from utils import HParams
    prompt = data['prompt'].strip()
    if data['language'] not in ('中文','日文') or not prompt or len(prompt)>300:
        raise ValueError('请选择参考语言，并填入参考录音的准确台词（最多 300 字）。')
    if data['language']=='中文' and re.search('[a-zA-Z]', prompt):
        raise ValueError('中文参考台词请把英文字母改写成中文读音。')
    validate_audio(folder)
    with torch.serialization.safe_globals([HParams]):
        g = torch.load(folder/'gpt.ckpt',map_location='meta',weights_only=True)
        s = torch.load(folder/'sovits.pth',map_location='meta',weights_only=True)
    if (g['weight']['model.ar_text_embedding.word_embeddings.weight'].shape[0]!=732 or
        s['weight']['enc_p.text_embedding.weight'].shape[0]!=732 or
        s['config']['data']['sampling_rate']!=32000 or not g['config']['data']['max_sec']):
        raise ValueError('请选择配套的 GPT-SoVITS v2 标准版模型。')

def validate_gsv5(folder, data):
    import hashlib
    from io import BytesIO
    import torch
    sys.path.insert(0, str(GPT/'GPT_SoVITS'))
    from utils import HParams
    prompt = str(data.get('prompt') or '').strip()
    if data.get('language') not in GSV5_REF_LANGS or not prompt or len(prompt) > 300:
        raise ValueError('请选择参考语言（中/日/英），并填入参考录音的准确台词（最多 300 字）。')
    validate_audio(folder)
    sovits_file = folder / 'sovits.pth'
    with sovits_file.open('rb') as fh:
        head_chunk = fh.read(8192)
    raw_head = head_chunk[:2]
    if raw_head not in (b'07', b'08', b'PK'):
        raise ValueError('请选择 GPT-SoVITS v5 (v5dev) 的 .pth 权重文件。')
    if raw_head == b'08' and not (GSV5_ROOT / 'GPT_SoVITS/pretrained_models/gsv-v5-pretrained/s2Gv5turbo.pth').is_file():
        raise ValueError('当前环境未安装 v5turbo 底模 s2Gv5turbo.pth，请导入 v5dev 模型。')
    md5_head = hashlib.md5(head_chunk).hexdigest()
    try:
        with torch.serialization.safe_globals([HParams]):
            if raw_head in (b'07', b'08'):
                payload = b'PK' + sovits_file.read_bytes()[2:]
                s = torch.load(BytesIO(payload), map_location='meta', weights_only=True)
            else:
                s = torch.load(sovits_file, map_location='meta', weights_only=True)
            cfg = s.get('config') if isinstance(s, dict) else None
            model_cfg = cfg.get('model') if isinstance(cfg, dict) else getattr(cfg, 'model', None)
            ver = model_cfg.get('version') if isinstance(model_cfg, dict) else getattr(model_cfg, 'version', None)
            is_known_v5_base = (md5_head == 'c4ce1f839a0d271e41963f9fb16ade76')
            if not isinstance(s, dict) or not isinstance(s.get('weight'), dict) or (ver not in ('v5dev', 'v5') and not is_known_v5_base):
                raise ValueError('所选 .pth 并非 GPT-SoVITS v5 模型（请勿混用 v2 或 DDSP 权重）。')
            gpt_file = folder / 'gpt.ckpt'
            if gpt_file.is_file():
                g = torch.load(gpt_file, map_location='meta', weights_only=True)
                if not isinstance(g, dict) or not isinstance(g.get('weight'), dict) or not isinstance(g.get('config'), dict):
                    raise ValueError('所选 .ckpt 并非有效的 GPT-SoVITS 语义模型权重。')
                emb = g['weight'].get('model.ar_text_embedding.word_embeddings.weight')
                data_cfg = g['config'].get('data') if isinstance(g['config'].get('data'), dict) else {}
                if emb is None or emb.shape[0] != 732 or not data_cfg.get('max_sec'):
                    raise ValueError('所选 .ckpt 并非有效的 GPT-SoVITS 语义模型权重。')
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError('模型权重文件已损坏或格式不受支持。') from exc

def _clear_ddsp_modules():
    for mod in list(sys.modules):
        if mod in ('reflow', 'ddsp', 'nsf_hifigan') or mod.startswith(('reflow.', 'ddsp.', 'nsf_hifigan.')):
            sys.modules.pop(mod, None)

def validate_ddsp(folder, data):
    import yaml
    path = folder/'config.yaml'
    cfg = yaml.safe_load(path.read_text(encoding='utf-8-sig'))
    d, m = cfg['data'], cfg['model']
    if 'n_aux_layers' in m or 'n_aux_chans' in m:
        raise ValueError('检测到 DDSP 6.3 模型配置，请切换到「DDSP 6.3」引擎导入。')
    if (m['type']!='RectifiedFlow' or d['encoder']!='contentvec768l12' or
        d['sampling_rate']!=44100 or d['block_size']!=512 or d['encoder_out_channels']!=768
        or cfg['vocoder']['type']!='nsf-hifigan'):
        raise ValueError('需要 DDSP 6.1 的 RectifiedFlow 模型，使用 ContentVec 768 L12、44100 Hz、512 步长及 NSF-HiFiGAN。')
    data['start'] = float(m.get('t_start',0.7))
    if not 0 <= data['start'] <= 1:
        raise ValueError('配置中的 t_start 须在 0 到 1 之间。')
    cfg['vocoder']['ckpt']='pretrain/nsf_hifigan/model'
    d['encoder_ckpt']='pretrain/contentvec/checkpoint_best_legacy_500.pt'
    path.write_text(yaml.safe_dump(cfg,allow_unicode=True),encoding='utf8')
    _clear_ddsp_modules()
    sys.path.insert(0,str(DDSP))
    from reflow.vocoder import load_model_vocoder
    old = Path.cwd()
    try:
        os.chdir(DDSP)
        load_model_vocoder(str(folder/'model.pt'),device='cpu')
    finally:
        os.chdir(old)
        if str(DDSP) in sys.path:
            sys.path.remove(str(DDSP))

def validate_ddsp63(folder, data):
    import yaml
    path = folder/'config.yaml'
    cfg = yaml.safe_load(path.read_text(encoding='utf-8-sig'))
    d, m = cfg['data'], cfg['model']
    if 'n_aux_layers' not in m or 'n_aux_chans' not in m:
        raise ValueError('这是旧版 DDSP 6.1 配置，请切回「DDSP 6.1」引擎导入；DDSP 6.3 须含 n_aux_layers / n_aux_chans。')
    if (m['type']!='RectifiedFlow' or d['encoder'] not in ('contentvec768l12', 'contentvec768l12tta2x', 'hubertsoft', 'cnhubertsoftfish') or
        d['sampling_rate']!=44100 or d['block_size']!=512 or
        cfg['vocoder']['type'] not in ('nsf-hifigan', 'nsf-hifigan-log10')):
        raise ValueError('需要 DDSP 6.3 的 RectifiedFlow 模型（44100 Hz、512 步长、PC-NSF-HiFiGAN）。')
    data['start'] = float(m.get('t_start', 0.0))
    if not 0 <= data['start'] <= 1:
        raise ValueError('配置中的 t_start 须在 0 到 1 之间。')
    cfg['vocoder']['ckpt'] = 'pretrain/nsf_hifigan/model'
    if str(d['encoder']).startswith('contentvec'):
        d['encoder_ckpt'] = 'pretrain/contentvec/pytorch_model.bin'
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding='utf8')
    _clear_ddsp_modules()
    sys.path.insert(0, str(DDSP63))
    from reflow.vocoder import load_model_vocoder
    old = Path.cwd()
    try:
        os.chdir(DDSP63)
        load_model_vocoder(str(folder/'model.pt'), device='cpu')
    finally:
        os.chdir(old)
        if str(DDSP63) in sys.path:
            sys.path.remove(str(DDSP63))

def validate_rvc(folder: Path, data: dict) -> None:
    import torch
    model_path = folder / 'model.pth'
    try:
        s = torch.load(model_path, map_location='meta', weights_only=True)
    except Exception as exc:
        raise ValueError('所选 .pth 并非有效的 RVC 模型权重，或文件已损坏。') from exc
    if (
        not isinstance(s, dict)
        or not isinstance(s.get('weight'), dict)
        or not isinstance(s.get('config'), (list, tuple))
        or len(s['config']) < 10
        or 'enc_p.text_embedding.weight' in s['weight']
        or s.get('version') in ('v5dev', 'v5')
    ):
        raise ValueError('所选 .pth 并非有效的 RVC 模型权重（请勿导入 DDSP 或 GPT-SoVITS 权重）。')
    sr = s.get('sr', '48k')
    if not isinstance(sr, (int, str)) or isinstance(sr, bool):
        sr = '48k'
    ver = s.get('version')
    if ver not in ('v1', 'v2'):
        emb = s['weight'].get('enc_p.emb_phone.weight')
        emb_shape = getattr(emb, 'shape', ()) if emb is not None else ()
        ver = 'v2' if (len(emb_shape) >= 1 and emb_shape[-1] == 768) else 'v1'
    try:
        f0 = int(s.get('f0', 1))
    except (TypeError, ValueError):
        f0 = 1
    data['sr'] = sr
    data['version'] = ver
    data['f0'] = f0
    idx_path = folder / 'added.index'
    if idx_path.is_file():
        import faiss
        try:
            faiss.read_index(str(idx_path))
        except Exception as exc:
            raise ValueError('RVC 特征索引文件 (.index) 已损坏或格式不受支持。') from exc

def validate_seedvc(folder: Path, data: dict) -> None:
    import numpy as np
    import soundfile as sf
    ref = folder / 'reference.wav'
    if not ref.is_file():
        ref = folder / 'reference.flac'
    if not ref.is_file():
        raise ValueError('请选用时长 3 到 30 秒的 WAV 或 FLAC 参考录音。')
    try:
        info = sf.info(ref)
    except Exception as exc:
        raise ValueError('参考录音无效或格式不受支持，请选用 3 到 30 秒的 WAV 或 FLAC 音频。') from exc
    if info.format not in ('WAV', 'WAVEX', 'FLAC') or not (3.0 <= info.duration <= 30.0):
        raise ValueError('请选用时长 3 到 30 秒的 WAV 或 FLAC 参考录音。')
    try:
        audio, _ = sf.read(ref, dtype='float32')
    except Exception as exc:
        raise ValueError('参考录音无效或格式不受支持，请选用 3 到 30 秒的 WAV 或 FLAC 音频。') from exc
    if audio.size == 0 or not np.isfinite(audio).all() or float(np.max(np.abs(audio))) < 1e-4:
        raise ValueError('参考录音为空或静音无效，请更换清晰的参考音频。')

def add(kind, data, paths):
    name = data['name'].strip()
    if not name or len(name)>40 or not name.isprintable():
        raise ValueError('角色名需为 1 到 40 个可显示的字符。')
    if name in catalog(kind):
        raise ValueError('此类模型已有同名角色，请换一个名称。')
    data['name']=name
    if kind == 'rvc' and len(paths) == 1:
        paths = [paths[0], '']
    dest=LIB/kind/uuid.uuid5(uuid.NAMESPACE_OID,name).hex
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        folder=Path(tmp)/'model'
        folder.mkdir()
        for filename, path in zip(FILES[kind],paths,strict=True):
            if kind=='bert':
                if not path: continue
                data[filename]=True
            elif kind=='gsv5' and filename=='gpt.ckpt':
                if not path: continue
                data[filename]=True
            elif kind=='rvc' and filename=='added.index':
                if not path: continue
                data[filename]=True
            src=Path(path)
            if kind == 'seedvc':
                if not src.is_file() or src.suffix.lower() not in ('.wav', '.flac'):
                    raise ValueError('文件不存在或格式错误，请重新选择 .wav 或 .flac 文件。')
                target_name = 'reference' + src.suffix.lower()
                data['reference_file'] = target_name
                shutil.copyfile(src, folder / target_name)
                continue
            if not src.is_file() or src.suffix.lower()!=Path(filename).suffix:
                raise ValueError('文件不存在或格式错误，请重新选择 '+Path(filename).suffix+' 文件。')
            if filename=='config.yaml' and src.stat().st_size>1024*1024:
                raise ValueError('配置文件过大，请检查文件。')
            shutil.copyfile(src,folder/filename)
        if kind=='bert':
            if not any(paths): raise ValueError('请至少选择一个文件。')
            if paths[0]: validate_audio(folder)
            if paths[1]:
                import torch
                state=torch.load(folder/'checkpoint.pt',map_location='meta',weights_only=True,mmap=True)
                if not {'generator','audio_config','model_config'} <= state.keys():
                    raise ValueError('请使用 BertVITS2pp 的 .pt 模型，不能使用 DDSP 权重。')
        elif kind=='gsv5':
            validate_gsv5(folder, data)
        elif kind=='vc63':
            validate_ddsp63(folder, data)
        elif kind=='rvc':
            validate_rvc(folder, data)
        elif kind=='seedvc':
            validate_seedvc(folder, data)
        else:
            (validate_tts if kind=='tts' else validate_ddsp)(folder,data)
        (folder/'role.json').write_text(json.dumps(data,ensure_ascii=False),encoding='utf8')
        folder.rename(dest)

if __name__=='__main__':
    try:
        add(**json.load(sys.stdin))
    except Exception as exc:
        import traceback
        traceback.print_exc()
        msg = str(exc) if isinstance(exc,(ValueError,OSError)) else '模型或配置与当前版本不匹配，请检查配套文件。'
        print('导入失败：'+msg[:220])
        sys.exit(1)

