import os, sys, subprocess, tempfile, re, json, math, shutil
from pathlib import Path
import numpy as np
import soundfile as sf

from roles import BERT, LANGS, ROOT, DDSP, DDSP63, GPT, catalog, DEFAULT

def pick(kind):
    options = catalog(kind)
    name = os.environ.get('STUDIO_'+kind.upper(), DEFAULT[kind])
    if name not in options:
        return {}
    return options[name]

use_bert = bool(os.environ.get('STUDIO_BERT'))
if os.environ.get('STUDIO_RVC'):
    vc_kind = 'rvc'
elif os.environ.get('STUDIO_SEEDVC'):
    vc_kind = 'seedvc'
elif os.environ.get('STUDIO_VC63'):
    vc_kind = 'vc63'
else:
    vc_kind = 'vc'
ddsp_dir = DDSP63 if vc_kind == 'vc63' else DDSP
voice = pick('bert' if use_bert else 'tts')
ddsp_role = pick(vc_kind)
REF = voice.get('reference')
MODEL = ddsp_role.get('model')
os.environ.update(PYTHONPATH=str(ROOT),VOICE_DDSP=str(MODEL),VOICE_START=str(ddsp_role.get("start", 0.0 if vc_kind=='vc63' else 0.7)), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                  TORCH_HOME=str(ROOT/'torch'), HF_HOME=str(ROOT/'hf'), PYTHONUTF8='1')
def tts(text, language, target):
    if use_bert:
        if not text.strip() or len(text)>20000 or language not in LANGS:
            raise ValueError('请检查文本与语言（最多 20000 字）。')
        env=dict(os.environ,PYTHONNOUSERSITE='1',PYTHONPATH='',PYTHONHOME='')
        subprocess.run([str(BERT/'runtime/python/python.exe'),'-X','utf8',str(ROOT/'bert_voice.py'),
                        str(target),LANGS[language],str(voice['checkpoint']),str(voice.get('reference',''))],
                       cwd=BERT,env=env,input=text.encode('utf8'),check=True,creationflags=subprocess.CREATE_NO_WINDOW)
        return
    if not text.strip() or len(text)>600 or language not in ('中文','日文'):
        raise ValueError('请输入 1 到 600 字的中文或日文。')
    if language=='中文' and re.search('[A-Za-z]',text):
        raise ValueError('中文模式请将英文字母写成中文读音。')
    os.environ.update(version='v2',language='zh_CN',gpt_path=str(voice['gpt']),
                      sovits_path=str(voice['sovits']))
    os.chdir(GPT)
    sys.path[:0]=[str(GPT),str(GPT/'GPT_SoVITS')]
    from studio_tts import get_tts_wav
    prompt=voice['prompt']
    sr,audio=next(get_tts_wav(str(REF),prompt,voice['language'],text,language,how_to_cut='按标点符号切',inp_refs=[]))
    sf.write(target,audio,sr)

def separate(mix):
    from scipy.signal import stft, istft
    import onnxruntime as ort
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=4
    model=ort.InferenceSession(str(ROOT/'downloads/mdx.onnx'),opts,providers=['CPUExecutionProvider'])
    # MDX Inst HQ 3 uses 256 frames, stereo real/imaginary pairs and instrumental gain 1.022.
    n=6144
    hop=1024
    size=hop*255
    edge=hop*16
    step=size-2*edge
    win=np.hanning(n+1)[:-1].astype('float32')
    padded=np.pad(mix.T,((0,0),(edge,size)))
    backing=np.empty_like(mix)
    for pos in range(0,len(mix),step):
        print('分离伴奏',int(pos*100/len(mix)),'%',flush=True)
        chunk=padded[:,pos:pos+size]
        z=stft(chunk,window=win,nperseg=n,noverlap=n-hop,padded=False)[2]*win.sum()
        x=np.stack([z.real,z.imag],axis=1).reshape(1,4,3073,256)[:,:,:3072,:]
        x[:,:,:3,:]=0
        y=model.run(None,{model.get_inputs()[0].name:x})[0][0]
        z[:,:-1]=(y[::2]+1j*y[1::2])/win.sum()
        z[:,-1]=0
        audio=istft(z,window=win,nperseg=n,noverlap=n-hop)[1]
        count=min(step,len(mix)-pos)
        backing[pos:pos+count]=audio[:,edge:edge+count].T*1.022
    return backing

def _resample_1d(audio, src_sr, dst_sr, target_len=None):
    from scipy.signal import resample_poly
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if src_sr != dst_sr and arr.size > 0:
        g = math.gcd(int(src_sr), int(dst_sr))
        arr = resample_poly(arr, int(dst_sr) // g, int(src_sr) // g, padtype='line').astype(np.float32, copy=False)
    if target_len is not None:
        if len(arr) > target_len:
            arr = arr[:target_len]
        elif len(arr) < target_len:
            arr = np.pad(arr, (0, target_len - len(arr)), mode='constant')
    return arr

def _convert_chunked_backend(backend, dry_mono, sr, params, step_s=4.0, context_s=1.0, xfade_s=0.04):
    eng_sr = int(backend.sample_rate)
    eng_in = _resample_1d(dry_mono, sr, eng_sr)
    total = len(eng_in)
    if total == 0:
        return np.zeros(len(dry_mono), dtype=np.float32)

    step = max(1, int(round(step_s * eng_sr)))
    ctx = max(0, int(round(context_s * eng_sr)))
    xfade = max(1, min(step // 2, int(round(xfade_s * eng_sr))))

    if total <= step + xfade:
        converted = backend.convert_chunk(eng_in, eng_sr, params, total)
        return _resample_1d(converted, eng_sr, sr, target_len=len(dry_mono))

    out = np.zeros(total, dtype=np.float32)
    t = np.linspace(0.0, math.pi / 2.0, xfade, dtype=np.float32)
    fade_in = (np.sin(t) ** 2).astype(np.float32)
    fade_out = (1.0 - fade_in).astype(np.float32)

    pos = 0
    while pos < total:
        end = min(total, pos + step)
        chunk_len = end - pos
        need_xfade = pos > 0
        req_len = chunk_len + (xfade if need_xfade else 0)
        win_start = max(0, pos - ctx - (xfade if need_xfade else 0))
        seg = eng_in[win_start:end]
        conv = backend.convert_chunk(seg, eng_sr, params, req_len)
        if need_xfade:
            ov = min(xfade, pos, len(conv))
            out[pos - ov:pos] = out[pos - ov:pos] * fade_out[:ov] + conv[:ov] * fade_in[:ov]
            body = conv[ov:ov + chunk_len]
        else:
            body = conv[:chunk_len]
        out[pos:pos + len(body)] = body
        pos = end

    return _resample_1d(out, eng_sr, sr, target_len=len(dry_mono))

def _load_vc_params(pitch):
    from vc_engine.base import VCParams
    raw = {}
    env_json = os.environ.get('STUDIO_VC_PARAMS')
    if env_json:
        try:
            parsed = json.loads(env_json)
            if isinstance(parsed, dict):
                raw.update(parsed)
        except ValueError:
            pass
    raw['pitch'] = float(pitch)
    return VCParams.from_dict(raw)

def convert(source, mode, pitch, target):
    if vc_kind == 'seedvc' and mode == 'song':
        raise ValueError('Seed-VC 22 kHz 仅用于纯人声说话转换，歌曲翻唱请用 DDSP 6.3/6.1 或 RVC v2。')
    if not Path(source).is_file() or not -24<=pitch<=24:
        raise ValueError('请检查输入文件和移调。')
    with tempfile.TemporaryDirectory(dir=ROOT/'test') as temp:
        temp=Path(temp)
        src=temp/'source.wav'
        out=temp/'voice.wav'
        subprocess.run(['ffmpeg','-v','error','-nostdin','-i',source,'-vn','-ac','2','-ar','44100','-t','601',str(src)],check=True)
        mix,sr=sf.read(src,dtype='float32')
        if not sr<=len(mix)<=600*sr:
            raise ValueError('请选择 1 秒到 10 分钟的音频。')
        music=separate(mix) if mode=='song' else None
        voice=mix if music is None else mix-music
        dry_mono=voice.mean(axis=1)
        print('正在转换音色',flush=True)
        if vc_kind == 'rvc':
            from vc_engine.rvc_backend import RVCBackend
            params = _load_vc_params(pitch)
            backend = RVCBackend()
            try:
                backend.load(ddsp_role, device='cuda')
                vc = _convert_chunked_backend(backend, dry_mono, sr, params, step_s=4.0, context_s=1.0, xfade_s=0.04)
            finally:
                backend.unload()
            rate = sr
        elif vc_kind == 'seedvc':
            from vc_engine.seedvc_backend import SeedVCBackend
            params = _load_vc_params(pitch)
            backend = SeedVCBackend()
            try:
                backend.load(ddsp_role, device='cuda')
                vc = _convert_chunked_backend(backend, dry_mono, sr, params, step_s=4.0, context_s=0.5, xfade_s=0.04)
            finally:
                backend.unload()
            rate = sr
        else:
            sf.write(temp/'dry.wav',dry_mono,sr,subtype='FLOAT')
            steps = '50' if vc_kind == 'vc63' else '20'
            subprocess.run([sys.executable,'main_reflow.py','-i',str(temp/'dry.wav'),'-o',str(out),
                            '-m',str(MODEL),'-pe','fcpe','-ts',str(ddsp_role['start']),'-step',steps,'-method','euler','-k',str(pitch)],cwd=ddsp_dir,check=True)
            vc,rate=sf.read(out,dtype='float32')
        if rate!=sr or not vc.size or not np.isfinite(vc).all() or np.max(np.abs(vc))<1e-5:
            raise ValueError('未检出可转换的人声。')
        vc=np.pad(vc[:len(mix)],(0,max(0,len(mix)-len(vc))))
        if music is not None:
            gain=np.clip(np.linalg.norm(dry_mono)/(np.linalg.norm(vc)+1e-8),.25,3)
            vc=music+vc[:,None]*gain
        sf.write(target,vc/max(1,np.max(np.abs(vc))/.97),sr)

if __name__=='__main__':
    mode=sys.argv[1]
    role=voice if mode=='tts' else ddsp_role
    if not role or any(isinstance(p,Path) and not p.is_file() for p in role.values()):
        raise FileNotFoundError('角色模型文件不完整，请重新选择或导入角色。')
    print('加载模型',role.get('checkpoint',role.get('gpt',MODEL or role.get('reference'))))
    if mode=='live':
        subprocess.run([sys.executable,'gui_reflow.py'],cwd=ddsp_dir,check=True)
    else:
        dest=Path(sys.argv[2]).resolve()
        if dest.exists(): raise FileExistsError(dest)
        with tempfile.TemporaryDirectory(dir=ROOT/'test') as tmp:
            path=Path(tmp)/'result.wav'
            if mode=='tts':
                tts(sys.stdin.read().strip(),sys.argv[3],path)
            elif mode in ('song','voice'):
                convert(sys.argv[3],mode,int(sys.argv[4]),path)
            else: raise ValueError(mode)
            data,rate=sf.read(path)
            if not data.size or not np.isfinite(data).all() or np.max(np.abs(data))<0.0001:
                raise ValueError('输出为空或无效。')
            shutil.move(str(path), str(dest))
        print('已完成',dest)
