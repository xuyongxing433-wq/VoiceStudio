"""B preset for the studio's mono BertVITS2pp WAV output."""
import tempfile
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy import signal
from scipy.ndimage import uniform_filter1d


def enhance(path):
    x, rate = sf.read(path)
    if rate != 44100 or x.ndim != 1 or x.size < 32 or not np.isfinite(x).all():
        raise ValueError('需要有效的 44.1 kHz 单声道 WAV。')

    def filt(samples, freq, kind='bandpass'):
        sos = signal.butter(2, freq, kind, fs=rate, output='sos')
        return signal.sosfiltfilt(sos, samples)

    def rms(samples):
        return np.sqrt(np.maximum(0, uniform_filter1d(samples * samples, 882)))

    y = filt(filt(x, 135, 'highpass'), 15100, 'lowpass')
    y -= .15 * filt(y, [650, 1650])
    y += .18 * filt(y, [3000, 5400])
    hi = filt(y, 6200, 'highpass')
    gain = uniform_filter1d(np.clip((rms(hi) / (rms(y) + .001) - .32) * .65, 0, .28), 500)
    y -= hi * gain
    if not np.isfinite(y).all() or y.std() < 1e-6:
        raise ValueError('处理后音频无效。')
    # Match the B preview's level, limiting gain on quiet passages.
    y *= min(.89 / np.max(abs(y)), .17653943 / y.std(), 2.0)
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        out = Path(folder) / 'out.wav'
        sf.write(out, y, rate, subtype='PCM_24')
        out.replace(path)

