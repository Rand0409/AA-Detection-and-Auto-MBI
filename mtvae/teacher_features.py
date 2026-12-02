"""Our 34-dimensional physiological teacher targets for prepared waveform windows.

Input [N,3840,3]: PPG/BVP, EDA, ACC magnitude. No labels or participant metadata.
This module does not read raw DAAD recordings or construct signal windows.
Feature-internal EDA decomposition and BVP peak/tachogram operations are part
of descriptor computation. It is not the author RF-62 MATLAB extractor.
"""
import argparse,json
from pathlib import Path
import numpy as np
from scipy import signal as sp_signal
from scipy.interpolate import CubicSpline
from common import file_hash,signature,save_json,read_json
FS=64.0
T=3840
N_FEATURES=34
GROUPS={'acc': {'start': 0, 'end': 10, 'names': ['acc_mean', 'acc_min', 'acc_std', 'acc_iqr', 'acc_spec_ent', 'acc_dc_power', 'acc_tkeo_mean', 'acc_tkeo_std', 'acc_tkeo_max', 'acc_tkeo_min']}, 'bvp': {'start': 10, 'end': 27, 'names': ['bvp_mean', 'bvp_max', 'bvp_min', 'bvp_std', 'bvp_iqr', 'bvp_total_avg_power', 'bvp_spec_ent', 'bvp_energy', 'bvp_dc_power', 'bvp_hrv_sdnn', 'bvp_mean_ibi', 'bvp_psd_01_02hz', 'bvp_lf_hf_ratio', 'bvp_tlf', 'bvp_tmf', 'bvp_thf', 'bvp_tmf_ratio']}, 'eda': {'start': 27, 'end': 34, 'names': ['eda_tonic_deriv_max', 'eda_tonic_mode', 'eda_phasic_n_peaks', 'eda_phasic_area', 'eda_std', 'eda_spec_ent', 'eda_signal_ent']}}
ALL_NAMES=[n for group in GROUPS.values() for n in group["names"]]
_FREQS   = np.fft.rfftfreq(T, 1.0 / FS)
_HF_MASK = (_FREQS >= 0.15) & (_FREQS <= 0.40)   # paper HF band
_LF_MASK = (_FREQS >= 0.00) & (_FREQS <= 0.08)   # paper LF band (0-0.08)
_BVP_PSD_01_02_MASK = (_FREQS >= 0.10) & (_FREQS <= 0.20)

# EDA Butterworth (low-pass at 0.05 Hz separates tonic from phasic)
_EDA_B, _EDA_A = sp_signal.butter(2, 0.05 / (FS / 2), 'low')

# Tachogram: interpolate RR to this uniform rate, then FFT
TACH_FS = 4.0    # Hz
TACH_NSAMP = 256   # for FFT; must cover >= ~64 seconds of RR
TACH_FREQS = np.fft.rfftfreq(TACH_NSAMP, 1.0 / TACH_FS)
TACH_TLF_MASK = (TACH_FREQS >= 0.01) & (TACH_FREQS <= 0.08)
TACH_TMF_MASK = (TACH_FREQS >= 0.08) & (TACH_FREQS <= 0.15)
TACH_THF_MASK = (TACH_FREQS >= 0.15) & (TACH_FREQS <= 0.40)

# Used for EDA signal entropy (Shannon on a histogram)
_ENT_BINS = 16

# BVP energy normalization constant (sum of per-sample squared / T)
_T_FLOAT = float(T)




def _bvp_features(bvp, psd):
    """
    bvp: (T,) float32 BVP signal
    psd: (F,) float32 power spectral density at _FREQS
    Returns 17 BVP features (see GROUPS['bvp']).
    """
    # ── Peak detection for IBI / HRV / tachogram ─────────────────────────
    try:
        prom = max(float(bvp.std()) * 0.3, 1e-3)
        peaks, _ = sp_signal.find_peaks(bvp, distance=int(0.4 * FS), prominence=prom)
    except Exception:
        peaks = np.array([])

    # Time-domain stats (always computable)
    mean = float(bvp.mean())
    mx   = float(bvp.max())
    mn   = float(bvp.min())
    std  = float(bvp.std())
    iqr  = float(np.percentile(bvp, 75) - np.percentile(bvp, 25))

    # Power & spectral
    psd_sum = float(psd.sum())
    total_avg_power = psd_sum / _T_FLOAT
    pn = psd / (psd_sum + 1e-8)
    spec_ent = float(-(pn * np.log2(pn + 1e-8)).sum())
    energy = float((bvp ** 2).sum())
    dc_power = float(psd[0])
    psd_01_02 = float(psd[_BVP_PSD_01_02_MASK].sum())
    lf_power = float(psd[_LF_MASK].sum())
    hf_power = float(psd[_HF_MASK].sum())
    lf_hf = lf_power / (hf_power + 1e-8)

    # HRV / IBI / tachogram (depend on peaks)
    if len(peaks) < 4:
        hrv_sdnn = 0.0
        mean_ibi = 0.0
        tlf = tmf = thf = 0.0
        tmf_ratio = 0.0
    else:
        rr_sec = np.diff(peaks).astype(np.float64) / FS   # (P-1,) seconds
        beat_times = peaks[1:].astype(np.float64) / FS     # time of each RR endpoint
        hrv_sdnn = float(rr_sec.std())
        mean_ibi = float(rr_sec.mean())

        # Cubic-spline interpolation to uniform 4 Hz grid, then FFT
        if len(rr_sec) >= 4 and beat_times[-1] > beat_times[0]:
            try:
                cs = CubicSpline(beat_times, rr_sec)
                t_uni = beat_times[0] + np.arange(TACH_NSAMP) / TACH_FS
                t_uni = np.clip(t_uni, beat_times[0], beat_times[-1])
                rr_uni = cs(t_uni)
                rr_uni = rr_uni - rr_uni.mean()
                # Window to reduce spectral leakage
                rr_uni = rr_uni * np.hanning(TACH_NSAMP)
                tach_psd = np.abs(np.fft.rfft(rr_uni)) ** 2
                tlf = float(tach_psd[TACH_TLF_MASK].sum())
                tmf = float(tach_psd[TACH_TMF_MASK].sum())
                thf = float(tach_psd[TACH_THF_MASK].sum())
                tmf_ratio = tmf / (thf + tlf + 1e-8)
            except Exception:
                tlf = tmf = thf = 0.0
                tmf_ratio = 0.0
        else:
            tlf = tmf = thf = 0.0
            tmf_ratio = 0.0

    return np.array([
        mean, mx, mn, std, iqr,
        total_avg_power, spec_ent, energy, dc_power,
        hrv_sdnn, mean_ibi,
        psd_01_02, lf_hf,
        tlf, tmf, thf, tmf_ratio,
    ], dtype=np.float32)


def _bvp_chunk(args):
    """args = (bvp_chunk, psd_chunk); returns (M, 17)."""
    bvp_chunk, psd_chunk = args
    return np.stack([_bvp_features(bvp_chunk[i], psd_chunk[i])
                     for i in range(len(bvp_chunk))], axis=0)


def _eda_signal_entropy_chunk(eda_chunk):
    """Shannon entropy of histogram of the raw EDA signal, per window."""
    N = eda_chunk.shape[0]
    out = np.empty(N, dtype=np.float32)
    for i in range(N):
        x = eda_chunk[i].astype(np.float64)
        if np.ptp(x) <= 32 * np.spacing(max(1.0, float(np.abs(x).max()))):
            out[i] = 0.0
            continue
        h, _ = np.histogram(x, bins=_ENT_BINS, density=False)
        p = h / (h.sum() + 1e-8)
        p = p[p > 0]
        out[i] = float(-(p * np.log2(p)).sum()) if len(p) else 0.0
    return out


def _eda_mode_chunk(eda_chunk):
    """Quantized mode of the EDA signal (most-frequent value after rounding)."""
    N = eda_chunk.shape[0]
    out = np.empty(N, dtype=np.float32)
    for i in range(N):
        x = eda_chunk[i].astype(np.float64)
        if np.ptp(x) <= 32 * np.spacing(max(1.0, float(np.abs(x).max()))):
            out[i] = float(x.mean())
            continue
        h, edges = np.histogram(x, bins=_ENT_BINS)
        idx = int(np.argmax(h))
        out[i] = float(0.5 * (edges[idx] + edges[idx + 1]))
    return out


def _compute_chunk_features(chunk, pool=None):
    """chunk: (N, T, 3) float32 -> (N,34) float32"""
    N = chunk.shape[0]
    psd = np.abs(np.fft.rfft(chunk, axis=1)) ** 2  # (N,F,3)

    def spec_ent(p):
        pn = p / (p.sum(axis=1, keepdims=True) + 1e-8)
        return -(pn * np.log2(pn + 1e-8)).sum(axis=1)

    out = np.empty((N, N_FEATURES), dtype=np.float32)

    # ── ACC (channel 0) — 10 features ────────────────────────────────────
    acc = chunk[:, :, 0]
    out[:, 0] = acc.mean(axis=1)
    out[:, 1] = acc.min(axis=1)
    out[:, 2] = acc.std(axis=1)
    out[:, 3] = np.percentile(acc, 75, axis=1) - np.percentile(acc, 25, axis=1)
    out[:, 4] = spec_ent(psd[:, :, 0])
    out[:, 5] = psd[:, 0, 0]                                  # DC bin power
    tkeo = acc[:, 1:-1] ** 2 - acc[:, :-2] * acc[:, 2:]
    out[:, 6] = tkeo.mean(axis=1)
    out[:, 7] = tkeo.std(axis=1)
    out[:, 8] = tkeo.max(axis=1)
    out[:, 9] = tkeo.min(axis=1)

    # ── BVP (channel 1) — 17 features, with per-window peak detection ────
    bvp = chunk[:, :, 1]
    bvp_psd = psd[:, :, 1]
    if pool is not None and N >= 200:
        sub_size = max(50, N // 8)
        args = [(bvp[i:i+sub_size], bvp_psd[i:i+sub_size])
                for i in range(0, N, sub_size)]
        results = pool.map(_bvp_chunk, args)
        out[:, 10:27] = np.concatenate(results, axis=0)
    else:
        out[:, 10:27] = _bvp_chunk((bvp, bvp_psd))

    # ── EDA (channel 2) — 7 features ─────────────────────────────────────
    eda = chunk[:, :, 2]
    tonic = sp_signal.filtfilt(_EDA_B, _EDA_A, eda, axis=1)
    phasic = eda - tonic

    # tonic: max of signal derivative (of the tonic)
    tonic_diff = np.diff(tonic, axis=1)
    out[:, 27] = tonic_diff.max(axis=1)
    # tonic: mode (quantized)
    out[:, 28] = _eda_mode_chunk(tonic)
    # phasic: number of peaks above 0.5σ
    pg = np.diff(phasic, axis=1)
    sign_change = (pg[:, :-1] > 0) & (pg[:, 1:] <= 0)
    threshold = 0.5 * phasic.std(axis=1, keepdims=True)
    above = phasic[:, 1:-1] > threshold
    out[:, 29] = (sign_change & above).sum(axis=1).astype(np.float32)
    # phasic: area under curve (positive part)
    out[:, 30] = np.maximum(phasic, 0).sum(axis=1)
    # whole-signal: std, spectral entropy, signal entropy
    out[:, 31] = eda.std(axis=1)
    out[:, 32] = spec_ent(psd[:, :, 2])
    out[:, 33] = _eda_signal_entropy_chunk(eda)

    return out

def descriptors(windows):
    """Return raw34 and validity mask. Input columns: PPG, EDA, ACC magnitude."""
    x=np.asarray(windows,dtype='float32')
    if x.ndim!=3 or x.shape[1:]!=(3840,3) or not np.isfinite(x).all(): raise ValueError('Expected finite prepared [N,3840,3] windows')
    if not len(x): return np.empty((0,34),dtype='float32'),np.empty((0,34),dtype=bool)
    features=_compute_chunk_features(np.ascontiguousarray(x[:,:,[2,0,1]])); valid=np.isfinite(features)
    for j,bvp in enumerate(x[:,:,0]):
        peaks,_=sp_signal.find_peaks(bvp,distance=25,prominence=max(float(bvp.std())*.3,1e-3))
        if len(peaks)<4: valid[j,19:21]=False
        if len(peaks)<5: valid[j,23:27]=False
    return features,valid

def teacher_features(windows):
    """Finite regression targets; undefined/nonfinite numeric outputs use zero."""
    features,_=descriptors(windows)
    return np.nan_to_num(features,nan=0.,posinf=0.,neginf=0.)

def prepare_file(signals,output,chunk_size=128,resume=False):
    signals=Path(signals); output=Path(output); output.mkdir(parents=True,exist_ok=True)
    x=np.load(signals,mmap_mode='r',allow_pickle=False)
    if x.ndim!=3 or x.shape[1:]!=(3840,3) or x.dtype!=np.float32: raise ValueError('Signals must be float32 [N,3840,3]')
    meta=dict(input_hash=file_hash(signals),extractor_hash=file_hash(__file__),shape=list(x.shape)); token=signature(meta); cursor=output/'teacher_features_cursor.json'
    names=['teacher34.npy','distill34.npy','distill34_valid.npy']; start=0
    if cursor.exists():
        if not resume: raise RuntimeError('Extraction output exists; pass --resume')
        saved=read_json(cursor)
        if saved['signature']!=token: raise RuntimeError('Extraction source or configuration changed')
        start=saved['next_id']; arrays=[np.load(output/n,mmap_mode='r+',allow_pickle=False) for n in names]
    else:
        if any((output/n).exists() for n in names): raise RuntimeError('Refusing to overwrite existing feature arrays')
        arrays=[np.lib.format.open_memmap(output/n,mode='w+',dtype=d,shape=(len(x),34)) for n,d in zip(names,['float32','float32','bool'])]
        save_json(cursor,dict(signature=token,next_id=0))
    for lo in range(start,len(x),chunk_size):
        hi=min(lo+chunk_size,len(x)); raw,valid=descriptors(x[lo:hi]); arrays[0][lo:hi]=np.nan_to_num(raw,nan=0.,posinf=0.,neginf=0.); arrays[1][lo:hi]=raw; arrays[2][lo:hi]=valid
        for a in arrays:a.flush()
        save_json(cursor,dict(signature=token,next_id=hi)); print('TEACHER_FEATURES',hi,'/',len(x),flush=True)
    save_json(output/'teacher_features_schema.json',dict(names=ALL_NAMES,groups=GROUPS,input_columns=['PPG_BVP','EDA','ACC_magnitude'],sample_rate=64,window_samples=3840,targets='finite numeric values; undefined HRV/tachogram targets retain zero fallback',validity='finite raw outputs;HRV/IBI require4peaks,tachogram requires5peaks',normalization='no feature standardization here; trainer fits it on training rows only'))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--signals',required=True,type=Path);parser.add_argument('--output',required=True,type=Path);parser.add_argument('--chunk-size',default=128,type=int);parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    if args.chunk_size<1:parser.error('chunk-size must be positive')
    prepare_file(args.signals,args.output,args.chunk_size,args.resume)
if __name__=='__main__':main()
