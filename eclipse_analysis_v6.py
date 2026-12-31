"""ECLIPSE research rPPG analysis. Usage: python eclipse_analysis_v6.py advanced_data.npz
Requires numpy scipy. Input: timestamps (seconds), forehead, left_cheek,
right_cheek (N x 3 RGB). Optional motion, exposure (percent) arrays.
Thresholds are provisional engineering heuristics, not clinical validation.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfiltfilt, periodogram, detrend, find_peaks

REGIONS = ("forehead", "left_cheek", "right_cheek")
LOW, HIGH = 0.7, 3.5


def pulse_signal(rgb, fs, method):
    """Overlap-add short locally normalized POS or CHROM projections."""
    size = int(round((1.6 if method == "POS" else 3.2) * fs))
    if len(rgb) < size:
        raise ValueError("Window too short")
    step = max(1, size // 2)
    taper = np.hanning(size + 2)[1:-1]
    out, weights = np.zeros(len(rgb)), np.zeros(len(rgb))
    starts = sorted(set(range(0, len(rgb)-size+1, step)) | {len(rgb)-size})
    sos = butter(3, [LOW, HIGH], fs=fs, btype="bandpass", output="sos")
    for start in starts:
        segment = rgb[start:start+size]
        means = segment.mean(axis=0)
        if np.any(means <= 1e-6):
            continue
        r, g, b = (segment / means - 1).T
        if method == "POS":
            a, c = g-b, g+b-2*r
            h = a + np.std(a)/max(np.std(c), 1e-8)*c
        else:
            a, c = 3*r-2*g, 1.5*r+g-1.5*b
            a, c = sosfiltfilt(sos, a), sosfiltfilt(sos, c)
            h = a - np.std(a)/max(np.std(c), 1e-8)*c
        h -= h.mean()
        out[start:start+size] += h*taper
        weights[start:start+size] += taper
    out /= np.maximum(weights, 1e-8)
    return sosfiltfilt(sos, detrend(out))


def spectrum(pulse, fs):
    if np.std(pulse) < 1e-9:
        raise ValueError("Flat pulse")
    # Zero padding interpolates the spectrum; resolution still depends on duration.
    nfft = max(4096, len(pulse))
    f, p = periodogram(pulse, fs=fs, window="hann", nfft=nfft, detrend="linear")
    keep = (f >= LOW) & (f <= HIGH)
    f, p = f[keep], p[keep]
    if not np.isfinite(p).all() or p.sum() <= 0:
        raise ValueError("Invalid spectrum")
    p = p / p.sum()
    i = int(np.argmax(p))
    concentration = float(p[np.abs(f-f[i]) <= 0.15].sum())
    peaks, _ = find_peaks(p)
    rivals = [p[j] for j in peaks if abs(f[j]-f[i]) > 0.25]
    dominance = float(p[i] / max(max(rivals, default=0), 1e-15))
    return f, p, float(f[i]*60), concentration, dominance


def analyze(data):
    t = np.asarray(data["timestamps"], float)
    if t.ndim != 1 or len(t)<2 or not np.isfinite(t).all() or np.any(np.diff(t)<=0):
        raise ValueError("Timestamps must be finite and strictly increasing")
    t = t - t[0]
    if t[-1] < 30 or np.max(np.diff(t)) > 0.5:
        raise ValueError("Need at least 30 seconds with no gaps over 0.5 seconds")
    fs = min(60., 1 / np.median(np.diff(t)))
    if fs < 8:
        raise ValueError("Sampling rate below 8 Hz")
    grid = np.arange(0, t[-1], 1/fs)
    regions = {}
    for name in REGIONS:
        rgb = np.asarray(data[name], float)
        if rgb.shape != (len(t), 3):
            raise ValueError(f"Invalid shape for {name}")
        valid = np.isfinite(rgb).all(axis=1) & (rgb > 0).all(axis=1)
        regions[name] = (rgb, valid)
    diagnostics = {}
    for name in ("motion", "exposure"):
        if name in data:
            x = np.asarray(data[name], float)
            if x.shape != t.shape:
                raise ValueError(f"Invalid shape for {name}")
            diagnostics[name] = x
    windows, details = [], []
    for start in np.arange(0, grid[-1]-15+1/fs, 5):
        end = start+15
        raw = (t >= start) & (t < end)
        times = grid[(grid >= start) & (grid < end)]
        reason = None
        for name, limit in (("motion", 0.10), ("exposure", 5.0)):
            if name in diagnostics:
                vals = diagnostics[name][raw]
                finite = vals[np.isfinite(vals)]
                if len(finite) < 0.8*len(vals) or len(finite)==0:
                    reason = f"Missing {name} diagnostics"
                elif (np.percentile(finite, 90) if name=="motion" else np.mean(finite)) > limit:
                    reason = f"High {name}"
        candidates = {}
        if reason is None:
            for name, (rgb, valid) in regions.items():
                mask = raw & valid
                vt = t[mask]
                if len(vt)<0.85*raw.sum() or len(vt)<2:
                    continue
                if vt[0]-start > 0.25 or end-vt[-1] > 0.25 or np.max(np.diff(vt)) > 0.25:
                    continue
                uniform = np.column_stack([np.interp(times, vt, rgb[mask, k]) for k in range(3)])
                spectra = []
                for method in ("POS", "CHROM"):
                    try:
                        f,p,bpm,q,dom = spectrum(pulse_signal(uniform,fs,method),fs)
                        details.append(dict(start=float(start),region=name,method=method,bpm=bpm,
                                            concentration=q,dominance=dom))
                        spectra.append((f,p,bpm,q,dom))
                    except ValueError:
                        pass
                # Methods share the same RGB data. Count the region once.
                if len(spectra)==2 and abs(spectra[0][2]-spectra[1][2]) <= 5:
                    if all(s[3]>=0.30 and s[4]>=1.15 for s in spectra):
                        candidates[name] = float(np.mean([s[2] for s in spectra]))
        groups = [[(name,bpm) for name,bpm in candidates.items() if abs(bpm-centre)<=5]
                  for centre in candidates.values()]
        group = max(groups, key=len, default=[])
        if len(group)>=2 and max(v for _,v in group)-min(v for _,v in group)<=8:
            bpm = float(np.median([v for _,v in group]))
            windows.append(dict(start=float(start),bpm=bpm,regions=len(group),reason="accepted"))
        else:
            windows.append(dict(start=float(start),bpm=None,regions=len(group),
                                reason=reason or "Insufficient regional agreement or spectral quality"))
    accepted = [w["bpm"] for w in windows if w["bpm"] is not None]
    coverage = len(accepted)/max(len(windows),1)
    spread = float(np.percentile(accepted,90)-np.percentile(accepted,10)) if accepted else None
    ok = len(accepted)>=3 and coverage>=0.60 and spread<=10
    return dict(estimated_bpm=float(np.median(accepted)) if ok else None,
                status="research estimate" if ok else "unreliable signal",
                coverage=coverage, spread_bpm=spread, sampling_hz=float(fs),
                diagnostics_present=list(diagnostics), windows=windows, details=details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    with np.load(args.input, allow_pickle=False) as data:
        result = analyze(data)
    out = args.output or args.input.parent / "eclipse_v6_results"
    out.mkdir(parents=True, exist_ok=True)
    (out/"results.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    for key in ("windows","details"):
        rows = result[key]
        if rows:
            with (out/(key+".csv")).open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    if result["estimated_bpm"] is None:
        print("UNRELIABLE SIGNAL")
    else:
        print(f"Estimated Heart Rate: {result['estimated_bpm']:.1f} BPM")
    print(f"Window coverage: {result['coverage']:.0%}. Research use only.")
    print(f"Results saved to {out}")


if __name__ == "__main__":
    main()
