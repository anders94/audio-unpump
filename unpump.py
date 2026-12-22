#!/usr/bin/env python3
"""
unpump.py - restore high frequencies that get "ducked" every time the bass/kick hits.

Loud modern masters (and EDM sidechain compression) turn the whole mix down on each
kick or bass note. The treble is still in the file, just at a lower gain. This script:

  1. Splits the audio into a low band (used for detection) and a high band (to restore).
  2. Measures how much the high band drops, on average, as a function of bass level.
     Natural treble fluctuations that happen regardless of bass are subtracted out.
  3. Learns the timing of the pumping (release time and lag) by finding the bass
     envelope that best predicts those drops.
  4. Applies the inverse of that drop to the high band only, scaled by --strength.

The band split is phase-exact (high = original - zero-phase lowpass), so nothing is
smeared or phase-shifted, and with --strength 0 the output equals the input.

Boosting the highs can raise peaks; if the result would peak above the original (or
-1 dBFS, whichever is higher) the whole file is turned down slightly to compensate.

Usage:
  python3 unpump.py song.flac                      # writes song_unpumped.wav
  python3 unpump.py song.mp3 -s 0.6 --plot dbg.png
  python3 unpump.py song.wav --analyze-only --plot dbg.png
  python3 unpump.py song.wav --ab 1:18             # listen: original, then unpumped

Requires: numpy, scipy, soundfile (pip install numpy scipy soundfile).
Optional: matplotlib for --plot, ffmpeg on PATH for m4a/aac/other formats.
"""

import argparse
import io
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import soundfile as sf
from scipy.ndimage import maximum_filter1d, minimum_filter1d, percentile_filter, uniform_filter1d
from scipy.signal import butter, find_peaks, sosfiltfilt

EPS = 1e-12


# --------------------------------------------------------------------------- I/O

def load_audio(path):
    """Return (samples[n, channels] float64, sample_rate)."""
    try:
        x, sr = sf.read(path, dtype="float64", always_2d=True)
        return x, sr
    except Exception as first_err:
        if not shutil.which("ffmpeg"):
            sys.exit(f"Could not read {path} ({first_err}). Install ffmpeg to read this format.")
        proc = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", path, "-vn", "-f", "wav", "-acodec", "pcm_f32le", "-"],
            capture_output=True,
        )
        if proc.returncode != 0:
            sys.exit(f"ffmpeg could not decode {path}:\n{proc.stderr.decode(errors='replace')}")
        x, sr = sf.read(io.BytesIO(proc.stdout), dtype="float64", always_2d=True)
        return x, sr


# ---------------------------------------------------------------------- helpers

def lowpass(x, cutoff, sr, order=4):
    """Zero-phase Butterworth lowpass along axis 0."""
    sos = butter(order, cutoff, btype="low", fs=sr, output="sos")
    return sosfiltfilt(sos, x, axis=0)


def frame_db(sig, hop, win):
    """Short-term RMS level in dB, one value per hop."""
    ms = uniform_filter1d(sig * sig, size=win, mode="nearest")
    centers = np.arange(hop // 2, len(sig), hop)
    return 10.0 * np.log10(ms[centers] + EPS)


def follower_db(level_db, frame_s, attack_s, release_s):
    """Peak-style envelope follower (fast attack, slower release) in the dB domain,
    the way a limiter's gain computer reacts."""
    a_att = np.exp(-frame_s / max(attack_s, 1e-4))
    a_rel = np.exp(-frame_s / max(release_s, 1e-4))
    out = np.empty_like(level_db)
    env = level_db[0]
    for i, v in enumerate(level_db):
        coeff = a_att if v > env else a_rel
        env = coeff * env + (1.0 - coeff) * v
        out[i] = env
    return out


def shift(arr, lag):
    """Shift by `lag` frames (positive = delay), padding with edge values."""
    if lag == 0:
        return arr
    if lag > 0:
        return np.concatenate([np.full(lag, arr[0]), arr[:-lag]])
    return np.concatenate([arr[-lag:], np.full(-lag, arr[-1])])


def corr(a, b):
    a = a - a.mean()
    b = b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else 0.0


# --------------------------------------------------------------------- analysis

def fit_mapping(drive, deficit, valid):
    """Map bass level -> typical high-band drop (dB). Median drop per bass-level bin,
    minus the drop seen when the bass is quietest (that part is just the music's own
    dynamics, not pumping). Forced to never decrease as the bass gets louder."""
    dv, df = drive[valid], deficit[valid]
    edges = np.unique(np.percentile(dv, np.linspace(0, 100, 25)))
    centers, medians = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (dv >= lo) & (dv <= hi)
        if m.sum() >= 20:
            centers.append(np.median(dv[m]))
            medians.append(np.median(df[m]))
    if len(centers) < 3:
        return np.array([drive.min(), drive.max() + 1e-6]), np.zeros(2)
    mx, my = np.array(centers), np.array(medians)
    # Keep the "quiet" reference narrow: in loud masters the limiter is almost never
    # fully released, so averaging over more bins would hide real ducking.
    my = np.maximum.accumulate(np.clip(my - my[0], 0.0, None))
    return mx, my


def analyze(x, sr, bass_hz, restore_hz, frame_ms=5.0, verbose=True):
    """Estimate the bass-driven drop (in dB) of the high band, per frame."""
    mono = x.mean(axis=1)
    hop = max(1, int(round(sr * frame_ms / 1000.0)))
    win = 2 * hop
    frame_s = hop / sr

    bass = lowpass(mono, bass_hz, sr)
    high = mono - lowpass(mono, restore_hz, sr)

    # Bass window spans at least one cycle of the lowest notes so it doesn't ripple.
    bass_win = max(win, int(round(sr * 0.025)))
    bass_db = frame_db(bass, hop, bass_win)
    high_db = frame_db(high, hop, win)

    # Measure the treble "floor" (sustained content: pads, vocals, reverb, air) rather
    # than the spikes from hi-hats and cymbals, which would otherwise swamp the signal.
    floor_len = max(3, int(round(0.035 / frame_s)))
    high_floor = percentile_filter(high_db, 20, size=floor_len, mode="nearest")

    # The level the floor "wants" to be at locally: a high percentile over ~2 s.
    ref_len = max(3, int(round(2.0 / frame_s)))
    high_ref = percentile_filter(high_floor, 95, size=ref_len, mode="nearest")
    deficit = np.clip(high_ref - high_floor, 0.0, 30.0)

    # Only learn from frames where there is real high-frequency content and some bass.
    peak_high = np.percentile(high_db, 99)
    peak_bass = np.percentile(bass_db, 99)
    valid = (high_ref > peak_high - 40.0) & (bass_db > peak_bass - 50.0)
    if valid.sum() < 200:
        valid = np.ones_like(deficit, dtype=bool)

    # Try a range of limiter-like timings. For each, learn the bass->drop mapping and
    # keep the timing whose correction leaves the treble floor flattest.
    smooth_len = max(3, int(round(1.0 / frame_s)))
    best = None
    for release_ms in (30, 60, 100, 150, 220, 320, 450, 600):
        env = follower_db(bass_db, frame_s, attack_s=0.002, release_s=release_ms / 1000.0)
        for lag in range(-3, 6):
            drive = shift(env, lag)
            mx, my = fit_mapping(drive, deficit, valid)
            duck = np.interp(drive, mx, my)
            fixed = high_floor + duck
            wobble = fixed - uniform_filter1d(fixed, size=smooth_len, mode="nearest")
            score = float(np.std(wobble[valid]))
            if best is None or score < best[0]:
                best = (score, release_ms, lag, drive, duck, mx, my)
    _, release_ms, lag, drive, duck_db, mapping_x, mapping_y = best
    best_corr = corr(drive[valid], deficit[valid])

    # If the bass barely predicts the drops, scale the correction way down.
    confidence = float(np.clip((best_corr - 0.05) / 0.25, 0.0, 1.0))

    info = dict(
        hop=hop, frame_s=frame_s, release_ms=release_ms, lag_ms=lag * frame_s * 1000.0,
        corr=best_corr, confidence=confidence, max_mapped_db=float(mapping_y.max()),
        bass_db=bass_db, high_db=high_db, drive=drive, deficit=deficit,
        edges=[restore_hz], smooth_s=0.010,
    )
    if verbose:
        print(f"  pumping timing: release ~{release_ms} ms, lag {info['lag_ms']:+.0f} ms")
        print(f"  bass->treble-drop correlation: {best_corr:.2f} (confidence {confidence:.0%})")
        print(f"  largest typical drop at loudest bass: {info['max_mapped_db']:.1f} dB")
    return [duck_db * confidence], info


def band_edges(restore_hz, sr):
    """Crossover frequencies for the restored bands. The ducking is measured and
    undone separately in each band, because it is often deeper in the top octaves."""
    return [restore_hz] + [f for f in (1000.0, 3000.0, 6000.0, 10000.0)
                           if f > restore_hz * 1.5 and f < sr * 0.45]


def split_bands(x, edges, sr):
    """Yield the signal between each pair of crossovers (the last band runs to the
    top). Zero-phase, and the bands plus the part below edges[0] sum to x exactly."""
    below = lowpass(x, edges[0], sr)
    for upper in edges[1:]:
        cur = lowpass(x, upper, sr)
        yield cur - below
        below = cur
    yield x - below


def analyze_kicks(x, sr, bass_hz, restore_hz, verbose=True):
    """Kick-locked estimate of the ducking (dB), per band, at 1 ms resolution.

    Finds every bass onset, lines up the level of each band around it, and takes the
    median shape across the neighbouring kicks only (a few seconds either side).
    Level that drops on every kick shows up as a dip in that median; hi-hats, vocals
    and anything else not locked to the kick averages out. Because each kick is only
    compared with its neighbours, a quiet verse can't water down the estimate for a
    heavily pumped chorus, and kicks in sections that don't pump get no boost.

    The ducking can fall 20 dB in a few milliseconds, so the kicks are re-aligned on
    the dip itself to within 1 ms before the final shape is measured; a gain curve
    that is even 5 ms late leaves a click on every beat.
    """
    mono = x.mean(axis=1)
    edges = band_edges(restore_hz, sr)

    # --- coarse pass (5 ms frames): where are the kicks?
    chop = max(1, int(round(sr * 0.005)))
    cframe_s = chop / sr
    bass = lowpass(mono, bass_hz, sr)
    cbass_db = frame_db(bass, chop, max(2 * chop, int(round(sr * 0.025))))
    look = max(2, int(round(0.030 / cframe_s)))
    prev_min = np.concatenate([np.full(look, cbass_db[0]),
                               np.lib.stride_tricks.sliding_window_view(cbass_db, look).min(axis=1)])[:len(cbass_db)]
    rise = cbass_db - prev_min
    loud = cbass_db > np.percentile(cbass_db, 99) - 10.0
    onsets, _ = find_peaks(np.where(loud, rise, 0.0), height=4.0,
                           distance=max(1, int(round(0.12 / cframe_s))))

    # --- fine pass (1 ms frames): level of each restored band
    hop = max(1, int(round(sr * 0.001)))
    win = 2 * hop
    frame_s = hop / sr
    band_db = [frame_db(b, hop, win) for b in split_bands(mono, edges, sr)]
    high_db = frame_db(mono - lowpass(mono, restore_hz, sr), hop, win)
    n = len(high_db)

    ms = lambda t: int(round(t / 1000.0 / frame_s))
    pre, post, slack = ms(60), ms(420), ms(20)
    grid = np.arange(-pre, post)
    pos = (onsets * chop + chop // 2) // hop
    pos = pos[(pos >= pre + slack) & (pos + post + slack < n)]

    ducks = [np.zeros(n) for _ in edges]
    info = dict(hop=hop, frame_s=frame_s, high_db=high_db, edges=edges, smooth_s=0.0,
                bass_db=frame_db(bass, hop, max(win, int(round(sr * 0.025)))),
                onsets=pos, kick_depth=np.zeros(len(pos)))
    if len(pos) < 4:
        if verbose:
            print("  found too few kicks to learn from; no correction")
        return ducks, info

    span = 8.0 / frame_s          # neighbours: kicks within 8 s
    min_kicks = 4
    lead = ms(35)                 # frames at the start of the window, well before the kick
    audible = np.percentile(high_db, 99) - 40.0

    def base_level(med):
        """The un-ducked level: what the band was doing just before the kick, so a
        note that simply rings out after its attack is not mistaken for ducking."""
        return min(np.percentile(med, 80), np.median(med[:lead]))

    def dip(med, base):
        d = np.clip(base - med, 0.0, None)
        d = d * np.clip((d - 1.0) / 2.0, 0.0, 1.0)          # ignore wiggles under ~1 dB
        # Err on the side of boosting slightly late/little at the steep edges, never
        # early: boosting sound that isn't ducked yet is far more audible.
        return uniform_filter1d(minimum_filter1d(d, 3, mode="nearest"), 3, mode="nearest")

    def neighbours(k):
        return (np.searchsorted(pos, pos[k] - span),
                np.searchsorted(pos, pos[k] + span, side="right"))

    # --- line the kicks up on the dip itself, to the millisecond
    start = pos.copy()
    shifts = np.arange(-ms(6), ms(6) + 1)
    for _ in range(3):
        curves = high_db[pos[:, None] + grid[None, :]]
        moved = pos.copy()
        for k in range(len(pos)):
            lo, hi = neighbours(k)
            if hi - lo < min_kicks:
                continue
            med = np.median(curves[lo:hi], axis=0)
            base = base_level(med)
            t = dip(med, base)
            if base < audible or t.max() < 6.0:
                continue
            # Only the steep leading edge says anything precise about timing.
            edge = int(np.argmax(t >= 0.5 * t.max()))
            near = grid[max(0, edge - ms(15)):edge + ms(15)]
            want = t[max(0, edge - ms(15)):edge + ms(15)]
            errs = [np.mean(np.abs(base - high_db[pos[k] + d + near] - want)) for d in shifts]
            moved[k] = pos[k] + shifts[int(np.argmin(errs))]
        pos = np.clip(moved, start - slack, start + slack)
    info["onsets"] = pos

    # --- measure each kick's dip from its neighbours, band by band
    curves = high_db[pos[:, None] + grid[None, :]]
    band_curves = [bd[pos[:, None] + grid[None, :]] for bd in band_db]
    for k, on in enumerate(pos):
        lo, hi = neighbours(k)
        # Try neighbours on both sides, only before, and only after, and keep whichever
        # matches this kick best -- so the first kick of a drop isn't averaged with
        # the un-pumped bars before it.
        best = None
        for a, b in ((lo, hi), (lo, k + 1), (k, hi)):
            if b - a < min_kicks:
                continue
            med = np.median(curves[a:b], axis=0)
            base = base_level(med)
            t = dip(med, base)
            tt = float(t @ t)
            d = base - curves[k]
            if base < audible or tt <= 0.0:
                fit = (float(np.mean(np.abs(d))), 0.0, a, b, t, base)
            else:
                s = float(np.clip((d @ t) / tt, 0.0, 1.25))   # this kick's own depth
                fit = (float(np.mean(np.abs(d - s * t))), s, a, b, t, base)
            if best is None or fit[0] < best[0]:
                best = fit
        if best is None or best[1] <= 0.0:
            continue
        _, s, a, b, overall, base = best
        info["kick_depth"][k] = s * overall.max()
        # Safety net for a kick that doesn't follow its neighbours (ducked a few ms
        # later, or not at all): never lift this kick's own level more than 6 dB
        # above the un-ducked level.
        room = np.clip(base + 6.0 - maximum_filter1d(curves[k], 3, mode="nearest"), 0.0, None)
        seg = slice(on - pre, on + post)
        for duck, bc in zip(ducks, band_curves):
            med = np.median(bc[a:b], axis=0)
            # A single band is a noisier measurement than the whole restored range,
            # so let it differ from the overall dip but not invent one of its own.
            t = np.minimum(s * np.minimum(dip(med, base_level(med)), 1.5 * overall), room)
            duck[seg] = np.maximum(duck[seg], t)

    if verbose:
        depth = info["kick_depth"]
        pumped = depth > 3.0
        print(f"  found {len(pos)} kicks; {pumped.sum()} of them duck the highs by more than 3 dB")
        if pumped.any():
            print(f"  drop on those kicks: median {np.median(depth[pumped]):.1f} dB, "
                  f"deepest {depth.max():.1f} dB")
            deep = depth > max(10.0, depth.max() - 8.0)
            if deep.any():
                names = [f"{lo:.0f}+" if hi is None else f"{lo:.0f}-{hi:.0f}"
                         for lo, hi in zip(edges, edges[1:] + [None])]
                per = [np.median([d[p - pre:p + post].max() for p in pos[deep]]) for d in ducks]
                print("  typical depth by band (Hz: dB): "
                      + ", ".join(f"{nm}: {v:.0f}" for nm, v in zip(names, per)))
            # Report where the pumped stretches are.
            times = pos[pumped] * frame_s
            breaks = np.flatnonzero(np.diff(times) > 4.0)
            starts = np.concatenate([[times[0]], times[breaks + 1]])
            ends = np.concatenate([times[breaks], [times[-1]]])
            spans = ", ".join(f"{fmt_time(a)}-{fmt_time(b)}" for a, b in zip(starts, ends))
            print(f"  pumped sections: {spans}")
    return ducks, info


# ------------------------------------------------------------------ processing

def process(x, sr, ducks, info, strength, max_boost_db):
    """Boost each band by its measured duck. `ducks` holds one dB curve per band in
    info["edges"]. Returns the audio and the largest boost in any band, per frame."""
    hop = info["hop"]
    smooth = int(round(info["smooth_s"] / info["frame_s"]))
    frame_pos = np.arange(len(ducks[0])) * hop + hop // 2
    samples = np.arange(x.shape[0])
    y = x.copy()
    shown = np.zeros(len(ducks[0]))
    for duck, band in zip(ducks, split_bands(x, info["edges"], sr)):
        gain_db = np.minimum(strength * duck, max_boost_db)
        if smooth > 1:      # light zero-phase smoothing so the gain doesn't "zipper"
            gain_db = uniform_filter1d(gain_db, size=smooth, mode="nearest")
        shown = np.maximum(shown, gain_db)
        g = 10.0 ** (np.interp(samples, frame_pos, gain_db) / 20.0)
        y += (g - 1.0)[:, None] * band
    return y, shown


# ------------------------------------------------------------------------ plot

def make_plot(path, info, gain_db, y, sr, restore_hz, seconds=3.0):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  (matplotlib not installed, skipping plot)")
        return

    fs = info["frame_s"]
    n = len(gain_db)
    span = int(seconds / fs)
    # Show the stretch with the most correction.
    if n > span:
        score = uniform_filter1d(gain_db, size=span, mode="nearest")
        mid = int(np.argmax(score))
        a = max(0, min(n - span, mid - span // 2))
    else:
        a = 0
    b = min(n, a + span)
    t = np.arange(a, b) * fs

    high_after = frame_db(y.mean(axis=1) - lowpass(y.mean(axis=1), restore_hz, sr),
                          info["hop"], 2 * info["hop"])[: n]

    fig, axes = plt.subplots(3, 1, figsize=(11, 7.5), sharex=True)
    ax = axes[0]
    ax.plot(t, info["bass_db"][a:b], color="#7a5c3a", lw=0.9, label="bass level")
    ax.set_ylabel("dB")
    ax.set_title("Bass level (what triggers the pumping)")
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.plot(t, info["high_db"][a:b], color="#999999", lw=0.9, label="before")
    ax.plot(t, high_after[a:b], color="#2b6cb0", lw=0.9, label="after")
    ax.set_ylabel("dB")
    ax.set_title(f"High band (> {restore_hz:.0f} Hz) level")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)

    ax = axes[2]
    ax.fill_between(t, 0, gain_db[a:b], color="#2f855a", alpha=0.5)
    ax.set_ylabel("dB")
    ax.set_xlabel("time (s)")
    ax.set_title("Boost applied to the high band")
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  plot written to {path}")


# ------------------------------------------------------------------- A/B test

def parse_time(text):
    """'78', '78.5', '1:18' or '0:01:18.5' -> seconds."""
    try:
        secs = 0.0
        for part in text.split(":"):
            secs = secs * 60.0 + float(part)
        return secs
    except ValueError:
        raise argparse.ArgumentTypeError(f"can't read {text!r} as a time (use 78 or 1:18)")


def fmt_time(secs):
    return f"{int(secs // 60)}:{secs % 60:04.1f}"


def find_player():
    for cmd in (["afplay"], ["ffplay", "-nodisp", "-autoexit", "-loglevel", "error"],
                ["play", "-q"], ["aplay", "-q"]):
        if shutil.which(cmd[0]):
            return cmd
    sys.exit("No audio player found (looked for afplay, ffplay, sox 'play', aplay).")


def ab_test(x, y, sr, start, seconds, save_dir=None):
    """Play the same stretch of the original and the processed audio back to back,
    or with save_dir just write the two clips there as WAV files."""
    a = int(max(0.0, start) * sr)
    b = min(len(x), a + int(seconds * sr))
    if b - a < sr // 10:
        sys.exit("--ab time is past the end of the file")
    fade = np.ones(b - a)
    ramp = min(int(0.01 * sr), (b - a) // 2)
    fade[:ramp] = np.linspace(0.0, 1.0, ramp)
    fade[-ramp:] = np.linspace(1.0, 0.0, ramp)

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        stamp = fmt_time(a / sr).replace(":", "m").replace(".", "s")
        for name, data in (("original", x), ("unpumped", y)):
            path = os.path.join(save_dir, f"{stamp}_{name}.wav")
            sf.write(path, data[a:b] * fade[:, None], sr, subtype="PCM_24")
            print(f"  wrote {path}")
        return

    player = find_player()
    with tempfile.TemporaryDirectory() as tmp:
        clips = {}
        for key, name, data in (("o", "original", x), ("u", "unpumped", y)):
            path = os.path.join(tmp, name + ".wav")
            sf.write(path, data[a:b] * fade[:, None], sr, subtype="PCM_24")
            clips[key] = (name, path)

        def play(key):
            name, path = clips[key]
            print(f"  > {name:9s} {fmt_time(a / sr)} - {fmt_time(b / sr)}", flush=True)
            subprocess.run(player + [path])

        try:
            play("o")
            play("u")
            while sys.stdin.isatty():
                choice = input("  [enter] both again, [o] original, [u] unpumped, [q] quit: ").strip().lower()
                if choice in ("q", "quit"):
                    break
                for key in (choice if choice in ("o", "u") else "ou"):
                    play(key)
        except (KeyboardInterrupt, EOFError):
            print()


# ------------------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(
        description="Undo bass-driven ducking of the high frequencies in a mixed/mastered track.")
    p.add_argument("input", help="audio file (wav, flac, mp3, ogg; others via ffmpeg)")
    p.add_argument("-o", "--output", help="output file (default: <input>_unpumped.wav)")
    p.add_argument("-s", "--strength", type=float, default=0.7,
                   help="how much of the measured drop to undo, 0-1 (default 0.7)")
    p.add_argument("--max-boost", type=float, default=18.0,
                   help="never boost the highs more than this many dB (default 18)")
    p.add_argument("--method", choices=("kick", "bass"), default="kick",
                   help="kick: learn the dip after each kick from its neighbouring kicks, so "
                        "each section gets its own correction (default). bass: one "
                        "bass-level-to-drop curve for the whole track (gentler)")
    p.add_argument("--restore-from", type=float, default=2000.0,
                   help="restore everything above this frequency in Hz (default 2000; "
                        "try 300 to also restore vocals and mids)")
    p.add_argument("--bass-below", type=float, default=150.0,
                   help="frequencies below this (Hz) count as the trigger (default 150)")
    p.add_argument("--ceiling", type=float, default=-1.0,
                   help="peaks may reach the original peak or this level, whichever is higher, dBFS (default -1)")
    p.add_argument("--plot", help="save a before/after diagnostic PNG here")
    p.add_argument("--ab", type=parse_time, metavar="TIME",
                   help="play the original then the unpumped audio starting at TIME "
                        "(seconds or m:ss, e.g. 1:18). Nothing is written unless -o is given")
    p.add_argument("--ab-seconds", type=float, default=8.0,
                   help="how many seconds to play for --ab (default 8)")
    p.add_argument("--ab-save", metavar="DIR",
                   help="with --ab: write the two clips into DIR as WAV files instead of playing them")
    p.add_argument("--analyze-only", action="store_true",
                   help="only measure the pumping (and plot), don't write audio")
    args = p.parse_args()

    if not 0.0 <= args.strength <= 1.5:
        sys.exit("--strength should be between 0 and 1 (up to 1.5 if you really want to)")
    if args.ab_save and args.ab is None:
        sys.exit("--ab-save needs --ab TIME to say which stretch to save")
    if args.restore_from <= args.bass_below:
        sys.exit("--restore-from must be above --bass-below")

    print(f"Reading {args.input}")
    x, sr = load_audio(args.input)
    print(f"  {x.shape[0] / sr:.1f} s, {sr} Hz, {x.shape[1]} channel(s)")
    if args.restore_from >= sr / 2:
        sys.exit("--restore-from is above the Nyquist frequency for this file")

    print("Measuring the pumping")
    if args.method == "kick":
        ducks, info = analyze_kicks(x, sr, args.bass_below, args.restore_from)
    else:
        ducks, info = analyze(x, sr, args.bass_below, args.restore_from)
        if info["confidence"] < 0.2:
            print("  note: highs don't drop much with the bass in this track; correction will be light")

    y, gain_db = process(x, sr, ducks, info, args.strength, args.max_boost)
    print(f"  boost applied: average {gain_db.mean():.1f} dB, "
          f"95th percentile {np.percentile(gain_db, 95):.1f} dB, max {gain_db.max():.1f} dB")

    if args.plot:
        make_plot(args.plot, info, gain_db, y, sr, args.restore_from)

    if args.analyze_only:
        return

    # Boosting the highs can raise peaks. Don't let them exceed the original's peak
    # or the ceiling, whichever is higher (and never above full scale).
    peak = np.max(np.abs(y))
    limit = min(1.0, max(np.max(np.abs(x)), 10.0 ** (args.ceiling / 20.0)))
    if peak > limit:
        y *= limit / peak
        x = x * (limit / peak)      # keep the A/B comparison level-matched
        print(f"  lowered overall level by {20 * np.log10(peak / limit):.1f} dB to avoid clipping")

    if args.ab is not None:
        print("A/B clips" if args.ab_save else "A/B test (ctrl-c to stop)")
        ab_test(x, y, sr, args.ab, args.ab_seconds, args.ab_save)
        if not args.output:
            return

    out = args.output or os.path.splitext(args.input)[0] + "_unpumped.wav"
    ext = os.path.splitext(out)[1].lower()
    subtype = "PCM_24" if ext in (".wav", ".flac", ".aiff", ".aif") else None
    sf.write(out, y, sr, subtype=subtype)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
