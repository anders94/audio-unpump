#!/usr/bin/env python3
"""Regenerate the figures for unpumping-titanium.md.

Run from the repository root:  python3 blog/make_figures.py
Needs Titanium.wav next to unpump.py, plus matplotlib.
"""

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from matplotlib.colors import LinearSegmentedColormap
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, sosfiltfilt, stft

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import unpump as u  # noqa: E402

OUT = os.path.join(ROOT, "blog", "img")
os.makedirs(OUT, exist_ok=True)

# Settings used for the "after" audio throughout the post.
RESTORE_HZ, BASS_HZ, STRENGTH, MAX_BOOST = 300.0, 150.0, 1.0, 36.0

SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
BLUE, ORANGE = "#2a78d6", "#eb6834"
BLUES = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#0d366b"]   # light -> dark

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "sans-serif", "font.size": 10.5,
    "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": AXIS,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False,
})


def save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print("wrote", os.path.relpath(path, ROOT))


def mmss(t, _=None):
    return f"{int(t // 60)}:{t % 60:04.1f}" if t % 1 else f"{int(t // 60)}:{int(t % 60):02d}"


def level_db(sig, sr, win_s):
    return 10 * np.log10(uniform_filter1d(sig * sig, max(1, int(win_s * sr))) + 1e-14)


# ------------------------------------------------------------------ data

x, sr = sf.read(os.path.join(ROOT, "Titanium.wav"), dtype="float64", always_2d=True)
mono = x.mean(axis=1)
ducks, info = u.analyze_kicks(x, sr, BASS_HZ, RESTORE_HZ)
y, _ = u.process(x, sr, ducks, info, STRENGTH, MAX_BOOST)
ymono = y.mean(axis=1)
print(f"peak before {20 * np.log10(np.abs(x).max()):.1f} dBFS, after {20 * np.log10(np.abs(y).max()):.1f} dBFS")

t_all = np.arange(len(mono)) / sr
bass_lvl = level_db(u.lowpass(mono, BASS_HZ, sr), sr, 0.025)
high_in = level_db(mono - u.lowpass(mono, RESTORE_HZ, sr), sr, 0.004)
high_out = level_db(ymono - u.lowpass(ymono, RESTORE_HZ, sr), sr, 0.004)

kick_t = info["onsets"] * info["frame_s"]
depth = info["kick_depth"]

# Sample-accurate kick positions in the heavy section, from the kick drum's own
# waveform (cross-correlating the low band against the first kick).
low = u.lowpass(mono, 200.0, sr)
heavy = (info["onsets"] * info["hop"])[(kick_t > 78.5) & (kick_t < 90) & (depth > 10)]
pre, post = int(0.08 * sr), int(0.40 * sr)
ref = low[heavy[0] - pre:heavy[0] + post]
aligned = np.array([s0 + max(range(-600, 601), key=lambda d: np.dot(ref, low[s0 + d - pre:s0 + d + post]))
                    for s0 in heavy])
rel_ms = np.arange(-pre, post) / sr * 1000.0
BANDS = [(300, 1000), (1000, 3000), (3000, 6000), (6000, 10000), (10000, 16000)]


def kick_locked(sig, lo, hi):
    """Median level around the kick (dB relative to just before it), 2 ms RMS."""
    b = sosfiltfilt(butter(4, [lo, hi], btype="band", fs=sr, output="sos"), sig)
    p = uniform_filter1d(b * b, int(0.002 * sr))
    med = 10 * np.log10(np.median(np.stack([p[a - pre:a + post] for a in aligned]), axis=0) + 1e-14)
    return med - np.median(med[(rel_ms > -60) & (rel_ms < -20)])


# ------------------------------------------------- 1. the problem, three seconds

W0, W1 = 85.8, 88.8
m = (t_all >= W0) & (t_all < W1)
step = 24
fig, axes = plt.subplots(2, 1, figsize=(9, 5.6), sharex=True)
axes[0].plot(t_all[m][::step], bass_lvl[m][::step], color=MUTED, lw=1.4)
axes[0].set_title("Every kick drum hit (bass below 150 Hz) ...")
axes[1].plot(t_all[m][::step], high_in[m][::step], color=BLUE, lw=1.2)
axes[1].set_title("... pushes everything above 300 Hz down by about 30 dB")
for ax in axes:
    ax.set_ylabel("level (dBFS)")
axes[1].xaxis.set_major_formatter(mmss)
axes[1].set_xlabel("time in track (m:ss)")
fig.tight_layout()
save(fig, "01-the-problem.png")

# ------------------------------------------------ 2. where in the track it happens

fig, ax = plt.subplots(figsize=(9, 3.6))
ax.vlines(kick_t, 0, depth, color=BLUE, lw=0.8, alpha=0.55)
ax.scatter(kick_t, depth, s=9, color=BLUE, zorder=3, linewidths=0)
ax.set_title("How far each kick ducks the music: one 14-second stretch dominates")
ax.set_ylabel("drop above 300 Hz (dB)")
ax.set_xlabel("time in track (m:ss)")
ax.xaxis.set_major_formatter(mmss)
ax.set_xticks(np.arange(0, 250, 30))
ax.set_xlim(0, len(mono) / sr)
ax.set_ylim(0, 36)
ax.annotate("1:17 - 1:31", xy=(84, 33), ha="center", va="bottom", color=INK2, fontsize=10)
fig.tight_layout()
save(fig, "02-depth-per-kick.png")

# ------------------------------------------------------- 3. anatomy of one duck

fig, ax = plt.subplots(figsize=(9, 4.6))
sel = (rel_ms >= -40) & (rel_ms <= 260)
labels = ["300 Hz - 1 kHz", "1 - 3 kHz", "3 - 6 kHz", "6 - 10 kHz", "10 - 16 kHz"]
for (lo, hi), color, label in zip(BANDS, BLUES, labels):
    curve = kick_locked(mono, lo, hi)
    ax.plot(rel_ms[sel], curve[sel], color=color, lw=1.6, label=label)
    print(f"  {label:>15}: deepest {curve.min():6.1f} dB at {rel_ms[np.argmin(curve)]:+.0f} ms")
ax.axvline(0, color=AXIS, lw=1)
ax.text(2, -39.0, "kick starts", color=INK2, fontsize=9.5, va="bottom")
ax.set_title("One duck, averaged over 24 kicks: 4 ms down, 25 ms held, 120 ms back up")
ax.set_ylabel("level relative to just before the kick (dB)")
ax.set_xlabel("time relative to the kick (ms)")
ax.set_ylim(-40, 5)
ax.legend(title="frequency band", loc="lower right", alignment="left")
fig.tight_layout()
save(fig, "03-anatomy.png")

# ---------------------------------------------- 4. the leading edge, two attempts

# Output of the first version of the correction (5 ms analysis steps, 10 ms gain
# smoothing, one gain for everything above 300 Hz), 6-10 kHz band, measured with
# kick_locked() before that version was replaced.
first_t = [-30, -20, -12, -10, -8, -6, -4, -2, 0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24,
           26, 28, 30, 32, 34, 36, 38, 40, 50, 60, 70, 80, 90, 100]
first_db = [-0.3, 0.1, -0.2, -2.9, -17.3, -18.2, -18.4, -17.7, -16.7, -12.2, -9.4, -7.2, -7.3,
            -6.5, -4.9, -4.5, -4.1, -2.7, -3.7, -2.2, -1.4, -0.8, -0.1, 1.0, 1.4, 1.5, 3.0,
            3.5, 2.9, 2.0, 3.5, 2.0, 2.3, 1.5, 1.6]
before = kick_locked(mono, 6000, 10000)
after = kick_locked(ymono, 6000, 10000)
sel = (rel_ms >= -30) & (rel_ms <= 100)
fig, ax = plt.subplots(figsize=(9, 4.4))
ax.plot(rel_ms[sel], before[sel], color=MUTED, lw=1.4, label="original")
ax.plot(first_t, first_db, color=ORANGE, lw=1.8, label="first attempt: 5 ms steps, one gain for all frequencies")
ax.plot(rel_ms[sel], after[sel], color=BLUE, lw=1.8, label="current: 1 ms steps, one gain per band")
ax.axhline(0, color=AXIS, lw=1)
ax.set_title("6 - 10 kHz through the kick: a late gain curve leaves a 12 ms hole")
ax.set_ylabel("level relative to just before the kick (dB)")
ax.set_xlabel("time relative to the kick (ms)")
ax.set_ylim(-40, 8)
ax.legend(loc="lower right")
fig.tight_layout()
save(fig, "04-leading-edge.png")
edge = (rel_ms > -12) & (rel_ms < 60)
print(f"  6-10 kHz after, -12..60 ms: min {after[edge].min():.1f}, max {after[edge].max():.1f} dB")

# --------------------------------------------------------- 5. before and after

fig, ax = plt.subplots(figsize=(9, 3.8))
ax.plot(t_all[m][::step], high_in[m][::step], color=MUTED, lw=1.2, label="original")
ax.plot(t_all[m][::step], high_out[m][::step], color=BLUE, lw=1.2, label="unpumped")
ax.set_title("Level above 300 Hz, the same three seconds, before and after")
ax.set_ylabel("level (dBFS)")
ax.set_xlabel("time in track (m:ss)")
ax.xaxis.set_major_formatter(mmss)
ax.legend(loc="lower right", ncols=2)
fig.tight_layout()
save(fig, "05-before-after-level.png")

# ---------------------------------------------------------------- 6. spectrograms

cmap = LinearSegmentedColormap.from_list("blues", [SURFACE, "#cde2fb", "#86b6ef", "#2a78d6", "#0d366b"])
S0, S1 = 86.0, 88.0
a, b = int(S0 * sr), int(S1 * sr)
fig, axes = plt.subplots(2, 1, figsize=(9, 6.2), sharex=True)
for ax, sig, title in ((axes[0], mono, "Original: a gap from 300 Hz to the top of the spectrum on every kick"),
                       (axes[1], ymono, "Unpumped: the synth runs straight through")):
    f, tt, Z = stft(sig[a:b], fs=sr, nperseg=512, noverlap=448)
    P = 20 * np.log10(np.abs(Z) + 1e-9)
    im = ax.pcolormesh(tt + S0, f / 1000.0, P, cmap=cmap, vmin=-110, vmax=-45, shading="auto", rasterized=True)
    ax.set_ylim(0, 16)
    ax.set_ylabel("frequency (kHz)")
    ax.set_title(title)
    ax.grid(False)
axes[1].set_xticks(np.arange(S0, S1 + 0.01, 0.5))
axes[1].xaxis.set_major_formatter(mmss)
axes[1].set_xlabel("time in track (m:ss)")
fig.tight_layout()
cbar = fig.colorbar(im, ax=axes, pad=0.015, aspect=40)
cbar.set_label("level (dB)")
cbar.outline.set_visible(False)
save(fig, "06-spectrogram.png")
