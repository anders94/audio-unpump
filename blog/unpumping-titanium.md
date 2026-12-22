# Un-pumping a dance track: measuring sidechain ducking and reversing it

Around 1:18 into "Titanium" the beat comes in and the top end of the mix seems to vanish in time with the kick drum. The synth that was playing steadily a moment earlier now gasps on every beat. This is the "pumping" sound of sidechain ducking: each kick turns everything else down for a moment so the kick can punch through.

I wanted to know two things. Is the missing treble actually gone from the file, or only turned down? And if it is only turned down, can the ducking be measured precisely enough to turn it back up?

The short answers: it is all still there, and yes, to within a couple of dB. This post walks through the measurements and the script, `unpump.py`, that does the reversal.

## What the ducking looks like

Here are three seconds from the middle of the pumped section. The top panel is the level of the bass (below 150 Hz), where the kick lives. The bottom panel is the level of everything above 300 Hz.

![Bass level and level above 300 Hz over three seconds](img/01-the-problem.png)

Every kick knocks the rest of the mix down by roughly 30 dB, and it takes more than 100 ms to come back. At 126 beats per minute the kicks are 476 ms apart, so the music spends about a fifth of every beat more than 5 dB below its normal level.

A spectrogram of the same passage shows it as a pale vertical gap on each kick, running from about 300 Hz to the top of the spectrum:

![Spectrogram of the original](img/06-spectrogram.png)

(The lower panel is the result; more on that below.)

The important detail is that the gaps are pale, not empty. At the bottom of each dip the level above 300 Hz is still well above the noise floor of a 16-bit file. The sound was turned down, not removed.

## It only happens in a few places

The script finds 377 kicks in the track. For each one it measures how far the music drops. Plotted across the whole song:

![Drop per kick across the track](img/02-depth-per-kick.png)

One 14-second stretch, from 1:17 to 1:31, is ducked by about 30 dB. A stretch from 3:35 to 3:45 is ducked by 12 to 14 dB, a few kicks near 2:35 by about 10 dB, and most of the rest by little or nothing.

This is why my first attempt barely worked. It fitted a single curve for the whole song: "when the bass is this loud, the treble drops this much." Most loud bass in the track does not duck anything, so the fit was diluted. The correlation between bass level and treble drop came out at 0.11, and the script ended up applying about 1 dB of correction to kicks that needed 30.

## The shape of one duck

Because the kick pattern repeats, the 24 heavily ducked kicks in that section can be lined up and averaged. Anything locked to the kick survives the averaging; everything else washes out. Split into five frequency bands, the median level around the kick looks like this:

![Median level around the kick in five frequency bands](img/03-anatomy.png)

Four things stand out.

- **It starts before the kick.** The level begins falling about 8 ms ahead of the kick's onset.
- **The fall is very fast.** It drops about 25 dB in roughly 4 ms.
- **It holds, then recovers slowly.** The level stays at the bottom for about 25 ms, then climbs back over the next 120 ms or so. The lowest band takes longer.
- **The top is ducked harder.** The bands below 6 kHz drop 30 to 32 dB; the bands above 6 kHz drop 35 to 37 dB.

The same curve repeats on every kick, which is what makes it reversible. It looks like a fixed volume envelope triggered by the kick rather than a compressor reacting to the signal, though I can only infer that from the audio.

One more useful fact: the kick drum itself has essentially no energy above 300 Hz in this track. Averaging the raw waveform across kicks isolates whatever repeats exactly, and above 300 Hz that repeating part is far below even the ducked music. So turning this range back up restores music, not an amplified kick click.

## How the script reverses it

The current method works kick by kick:

1. **Find the kicks.** Look for the bass level jumping up sharply to somewhere near its loudest.
2. **Compare each kick only with its neighbours.** For each kick, take the kicks within 8 seconds and compute the median level curve around them. A dip that appears in that median is ducking; hi-hats and vocals that are not locked to the kick average out. A kick in a section that does not pump gets no correction, however loud its bass.
3. **Handle section boundaries.** The median is tried with neighbours on both sides, only earlier ones, and only later ones, keeping whichever best matches the kick in question. The first kick of a drop is then not averaged with the un-pumped bars before it.
4. **Measure the un-ducked level just before the kick.** A note that simply rings out after its attack is then not mistaken for ducking.
5. **Line the kicks up to the millisecond.** The kicks are re-aligned on the steep leading edge of the dip itself, then the curve is measured in 1 ms steps.
6. **Do it per band.** The dip is measured separately in five bands above the crossover, since the depth differs between them.
7. **Apply the inverse.** Each band is multiplied by the inverse of its measured dip. The band split is zero-phase and sums back to the original exactly, so with the strength set to zero the output is identical to the input.

Two safety limits stop a bad measurement from doing damage. A single band may differ from the overall dip but cannot exceed 1.5 times it. And no kick may have its own level lifted more than 6 dB above the un-ducked level, which catches the occasional kick that is ducked a few milliseconds later than its neighbours.

## Timing is everything

The first kick-by-kick version measured the dip in 5 ms steps, smoothed the gain over 10 ms, and used one gain for all frequencies. It sounded much better than the original, but with a "sparkle" on every beat. The plot below shows why, for the 6 to 10 kHz band:

![6 to 10 kHz through the kick: original, first attempt, current](img/04-leading-edge.png)

The dip falls 25 dB in 4 ms, and a gain curve that coarse cannot keep up. The first attempt (orange) left a hole of about 18 dB for the first 12 ms, snapped back, then overshot by about 3 dB because the single gain was too small for the top bands early on and too large later. A sharp hole followed by a snap is a click, and a click on every beat is the sparkle.

The current version (blue) stays within 2 to 3 dB from 10 ms after the kick onward. What remains is a brief dip of about 10 dB right at the leading edge, lasting a few milliseconds, and a few dB of shortfall for the next 10 ms. I deliberately err in that direction: boosting slightly late leaves a small dip, while boosting slightly early amplifies sound that has not been ducked yet by 20 dB or more.

## The result

The level above 300 Hz over the same three seconds as the first plot:

![Level above 300 Hz before and after](img/05-before-after-level.png)

The 30 dB holes are gone and the level runs at roughly the same height through the kick as between kicks. In the spectrogram above, the lower panel shows the synth continuing straight through each beat, with a thin pale line left at each leading edge.

Headroom was not a problem. The original peaks at -7.8 dBFS, and the fully restored version peaks at -5.4 dBFS. If a track did run out of room, the script turns the whole file down to fit.

These figures use full restoration from 300 Hz up:

```
python3 unpump.py Titanium.wav --restore-from 300 -s 1.0 --max-boost 36
```

To compare by ear, `--ab` plays the same stretch of the original and the processed audio back to back:

```
python3 unpump.py Titanium.wav --restore-from 300 -s 1.0 --max-boost 36 --ab 1:18
```

## Limits

- **The leading edge is not perfect.** The few-millisecond dip at the start of each duck is still there.
- **The low mids are under-restored.** The 300 Hz to 1 kHz band stays 2 to 4 dB low for the first 150 ms after each kick.
- **Nothing below 300 Hz is touched.** The bass line is ducked too, but it shares its frequency range with the kick, and a gain cannot separate them.
- **It needs a repeating kick.** The method depends on a dip that recurs on neighbouring kicks. Irregular or gradual compression pumping would need the older whole-track method, which is still available as `--method bass`.
- **There are occasional false readings.** A lone kick at 0:16 is measured as ducked when it probably is not.
- **A lossy source may not survive it.** Boosting by 30 dB also boosts whatever a lossy codec left in the gaps.
- **This undoes a deliberate choice.** The pumping is part of how the track was produced. Removing it gives a different mix, not a corrected one.

## Reproducing the figures

```
python3 blog/make_figures.py
```

The script reads `Titanium.wav`, runs the same analysis as `unpump.py`, and writes the six images to `blog/img/`. The orange curve in the leading-edge plot is a recorded measurement from the earlier version of the code, which no longer exists in the repository.
