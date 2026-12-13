# sync_signals

`sync_signals` is the call most users want. It takes two or three frequency series, shifts every series after the first, and returns the null from before the search together with the synchronized result.

`sync_multiple_twosignals` does the same two-series search once per secondary series. The first array is the reference for every pair. Offsets are not solved jointly. A measurement that really is a three-signal null belongs in `sync_signals` with three arrays.

## sync_signals

```text
sync_signals(
    in_signals,
    fs,
    p_lpsd,
    init_offsets=None,
    model="total",
    domain="time",
    method="Nelder-Mead",
    interp_order=121,
    n_truncate=None,
    clock_refs=None,
    logger=None,
)
```

`in_signals` is a sequence of two or three one-dimensional arrays. Each array is a frequency in hertz, finite, and the same length as the others. The first array is the reference. It is truncated and otherwise left on its own time axis. Each later array is shifted.

`fs` is the sample rate in hertz. It has to be finite and greater than 0, and greater than 1.6 Hz so that the default low-pass cutoff of 0.8 Hz sits below Nyquist.

`p_lpsd` is the SpecKit dictionary. The required keys are `olap`, `bmin`, `Lmin`, `Jdes`, `Kdes`, `order`, `win`, and `psll`. They are checked immediately. A missing key raises `ValueError` and lists the missing names. The dictionary is forwarded unchanged to SpecKit. See the [overview](index.md) for what each key means.

`init_offsets` is the starting guess, in seconds, with one entry per secondary series. `None` becomes zeros. The length has to match. A two-series call with `[0.0, 0.0]` raises `ValueError` because only one secondary exists.

`model` is `"total"` or `"fluc"`. `domain` is `"time"` or `"freq"`. Anything else raises `ValueError`. The [overview](index.md) describes what each setting changes in the null and in the cost. The home example uses `"fluc"` and `"freq"` because the series is a short residual and the frequency-domain cost can score it. `"time"` on a record of a few hundred samples scores every trial as `1e10`.

`method` is passed to `scipy.optimize.minimize`. The default is `"Nelder-Mead"`. `Synchronization`'s own default is `"Powell"`. `sync_signals` passes the method you give it, so the default a caller of this function sees is Nelder-Mead.

`interp_order` is the Lagrange order used by pytdi to apply the shift. It has to be a positive integer. The default is 121.

`n_truncate` is how many samples to drop at each end after the shift. `None` chooses it from the initial guess, before the search:

- If `init_offsets` is omitted, the value is 150.
- If `init_offsets` is given, the value is `int(2 * max(abs(init_offsets)) * fs)`. A guess of `[0.0]` therefore truncates nothing. A guess of `[1.0]` at 10 Hz truncates 20 samples per end.

The chosen value is then capped at `len(data) // 2 - 1`. If the cap is applied, a warning is logged. An explicit value has to be a non-negative integer. Zero is allowed and drops nothing. A value greater than or equal to `len(data) // 2` raises `ValueError`. Truncation follows the initial guess, not the offset the optimizer finishes on.

`clock_refs` is one fractional-frequency array per secondary series, or `None`. `None` attaches a clock of zeros, which is a constant offset and no clock jitter. Each array has to be one-dimensional, finite, and the same length as the inputs. The Doppler factor is `1 + clock` when the clock is primary-stamped, which is the default `Clock` built here. A carrier-scale number in this array would multiply the frequency series by that amount.

`logger` replaces the module logger for the debug lines this function writes. `None` uses the logger named `synctools.synchronization`.

The return value is `(unsynced, synced)`.

- With two inputs, `unsynced` is a `TwoSignals`. With three, it is a `ThreeSignals`. It is built before the shift. The null is `unsynced.main.freq`, in hertz. The detrended phase of that null is `unsynced.main.phase`, in radians. The spectrum of the null is `unsynced.main.fourier_freq` and `unsynced.main.freq_asd`. There is no `fourier_freq` attribute on the `TwoSignals` or `ThreeSignals` object itself.
- `synced` is a `Synchronization`. `synced.timer_offsets` is the fitted offsets in seconds, shape `(n_signals - 1,)`. The shifted carriers are `synced.ccs`. The [Synchronization](synchronization.md) page lists the rest of the attributes.

If the optimizer reports failure, the function still returns, and a warning is logged. Non-finite offsets raise `ValueError`.

The function also raises `ValueError` when there are fewer than two series or more than three, when the arrays differ in length, when a series is empty or not one-dimensional, or when a sample is not finite. `fs` of 1 Hz fails later, inside `Synchronization`, with `lpf_cutoff (0.8) must be < fs/2 (0.5)`.

The example below delays two different secondaries and synchronizes each against the same reference. The fitted offsets on this seed print as `0.0485156250000003` and `0.08101562500000024` seconds. The planted delays were 0.05 s and 0.08 s.

```python
import numpy as np
from pytdi.dsp import timeshift
from synctools import sync_multiple_twosignals

fs = 10.0
n_samples = 200
np.random.seed(1)
reference = np.random.randn(n_samples)
secondary_b = timeshift(reference, -0.05 * fs)
secondary_c = timeshift(reference, -0.08 * fs)

p_lpsd = {
    "olap": "default",
    "bmin": 1.0,
    "Lmin": 1,
    "Jdes": 100,
    "Kdes": 500,
    "order": 0,
    "win": "Kaiser",
    "psll": 200.0,
}

results = sync_multiple_twosignals(
    [reference, secondary_b, secondary_c],
    fs,
    p_lpsd,
    init_offsets=[[0.2], [0.2]],
    model="fluc",
    domain="freq",
    method="Nelder-Mead",
    n_truncate=10,
)

print(results[0][1].timer_offsets[0])
print(results[1][1].timer_offsets[0])
```

A single pair, including the reading of `TDIR_precision`, is the [home example](../index.md).

## sync_multiple_twosignals

```text
sync_multiple_twosignals(
    in_signals,
    fs,
    p_lpsd,
    init_offsets=None,
    model="total",
    domain="time",
    method="Nelder-Mead",
    interp_order=121,
    n_truncate=None,
    clock_refs=None,
    logger=None,
)
```

`in_signals` holds at least two one-dimensional frequency arrays, all the same length, in hertz. Index 0 is the reference. There is no upper limit of three, because each secondary is synchronized on its own.

`fs`, `p_lpsd`, `model`, `domain`, `method`, `interp_order`, `n_truncate`, and `logger` mean the same thing as in `sync_signals`. `n_truncate`, when you pass it, is checked against the common length once, then handed to every pair.

`init_offsets` has one entry per secondary. The entry is `None`, which becomes `[0.0]` for that pair, or a one-element sequence of seconds. The outer list length has to equal the number of secondaries. A one-element sequence with the wrong length raises `ValueError` naming `init_offsets[i]`.

`clock_refs` has the same outer length. Each entry is `None` or one fractional-frequency array of the common length. `None` for the whole argument, and `None` for a single entry, both mean a zero clock for that pair.

The return value is a list of `(unsynced, synced)` pairs, in the same order as the secondaries. Each `unsynced` is a `TwoSignals`. Each `synced` is a `Synchronization` whose `timer_offsets` has shape `(1,)`.

The same validation errors as `sync_signals` apply to each pair. A reference list shorter than two series raises `ValueError: Insufficient input signals for synchronization`.

## What the search stores

Both functions register a clock on every secondary before the optimization, including the zero clock used when `clock_refs` is omitted. The fitted positive offset advances that secondary. In the home example the second series was delayed with a negative `timeshift`, and the fitted offset came back positive and close to that delay.

`synced.ccs[0]` is the truncated reference. `synced.ccs[1]` (and `synced.ccs[2]`, for three series) is the shifted and truncated secondary. Those objects are copies. The arrays you passed in are not modified.
