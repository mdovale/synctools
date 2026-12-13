# TwoSignals and ThreeSignals

These objects are the null combination before a search. `sync_signals` builds one and returns it as the first value. You can also build one from `FrequencyData` series you already have, to inspect the null and its spectrum without running the optimizer.

The combination itself lives on `.main`. For two series, `.main` is a `TwoSignalsElement`. For three, it is a `ThreeSignalsElement`. Those classes are not exported from the root `synctools` package. They are public classes in `synctools.signals`, and the containers construct them for you.

## TwoSignals

```text
TwoSignals(sigs, p_lpsd)
```

`sigs` is a sequence of exactly two frequency objects. Each needs a finite one-dimensional `total`, a `tau` of that same length, and a positive `fs`. Both series must share the length, the sample rate, and the time axis (`numpy.allclose` on `tau`). `p_lpsd` is the SpecKit dictionary, checked when the spectrum is computed.

`name` is `"{first} vs. {second}"`, using each object's `name`. `fs` and `tau` are taken from the first series. `tau` is a copy.

`main.freq` is the first total minus the second, in hertz. The weights are ones and the signs are `+1, -1`. `main.phase` is the detrended residual phase of that difference, in radians. The mean frequency is removed before the integral, and a line is then removed from the phase. `main.scaling` is `1.0`.

`main.compute_all_spectrum(p_lpsd)` sets `main.fourier_freq`, `main.freq_asd` in Hz/√Hz, and `main.phase_asd` in rad/√Hz. `TwoSignals` calls it once during construction. `phase_asd` is `freq_asd / fourier_freq`. Empty spectral arrays mean SpecKit returned nothing usable. The missing-key error is a `ValueError` from the spectrum helper.

A constant 1e6 Hz minus a constant 1e6 + 2 Hz is -2 Hz on every sample. With 128 samples at 10 Hz and the test dictionary, the spectrum has 9 bins and starts at 0.078125 Hz.

```python
import numpy as np
from synctools import FrequencyData, TwoSignals

fs = 10.0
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
pair = TwoSignals(
    [
        FrequencyData(np.full(128, 1.0e6), fs, name="a"),
        FrequencyData(np.full(128, 1.0e6 + 2.0), fs, name="b"),
    ],
    p_lpsd,
)
print(pair.name)
print(pair.main.freq[0], pair.main.fourier_freq[0], pair.main.freq_asd.size)
```

The prints are `a vs. b`, then `-2.0`, `0.078125`, and `9`.

Mismatched lengths raise `ValueError: All signals must have same length`. A sequence with a count other than two raises `ValueError` naming `sigs`. Non-finite samples in an element you build yourself raise `ValueError` from that element. The container's path validates each `.total` the same way.

## ThreeSignals

```text
ThreeSignals(sigs, p_lpsd, bsigs=None)
```

`sigs` is exactly three frequency objects, with the same length, sample rate, and time axis as a `TwoSignals` pair. `bsigs` is `None`, or a sequence of three entries that are either `None` or another frequency object of the same length and sample rate. `None` for the whole argument means no balanced-detection companions.

The signs are chosen by trying the three patterns that negate exactly one channel: `[-1, 1, 1]`, `[1, -1, 1]`, and `[1, 1, -1]`. The pattern whose smallest absolute residual is below `1e5` Hz is kept, and the negated channel is the one with that smallest residual. If none of the three residuals fall under `1e5` Hz, every sign stays `+1` and a warning is logged. The signs are derived from the three totals, before any balancing companion is added. They are stored on `signs`.

`main.freq` is the signed, weighted sum of the three totals, in hertz. A companion that is `None` adds nothing and leaves that channel's weight at 1. A companion that exists is added into that channel, and that channel's weight is set to 0.5. `main.phase` is the detrended phase of the sum, same definition as for two series. The spectrum attributes match `TwoSignals`.

`name` joins the signal names. A companion appends `+` and the companion's name. The test series named `a`, `b`, and `c`, with a zero companion on `b` named `b_balanced`, produces `(a,b+b_balanced,c)`.

Carriers of 1.0e6 Hz, 1.1e6 Hz, and 2.1e6 Hz select signs `[1, 1, -1]`. The null mean is 0 Hz.

```python
import numpy as np
from synctools import FrequencyData, ThreeSignals

fs = 10.0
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
trio = ThreeSignals(
    [
        FrequencyData(np.full(128, 1.0e6), fs, name="m"),
        FrequencyData(np.full(128, 1.1e6), fs, name="n"),
        FrequencyData(np.full(128, 2.1e6), fs, name="p"),
    ],
    p_lpsd,
)
print(trio.signs)
print(trio.name, trio.main.freq.mean())
```

The signs print as `[1 1 -1]`, the name as `(m,n,p)`, and the mean as `0.0`.

A companion of the wrong length raises `ValueError` naming `bsigs[i].total`. A `bsigs` sequence whose length is not three raises `ValueError` naming `bsigs`.

## Building an element directly

`TwoSignalsElement(freqs, fs, scaling=1.0, weights=None)` takes `freqs` of shape `(n_samples, 2)`, in hertz. `ThreeSignalsElement(freqs, fs, signs, scaling=1.0, weights=None)` takes shape `(n_samples, 3)` and a sign vector of length 3 whose entries are `-1` or `+1`. `fs` must be greater than 0. `scaling` is a finite dimensionless multiplier. `weights`, when passed, must match `freqs` exactly and be finite. `None` becomes an array of ones.

Both constructors set `freq` and `phase` immediately. Call `compute_all_spectrum(p_lpsd)` to fill the spectral attributes. An empty row count raises `ValueError`. So does a sign outside `{-1, +1}`.
