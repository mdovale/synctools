# synctools

synctools lines up frequency recordings that should cancel. You give it two copies of one measurement, or three measurements that form a null, and it searches for the time offsets that make the combination small.

Every series is a one-dimensional array of frequency samples in hertz, taken at one common sample rate. The first series is the time reference. Each later series is shifted onto that reference. A differential clock, if you have one, rides along with the shift. The usual way in is [`sync_signals`](reference/sync.md).

## Install

```bash
pip install synctools
```

The package needs Python 3.10 or newer, together with NumPy, SciPy, SpecKit, and pytdi.

## A worked example

This example delays a second copy of a synthetic residual by 0.1234 seconds, then asks for that delay back. The samples are hertz. Here they are standard normal draws with a standard deviation of 1 Hz, so the series is a residual rather than a megahertz carrier. `pytdi.dsp.timeshift` is the same interpolator the library uses when it applies an offset. A negative shift delays the series. A positive shift advances it.

The search runs in the frequency domain. That cost is a spectrum of the residual phase, and a few hundred samples are enough for it. The time-domain cost needs a much longer record, because it low-pass filters the phase and then drops several filter lengths of warmup. At the default cutoff of 0.8 Hz and a sample rate of 10 Hz, that warmup is 10374 samples after truncation.

`n_truncate=20` drops 20 samples at each end after the shift, which removes the edge of the interpolator. `init_offsets` is only the starting guess, in seconds. One guess is required for two series, because only the second series moves.

```python
import numpy as np
from pytdi.dsp import timeshift
from synctools import sync_signals

fs = 10.0
n_samples = 200
true_offset = 0.1234

np.random.seed(42)
reference = np.random.randn(n_samples)
secondary = timeshift(reference, -true_offset * fs)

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

unsynced, synced = sync_signals(
    [reference, secondary],
    fs=fs,
    p_lpsd=p_lpsd,
    init_offsets=[1.0],
    model="fluc",
    domain="freq",
    method="Nelder-Mead",
    interp_order=121,
    n_truncate=20,
)

print(synced.timer_offsets[0])
```

On this seed the print is `0.12392578124999923`. The planted delay was 0.1234 seconds, so the miss is about half a millisecond. SciPy reports success after 32 evaluations of the cost.

`unsynced` is a [`TwoSignals`](reference/combinations.md) object built before any shift. Its null is `unsynced.main.freq`, in hertz, one sample per input sample. `synced` is a [`Synchronization`](reference/synchronization.md) object. `synced.timer_offsets` has shape `(1,)` and is in seconds. `synced.freq["time"]` is the null after the shift and the truncation, shape `(160,)`, in hertz. `synced.freq["asd"]` is the amplitude spectral density of that null, shape `(9,)`, in Hz/√Hz. `synced.tau` still carries the original sample times, so it runs from 2.0 s to 17.9 s rather than restarting at zero. `synced.TDIR_precision` on this run is 0.0010140250477146436 seconds.

`p_lpsd` is forwarded to SpecKit. Every key in that dictionary is required. The numbers above are the ones the synctools tests use. The [synchronizing signals](reference/sync.md) page lists the keys and what happens when one is missing.

`model="fluc"` builds the null from each series after its mean is removed. `sync_signals` always fits that mean with a polynomial of order 0. There is no argument for a higher order. A linear drift therefore stays inside the fluctuation.

## Read next

The [reference](reference/index.md) covers every name exported from `synctools`.

The repository also has notebooks under `notebooks/` and a Moku acquisition script at `examples/moku.py`. Those files are examples. They are not part of the import list.
