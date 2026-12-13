# Conversions

The root package exports two converters. Both live in `synctools.auxiliary` and are re-exported because `TwoSignals` and `ThreeSignals` use the first one for `main.phase`.

```text
convert_frequency_to_detrended_phase_in_time(data, fs)
convert_phase_to_frequency_in_time(data, fs, prepend=np.nan)
```

## Frequency to residual phase

`data` is a one-dimensional frequency in hertz. Every sample has to be finite. An empty array returns an empty `float64` array. `fs` is the sample rate in hertz and must be finite and greater than 0. The message for a bad rate is `ValueError: Sampling rate fs must be > 0`.

The conversion subtracts the mean frequency, then integrates

```text
phase = (2 * pi / fs) * cumsum(frequency_without_mean)
```

A series of one sample then has its mean removed and is returned. A longer series is passed through `scipy.signal.detrend` with `type="linear"`. The result is in radians, and its mean is zero up to roundoff.

A constant frequency has nothing left after the mean is removed, so the phase is all zeros. Differentiating that phase does not restore the constant. The constant was the part the converter removed.

```python
import numpy as np
from synctools import (
    convert_frequency_to_detrended_phase_in_time,
    convert_phase_to_frequency_in_time,
)

phase = convert_frequency_to_detrended_phase_in_time(np.ones(100), fs=10.0)
recovered = convert_phase_to_frequency_in_time(phase, fs=10.0)
print(np.max(np.abs(phase)))
print(np.isnan(recovered[0]), np.nanmax(np.abs(recovered)))
```

Both numeric prints are `0.0`, and `recovered[0]` is `nan`.

A tone of `1 + 0.01 * sin(2 * pi * 0.01 * t)` at 10 Hz, 200 samples long, comes back with a phase mean of about `2e-17` radians. That is the same linear detrend, applied to a series that still has a fluctuation.

## Phase to frequency

`data` is a one-dimensional phase in radians and must be finite. `fs` follows the same rule as above. `prepend` is the value `numpy.diff` inserts before the first sample. The default is `nan`, so the first output sample is `nan` and the returned length matches the phase.

```text
frequency = diff(phase, prepend=prepend) * fs / (2 * pi)
```

The unit is hertz. Samples after the first are the phase advance per sample, converted back to frequency. They follow whatever phase you pass in. Fed the residual phase from the other converter, they are the frequency of that residual, which has had its mean removed.

`prepend` is not checked for finiteness. Passing a finite `prepend` fills the first sample instead of leaving `nan`. The phase array itself still has to be finite. A phase that already contains `nan` raises `ValueError: data must contain only finite values`.
