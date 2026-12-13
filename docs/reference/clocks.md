# Clock and TimerData

A `Clock` is a fractional-frequency measurement and the timer obtained by integrating it. `sync_signals` builds one clock per secondary series and registers it on that series. `TimerData` is the integrator. You can construct either object on its own.

The fractional frequency is dimensionless. A constant `1e-12` integrates to a timer that grows by `1e-12` seconds per second of data. The carrier frequency, in hertz, lives on a `FrequencyData`. The clock does not.

## TimerData

```text
TimerData(rd, fs, sign=-1, offset=0.0, skip_error_computation=False)
```

`rd` must look like a `FrequencyData`: finite one-dimensional `tau`, `total`, `fit`, and `fluc`, all the same length, plus `order` and `p_fit` of length `order + 1`. `fs` is the sample rate in hertz, finite and greater than 0. It is the rate used for the integral. It is not read from `rd.fs`.

`sign` is exactly `-1` or `+1`. The default is `-1`, which flips the integral. `offset` is a finite number of seconds added to the raw timer and to the fitted raw timer. It is not added to the fluctuation timer.

`skip_error_computation=False` calls `compute_timer_deviation_error` before the constructor returns. `True` leaves `timer_dev_err` unset.

The raw timer is the cumulative sum

```text
cumsum(sign * fractional_frequency) / fs + offset
```

Sample 0 includes the first frequency sample, so a constant fractional frequency `y` and `sign=+1` gives `raw[i] = (i + 1) * y / fs + offset`. The keys `"raw"` and `"inv"` exist on `total`, `fit`, and `fluc`.

`"inv"` starts from `pytdi.dsp.calculate_advancements` of the raw total. That advancement is then fitted with a polynomial whose order is `rd.order + 1`. `p_fit_inv` holds those coefficients, highest degree first. `fluc["inv"]` is the advancement minus that fit. `p_fit_model` is `rd.p_fit` with a zero appended, which is the coefficient array the deviation model integrates.

`fit_timer(tau, data, order=0)` is the static polynomial fit used for the inverse timer. Order 0 returns the mean. The arguments follow the same finite, one-dimensional, equal-length rules as `FrequencyData.fit_frequency`.

`convert_frac_frequency_to_time(data, fs, zeroed=False)` is the static cumulative sum above, without a sign argument. `data` is the fractional frequency. `zeroed=True` subtracts the first sample after the sum.

`inverse_timer_wo_large_offset(data, fs, interp_order=5, delta=1e-12, maxiter=100)` subtracts `data[0]`, calls `calculate_advancements`, and adds `data[0]` back. `interp_order` and `maxiter` are positive integers. `delta` is a positive finite convergence threshold passed through to pytdi. The result is in seconds.

`compute_timer_deviation_error(fs)` sets `timer_dev_err` to a dictionary with two arrays, each the same length as `tau`, in seconds:

- `"estimate"` is `inverse_timer_wo_large_offset(total["raw"]) - total["raw"]`
- `"model"` is the deterministic approximation from `model_timer_deviation_error` on the integrated polynomial

`truncation(n_trunc)` drops `n_trunc` samples from both ends of `tau`, of every `"raw"` and `"inv"` array, and of both deviation-error arrays when they exist. Zero is a no-op. A value greater than or equal to half the length raises `ValueError`.

The series below is a constant fractional frequency of `1e-12` at 1 Hz, with `sign=+1`. The raw timer starts at `1e-12` seconds. The last sample is `5.000000000000006e-11` seconds, from 50 steps of `1e-12`. The default sign of `-1` would negate the timer. Both deviation-error arrays are 0 at the first sample for this constant.

```python
import numpy as np
from synctools import FrequencyData, TimerData

frac = FrequencyData(np.full(50, 1e-12), fs=1.0)
timer = TimerData(frac, fs=1.0, sign=1, offset=0.0)
print(timer.total["raw"][0], timer.total["raw"][-1])
print(timer.timer_dev_err["estimate"][0], timer.timer_dev_err["model"][0])
```

`sign=0`, a non-positive `fs`, or a `FrequencyData` whose `p_fit` length does not equal `order + 1` raises `ValueError`.

## Clock

```text
Clock(rd, timer_offset=0.0, timer_sign=1, primary_stamped=True, name="diff_clock")
```

`rd` is deep-copied. It needs the `FrequencyData` attributes `total`, `fit`, `fluc`, `tau`, `fs`, `order`, and `p_fit`, plus callable-looking `time_stamping` and `truncation` attributes. A plain object raises `ValueError` listing the missing names.

`timer_offset` is a finite number of seconds. `timer_sign` is exactly `-1` or `+1`. The default is `+1`, which is the opposite of `TimerData`'s default sign. `primary_stamped` has to be a real `bool`. `name` has to be a `str`.

`tshift` is the `TimerData` built from the copy, using `rd.fs`, `timer_sign`, and `timer_offset`. Replacing `rd` yourself does not refresh `tshift`. Use the methods below.

`add_timer_offset(addition)` adds a finite number of seconds to `timer_offset` and rebuilds `tshift` with `skip_error_computation=True`. After that, `timer_dev_err` is absent until something calls `compute_timer_deviation_error`. `Synchronization.generate_performances` does that call for clocks it owns.

`time_stamping(shifts, factor=1.0, order=121)` forwards the arguments to `rd.time_stamping` and rebuilds `tshift` the same way, again without the deviation-error arrays. `shifts` must match the frequency series. `order` has to be a positive integer.

`truncation(n_trunc)` checks that `rd` and `tshift` still have the same length, then truncates both. The rules match `TimerData.truncation`.

A clock of zeros with a 1 microsecond offset stores that offset in the raw timer. The first sample is `1e-6` seconds.

```python
import numpy as np
from synctools import Clock, FrequencyData

clock = Clock(
    FrequencyData(np.zeros(50), fs=10.0),
    timer_offset=1e-6,
    name="diff",
)
print(clock.primary_stamped, clock.timer_sign)
print(clock.tshift.total["raw"][0])
```

`primary_stamped` prints `True` and `timer_sign` prints `1`.

Register the clock on a carrier with `FrequencyData.register_differential_clock`. That copies the clock again. How the raw and inverse timers are chosen during a shift is described on the [FrequencyData](frequency.md) page.
