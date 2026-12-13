# FrequencyData

`FrequencyData` is one frequency series. It keeps the samples you pass, a polynomial fit of those samples, and the residual. Arithmetic returns a new object. Time-stamping and truncation change the object in place.

## Creating one

```text
FrequencyData(main_tot, fs, name="y", order=0)
```

`main_tot` is a non-empty one-dimensional array of finite frequencies, in hertz. It is copied. `fs` is the sample rate in hertz and must be finite and greater than 0. `name` is stored as given and is used when a `TwoSignals` or `ThreeSignals` builds its label. `order` is a non-negative integer and must be strictly less than the number of samples. Order 0 fits the mean. Order 1 fits a line. Higher orders go to `numpy.polyfit`.

After construction:

| Attribute | Meaning |
|-----------|---------|
| `total` | Copy of `main_tot`, shape `(n_samples,)`, hertz |
| `fit` | Polynomial evaluated on `tau`, same shape, hertz |
| `fluc` | `total - fit`, then shifted so its mean is zero, hertz |
| `p_fit` | Coefficients, highest degree first, shape `(order + 1,)` |
| `tau` | `arange(n_samples) / fs`, seconds |
| `fs`, `name`, `order` | The arguments, after validation |
| `clock_registered` | `False` until `register_differential_clock` |
| `fourier_freq`, `asd` | `None` until `compute_spectrum` |

For order 0, `p_fit` is a one-element array holding the mean, in hertz. For order 1, `p_fit[0]` is the slope in Hz/s and `p_fit[1]` is the intercept in hertz. `numpy.polyfit` writes the highest power first at every order.

A series that is not one-dimensional raises `ValueError` and includes the shape. An empty series, a non-finite sample, a sample rate that is not positive, or an order that is out of range does the same.

This line is 1e6 Hz plus 1e-3 Hz/s. The fitted coefficients are `9.99999924e-4` and `1.00000000e6`. The residual mean is numerical noise around `1e-25` Hz.

```python
import numpy as np
from synctools import FrequencyData

fs = 10.0
t = np.arange(200) / fs
beat = FrequencyData(1e6 + 1e-3 * t, fs, name="beat", order=1)
print(beat.p_fit)
print(beat.fluc.mean(), beat.tau[1])
```

`tau[1]` is `0.1` seconds.

## Arithmetic

Adding or subtracting two `FrequencyData` objects requires the same length and the same `fs`. The sample rates are compared with exact equality. The result is a new `FrequencyData` of the summed or differenced totals, using the left operand's `name`, `fs`, and `order`, and the polynomial is fitted again.

A real scalar can be added or subtracted on either side, and it can multiply a series on either side. Division is by a real scalar. Division by zero raises `ZeroDivisionError`. Multiplying two `FrequencyData` objects raises `TypeError`.

```python
import numpy as np
from synctools import FrequencyData

fs = 10.0
first = FrequencyData(np.full(100, 1e6), fs)
second = FrequencyData(np.full(100, 2e6), fs)
print((first + second).total[0])
print((first * 2).total[0])
print((3e6 - first).total[0])
```

Those prints are `3000000.0`, `2000000.0`, and `2000000.0`.

## Spectrum

`compute_spectrum(p_lpsd)` sets `fourier_freq` and `asd` from the total series, in hertz and Hz/√Hz. The polynomial residual is not what gets transformed. SpecKit still detrends each segment using `p_lpsd["order"]`. The required keys are the same eight keys `sync_signals` demands. Missing keys raise `ValueError`. A series shorter than `Lmin`, or a SpecKit failure, leaves both arrays empty and logs a warning.

The [home example](../index.md) dictionary is a valid `p_lpsd`. On 128 constant samples at 10 Hz, with that dictionary, `compute_spectrum` returns 9 bins and the first Fourier frequency is 0.078125 Hz. `TwoSignals` in the [combinations](combinations.md) page shows that call on a null rather than on one carrier.

## Clock registration and time-stamping

`register_differential_clock(clock)` deep-copies a `Clock` onto `diff_clock` and sets `clock_registered` to `True`. Anything that is not a `Clock` raises `ValueError`. If the clock's `primary_stamped` is `True`, `timer_type` becomes `"raw"` and `clock_sign` becomes `-1`. If it is `False`, `timer_type` becomes `"inv"` and `clock_sign` becomes `+1`. The default `Clock` is primary-stamped, so a clock you attach without changing that flag uses the raw timer and a clock sign of -1.

`timing_transformation` shifts this series onto the primary clock. It requires a registered clock. Without one it raises `ValueError: A differential clock must be registered before timing_transformation`.

```text
timing_transformation(
    fs,
    timer_offset=0.0,
    interp_order=121,
    n_trunc=150,
    Doppler_type="total",
    shifts=None,
)
```

`fs` has to be finite and greater than 0. `timer_offset` is added to the clock, in seconds. `None` is treated as 0. `interp_order` is a positive integer. `n_trunc` is a non-negative integer strictly less than half the current length. `Doppler_type` is `"total"` or `"fit"`. `shifts`, when you pass it, is a finite one-dimensional array of sample shifts with the same length as `total`, and then `timer_offset` is ignored.

When `shifts` is omitted, the sample shifts are `fs * clock.tshift.total[timer_type]` after the offset is added. A primary-stamped clock uses Doppler factor `1 + clock.rd.total` or `1 + clock.rd.fit`. A clock that is not primary-stamped is shifted first, and the factor is the reciprocal of `1 +` that same field. A zero in the denominator raises `ZeroDivisionError`.

The series is then multiplied by the Doppler factor and passed through `time_stamping`. The clock and this series are both truncated. `clock_correction_term` is

```text
fit * clock_sign * clock.rd.fluc / (1 + clock_sign * clock.rd.fit)
```

in hertz. A zero denominator there also raises `ZeroDivisionError`.

A zero clock and a zero offset leave the interior samples equal to the original carrier. With 80 samples, `interp_order=5`, and `n_trunc=4`, 72 samples remain and `clock_correction_term` is 0.

```python
import numpy as np
from synctools import Clock, FrequencyData

fs = 10.0
series = FrequencyData(np.full(80, 1e6), fs, name="sec")
series.register_differential_clock(Clock(FrequencyData(np.zeros(80), fs)))
original = series.total.copy()
series.timing_transformation(
    fs=fs,
    timer_offset=0.0,
    interp_order=5,
    n_trunc=4,
    Doppler_type="fit",
)
print(series.total.size, np.allclose(series.total, original[4:-4]))
```

`time_stamping(shifts, factor=1.0, order=121)` multiplies `total`, `fit`, and `fluc` by `factor` after a pytdi Lagrange shift. `shifts` is in samples and must match the current length. `factor` is a finite scalar or a finite array of that same length. `order` is a positive integer. `tau` is left unchanged. This method does not require a clock.

`truncation(n_trunc)` drops `n_trunc` samples from both ends of `tau`, `total`, `fit`, and `fluc`. Zero is a no-op. A value greater than or equal to half the length raises `ValueError`. The polynomial coefficients are not refitted.

`fit_frequency(tau, data, order=0)` is the static fitter the constructor uses. It returns `(data_fit, p_fit)`. `tau` and `data` must be finite, one-dimensional, and the same length. Order 0 returns the mean and a one-element coefficient array. A larger order uses `numpy.polyfit`.
