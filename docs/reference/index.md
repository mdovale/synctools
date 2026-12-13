# synctools reference

These notes describe the names a caller gets from `import synctools`, the units those calls use, and the errors the functions actually raise. The behavior below is the behavior in `synctools/` and in `tests/`.

## Goal

Give a reader one place to call the library without opening the source. Each page says what a call does, what the arguments mean, what shape and units come back, and which exceptions are raised.

## Scope

In:

- `sync_signals` and `sync_multiple_twosignals`
- `Synchronization`, the object those functions return
- `FrequencyData`, `TimerData`, and `Clock`
- `TwoSignals` and `ThreeSignals`, including the `.main` combination they store
- `convert_frequency_to_detrended_phase_in_time` and `convert_phase_to_frequency_in_time`

Out:

- helpers in `synctools.auxiliary` that are not re-exported from the root package
- `examples/moku.py` and the notebooks
- functions whose names start with an underscore

`synctools/__init__.py` and `synctools/auxiliary.py` both still describe the auxiliary helpers as provisional. This reference follows that boundary. The two converters above are the auxiliary functions the root package re-exports, so they are included.

## Behavior and conventions

`import synctools` loads NumPy, SciPy, SpecKit, and pytdi. It exports the ten names in `synctools.__all__`:

| Name | Role |
|------|------|
| `sync_signals` | Search offsets for two or three series |
| `sync_multiple_twosignals` | Repeat the two-series search against one reference |
| `Synchronization` | The search, and the result object |
| `FrequencyData` | One frequency series, split into a polynomial and a residual |
| `Clock` | A differential clock and the timer derived from it |
| `TimerData` | Integral of a fractional frequency |
| `TwoSignals` | Null of two series, before a search |
| `ThreeSignals` | Null of three series, before a search |
| `convert_frequency_to_detrended_phase_in_time` | Residual phase, in radians |
| `convert_phase_to_frequency_in_time` | Derivative of a phase, in hertz |

Frequency arrays passed to `sync_signals` are in hertz. `fs` is the sample rate in hertz and must be greater than 0. Time offsets are in seconds. Phase is in radians. A frequency amplitude spectral density is in Hz/√Hz. A phase amplitude spectral density is in rad/√Hz, and the code forms it by dividing the frequency density by the Fourier frequency.

A clock reference is a fractional frequency. The Doppler factor is `1 + clock`, or the reciprocal of that, so a value of `1e-9` scales the carrier by about one part per billion. Comments in the source also call this array hertz. The arithmetic adds it to 1.

`TDIR_precision` is a time in seconds. The implementation computes `arcsin(argument) / (pi * f)` and passes that number to the delay factor as a delay. Some docstrings in the source call the same attribute dimensionless. The formula and the delay factor are in seconds.

`p_lpsd` is a dictionary that `sync_signals` checks and then forwards to `speckit.compute_spectrum`. These keys must be present, or the call raises `ValueError` before any optimization:

| Key | What SpecKit does with it |
|-----|---------------------------|
| `olap` | Fractional overlap. The string `"default"` asks SpecKit to pick the overlap from the window. |
| `bmin` | Minimum fractional bin number. |
| `Lmin` | Minimum segment length, in samples. |
| `Jdes` | Desired number of frequency bins. The spectrum can come back with a different count. |
| `Kdes` | Desired number of averaged segments. |
| `order` | Polynomial order removed from each spectral segment. Allowed by SpecKit: -1, 0, 1, 2. |
| `win` | Window. `"Kaiser"` selects the Kaiser window. |
| `psll` | Kaiser peak sidelobe level, in dB. |

synctools does not fill in SpecKit's defaults. A missing key is an error. The values in the [home example](../index.md) are the dictionary in `tests/conftest.py`.

Inside `sync_signals`, each input array becomes a `FrequencyData` with polynomial order 0. That order is fixed. `p_lpsd["order"]` is a separate detrend, applied by SpecKit to each spectral segment, and it does not change the time-domain polynomial.

`model` is `"total"` or `"fluc"`. `"total"` builds the null from `FrequencyData.total` and uses the clock's total fractional frequency in the Doppler factor. `"fluc"` builds the null from `FrequencyData.fluc`, subtracts `clock_correction_term` on every channel that has a clock, and uses the clock's polynomial fit in the Doppler factor. The default in `sync_signals` is `"total"`.

`domain` is `"time"` or `"freq"`. `"freq"` minimizes the square of the band-limited RMS of the phase amplitude spectral density, from 0 Hz to the low-pass cutoff. `"time"` minimizes the mean square of the filtered, linearly detrended phase. The default is `"time"`. The time-domain score discards five filter lengths at the start of the series and one filter length at the end. With the default cutoff of 0.8 Hz and `fs` of 10 Hz, the Kaiser filter has 1729 taps, so the phase series after truncation has to be longer than 10374 samples. A shorter series is scored as `1e10` on every trial, and the offset stays at the initial guess.

The low-pass cutoff is 0.8 Hz. `sync_signals` does not expose it. `Synchronization` rejects a cutoff that is not strictly below `fs / 2`, so a call with `fs` of 1 Hz raises `ValueError: lpf_cutoff (0.8) must be < fs/2 (0.5)`. The sample rate has to be greater than 1.6 Hz.

Spectra are one-sided amplitude spectral densities. `synctools.auxiliary.spectra` takes the square root of SpecKit's `Gxx` after replacing negative values with zero. Fourier frequencies and densities that come back empty are a logged warning from that helper: the series was empty, shorter than `Lmin`, or SpecKit raised `ValueError`, `ZeroDivisionError`, or `FloatingPointError`. They are not a second exception from `spectra` itself.

## Algorithm

`sync_signals` builds one `FrequencyData` per input, attaches a `Clock` to every series except the first, and forms the unsynchronized null (`TwoSignals` or `ThreeSignals`). It then constructs a `Synchronization` and minimizes the null. The first series is only truncated. Each later series is time-shifted by its clock timer, scaled by the Doppler factor, and then truncated by the same number of samples.

`sync_multiple_twosignals` repeats that two-series search. The first array is the reference every time. Offsets of different secondaries are not solved together.

## Key files

| Area | Page | Module |
|------|------|--------|
| Entry points | [sync.md](sync.md) | `synctools/synchronization.py` |
| Search and result | [synchronization.md](synchronization.md) | `synctools/synchronization.py` |
| One frequency series | [frequency.md](frequency.md) | `synctools/frequency.py` |
| Clock and timer | [clocks.md](clocks.md) | `synctools/clock.py`, `synctools/timer.py` |
| Null combinations | [combinations.md](combinations.md) | `synctools/signals.py` |
| Phase conversion | [conversions.md](conversions.md) | `synctools/auxiliary.py` |

## Related docs

`README.md` is the short overview in the repository. Where it disagrees with these notes, the code and the tests decide. One such disagreement is the unit of `TDIR_precision`, which these notes take from the formula in `compute_tdir_accuracy`.
