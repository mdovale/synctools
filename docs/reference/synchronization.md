# Synchronization

`Synchronization` runs the offset search and holds the result. `sync_signals` builds one for you. Construct it yourself when the carriers are already `FrequencyData` objects, when you need a cutoff other than 0.8 Hz, or when you want to skip the optimizer with `bypass=True`.

A positive timer offset advances that carrier. The shift in samples is the sample rate times the clock timer, and the timer includes the offset.

## Constructor

```text
Synchronization(
    combination,
    desync,
    fs,
    p_lpsd,
    model="total",
    domain="time",
    method="Powell",
    interp_order=121,
    n_trunc=150,
    lpf_cutoff=0.8,
    myfolder="/result_sync",
    name="",
)
```

`combination` is the function that turns a `(n_samples, n_signals)` frequency array and a weight array into one null, in hertz. `sync_signals` passes `combination_2sig`, or `combination_3sig` bound to the signs stored on the `ThreeSignals` object.

`desync` is the `TwoSignals` or `ThreeSignals` object from before the search. It is stored and used to decide how many carriers `processing` expects. Two carriers are required for a `TwoSignals` desync, three for a `ThreeSignals` desync.

`fs` is the sample rate in hertz, finite and greater than 0. `p_lpsd` is checked for the eight SpecKit keys at construction time. `model` and `domain` must be the same two strings `sync_signals` accepts.

`method` goes to `scipy.optimize.minimize`. This class defaults to `"Powell"`. `sync_signals` overrides that with `"Nelder-Mead"` unless you pass something else.

`interp_order` is a positive integer. `n_trunc` is a non-negative integer. It is checked against the carrier length later, inside `processing`, and has to be strictly less than half that length. Zero drops nothing.

`lpf_cutoff` is in hertz. It has to be finite, greater than 0, and strictly less than `fs / 2`. The constructor designs the filter immediately. The passband edge is `0.75 * lpf_cutoff` and the stopband edge is `1.25 * lpf_cutoff`, because the code sets the transition width to half the cutoff and then centers that transition on the cutoff. The taps are a Kaiser FIR from `build_kaiser_lpf_taps` with the default stopband attenuation of 1000 dB. At a cutoff of 0.8 Hz and a sample rate of 10 Hz the filter has 1729 taps. `lpf_taps` is the `(taps, [1])` pair that `scipy.signal.lfilter` expects. `lpf_size` is the number of taps.

`myfolder` is stored and is not read by any method. `name` is included in the log lines from `run_optimization`.

`design_filter_taps` rebuilds `lpf_taps` from the current `fs` and `lpf_cutoff`. The constructor calls it once.

## processing

```text
processing(ccs, init_offsets, weights="default", bypass=False)
```

`ccs` is the list of carriers. It must contain two or three objects, each with finite one-dimensional `total` and `tau` of equal length, and an `fs` that matches this object's `fs`. The length of the list has to match the combiner: two for a `TwoSignals` desync, three for a `ThreeSignals` desync. The carriers are deep-copied into `self.ccs` before anything is shifted.

`init_offsets` has one entry per carrier after the first, in seconds. `weights` is `"default"`, `None`, or a finite one-dimensional array with one weight per carrier. `"default"` and `None` become ones. Those weights are broadcast across samples when the null is formed.

`bypass=True` skips `scipy.optimize.minimize`, stores `optimization_result` as `None`, and still applies `init_offsets` and the truncation.

Each carrier with `clock_registered` True is passed through `timing_transformation`. Every carrier, including the reference, is then truncated by `n_trunc`. The offset vector applied there has one entry per registered clock, not per secondary. If no carrier has a clock, that length is 0. `processing` first accepts `init_offsets` of length `len(ccs) - 1`, and the later apply step rejects that vector when no clock is registered. The error is `ValueError: timer_offsets must have length 0 (number of secondary signals), got 1`. `sync_signals` avoids this by registering a clock on every secondary, using zeros when you do not pass `clock_refs`.

After the shifts, `generate_performances` fills the attributes below.

## The result

These attributes exist after `processing` returns.

| Attribute | Shape and units |
|-----------|-----------------|
| `timer_offsets` | `(n_secondaries,)`, seconds |
| `tau` | `(n_samples - 2 * n_trunc,)`, seconds, the reference's original sample times after the slice |
| `freq["time"]` | same length as `tau`, hertz, the null |
| `freq["asd"]` | `(n_freq,)`, Hz/√Hz, or an empty array if the spectrum was not computed |
| `phase["time"]` | same length as `tau`, radians, the running integral of `freq["time"]` |
| `phase["asd"]` | `(n_freq,)`, rad/√Hz |
| `fourier_freq` | `(n_freq,)`, hertz |
| `freq_filt` | same length as `tau`, hertz |
| `phase_filt` | same length as `tau`, radians |
| `TDIR_precision` | one float, seconds, or `nan` |
| `TDIR_residual_asd` | phase residual amplitude spectral density, rad/√Hz, or empty |
| `ccs` | the shifted, truncated carriers |
| `n_clocks` | how many of `ccs` had a clock |
| `is3S` | `True` when there are three carriers |
| `optimization_result` | the SciPy `OptimizeResult`, or `None` when `bypass` is true |
| `weights` | one weight per carrier |

`freq["time"]` depends on `model`. `"total"` combines `FrequencyData.total`. `"fluc"` combines `FrequencyData.fluc`, and subtracts `clock_correction_term` on clocked channels. `phase["time"]` is that combination integrated by `2 * pi / fs * cumsum(frequency)`. It is not the linearly detrended phase stored on `TwoSignals.main.phase`.

`freq_filt` is `freq["time"]` after a constant detrend and the low-pass filter. `phase_filt` is `phase["time"]` after a linear detrend and the same filter. The filter warmup is left in these arrays. The optimizer's time-domain cost crops that warmup. `generate_performances` does not.

`fourier_freq` is `None` and the densities are empty when the truncated null is shorter than 100 samples, or when SpecKit returns an empty spectrum. In that case `TDIR_precision` is `nan` and `TDIR_residual_asd` is empty.

On the [home example](../index.md), `timer_offsets[0]` is 0.12392578124999923 s, `freq["time"]` has length 160, the spectrum has 9 bins starting at 0.0625 Hz, `tau` runs from 2.0 s to 17.9 s, and `TDIR_precision` is 0.0010140250477146436 s.

## The cost

`run_optimization` calls `scipy.optimize.minimize` on `f_timer_offset`, starting at `init_offsets`. The method is `self.method`. The result is stored on `optimization_result`. A failed `OptimizeResult.success` is logged as a warning, and the offsets are still used. Offsets that are not finite raise `ValueError`.

`f_timer_offset(param, ccs)` returns a float. In the time domain it shifts a copy of the carriers, integrates the null to phase, removes a linear trend, low-pass filters, drops five filter lengths at the start and one at the end, and returns the mean square of what remains, in rad². In the frequency domain it computes the phase amplitude spectral density and returns the square of `integral_rms` over `[0, lpf_cutoff]`. That integral is the band-limited variance of the phase, in rad².

A trial that raises `ValueError`, `ZeroDivisionError`, or `FloatingPointError` returns `1e10`. So does a trial whose filtered phase is empty, whose spectrum is empty, or whose cost is not finite. The winning offsets are applied again after the search, outside that catch, so an error in the final apply propagates.

## TDIR

`compute_tdir_accuracy(frfr, ccs, combi_asd, factor=None, test_freq=None)` estimates a residual delay.

`frfr` and `combi_asd` are the Fourier frequencies and the combination phase amplitude spectral density, same length, finite. `test_freq` picks the bin nearest that frequency in hertz. `None` uses the bin where `combi_asd` is smallest.

`factor` defaults to `sqrt(n_clocks)`. Pass a positive finite float to override it. The reference carrier's spectrum is computed if `ccs[0].asd` is still `None`. The precision is

```text
arcsin(combi_asd[k] / (2 * factor * input_phase_asd[k])) / (pi * frfr[k])
```

with `input_phase_asd = ccs[0].asd / ccs[0].fourier_freq`. The result is in seconds. The residual spectrum is `factor * |exp(-2 * pi * i * f * precision) - 1| * input_phase_asd`, evaluated with `expm1` so a tiny delay stays finite.

The method returns `(nan, empty)` when `factor` is 0, the input spectrum is empty, a denominator or a Fourier bin is 0, or the arcsin argument falls outside `[-1, 1]`. It returns `(nan, nan-filled array)` when the bin index does not exist on the input spectrum. `generate_performances` calls this with the defaults and stores the pair on `TDIR_precision` and `TDIR_residual_asd`.

## The other methods

`update_timer_and_time_stamping_and_truncation(ccs, timer_offsets="default", shifts="default")` applies offsets in place to the list you pass. `"default"` reuses `self.timer_offsets` and computes the shifts from the clocks. `shifts` can instead be a list of sample-shift arrays, one per registered clock, of the same length as that carrier. `model="total"` uses Doppler type `"total"`. `model="fluc"` uses Doppler type `"fit"`.

`IO_compute_TDIR_output(ccs, skip_asd_computation=False)` chooses `total` or `fluc` as above, stacks the carriers, and calls `compute_TDIR_output`. `skip_asd_computation=True` returns Fourier frequencies as `None` and densities as `None`. The time series are still filled. The time-domain cost uses that skip.

`compute_TDIR_output(ccs, skip_asd_computation=False)` expects `ccs` as a finite two-dimensional array with one column per weight. It applies `self.combination`, integrates the null to phase, and, unless skipped, estimates the spectrum. A null shorter than 100 samples returns the time series and empty spectral arrays. A SpecKit failure does the same and logs a warning. The phase density is the frequency density divided by the Fourier frequency. If a Fourier bin is not positive, the method logs a warning and estimates the phase spectrum from the phase time series instead.

`generate_performances` is what `processing` calls last. It fills `fourier_freq`, `freq`, `phase`, the two filtered series, the TDIR attributes, and then calls `compute_timer_deviation_error` on every registered clock.
