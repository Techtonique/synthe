# History

## Unreleased

* `MixedPCARVFLSimulator`: PCARVFLSimulator for mixed continuous / integer /
  categorical DataFrames (one-hot + FAMD block weighting, residual-argmax
  decoding, NaN as a level, dtypes preserved, optional log transform of
  skewed positive columns, `latent_noise` smoothed bootstrap in latent space
  to limit copying of training rows).
* `mixed_adequacy_report`: marginal (TVD, chi-square), association (Cramér's V,
  correlation ratio), joint (MMD, energy) and novelty (exact-copy rate,
  distance to closest record) diagnostics for mixed data.

## 0.1.0 (2025-09-27)

* First release on PyPI.
