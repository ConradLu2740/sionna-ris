# Golden fixture provenance

## What this is

`zy_lwd_v1.npz` is a one-time extraction from the zy-lwd reference project
(`C:\ai-workspace\qoder\zy-lwd\sensing_reconstruction`), the analytic
pipeline behind the IRS-assisted point-cloud reconstruction paper. The
sionna-ris golden tests compare the module against it; CI consumes only
the npz, never the reference project.

## Extraction

- Date: 2026-11-29
- Command: `python tools/extract_golden.py` (system Python 3.11.9,
  torch 2.7.0+cu128; `precompute_ch4` run on CPU)
- Reference code state: `data_ch4.py` / `occlusion.py` / `setup.py` as of
  2026-11-29 (uncommitted working tree of the reference project)

## Scene and inputs

- Scene 0: voxels `notes/ch4_rois_6464_uint8.pt[0]` (16x16x16 ROI grid,
  unit centers 0.1 m spacing, span [0.1, 1.6]^3)
- Occlusion masks: `notes/ch4_masks_6464_packed.npz` scene 0, bit-unpacked
  (keys A_S, S_A, S_R, R_S, A_R)
- Phase schedule: `core/runs_template_ceiling_seed21/template.pth`, key
  `phis`, shape `[7, 32]` — the REAL paper schedule; frame 0 is all-zero
  by convention, giving `[8, 32]` (the paper's "224 phase values" are the
  7 non-zero frames). This is the same template that built the paper's
  condition cache.
- Transmit signal: `X = ones(12,1)/4 * 8.2337` (complex64), as in
  `scripts/_build_cond_cache.py`.

## Conventions (signal_y_batch)

- AP-to-IRS legs (`A_R`, `R_A`) are UNMASKED (`data_ch4.py:170-171`)
- IRS-to-ROI legs (`S_R`, `R_S`) are masked by `v["S_R"]` (`:167-168`)
- Amplitude law `sqrt(0.1) * exp(+j*2*pi*d/0.01) / d` (`data_ch4.py:33-37`)
- The fixture's `cond_feature` stores the NOISELESS observation. The
  reference condition cache (`notes/_probe_t2_cond.pt`) is noisy by
  design: `_build_cond_cache.py:58` calls `signal_y_batch` without
  `add_noise=False`, so its `y` carries noise with std sqrt(0.01) = 0.1.

## Cross-check against the reference condition cache

`tr[0, 0]` of `notes/_probe_t2_cond.pt` vs the fixture's frame-0 feature:

- X and phi parts: max |diff| = 0.0 (bit-exact)
- y part: diff mean +4.4e-03, std 0.109, consistent with the 0.1 noise std

## npz keys

| key | shape | meaning |
|---|---|---|
| `panel_centers` | [2,3] | panel centers [1,2,1.5], [-1,-1,1.5] |
| `aps` | [12,3] | 3 APs x 4 antennas |
| `roi_centers` | [4096,3] | ROI unit centers |
| `irs_elements` | [32,3] | 2 panels x 16 elements (panel 0 = first 16) |
| `phase_schedule` | [8,32] | frame 0 zeros + 7 template frames |
| `A_R_raw` | [32,12] | AP-to-element link, unmasked |
| `S_R_raw` | [4096,32] | element-to-ROI link, unmasked |
| `S_R_masked` | [4096,32] | element-to-ROI link, masked (pipeline口径) |
| `v_S_R` | [4096,32] | the mask itself |
| `expected_H_t0` | [4096,12] | composed two-hop, frame 0 (all-zero phases), panel 0, unmasked |
| `expected_H_t1` | [4096,12] | composed two-hop, frame 1 (first non-zero frame), panel 0, unmasked; pins the phase-sign convention |
| `cond_feature` | [80] | noiseless frame-0 condition feature |

## Integrity

`sha256(zy_lwd_v1.npz) = e8b7518da6bb4658251c09eb93703a3c4eec0cecd32bc3fbd541565affe12aaf`

Re-running the extractor rewrites the npz (zip timestamps), so the hash
changes even with identical data; compare it after a deliberate re-extract
to detect unintended fixture drift.

## Reproduce

```bash
python tools/extract_golden.py            # needs the zy-lwd project
pytest tests/golden/ -v -s                # consumes only the npz
```
