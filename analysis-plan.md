# Analysis plan: eyewall-analysis-testing

## Objectives
- Main hypothesis: CRL eyewall slope differs from TDR eyewall slope (CRL samples lower heights, likely boundary-layer influenced; different remote-sensing technique).
- Secondary: environmental shear and other factors affect CRL or TDR tilt.
- Representativeness: how representative is the CRL sample of all NOAA P-3 TDR data (TC-RADAR)?
- Updated TDR eyewall-slope climatology (Hazelton's work is >10 years old).
- Targets: GRL paper (4 figures) on CRL results; possibly a second paper on the TDR climatology.
- Timeline: a couple of months.

## Ground rules
- Code: `code/eyewall-analysis-testing/`; figures: `figures/eyewall-analysis-testing/`; small temporary data: `data/eyewall-analysis-testing/`.
- Old code (`code/eyewall-old/`) is read-only reference; do not edit its paths. Old data is read-only input.
- One `run.py` drives all tests; helpers live in the same folder. All options live in `config.yaml` (or the header of `run.py`).
- New paths in the testing folder may be flexible (config-driven, no hard-coded user paths in helpers).
- Each phase ends with a validation gate: rebuild, diff against old output, and plot. Check that calculations are correct independent of plotting.
- Commit only when asked.
- Slopes are stored as dr/dz in km/km, with one consistent unit convention.
- Defaults: swath product primary (merge optional); dBZ for CRL comparisons, vmax and other fields for climatology; inclusive CRL limits are truth; include single, partial and multiple eyewalls (flagged); manual CRL limits; AIC for fit selection (default; revisit).

## Data locations
- Full TC-RADAR outputs: `data/eyewall-analysis-full-tc-radar/`
- Original TC-RADAR: `data/eyewall-analysis-old/tcradar-updated/`
- Raw CRL/TDR files and metadata: `backup-full-2025-07-27/all-research/data-creation-winter-2026/` (data-all-radial-legs, data-metadata, data-crl, data-original)
- Existing metadata is trusted for now (expensive to rebuild); only eyewall limits and slopes are rebuilt. Save new metadata to the testing data folder.

## Phase 0: Scaffold
- `run.py`, `config.yaml`, `helpers/` (io, limits, slopes, fits, plots).
- Config: data paths; product (swath/merge); tdr_field (dbz/vmax); CRL and TDR height ranges (TDR separately for CRL comparison, 2-5 km, and climatology, 2-8 km); dbz_cutoff (20); eyewall-flag inclusion; limits_version (inclusive/exclusive); fit type (linear/exponential/both); output dirs.
- Gate: `run.py` loads the old metadata and `tdr_crl_tcradar_slopes.pkl` without errors.

## Phase 1: Eyewall limits to CSV (CRL)
- Convert hard-coded lists in `eyewall_metadata_crl_limits.py` to `crl_eyewall_limits.csv`.
- Keep inclusive and exclusive limits at original precision. Columns: flight, leg index, leg file, inner, outer, version, flag (single/partial/multiple), notes.
- Seed flags from `eyewall-analysis-case-by-case.txt` (separate CRL and TDR flag columns).
- Default to inclusive limits.
- Gate: CSV reloads to match the old lists; verify how the old code mapped lists to legs (empty lists, differing leg counts).

## Phase 2: Rebuild TDR edges and slopes (CRL-matched sample)
- Rebuild TDR dBZ (20 dBZ) and vmax edges, swath and merge.
- Slopes from config ranges, stored as dr/dz in km/km; check m vs km conversions.
- Rebuild CRL slopes and RMW proxies; fix the `dbzxs` condition in the vmax branch of old `add_additional_params.py`.
- Gate: diff new `tdr_crl_tcradar_slopes.pkl` and `combined_data.pkl` against old; explain every difference (bug fix or rounding). Keep full precision internally.

## Phase 3: Recreate the AMS figures
- CRL vs TDR slope scatter, slope vs environment, RMW proxies, shear quadrants, environment bars, Grace and Ian case studies.
- Compute plotted quantities before plotting and verify separately.
- Add stats: n, correlation, regression, bootstrap CIs.
- Gate: side-by-side with old figures; explain changes.

## Phase 4: Exponential vs linear CRL fits
- Add z = a*exp(b*r) alongside the linear fit; fit in the same direction (z on r) and test sensitivity to inverting vs fitting r on z.
- Selection criterion: AIC by default, cross-validation as a check.
- Define a comparable slope metric (dr/dz at a reference height, or parameter b).
- Gate: synthetic profiles recover known parameters, then real legs.

## Phase 5: Full TC-RADAR analysis
- Port `eyewall-analysis-full-tc-radar` into the new structure; intensity classes (cat5, cat35, cat15, cat12) become config presets.
- Validate polar grids, radius-height composites and slopes against old `.nc`/`.pkl` outputs; test 2-8 km and 2-5 km ranges; report sample counts.
- Representativeness tests of CRL subset vs full sample (intensity, shear, pressure, slope distributions; KS tests, quantile plots).
- Updated slope climatology by intensity, shear, basin; compare to Hazelton.
- Gate: reproduce old cat15 `.pkl`.

## Phase 6: Paper deliverables
- GRL (4 figures), draft: (1) case study with GOES, flight track, cross-sections; (2) CRL vs TDR slope scatter; (3) exponential vs linear fits; (4) environmental dependence or representativeness.
- Optional second paper on the climatology.
- User reads literature to connect slopes to other TC science.

## Risks
- Unknown how the existing pipeline filtered legs vs the manual flags; Phase 1 should surface this.
- CRL-to-TDR matching is hand-selected (`tc_radar_valid_indices.npy`, hard-coded indices); keep existing rules isolated in one place for later replacement.
- Known bad data (e.g. missing TDR sections on 8/16) needs an exclusion list.
- Small sample (~60 usable legs, more with partial/multiple); confidence intervals matter.
