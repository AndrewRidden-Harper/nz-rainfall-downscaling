# Data notes

From `scripts/first_look.py`, run on 4 December 2026 on Zenodo record 20985924 (`NZ_domain.zip`, MD5 checked).

## Files used (under `NZ_domain/`)

| Use | File |
|---|---|
| Training inputs, 1961 to 1980 | `train/ESD_pseudo_reality/predictors/ACCESS-CM2_1961-1980.nc` |
| Training target | `train/ESD_pseudo_reality/target/pr_tasmax_ACCESS-CM2_1961-1980.nc` |
| Terrain | `train/ESD_pseudo_reality/predictors/Static_fields.nc` |
| Test inputs, 1981 to 2000 | `test/historical/predictors/perfect/ACCESS-CM2_1981-2000.nc` |
| Test target | `test/historical/target/pr_tasmax_ACCESS-CM2_1981-2000.nc` |
| Warmer climate inputs, 2080 to 2099 | `test/end_century/predictors/perfect/ACCESS-CM2_2080-2099.nc` |
| Warmer climate target | `test/end_century/target/pr_tasmax_ACCESS-CM2_2080-2099.nc` |

The zip also holds a combined 40-year training set (`Emulator_hist_future`), "imperfect" test inputs, a mid-century period (2041 to 2060) and runs driven by EC-Earth3. None are used yet.

The benchmark paper (Rampal et al. 2026) does not give the periods the same way throughout. The historical test period is 1981 to 2010 in its sect. 2.2.2, in Table 2 and in the labels of Fig. 1, and 1981 to 2000 in the caption of Table 3 and elsewhere in sects. 2.4, 2.5 and 3 (the caption of Fig. 3 has 1981 to 2010). The end-of-century period is 2080 to 2099 in its text and 2081 to 2099 in a label of Fig. 1. The files hold 1981 to 2000 and 2080 to 2099, each with 7,300 days. The future period the paper's scores are for is the mid-century one, 2041 to 2060 (Table 3), which is not used here.

## Facts

- **Inputs:** 15 float32 variables named `{u,v,q,t,z}_{850,700,500}`: wind (m s⁻¹), specific humidity (kg/kg, units "1"), temperature (K), geopotential height (m). **No missing values** in any period, including the 850 hPa fields.
- **Target:** `pr`, float64, **no `units` attribute**. Values (training mean 3.35, 99.9th percentile 93, maximum 538 per day) only make sense as **mm/day**. The loader treats it as mm/day and converts to float32. The file also holds `tasmax`, which is not used.
- **Terrain:** variable `orog` (m), 0 over the sea, maximum 1,733 m (smoothed to the grid). **17% of cells are land** (orog > 0; 2,804 of 16,384).
- **Calendar:** stored as `proleptic_gregorian` with **29 February removed**, so every year has 365 days and each period has 7,300. Timestamps are at 00:00. Read with cftime.
- **Alignment:** input and target times are identical in every period.
- **Wet days:** 36.7% of training cell-days have more than 1 mm. Only about 2% are exactly 0; most of the rest is drizzle under 1 mm.

## Grids

| | Latitude | Longitude | Spacing | Size |
|---|---|---|---|---|
| Inputs | −55.5 to −25.5 | 157.5 to 187.5 | 2° | 16 × 16 |
| Target and terrain | −47.564 to −33.933 | 166.041 to 179.671 | 0.1073° | 128 × 128 |

The target covers only part of the input grid: in input-grid index units, rows 3.97 to 10.78 and columns 4.27 to 11.09, about seven input cells each way. The surrounding input cells give context about approaching weather.
