# Data Cleaning & Preprocessing Decisions (Georgia NBI 1992-2022)

## 1. Raw Data Integrity
- Original downloaded annual FHWA Georgia NBI delimited files (`data/raw/fhwa_ga/GA*.txt`) are preserved completely unmodified.
- Total raw rows across all annual files: **494,883**.

## 2. Record Filtering & Deduplication Rules
1. **State & Structure Identifier Validation**: Kept only State Code `13` (Georgia) and primary inventory route records (`RECORD_TYPE_005A == '1'`, removing 41,875 under-structure/secondary route rows).
2. **Structure ID Normalization**: Early Georgia NBI files zero-pad numeric IDs (e.g., `000000000100010`) while later files space-pad (`       04750040`). Whitespace was stripped and leading zeros on purely numeric IDs were normalized so each physical bridge is tracked consistently across 1992-2022.
3. **Exact Duplicate Removal**: Removed 0 exact duplicate rows.
4. **Inspection Year Handling (`DATE_OF_INSPECT_090`)**: Parsed `MMYY` inspection dates strictly without fabricating missing dates. Removed 90 rows with missing/unparseable inspection dates and 4 rows with out-of-range dates.
5. **Annual Snapshot Deduplication**: Because NBI inspections occur roughly every 2 years, consecutive annual NBI submission files repeat the previous inspection record until a new inspection is performed. Records were deduplicated by `(STRUCTURE_ID, INSPECT_YEAR)` keeping the latest submission snapshot, removing 216,809 repeated snapshots.

## 3. Condition Ratings & Culvert Distinction
- Per the official FHWA Recording & Coding Guide (`mtguide.pdf`), **culverts (`Item 43B = 19`)** code Deck (`058`), Superstructure (`059`), and Substructure (`060`) as `'N'` and report condition in `CULVERT_COND_062`.
- Valid ratings are integers `0-9`; `'N'`, blanks, and invalid characters are converted to `NaN` rather than imputed.
- For non-culvert bridges, `LOWEST_RATING = min(DECK_RATING, SUPERSTRUCTURE_RATING, SUBSTRUCTURE_RATING)` and `IS_POOR = (LOWEST_RATING <= 4)`.

## 4. Bridge Age & Reconstruction Handling
- `BRIDGE_AGE = INSPECT_YEAR - YEAR_BUILT` (values `< 0` or `> 160` treated as `NaN`).
- When `YEAR_RECONSTRUCTED_106` is valid (`YEAR_BUILT < YEAR_RECONSTRUCTED <= INSPECT_YEAR`), `IS_RECONSTRUCTED = True` and `EFFECTIVE_AGE = INSPECT_YEAR - YEAR_RECONSTRUCTED`.

## 5. Investigating Upward Rating Changes
Not every upward rating jump represents physical maintenance. Consecutive inspection transitions are classified as:
- **DETERIORATION (`delta < 0`)**: 13,177 transitions
- **NO_CHANGE (`delta == 0`)**: 113,848 transitions
- **UPWARD_RECONSTRUCTION_OR_REPLACEMENT**: 646 transitions — triggered when `YEAR_RECONSTRUCTED` falls in `(prev_year, curr_year]`, `YEAR_BUILT` increased, or rating jumped by `>= +3` to `>= 7`.
- **UPWARD_PROBABLE_REPAIR**: 2,365 transitions — rating jumped by `+2`, or `+1` out of a Poor state (`<= 4` to `5`).
- **UPWARD_POSSIBLE_INSPECTOR_DISAGREEMENT**: 6,325 transitions — `+1` jump from a non-poor rating (`>= 5`) with no documented reconstruction/replacement (commonly due to subjective inspector variability or coding clarifications).

**Modeling Assumption**: Natural deterioration modeling excludes reconstruction/repair intervals and treats small upward `+1` non-poor oscillations carefully (either censored from natural decay or retained as non-deteriorating stationary intervals depending on the transition matrix formulation) to prevent upward coding noise from distorting downward decay probabilities.

## 6. Output Summary
- Final cleaned chronological inspection records: **236,105**
- Unique structures: **18,666** (Non-culvert bridges: **12,697**)
- Inspection year span: **1990–2022**
