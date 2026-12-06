# Bridge Type Selection & Justification

## Selection Decision
- **Selected Bridge Type**: **Prestressed Concrete** (FHWA Item 43A codes `[5, 6]`)
- **Selection Basis**: Autonomous empirical evaluation of the downloaded FHWA Georgia NBI (1992-2022) dataset (not faculty-assigned; faculty authorized free selection among Prestressed Concrete, Steel, and Reinforced Concrete).

## Candidate Comparison Table
| Bridge_Type | FHWA_43A_Codes | Total_Structures_Incl_Culverts | Culvert_Share_Pct | Non_Culvert_Unique_Bridges | Non_Culvert_Inspection_Records | Bridges_With_3Plus_Valid_Inspections | Bridges_3Plus_Share_Pct | Deck_Rating_Completeness_Pct | Super_Rating_Completeness_Pct | Sub_Rating_Completeness_Pct | Age_Completeness_Pct | ADT_Completeness_Pct | Deck_Area_Completeness_Pct | Usable_Transitions_Total | Deteriorating_Transitions | Records_UpTo_2012 | Records_2013_2022 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Prestressed Concrete | [5, 6] | 3717 | 0.07 | 3711 | 32562 | 3047 | 82.11 | 99.98 | 99.99 | 100.0 | 99.99 | 99.96 | 100.0 | 29394 | 3150 | 18931 | 13631 |
| Steel | [3, 4] | 5848 | 13.03 | 5086 | 59948 | 4581 | 90.07 | 100.0 | 100.0 | 99.99 | 100.0 | 99.98 | 99.99 | 53478 | 5036 | 45199 | 14749 |
| Reinforced Concrete | [1, 2] | 9518 | 59.72 | 4218 | 52325 | 3899 | 92.44 | 99.95 | 99.95 | 99.97 | 99.99 | 99.99 | 99.98 | 47150 | 4449 | 38230 | 14095 |

## Engineering & Data Justification
Prestressed Concrete satisfies all sufficiency criteria and is preferred per project guidelines: 3,711 unique non-culvert bridges across 32,562 chronological inspection records, 3,047 bridges (82.1%) with >=3 valid inspections, 100.0%+ rating completeness, 100.0% age & 100.0% ADT completeness, and 29,394 usable transitions (3,150 downward decay events).

Note also that **Reinforced Concrete** (`43A in [1, 2]`) includes a large proportion of culverts (`43B = 19`), which do not carry Deck/Superstructure/Substructure ratings per the FHWA Coding Guide. Filtering strictly to non-culvert bridges ensures all three structural component ratings are consistently defined across the fleet.

## Filtered Dataset Summary
- **Unique Prestressed Concrete Bridges**: **3,711**
- **Chronological Inspection Records**: **32,562**
- **Training Period Records (<= 2012)**: **18,931**
- **Validation Period Records (2013-2022)**: **13,631**
- **Saved File**: `data/processed/filtered_bridge_data.csv`
