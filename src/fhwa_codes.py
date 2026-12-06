"""FHWA Recording and Coding Guide lookup dictionaries (verified against data/raw/docs/mtguide.pdf)."""

from typing import Dict

# Item 43A: Kind of Material and/or Design
MATERIAL_KIND_MAP: Dict[int, str] = {
    0: "Other",
    1: "Concrete",
    2: "Concrete Continuous",
    3: "Steel",
    4: "Steel Continuous",
    5: "Prestressed Concrete",
    6: "Prestressed Concrete Continuous",
    7: "Wood or Timber",
    8: "Masonry",
    9: "Aluminum / Wrought Iron / Cast Iron",
}

# Grouped material family for academic comparison
MATERIAL_FAMILY_MAP: Dict[int, str] = {
    1: "Reinforced Concrete",
    2: "Reinforced Concrete",
    3: "Steel",
    4: "Steel",
    5: "Prestressed Concrete",
    6: "Prestressed Concrete",
    7: "Timber",
    8: "Masonry",
    9: "Metal (Other)",
    0: "Other",
}

# Item 43B: Predominant Type of Design and/or Construction
DESIGN_TYPE_MAP: Dict[int, str] = {
    0: "Other",
    1: "Slab",
    2: "Stringer/Multi-beam or Girder",
    3: "Girder and Floorbeam System",
    4: "Tee Beam",
    5: "Box Beam or Girders - Multiple",
    6: "Box Beam or Girders - Single or Spread",
    7: "Frame (except frame culverts)",
    8: "Orthotropic",
    9: "Truss - Deck",
    10: "Truss - Thru",
    11: "Arch - Deck",
    12: "Arch - Thru",
    13: "Suspension",
    14: "Stayed Girder",
    15: "Movable - Lift",
    16: "Movable - Bascule",
    17: "Movable - Swing",
    18: "Tunnel",
    19: "Culvert (includes frame culverts)",
    20: "Mixed types (approach only)",
    21: "Segmental Box Girder",
    22: "Channel Beam",
}

# Items 58, 59, 60, 62: General Condition Ratings
CONDITION_RATING_LABELS: Dict[int, str] = {
    9: "Excellent",
    8: "Very Good",
    7: "Good",
    6: "Satisfactory",
    5: "Fair",
    4: "Poor",
    3: "Serious",
    2: "Critical",
    1: "Imminent Failure",
    0: "Failed",
}

# Item 26: Functional Classification of Inventory Route
FUNCTIONAL_CLASS_MAP: Dict[int, str] = {
    1: "Rural - Principal Arterial (Interstate)",
    2: "Rural - Principal Arterial (Other)",
    6: "Rural - Minor Arterial",
    7: "Rural - Major Collector",
    8: "Rural - Minor Collector",
    9: "Rural - Local",
    11: "Urban - Principal Arterial (Interstate)",
    12: "Urban - Principal Arterial (Other Freeways/Expressways)",
    14: "Urban - Other Principal Arterial",
    16: "Urban - Minor Arterial",
    17: "Urban - Collector",
    19: "Urban - Local",
}

# Item 21: Maintenance Responsibility (key categories)
MAINTENANCE_RESP_MAP: Dict[int, str] = {
    1: "State Highway Agency",
    2: "County Highway Agency",
    3: "Town or Township Highway Agency",
    4: "City or Municipal Highway Agency",
    11: "State Park, Forest, or Reservation Agency",
    12: "Local Park, Forest, or Reservation Agency",
    21: "Other State Agencies",
    25: "Other Local Agencies",
    26: "Private (other than railroad)",
    27: "Railroad",
    31: "State Toll Authority",
    32: "Local Toll Authority",
    60: "Other Federal Agencies",
    62: "Bureau of Indian Affairs",
    63: "Bureau of Fish and Wildlife",
    64: "U.S. Forest Service",
    66: "National Park Service",
    68: "Bureau of Land Management",
    70: "Military Reservation/Corps of Engineers",
    72: "Air Force",
    73: "Navy/Marines",
    74: "Army",
    80: "Unknown",
}

# Item 41: Open, Posted, or Closed to Traffic
OPEN_CLOSED_MAP: Dict[str, str] = {
    "A": "Open, no restriction",
    "B": "Open, posting recommended but not legally implemented",
    "D": "Open, would be posted/closed except temporary shoring",
    "E": "Open, temporary structure in place",
    "G": "New structure not yet open to traffic",
    "K": "Bridge closed to all traffic",
    "P": "Posted for load",
    "R": "Posted for other load-capacity restriction",
}

# Item 107: Deck Structure Type
DECK_STRUCTURE_TYPE_MAP: Dict[str, str] = {
    "1": "Concrete Cast-in-Place",
    "2": "Concrete Precast Panels",
    "3": "Open Grating",
    "4": "Closed Grating",
    "5": "Steel Plate (includes orthotropic)",
    "6": "Corrugated Steel",
    "7": "Aluminum",
    "8": "Wood or Timber",
    "9": "Other",
    "N": "Not Applicable",
}
