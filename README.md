# Country Structures & Functional Map Analysis

## Description

The **Country Structures & Functional Map Analysis** project is a
geospatial analytics system designed to generate advanced, data-driven
maps for countries, regions, constituencies, and electoral areas. It
processes statistical, demographic, and structural datasets together
with boundary files to produce:

-   Voronoi-based functional maps\
-   Boundary-validated location datasets\
-   Structure/population-shaded polygons\
-   Automated PDF map exports\
-   GeoJSON & CSV outputs\
-   Misalignment detection for electoral areas\
-   Roads overlay & jitter correction for coordinate duplicates

The project's core functionality is implemented inside
**`utils/analysis.py`**, which orchestrates data loading, spatial
cleaning, Voronoi generation, shading, map rendering, and exporting.

------------------------------------------------------------------------

## Features

### ✔ Boundary-Based Spatial Processing

-   Ensures polling units / structures / electoral areas fall inside the
    correct boundary.
-   Identifies and exports **points outside expected boundaries**.

### ✔ Voronoi Polygon Generation

-   Creates Voronoi diagrams clipped to country/region/constituency
    boundaries.
-   Handles duplicate and coincident points using jitter algorithms.
-   Rounds geometry coordinates for clean GeoJSON output.

### ✔ Automated Functional Map Production

-   Generates functional maps for:
    -   **Country**
    -   **Region / Div One**
    -   **Constituency / Div Two**
    -   **Electoral Area / Div Three**
-   Outputs aesthetically formatted PDFs with labels, shading, and
    optional road overlays.

### ✔ Shading Based on Structures or Population

-   Automatically classifies polygons into structure/population buckets.
-   Assigns color shades (e.g., red scale: light → dark) for
    visualization.

### ✔ Road Network Overlay

-   Imports GeoJSON road networks and overlays primary, secondary,
    tertiary, and service roads on each map.

### ✔ Misalignment Detection (No Boundaries Required)

-   Heuristic method to detect **EAs sitting closer to a different
    constituency**.
-   Uses centroid-to-point distance comparison.
-   Outputs detailed CSV summaries.

### ✔ GeoJSON & CSV Exports

-   Saves:
    -   **Voronoi polygons**
    -   **Points inside boundary**
    -   **Points outside boundary**
    -   **Misaligned EA summaries**

### ✔ CLI-Ready Script Entry Point

The `__main__` block allows running analysis directly, e.g.:

``` python
python analysis.py
```

------------------------------------------------------------------------

## Installation and Setup

### 1. Clone the Repository

``` bash
git clone https://github.com/yourusername/country_structures_analysis.git
cd country_structures_analysis
```

### 2. Create a Virtual Environment (Recommended)

``` bash
python3 -m venv venv
source venv/bin/activate         # macOS/Linux
venv\Scripts\activate          # Windows
```

### 3. Install Dependencies

``` bash
pip install -r requirements.txt
```

------------------------------------------------------------------------

## Basic Usage

Run:

``` bash
python analysis.py
```

Modify the `__main__` block inside **analysis.py** to select country,
region, and map type.

------------------------------------------------------------------------

## Configuration

Key settings in **utils/analysis.py**:

``` python
data_file_name = "ashanti_areas"
roads_file_name = "ashanti_roads"
ROAD_CLASSES = {"primary", "secondary", "tertiary", "service"}
JITTER_METERS = 10.0
```

Output folders:

    files/<country>/functional_maps/
    files/geojson files/
    files/outputs/

------------------------------------------------------------------------

## Core Logic Overview

Includes:

-   Data loading/cleaning\
-   Boundary parsing\
-   Voronoi polygon generation\
-   In/out boundary checks\
-   Shading and labeling\
-   Road overlay\
-   File exports (PDF, GeoJSON, CSV)\
-   Misalignment detection


