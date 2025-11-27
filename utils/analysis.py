

import io
import math
import json
import chardet
from pathlib import Path
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import geopandas as gpd
import pandas as pd
import warnings
import shapely
import seaborn
import numpy as np

import matplotlib.pyplot as plt
from PIL import Image
from geopandas import GeoDataFrame
from matplotlib.font_manager import FontProperties
from pypdf import PdfReader, PdfWriter
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.patches as mpatches

import cartopy.crs as ccrs
from reportlab.lib.utils import ImageReader
from shapely.geometry.multipolygon import MultiPolygon
from shapely.geometry.point import Point
from typing import Optional
from shapely.ops import voronoi_diagram
from shapely.geometry import MultiPoint

from sqlalchemy import func
import re

from core.boundary import Boundary, BoundarySpan
from database.connection import get_db
from versions.v1.models.station_master_item import StationMasterItem

from datetime import date

today_str = date.today().strftime("%d.%m.%Y")

import matplotlib.colors as mcolors

from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import LETTER

BASE_DIR = Path(__file__).resolve().parent.parent

# COLORS = list(mcolors.TABLEAU_COLORS) + list(mcolors.CSS4_COLORS)

data_file_name = "ashanti_areas"

# Road network GeoJSON (same folder as data_file_name CSV)
# e.g. files/inputs/ghana/ashanti_roads.geojson
roads_file_name = "ashanti_roads"   # <- change this to your actual roads file stem

# Only these road classes will be shown
ROAD_CLASSES = {"primary", "secondary", "tertiary", "service"}

COLORS = [
    '#1efaea', '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728',
    '#8c564b', '#e377c2', '#777f7f', '#bcbd22', '#17becf',
    '#8dd3c7', '#ffaab3', '#bebada', '#fb8072', '#80b1d3',
    '#fdb462', '#b3de69', '#fccde5', '#d9d9d9', '#bc80bd',
    '#ccebc5', '#ffed6f', '#a6cee3', '#1f78b4', '#b2df8a',
    '#33a02c', '#fb9a99', '#e31a1c', '#fdbf6f', '#ff7f00',
    '#cab2d6', '#6a3d9a', '#ffff99', '#b15928', '#aec7e8',
    '#ffbb78', '#98df8a', '#ff9896', '#c5b0d5', '#c49c94',
    '#f7b6d2', '#c7c7c7', '#dbdb8d', '#9edae5', '#ccdae5',
    '#eedabc', '#efdfe5', '#eedaee', '#ffdae5', '#9467bd'
]

pattern = re.compile(r'\(\d+\)$')

# How much max jitter (in metres) you’d like, e.g. 1 m.
JITTER_METERS = 10.0
# Rough conversion: 1° ≈ 111 000 m
METRES_PER_DEGREE = 111_000

# Compute the jitter in degrees latitude
jitter_deg_lat = JITTER_METERS / METRES_PER_DEGREE


def ends_with_number(s: str) -> bool:
    return bool(pattern.search(s))


def jitter_preserve_mean(group):
    lat0 = group['latitude'].iloc[0]
    lon0 = group['longitude'].iloc[0]
    # Longitude degrees shrink by cos(lat)
    lon_scale = 1 / np.cos(np.deg2rad(lat0))
    jitter_deg_lon = jitter_deg_lat * lon_scale

    n = len(group)
    # 1) draw raw random offsets
    dlat = np.random.uniform(-jitter_deg_lat, jitter_deg_lat, size=n)
    dlon = np.random.uniform(-jitter_deg_lon, jitter_deg_lon, size=n)
    # 2) subtract their means so sum(dlat)=sum(dlon)=0
    dlat -= dlat.mean()
    dlon -= dlon.mean()

    out = group.copy()
    out['latitude_jittered'] = out['latitude'] + dlat
    out['longitude_jittered'] = out['longitude'] + dlon

    return out


def round_coordinates(geom, decimals=8):
    """Round the coordinates of a geometry to the specified number of decimal places."""
    if geom.is_empty:
        return geom
    if geom.geom_type == 'Point':
        return Point(round(geom.x, decimals), round(geom.y, decimals))
    elif geom.geom_type == 'MultiPoint':
        return shapely.MultiPoint([round_coordinates(point, decimals) for point in geom.geoms])
    elif geom.geom_type == 'LineString':
        return shapely.LineString([(round(x, decimals), round(y, decimals)) for x, y in geom.coords])
    elif geom.geom_type == 'MultiLineString':
        return shapely.MultiLineString([round_coordinates(line, decimals) for line in geom.geoms])
    elif geom.geom_type == 'Polygon':
        return shapely.Polygon(
            [(round(x, decimals), round(y, decimals)) for x, y in geom.exterior.coords],
            [[(round(x, decimals), round(y, decimals)) for x, y in interior.coords] for interior in geom.interiors]
        )
    elif geom.geom_type == 'MultiPolygon':
        return shapely.MultiPolygon([round_coordinates(polygon, decimals) for polygon in geom.geoms])
    else:
        raise ValueError(f"Unsupported geometry type: {geom.geom_type}")

def report_points_outside_boundary(locs_out_gdf: gpd.GeoDataFrame,
                                   boundary: Boundary,
                                   region_label: str,
                                   output_prefix: str = "outside_boundary"):
    """
    Take the locs_out GeoDataFrame from generate_functional_map and:
    - Add lon/lat columns from geometry (for readability)
    - Print a clean table of which points are outside the given boundary
    - Save to CSV: one row per outside point

    region_label is just for naming the CSV (e.g. constituency/region name).
    """

    if locs_out_gdf is None or len(locs_out_gdf) == 0:
        print(f"[OK] No points outside boundary for {region_label}")
        return

    # Extract numeric lon/lat from geometry for clarity (rounded a bit)
    outside_df = locs_out_gdf.copy()

    outside_df["longitude_actual"] = outside_df.geometry.x.round(6)
    outside_df["latitude_actual"] = outside_df.geometry.y.round(6)

    # Choose the columns you care about. You already have:
    #   'name', 'code', 'div_one', 'div_two', 'div_three', etc.
    cols = [
        "name",
        "code",
        "div_one",
        "div_two",
        "div_three",
        "longitude_actual",
        "latitude_actual"
    ]
    # Safely keep only those that exist
    cols_present = [c for c in cols if c in outside_df.columns]

    outside_trimmed = outside_df[cols_present].drop_duplicates()

    # Print to console in a readable way
    pd.set_option('display.max_rows', None)
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', 200)

    print("\n=== POINTS OUTSIDE BOUNDARY ===")
    print(f"Boundary: {region_label}")
    print(outside_trimmed.to_string(index=False))

    # Save to CSV next to script
    script_dir = Path(__file__).resolve().parent
    out_csv_path = script_dir / f"{output_prefix}_{region_label.replace(' ', '_').lower()}.csv"
    outside_trimmed.to_csv(out_csv_path, index=False)

    print(f"\n[WROTE] {out_csv_path}\n")


def generate_functional_map(
        data_df: pd.DataFrame,
        boundary: Boundary,
        level: int = 0,
        lat_col: str = "latitude",
        lon_col: str = "longitude",
        buffer_size: Optional[float] = 1e-5,
        r: Optional[float] = 3e-3
):
    """Generate GeoJSON of voronoi polygons and points using lat/lon points and boundary.

    data_df : pd.DataFrame
        Pandas DataFrame of locations -- location_id, lat_col, lon_col, and optionally value_col and
        each element of additional_return_columns should be column labels of this.
    boundary : Boundary
        Representation of the boundary, which should be the first or only feature.
    uid : any
        Column label to return with each polygon
    value_col : any = None
        Column label of the values to use for the colours. If None, the colours returned are all None
    levels : list[float]
        The break points between colours as floats. If value_col is provided but this isn't,
        then 10 equal sized segments will be used between the minimum and maximum values
    lat_col : any = "latitude"
        column label for the latitude
    lon_col : any = "latitude"
        column label for the longitude
    cmap : str = "vlag"
        Name of a matplotlib colormap, used to generate the colours
    additional_return_columns : list[any] = []
        column labels for any additional columns to return
    buffer_size : float = 1e-5
        The boundary is buffered (expanded outwards) by this amount (in degrees) to make sure
        points on the boundary are included in the Voronoi algorithm.
    r : float = 3e-3
        Coincident points are spread out in a circle with this radius in the first pass. If this
        generates further coincident points, then in the subsequent pass those will be scatter by r/2 (etc).

    Returns:
        Tuple[str, matplotlib.colorbar.Colorbar] GeoJSON representation of the polygons and points,
        and the accompanying colorbar for plotting. The colour for each polygon is labelled as "colour"
        and returned in hex RGBA.
    """

    # setup
    seaborn.set_theme()
    # return_columns = [lat_col, lon_col, "div_one", "div_two", "div_three", "colour", "estimated_adults", "estimated_children", "estimated_male", "estimated_female"]
    # Base columns we always want back
    return_columns = [
        lat_col, lon_col,
        "div_one", "div_two", "div_three",
        "colour",
        "name", "code", "row_number"
    ]

    # ✅ Add optional columns if they exist in the input data
    for extra_col in ["population", "structures"]:
        if extra_col in data_df.columns and extra_col not in return_columns:
            return_columns.append(extra_col)

    shapely_geoms = [shapely.make_valid(geom) for geom in boundary.geometry]
    shapely_boundary = shapely_geoms[0] if len(shapely_geoms) == 1 else MultiPolygon(shapely_geoms)

    locations_df = (data_df.replace([np.inf, -np.inf], np.nan)
                    .dropna(subset=['latitude', 'longitude'], how='any'))

    if len(locations_df) == 0:
        pass

    if level == 0:
        local_tag = "div_one"
    elif level == 1:
        local_tag = "div_two"
    elif level == 2:
        local_tag = "div_three"

    locals = locations_df[[local_tag]].drop_duplicates()

    pd.set_option('display.max_rows', None)

    # print("length of locals", len(locals))
    # print(locals)

    palette = seaborn.color_palette("Set3", len(locals)).as_hex()
    locals["colour"] = COLORS[:len(locals)]

    locations_df = locations_df.merge(locals, on=[local_tag], how="left")

    locs = gpd.GeoDataFrame(
        locations_df[return_columns],
        geometry=[
            *shapely.MultiPoint(
                [
                    (round(lon, 10), round(lat, 10)) for lon, lat in zip(locations_df[lon_col], locations_df[lat_col])
                ]
            ).geoms
        ],
    )

    boundary_buffer = shapely_boundary.buffer(buffer_size)

    # check for locations not in the boundary
    locs_geom = locs['geometry']

    idx = locs_geom.apply(lambda xx: xx.intersects(boundary_buffer))

    locs_out = locs[~idx]
    locs_in = locs[idx]

    # make copies so you don’t get the “SettingWithCopy” warning
    in_df = locs[idx].copy()
    out_df = locs[~idx].copy()

    # add a “category” column
    in_df = in_df.assign(category='in')
    out_df = out_df.assign(category='out')

    # stitch them back together
    combined = pd.concat([in_df, out_df], ignore_index=True)

    combined.to_csv('ablekuma_west_stations.csv')

    if len(locs_out) > 0:
        warnings.warn(f"{len(locs_out)} locations are not in the given boundary")

    poly = None
    # make the voronoi polygons, using only locs_in
    done = False
    while not done:  # iterate to deal with coincident points
        try:
            poly = gpd.GeoSeries(
                [
                    *shapely.voronoi_polygons(
                        shapely.MultiPoint(locs_in["geometry"].reset_index(drop=True)),
                        extend_to=shapely_boundary
                    ).geoms,
                ],
                index=locs_in.index
            )

            done = True

        except ValueError:  # should trigger for coincident points, since locs.index will be shorter than num polygons
            for ii, i in enumerate(locs_in.index):
                clashes = []
                for j in locs_in.index[ii + 1:]:
                    if locs_in.loc[i, "geometry"] == locs_in.loc[j, "geometry"]:
                        clashes.append(j)
                if len(clashes) > 0:
                    clashes.append(i)
                    angles = [2 * math.pi / len(clashes) * k for k in range(len(clashes))]
                    for clash, angle in zip(clashes, angles):
                        x, y = locs_in.loc[clash, "geometry"].coords[0]
                        dy = r * math.sin(angle)
                        dx = r * math.cos(angle)
                        locs_in.loc[clash, "geometry"] = shapely.Point(round(x + dx, 10), round(y + dy, 10))

            r = r / 2

    # trim to boundary
    poly = poly.apply(lambda xt: shapely.intersection(shapely.make_valid(xt), shapely_boundary))

    # Round the coordinates of the polygons
    poly = poly.apply(lambda xt: round_coordinates(xt, decimals=10))

    # out = gpd.GeoDataFrame(locs_in[return_columns], geometry=poly)
    # out = gpd.GeoDataFrame(pd.concat([out, locs], ignore_index=True))
    # out['geometry'] = out['geometry'].apply(lambda xt: round_coordinates(xt, decimals=5))

    poly_gdf = gpd.GeoDataFrame(geometry=poly, crs=locs_in.crs)
    out = gpd.sjoin(locs_in, poly_gdf.set_geometry("geometry"), predicate="within", how="inner")
    out["geometry"] = poly.loc[out["index_right"]].values

    plt.clf()

    # bound = Boundary(poly_gdf)
    # bound.display()

    # suppose your GeoDataFrame is called `gdf`
    # make sure its CRS is what you want (e.g. EPSG:4326 for lon/lat)

    # print(type(out))
    # gdf = out.to_crs(epsg=4326)

    # save to GeoJSON
    out.to_file("kenya.geojson", driver="GeoJSON")

    return out, locs_in, locs_out

def _poly_main_axis_deg(poly: shapely.geometry.base.BaseGeometry) -> float:
    """
    Returns the orientation angle (degrees) of the polygon's longest edge
    from its minimum rotated rectangle. Normalized to [-90, 90] for readability.
    """
    if poly.is_empty:
        return 0.0

    # Some geometries might be MultiPolygon; pick the largest piece
    if isinstance(poly, shapely.geometry.MultiPolygon):
        if len(poly.geoms) == 0:
            return 0.0
        poly = max(poly.geoms, key=lambda g: g.area)

    # Degenerate or tiny polygons: avoid crashing
    try:
        mrr = poly.minimum_rotated_rectangle
    except Exception:
        return 0.0

    xs, ys = mrr.exterior.coords.xy
    # The rectangle has 5 coords (first=last). Build its 4 edges.
    edges = []
    for i in range(4):
        dx = xs[i+1] - xs[i]
        dy = ys[i+1] - ys[i]
        edges.append((dx, dy))

    # Longest edge = main axis
    lengths2 = [dx*dx + dy*dy for dx, dy in edges]
    i_long = int(np.argmax(lengths2))
    dx, dy = edges[i_long]

    ang = math.degrees(math.atan2(dy, dx))

    # Normalize to [-90, 90] to avoid upside-down text
    if ang > 90:
        ang -= 180
    if ang < -90:
        ang += 180

    return float(ang)


def _poly_label_point(poly: shapely.geometry.base.BaseGeometry) -> tuple[float, float]:
    """
    A safe interior point for labeling (uses representative_point, which is guaranteed inside).
    """
    try:
        pt = poly.representative_point()
        return float(pt.x), float(pt.y)
    except Exception:
        c = poly.centroid
        return float(c.x), float(c.y)

def display_functional_map(
        voronoi: GeoDataFrame,
        boundary: Boundary,
        region: str,
        title: str,
        file_name: str = None,
        country: str = "GHANA",
        level: int = 0,
        legend_location: str = "lower right",
        legend_columns=2,
        original_data = None
):
    script_dir = Path(__file__).resolve().parent
    font_path = script_dir.parent / 'styling' / 'fonts' / 'avenir_medium.otf'
    title_font_path = script_dir.parent / 'styling' / 'fonts' / 'avenir_black.otf'

    # put outputs inside the country-specific folder instead of hard-coded 'kenya'
    output_folder = script_dir.parent / 'files' / country.lower() / 'functional_maps'
    output_folder.mkdir(parents=True, exist_ok=True)

    if boundary.max_pan == BoundarySpan.HORIZONTAL:
        landscape = True
        fig_size = (253, 204)
        cbar_orientation = 'horizontal'
    else:
        landscape = False
        fig_size = (204, 253)
        cbar_orientation = 'vertical'

    crs: ccrs.PlateCarree = ccrs.PlateCarree()

    # --- NEW: make sure voronoi has a CRS (assume WGS84) ---
    if voronoi is not None and voronoi.crs is None:
        try:
            voronoi = voronoi.set_crs(epsg=4326)
        except Exception as e:
            print(f"[WARN] Could not set CRS on voronoi: {e}")
    # -------------------------------------------------------

    fig, ax = plt.subplots(1, 1, figsize=fig_size, subplot_kw={'projection': crs})
    ax.axis("off")

    # Ensure content is centered by dynamically adjusting extent
    ax.set_extent([boundary.min_x, boundary.max_x, boundary.min_y, boundary.max_y], crs=crs)
    ax.set_adjustable("datalim")

    if level == 0:
        local_tag = "div_one"
    elif level == 1:
        local_tag = "div_two"
    elif level == 2:
        local_tag = "div_three"

    # safety: expect local_tag in voronoi
    if local_tag not in voronoi.columns:
        raise KeyError(f"expected column '{local_tag}' in voronoi GeoDataFrame")

    # ----------------- PLOT POLYGONS (already colorised via 'colour') -----------------
    for _, row in voronoi.iterrows():
        ax.add_geometries(
            [row.geometry],
            crs=crs,
            facecolor=row.get("colour", "#ffffff"),
            edgecolor="black",
            alpha=0.6,
            linewidth=0.3,
            zorder=1
        )

    # ----------------- OVERLAY ROADS -----------------
    # Roads GeoJSON: same input folder as data_file_name
    try:
        roads_dir = script_dir.parent / 'files' / 'inputs' / country.lower()
        roads_path = roads_dir / f"{roads_file_name}.geojson"

        if roads_path.exists():
            roads_gdf = gpd.read_file(roads_path)

            # Filter on class
            if "fclass" in roads_gdf.columns:
                cls = roads_gdf["fclass"].astype(str).str.lower()
                roads_gdf = roads_gdf[cls.isin(ROAD_CLASSES)]
            else:
                print("[WARN] Roads GeoJSON has no 'class' column; skipping class filter.")

            if not roads_gdf.empty:
                # Ensure roads CRS
                if roads_gdf.crs is None:
                    # assume same as voronoi, or WGS84 if that is also None
                    if voronoi.crs is not None:
                        roads_gdf = roads_gdf.set_crs(voronoi.crs)
                    else:
                        roads_gdf = roads_gdf.set_crs(epsg=4326)

                # Ensure voronoi CRS (should already be set by now)
                if voronoi.crs is None:
                    voronoi = voronoi.set_crs(roads_gdf.crs)

                # Reproject roads if needed
                if roads_gdf.crs != voronoi.crs:
                    roads_gdf = roads_gdf.to_crs(voronoi.crs)

                # Optional: trim to boundary bbox
                roads_gdf = roads_gdf.cx[boundary.min_x:boundary.max_x, boundary.min_y:boundary.max_y]

                ax.add_geometries(
                    roads_gdf.geometry,
                    crs=crs,
                    facecolor="none",
                    edgecolor="black",
                    linewidth=0.4,
                    alpha=0.7,
                    zorder=2
                )
        else:
            print(f"[INFO] Roads file not found at {roads_path}; skipping roads overlay.")
    except Exception as e:
        print(f"[WARN] Failed to overlay roads: {e}")
    # -----------------------------------------------------------------

    # ----------------- POINTS (unchanged) -----------------
    if "longitude_jittered" in voronoi.columns and "latitude_jittered" in voronoi.columns:
        lon_col, lat_col = "longitude_jittered", "latitude_jittered"
    elif "longitude" in voronoi.columns and "latitude" in voronoi.columns:
        lon_col, lat_col = "longitude", "latitude"
    else:
        lon_col = lat_col = None

    if lon_col and lat_col:
        xs = pd.to_numeric(voronoi[lon_col], errors="coerce")
        ys = pd.to_numeric(voronoi[lat_col], errors="coerce")
        valid_mask = xs.notna() & ys.notna()
        if valid_mask.any():
            ax.scatter(xs[valid_mask], ys[valid_mask], transform=crs, s=0, marker='o', zorder=3)
    else:
        centroids = voronoi.geometry.centroid
        xs = centroids.x
        ys = centroids.y
        ax.scatter(xs, ys, transform=crs, s=40, marker='o', zorder=3)

    # ----------------- LABELS: div_two (top) + row_number (middle) + div_three/P/S (bottom) -----------------
    name_col  = "div_three"
    div2_col  = "div_two"
    pop_col   = "population"
    struct_col = "structures"
    row_col   = "row_number"

    # overall vertical span of the map, to scale font sizes for tiny cells
    map_height = boundary.max_y - boundary.min_y
    if map_height <= 0:
        map_height = 1e-6

    if name_col in voronoi.columns and row_col in voronoi.columns and div2_col in voronoi.columns:
        for _, row in voronoi.iterrows():
            geom = row.geometry
            if geom is None or geom.is_empty:
                continue

            # --- base centre of the polygon ---
            x_mid, y_mid = _poly_label_point(geom)

            # polygon height to scale offsets + fonts
            try:
                minx, miny, maxx, maxy = geom.bounds
                height = maxy - miny
                if height <= 0:
                    height = 1e-6
            except Exception:
                height = 1e-6

            # scale 0.3–1.0 depending on size of cell
            size_ratio = height / (0.05 * map_height)   # 5% of map height as reference
            scale = max(0.3, min(1.0, size_ratio))

            # font sizes (shrink for tiny cells, but keep readable)
            fs_div2 = max(3.0, 7.0 * scale)   # constituency name
            fs_row  = max(3.0, 10.0 * scale)  # row_number (bold)
            fs_main = max(2.5, 5.0 * scale)   # EA + P + S

            # vertical offsets (in map units, scaled with cell height)
            offset_step = height * 0.10  # vertical spacing between lines
            y_div2 = y_mid + offset_step      # top
            y_row  = y_mid                    # middle
            y_main = y_mid - offset_step      # bottom

            # ---------- div_two (top) ----------
            div2_name = str(row.get(div2_col, "")).strip()
            if div2_name:
                ax.text(
                    x_div2 := x_mid, y_div2,
                    div2_name,
                    transform=crs, zorder=4,
                    ha="center", va="center",
                    rotation=0,  # keep unrotated for cleaner stacking
                    fontsize=fs_div2,
                    fontproperties=FontProperties(fname=font_path, size=fs_div2),
                )

            # ---------- row_number (middle, bold) ----------
            row_val = row.get(row_col, None)
            if pd.notna(row_val):
                try:
                    row_int = int(round(float(row_val)))
                    row_text = str(row_int)
                except Exception:
                    row_text = str(row_val)

                ax.text(
                    x_mid, y_row,
                    row_text,
                    transform=crs, zorder=5,
                    ha="center", va="center",
                    rotation=0,
                    fontsize=fs_row,
                    fontproperties=FontProperties(fname=title_font_path, size=fs_row),  # bold-ish font
                )

            # ---------- div_three + P + S (bottom, multi-line) ----------
            label_lines = []
            ea_name = str(row.get(name_col, "")).strip()
            if ea_name:
                label_lines.append(ea_name)

            if pop_col in voronoi.columns:
                pop_val = row.get(pop_col, None)
                if pd.notna(pop_val):
                    try:
                        pop_int = int(round(float(pop_val)))
                        label_lines.append(f"P: {pop_int}")
                    except Exception:
                        label_lines.append(f"P: {pop_val}")

            if struct_col in voronoi.columns:
                s_val = row.get(struct_col, None)
                if pd.notna(s_val):
                    try:
                        s_int = int(round(float(s_val)))
                        label_lines.append(f"S: {s_int}")
                    except Exception:
                        label_lines.append(f"S: {s_val}")

            if label_lines:
                label = "\n".join(label_lines)
                txt = ax.text(
                    x_mid, y_main,
                    label,
                    transform=crs, zorder=4,
                    ha="center", va="center",
                    rotation=0,
                    fontsize=fs_main,
                    fontproperties=FontProperties(fname=font_path, size=fs_main),
                    linespacing=0.9,
                )

            # -------------------------------------------------------------------------

    # ----------------- LEGEND: SHADES (Namibia-style, but with buckets) -----------------
    legend_handles = []
    if "shade_bucket" in voronoi.columns and "colour" in voronoi.columns:
        shade_info = (
            voronoi[["shade_bucket", "colour"]]
            .dropna()
            .drop_duplicates()
        )

        # If shade_bucket is Categorical, sort by the category order
        if hasattr(voronoi["shade_bucket"].dtype, "categories"):
            shade_info = shade_info.sort_values(
                by="shade_bucket",
                key=lambda s: s.cat.codes
            )
        else:
            shade_info = shade_info.sort_values("shade_bucket")

        for _, item in shade_info.iterrows():
            legend_handles.append(
                mpatches.Patch(
                    color=item["colour"],
                    label=str(item["shade_bucket"]),
                    alpha=0.6
                )
            )

        ax.legend(
            handles=legend_handles,
            title="COLOR SHADES",
            loc=legend_location,
            title_fontproperties=FontProperties(fname=font_path, size=90),
            prop=FontProperties(fname=font_path, size=60),
            handlelength=1.5,
            frameon=False,
            ncol=legend_columns
        )
    # ---------------------------------------------------------------------

    # Add title
    plt.title(title, fontproperties=FontProperties(fname=title_font_path, size=100))

    if file_name is None:
        file_name = region

    output_path = f'{output_folder}/{file_name.lower()}.pdf'

    with PdfPages(output_path) as pdf:
        pdf.savefig(fig)

    plt.close(fig)

    # Rotate PDF if landscape
    reader = PdfReader(output_path)
    writer = PdfWriter()

    if landscape:
        for page in reader.pages:
            page.rotate(90)
            writer.add_page(page)
        with open(output_path, "wb") as output_file:
            writer.write(output_file)

    add_logo(output_path, output_path)

    return output_path


def add_logo(
    input_pdf_path, output_pdf_path,
    logo_path=None,
    margin_pts: float = 500
):
    if logo_path is None:
        logo_path = BASE_DIR / 'styling' / 'logo' / 'ow_logo.png'
    else:
        logo_path = Path(logo_path)
    """
    Stamps `logo_path` in the lower-right corner of every page of `input_pdf_path`,
    writing the result to `output_pdf_path`.

    - margin_pts: space (in PDF points) between the logo and the page edges.
    """
    # 1) Read PDF
    reader = PdfReader(input_pdf_path)
    writer = PdfWriter()

    # 2) Load logo & compute its size in PDF points
    img = Image.open(logo_path)
    dpi = img.info.get('dpi', (72, 72))[0]  # use first DPI value, default 72
    logo_w_pts = (img.width / dpi * 72) * 1.0
    logo_h_pts = (img.height / dpi * 72) * 1.0
    img_reader = ImageReader(img)

    # 3) Loop pages, overlaying the logo
    for page in reader.pages:
        # a) get page dimensions
        mediabox = page.mediabox
        page_w_pts = float(mediabox.width)
        page_h_pts = float(mediabox.height)

        # b) build a small PDF in memory with just the logo
        packet = io.BytesIO()
        c = canvas.Canvas(packet, pagesize=(page_w_pts, page_h_pts))
        x = page_w_pts - logo_w_pts - margin_pts
        y = margin_pts
        c.drawImage(
            img_reader, x, y,
            width=logo_w_pts, height=logo_h_pts,
            mask='auto'
        )

        c.save()
        packet.seek(0)

        # c) merge onto the original page
        overlay_page = PdfReader(packet).pages[0]
        page.merge_page(overlay_page)
        writer.add_page(page)

    # 4) Write out the stamped PDF
    with open(output_pdf_path, "wb") as out_f:
        writer.write(out_f)


def get_div_one_data(country, region):

    if country.lower() == "ghana":
        db_session = get_db()

        stations = db_session.query(StationMasterItem).filter(
            StationMasterItem.country == country.upper(),
            StationMasterItem.div_one == region.upper()
        ).all()

        # ).order_by(
        # func.concat(
        #     getattr(StationMasterItem, "div_two")
        # ).asc()

        db_session.close()

        data = pd.DataFrame([station.to_dict() for station in stations])

    else:
        script_dir = Path(__file__).resolve().parent
        csv_path = script_dir.parent / 'files' / 'inputs' / country.lower() / f'{data_file_name}.csv'
        data = pd.read_csv(csv_path)
        data = data[data["div_one"].str.strip().str.upper() == region.upper()]

    return data


def get_div_one_data_2(country, div_one):
    script_dir = Path(__file__).resolve().parent
    csv_path = script_dir.parent / 'files' / 'inputs' / country.lower() / f'{data_file_name}.csv'
    data = pd.read_csv(csv_path)
    data = data[data["div_one"].str.strip().str.upper() == div_one.upper()]
    return data


def get_ea_div_two_data(country, div_two):
    script_dir = Path(__file__).resolve().parent
    csv_path = script_dir.parent / 'files' / 'inputs' / country.lower() / f'{data_file_name}.csv'
    data = pd.read_csv(csv_path)
    data = data[data["div_one"].str.strip().str.upper() == div_two.upper()]
    return data


def get_div_one_boundary(country, div_one):
    script_dir = Path(__file__).resolve().parent
    file_path = script_dir.parent / 'files' / 'boundaries' / country.lower() / 'div_one(region).geojson'
    boundary_df = gpd.read_file(file_path)

    div_one_title = ""
    if country.lower() == "nigeria":
        div_one_title = "STATE"
    elif country.lower() == "ghana":
        div_one_title = "REGION"
    elif country.lower() == "kenya":
        div_one_title = "COUNTY"

    boundary_df = boundary_df[
        boundary_df[div_one_title].str.upper() == div_one.upper()
    ]

    boundary = Boundary(boundary_df)

    return boundary


def get_div_two_boundary(country, div_two):
    script_dir = Path(__file__).resolve().parent
    file_path = script_dir.parent / 'files' / 'boundaries' / country.lower() / 'div_one(region).geojson'
    boundary_df = gpd.read_file(file_path)

    div_two_title = ""
    if country.lower() == "nigeria":
        div_two_title = "LGA"
    elif country.lower() == "ghana":
        div_two_title = "CONSTITUENCY"
    elif country.lower() == "kenya":
        div_two_title = "CONSTITUENCY"

    boundary_df = boundary_df[
        boundary_df[div_two_title].str.upper() == div_two.upper()
    ]

    boundary = Boundary(boundary_df)

    return boundary


def pc_div_one_map(country, div_one, version=1):

    data = get_div_one_data(country, div_one)
    bound = get_div_one_boundary(country, div_one)

    bound.display()

    functional_map = generate_functional_map(data_df=data, boundary=bound, level=1)

    pu_title = ""
    div_one_title = ""
    if country.lower() == "nigeria":
        pu_title = "POLLING UNIT"
        div_one_title = "STATE"
    if country.lower() == "ghana":
        pu_title = "POLLING CENTER"
        div_one_title = "REGION"
    if country.lower() == "kenya":
        pu_title = "POLLING STATION"
        div_one_title = "COUNTY"

    title = f"FUNCTIONAL MAP FOR {div_one.upper()} {div_one_title} - {country.upper()}\nBASED ON {pu_title}\n(WIP VERSION {version} - {today_str})"
    sanitized_title = title.replace(' ', '_').replace('\n', '_').lower()
    file_name = f"{sanitized_title}"


    display_functional_map(
        voronoi=functional_map[0],
        boundary=bound,
        region=div_one,
        title=title,
        file_name=file_name,
        country=country.upper(),
        level=1
    )


def ea_div_one_map(country, region, legend_location="lower left", legend_columns=2, version=1):
    # load data (same as before)
    data = get_div_one_data_2(country, region)

    # strip whitespace strings
    data = data.apply(lambda col: col.str.strip() if col.dtype == "object" else col)

    # ensure we have row_number because generate_functional_map expects it in return_columns
    if "row_number" not in data.columns:
        data = data.copy()
        data["row_number"] = range(1, len(data) + 1)

    bound = get_div_one_boundary(country, region)

    functional_map = generate_functional_map(data_df=data, boundary=bound, level=1)

    # unpack
    voronoi_gdf, locs_in, locs_out = functional_map

    # ================== NEW: SHADES BY STRUCTURES ==================
    # Use the 'structures' column from the input (per polygon) for shading.
    # If it's missing, fall back to 'population'.
    metric_col = None
    if "structures" in voronoi_gdf.columns:
        metric_col = "structures"
    elif "population" in voronoi_gdf.columns:
        metric_col = "population"

    if metric_col is not None:
        # Compute max so the last bucket goes up to actual max
        max_val = float(voronoi_gdf[metric_col].max())

        # Intervals based on your earlier quartiles:
        # 0–567, 568–952, 953–1445, 1446–max
        bins = [-0.1, 567, 952, 1445, max_val]
        labels = [
            "0 – 567",
            "568 – 952",
            "953 – 1445",
            f"1446 – {int(max_val)}"
        ]

        voronoi_gdf["shade_bucket"] = pd.cut(
            voronoi_gdf[metric_col],
            bins=bins,
            labels=labels,
            include_lowest=True
        )

        # 4 red shades (light → dark)
        red_shades = [
            "#fee5d9",  # bucket 1
            "#fcae91",  # bucket 2
            "#fb6a4a",  # bucket 3
            "#cb181d",  # bucket 4
        ]

        # Map bucket → color via category codes
        codes = voronoi_gdf["shade_bucket"].cat.codes  # 0..3 or -1 for NaN
        colours = []
        for c in codes:
            if c < 0:
                colours.append("#ffffff")  # default for missing
            else:
                colours.append(red_shades[int(c)])
        voronoi_gdf["colour"] = colours
    else:
        print("[WARN] No 'structures' or 'population' column found for shading.")
    # ==============================================================



    # NEW: print / save any stations outside the boundary
    report_points_outside_boundary(
        locs_out_gdf=locs_out,
        boundary=bound,
        region_label=region,
        output_prefix="outside_boundary_points"
    )

    # -------- SAVE GEOJSON & CSV OUTPUTS (NEW) ----------
    script_dir = Path(__file__).resolve().parent
    geojson_folder = script_dir.parent / 'files' / 'geojson files'
    geojson_folder.mkdir(parents=True, exist_ok=True)

    # make filename consistent with your PDF naming
    ea_title = ""
    div_one_title = ""
    if country.lower() == "nigeria":
        ea_title = "WARD"
        div_one_title = "STATE"
    if country.lower() == "ghana":
        ea_title = "STRUCTURES"
        div_one_title = "REGION"
    if country.lower() == "kenya":
        ea_title = "COUNTY ASSEMBLY WARD"
        div_one_title = "COUNTY"

    title = f"FUNCTIONAL MAP FOR {region.upper()} {div_one_title} - {country.upper()}\nBASED ON {ea_title}\n(WIP VERSION-{version} {today_str})"
    sanitized_title = title.replace(' ', '_').replace('\n', '_').lower()
    file_name = f"{sanitized_title}"

    # Save Voronoi GeoJSON
    try:
        vor = voronoi_gdf.copy()
        # ensure a CRS (GeoJSON expects lon/lat)
        if vor.crs is None:
            vor.set_crs(epsg=4326, inplace=True)
        geojson_path = geojson_folder / f'{file_name}_voronoi.geojson'
        vor.to_file(geojson_path, driver='GeoJSON')
        print(f"[SAVED] Voronoi GeoJSON -> {geojson_path}")
    except Exception as e:
        warnings.warn(f"Failed to write Voronoi GeoJSON: {e}")

    # Save the in/out point tables as CSV (explicit output paths)
    csv_folder = script_dir.parent / 'files' / 'outputs'
    csv_folder.mkdir(parents=True, exist_ok=True)
    try:
        locs_in.to_csv(csv_folder / f'{file_name}_locs_in.csv', index=False)
        locs_out.to_csv(csv_folder / f'{file_name}_locs_out.csv', index=False)
        print(f"[SAVED] locs_in -> {csv_folder / f'{file_name}_locs_in.csv'}")
        print(f"[SAVED] locs_out -> {csv_folder / f'{file_name}_locs_out.csv'}")
    except Exception as e:
        warnings.warn(f"Failed to write locs CSVs: {e}")
    # ----------------------------------------------------

    display_functional_map(
        voronoi=voronoi_gdf,
        boundary=bound,
        region=region,
        title=title,
        file_name=file_name,
        country=country.upper(),
        level=1,
        legend_location=legend_location,
        legend_columns=legend_columns
    )

def ea_div_two_map(country, div_two, legend_location="lower right", legend_columns=2, version=1):
    data = get_ea_div_two_data(country, div_two)

    data = data.apply(lambda col: col.str.strip() if col.dtype == "object" else col)

    # make sure row_number exists
    if "row_number" not in data.columns:
        data = data.copy()
        data["row_number"] = range(1, len(data) + 1)

    bound = get_div_two_boundary(country, div_two)
    bound.display()

    functional_map = generate_functional_map(data_df=data, boundary=bound, level=2)

    voronoi_gdf, locs_in, locs_out = functional_map

    # NEW:
    report_points_outside_boundary(
        locs_out_gdf=locs_out,
        boundary=bound,
        region_label=div_two,
        output_prefix="outside_boundary_points"
    )

    ea_title = ""
    div_two_title = ""
    if country.lower() == "nigeria":
        ea_title = "WARD"
        div_two_title = "LGA"
    if country.lower() == "ghana":
        ea_title = "ELECTORAL AREA"
        div_two_title = "CONSTITUENCY"
    if country.lower() == "kenya":
        ea_title = "COUNTY ASSEMBLY WARD"
        div_two_title = "COUNTY"

    title = f"FUNCTIONAL MAP FOR {div_two.upper()} {div_two_title} - {country.upper()}\nBASED ON {ea_title}\n(WIP VERSION-{version} {today_str})"
    sanitized_title = title.replace(' ', '_').replace('\n', '_').lower()
    file_name = f"{sanitized_title}"

    display_functional_map(
        voronoi=voronoi_gdf,
        boundary=bound,
        region=div_two,
        title=title,
        file_name=file_name,
        country=country.upper(),
        level=2,
        legend_location=legend_location,
        legend_columns=legend_columns
    )


def pc_div_two_map(country, div_two, legend_location="lower right", legend_columns=2, version=1):
    data = get_ea_div_two_data(country, div_two)

    data = data.apply(lambda col: col.str.strip() if col.dtype == "object" else col)
    data['row_number'] = range(1, len(data) + 1)

    data['coordinate_group'] = data.groupby(['latitude', 'longitude']).ngroup()

    data = (
        data
        .groupby('coordinate_group', group_keys=False)
        .apply(jitter_preserve_mean)
        .reset_index(drop=True)
    )

    pd.set_option('display.max_columns', None)
    pd.set_option('display.expand_frame_repr', False)
    pd.set_option('display.width', 500)
    pd.set_option('display.max_rows', None)

    print(data[['code', 'name', 'latitude', 'longitude', 'latitude_jittered', 'longitude_jittered', 'coordinate_group']])

    data.to_csv(f'{div_two.lower()}.csv')

    bound = get_div_two_boundary(country, div_two)
    bound.display()

    functional_map = generate_functional_map(
        data_df=data,
        boundary=bound,
        level=2,
        lat_col="latitude_jittered",
        lon_col="longitude_jittered",
    )

    voronoi_gdf, locs_in, locs_out = functional_map

    # NEW:
    report_points_outside_boundary(
        locs_out_gdf=locs_out,
        boundary=bound,
        region_label=div_two,
        output_prefix="outside_boundary_points"
    )

    pc_title = ""
    div_two_title = ""
    if country.lower() == "nigeria":
        pc_title = "POLLING UNITS"
        div_two_title = "LGA"
    if country.lower() == "ghana":
        pc_title = "POLLING STATION"
        div_two_title = "CONSTITUENCY"
    if country.lower() == "kenya":
        pc_title = "POLLING STATIONS"
        div_two_title = "COUNTY"

    title = f"FUNCTIONAL MAP FOR {div_two.upper()} {div_two_title} - {country.upper()}\nBASED ON {pc_title}\n(WIP VERSION-{version} {today_str})"
    sanitized_title = title.replace(' ', '_').replace('\n', '_').lower()
    file_name = f"{sanitized_title}"

    display_functional_map(
        voronoi=voronoi_gdf,
        boundary=bound,
        region=div_two,
        title=title,
        file_name=file_name,
        country=country.upper(),
        level=2,
        legend_location=legend_location,
        legend_columns=legend_columns,
        original_data=data
    )

def pc_country_map(country, version=1):
    script_dir = Path(__file__).resolve().parent
    file_path = script_dir.parent / 'files' / 'boundaries' / country.lower() / 'div_one(region).geojson'
    boundary_df = gpd.read_file(file_path)
    bound = Boundary(boundary_df)

    raw = open(file_path, 'rb').read(100_000)
    detected = chardet.detect(raw)

    script_dir = Path(__file__).resolve().parent
    csv_path = script_dir.parent / 'files' / 'inputs' / country.lower() / 'electoral_area_with_stats_estimate_v6.csv'

    data = pd.read_csv(csv_path)
    data = data.apply(lambda col: col.str.strip() if col.dtype == "object" else col)

    functional_map = generate_functional_map(data_df=data, boundary=bound, level=0)

    pc_title = ""
    if country.lower() == "nigeria":
        pc_title = "POLLING UNITS"
    if country.lower() == "ghana":
        pc_title = "POLLING CENTERS"
    if country.lower() == "kenya":
        pc_title = "POLLING STATIONS"

    title = f"FUNCTIONAL MAP FOR {country.upper()}\nBASED ON {pc_title}\n(WIP VERSION-{version} {today_str})"
    sanitized_title = title.replace(' ', '_').replace('\n', '_').lower()
    file_name = f"{sanitized_title}"

    # Save GeoJSON of the voronoi GeoDataFrame
    try:
        voronoi_gdf = functional_map[0].copy()
        # make sure there's a CRS
        if voronoi_gdf.crs is None:
            voronoi_gdf.set_crs(epsg=4326, inplace=True)
        geojson_folder = script_dir.parent / 'files' / 'geojson files'
        geojson_folder.mkdir(parents=True, exist_ok=True)
        geojson_path = geojson_folder / f'{file_name.lower()}.geojson'
        voronoi_gdf.to_file(geojson_path, driver='GeoJSON')
        print(f"Saved voronoi GeoJSON to: {geojson_path}")
    except Exception as e:
        warnings.warn(f"Failed to write Voronoi GeoJSON: {e}")

    display_functional_map(
        voronoi=functional_map[0],
        boundary=bound,
        region="region",
        title=title,
        file_name=file_name,
        country=country.upper(),
        level=0,
        original_data=data
    )


def ea_country_map(country, version=1):
    script_dir = Path(__file__).resolve().parent
    file_path = script_dir.parent / 'files' / 'boundaries' / country.lower() / 'div_one(region).geojson'
    boundary_df = gpd.read_file(file_path)
    bound = Boundary(boundary_df)

    script_dir = Path(__file__).resolve().parent
    csv_path = script_dir.parent / 'files' / 'inputs' / country.lower() / 'electoral_area_with_stats_estimate_v6.csv'

    data = pd.read_csv(csv_path)
    data = data.apply(lambda col: col.str.strip() if col.dtype == "object" else col)
    functional_map = generate_functional_map(data_df=data, boundary=bound, level=0)

    ea_title = ""
    if country.lower() == "nigeria":
        ea_title = "WARDS"
    if country.lower() == "ghana":
        ea_title = "ELECTORAL AREAS"
    if country.lower() == "kenya":
        ea_title = "COUNTY ASSEMBLY WARDS"

    title = f"FUNCTIONAL MAP FOR {country.upper()}\nBASED ON {ea_title}\n(WIP VERSION-{version} {today_str})"
    sanitized_title = title.replace(' ', '_').replace('\n', '_').lower()
    file_name = f"{sanitized_title}"

    display_functional_map(
        voronoi=functional_map[0],
        boundary=bound,
        region="region",
        title=title,
        file_name=file_name,
        country=country.upper(),
        level=0
    )

def find_misaligned_electoral_areas_no_polygons(country: str,
                                                div_one_filter: str,
                                                max_distance_ratio=0.5):
    """
    Heuristic check for EAs (div_three) that appear to sit in the wrong constituency (div_two),
    WITHOUT USING BOUNDARY POLYGONS.

    We now scope the analysis to a single div_one (e.g. GREATER ACCRA),
    instead of the whole country.

    Params:
    - country: "GHANA", etc.
    - div_one_filter: e.g. "GREATER ACCRA"
    - max_distance_ratio: how strict we are when deciding a point 'prefers' another constituency.
    """

    script_dir = Path(__file__).resolve().parent

    # 1. Load ALL station / polling rows for this country
    if country.lower() == "ghana":
        db_session = get_db()
        stations = db_session.query(StationMasterItem).filter(
            StationMasterItem.country == country.upper()
        ).all()
        db_session.close()
        df = pd.DataFrame([st.to_dict() for st in stations])
    else:
        csv_path = script_dir.parent / 'files' / 'inputs' / country.lower() / 'accra.csv'
        df = pd.read_csv(csv_path)

    # Clean strings
    df = df.apply(lambda col: col.str.strip() if col.dtype == "object" else col)

    # FILTER BY div_one / region here 👇
    region_upper = div_one_filter.strip().upper()
    if "div_one" in df.columns:
        df = df[df["div_one"].astype(str).str.strip().str.upper() == region_upper].copy()

    # Safety: if we filtered everything out, bail gracefully
    if df.empty:
        print(f"[WARN] No rows found for {div_one_filter} in {country}. Cannot run misalignment test.")
        return pd.DataFrame(), pd.DataFrame()

    # drop rows with missing coords
    df = (
        df
        .replace([np.inf, -np.inf], np.nan)
        .dropna(subset=['latitude', 'longitude'], how='any')
        .copy()
    )

    # normalize div_two/div_three for comparisons
    df['div_two_clean'] = df['div_two'].astype(str).str.strip().str.upper()
    df['div_three_clean'] = df['div_three'].astype(str).str.strip().str.upper()

    # 2. constituency centers (median lat/lon per div_two) BUT only within this region subset
    div2_centers = (
        df.groupby('div_two_clean')[['latitude', 'longitude']]
        .median()
        .rename(columns={'latitude': 'lat_med', 'longitude': 'lon_med'})
        .reset_index()
    )

    div2_names = div2_centers['div_two_clean'].to_list()
    div2_lat = div2_centers['lat_med'].to_numpy()
    div2_lon = div2_centers['lon_med'].to_numpy()

    # helper: haversine distance in meters between two lat/lon arrays
    def haversine_meters(lat1, lon1, lat2, lon2):
        R = 6371000.0
        lat1_r = np.radians(lat1)
        lon1_r = np.radians(lon1)
        lat2_r = np.radians(lat2)
        lon2_r = np.radians(lon2)

        dlat = lat2_r - lat1_r
        dlon = lon2_r - lon1_r

        a = np.sin(dlat/2.0)**2 + np.cos(lat1_r)*np.cos(lat2_r)*(np.sin(dlon/2.0)**2)
        c = 2.0 * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))
        return R * c  # meters

    # 3. Distance comparisons row-by-row
    best_match_list = []
    d_best_list = []
    d_own_list = []

    center_lookup = {
        row['div_two_clean']: (row['lat_med'], row['lon_med'])
        for _, row in div2_centers.iterrows()
    }

    for idx, row in df.iterrows():
        lat = row['latitude']
        lon = row['longitude']
        claimed = row['div_two_clean']

        # distance to each constituency centroid (within this region only)
        dists = haversine_meters(
            lat,
            lon,
            div2_lat,
            div2_lon
        )

        best_idx = int(np.argmin(dists))
        d_best = float(dists[best_idx])
        best_match = div2_names[best_idx]

        # distance to claimed constituency centroid
        if claimed in center_lookup:
            own_lat_med, own_lon_med = center_lookup[claimed]
            d_own = float(haversine_meters(lat, lon, own_lat_med, own_lon_med))
        else:
            d_own = float('inf')

        best_match_list.append(best_match)
        d_best_list.append(d_best)
        d_own_list.append(d_own)

    df['actual_closest_div_two'] = best_match_list
    df['dist_to_closest_m'] = d_best_list
    df['dist_to_claimed_m'] = d_own_list

    # 4. Mark suspicious rows
    df['suspicious'] = (
        (df['actual_closest_div_two'] != df['div_two_clean']) &
        (df['dist_to_closest_m'] <= max_distance_ratio * df['dist_to_claimed_m'])
    )

    suspicious_df = df[df['suspicious'] == True].copy()

    # 5. Row-level summary (for debug / QA)
    cols_keep = [
        'div_three',
        'div_three_clean',
        'div_two',
        'div_two_clean',
        'actual_closest_div_two',
        'dist_to_closest_m',
        'dist_to_claimed_m',
        'latitude',
        'longitude'
    ]

    ea_problem_rows = (
        suspicious_df[cols_keep]
        .drop_duplicates()
        .sort_values(by=['div_three_clean', 'div_two_clean', 'actual_closest_div_two'])
    )

    # 6. EA-level summary within the region
    ea_flags = (
        suspicious_df
        .groupby('div_three_clean')
        .agg(
            claimed_div_two=('div_two_clean', lambda x: x.mode().iat[0] if len(x.mode())>0 else list(x)[0]),
            most_common_alt=('actual_closest_div_two', lambda x: x.mode().iat[0] if len(x.mode())>0 else list(x)[0]),
            num_points=('div_three_clean', 'count'),
            median_dist_claimed_m=('dist_to_claimed_m', 'median'),
            median_dist_alt_m=('dist_to_closest_m', 'median')
        )
        .reset_index()
        .sort_values('num_points', ascending=False)
    )

    # 7. Majority-vote mismatch table
    ea_majority = (
        suspicious_df
        .groupby(['div_three_clean'])
        .agg(
            claimed_div_two=('div_two_clean', lambda x: x.mode().iat[0] if len(x.mode())>0 else list(x)[0]),
            most_common_alt=('actual_closest_div_two', lambda x: x.mode().iat[0] if len(x.mode())>0 else list(x)[0]),
            num_points=('div_three_clean', 'count')
        )
        .reset_index()
    )

    ea_majority_mismatch = ea_majority[
        ea_majority['claimed_div_two'] != ea_majority['most_common_alt']
    ].copy()

    # 8. Print nicely (scoped label!)
    scope_label = f"{div_one_filter} / {country}"

    pd.set_option('display.max_rows', None)
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', 200)

    print("\n=== EA MISASSIGNMENTS (majority vote) ===")
    print(f"Scope: {scope_label}")
    if ea_majority_mismatch.empty:
        print("No full EAs that overwhelmingly sit in someone else's constituency.")
    else:
        ea_majority_mismatch = ea_majority_mismatch.rename(columns={
            'div_three_clean': 'EA_div_three',
            'claimed_div_two': 'EA_claimed_div_two',
            'most_common_alt': 'EA_sits_near_div_two',
            'num_points': 'num_points_flagged'
        })
        print(ea_majority_mismatch.to_string(index=False))

    print("\n=== SUSPECT ELECTORAL AREAS (heuristic, no polygons) ===")
    print(f"Scope: {scope_label}")
    if ea_flags.empty:
        print("Great news: no suspicious EAs by centroid-distance test 🎉")
    else:
        print(ea_flags.to_string(index=False))

    print("\n--- Detailed suspicious rows (sample points) ---")
    print(f"Scope: {scope_label}")
    if ea_problem_rows.empty:
        print("No individual rows flagged.")
    else:
        print(ea_problem_rows.to_string(index=False))

    # 9. Save CSVs but name them with region
    out_base = script_dir.parent / f"{country.lower()}_{div_one_filter.replace(' ', '_').lower()}_ea_outside_constituency_heuristic"
    ea_problem_rows.to_csv(str(out_base) + "_rows.csv", index=False)
    ea_flags.to_csv(str(out_base) + "_ea_summary.csv", index=False)

    return ea_flags, ea_problem_rows


if __name__ == "__main__":
    _country = "GHANA"
    _div_one = "ASHANTI"
    _div_two = ""

    # pc_div_one_map(_country, _div_one)

    ea_div_one_map(
         _country,
         _div_one,
         legend_location="lower right",
         legend_columns=3,
         version=5
     )
    
    find_misaligned_electoral_areas_no_polygons(
    country=_country,
    div_one_filter=_div_one,
    max_distance_ratio=0.5
)

    # ea_country_map(_country, version=1)

    # pc_country_map(_country, version=2)

    # ea_div_two_map(_country, _div_two)
    #
    #pc_div_two_map(_country, _div_two)