"""Build a crosswalk between two maps of the same territory.

Eckert, Gvirtz, Liang, Peters, "Constructing Geographical Crosswalks:
Method and Application to US Counties since 1790", working paper, 2026. www.fpeckert.me/eglp

In Python:
    from geocross import crosswalk, Map, WeightingMap
    cw = crosswalk(Map('reporting.shp', id='rep_id'), Map('reference.shp', id='ref_id'))
    cw = crosswalk(Map('reporting.shp', id='rep_id'), Map('reference.shp', id='ref_id'),
                   weighting=WeightingMap('people.shp', 'pop'))

From the command line (cli.py; crosswalk --help after pip install, or python -m geocross.cli --help):
    crosswalk reporting.shp rep_id reference.shp ref_id crosswalk.csv

A crosswalk has one row per subunit, the part of a reporting unit that lies in one reference unit: the two IDs, the
uniform weight (the subunit's share of the area of its reporting unit) and the area of the subunit. A weighting map
adds the proportional weight: each subunit's share of the weighting variable of its reporting unit. The weighting map
must give a number everywhere: a grid, or polygons. This file reads and checks the inputs, says what it changes or
leaves out, puts the weighting map on a grid, and runs the method of Section I of the paper, which is in method.py.
See README.md.
"""
import os
from dataclasses import dataclass

import geopandas as gpd
import numpy as np
import pandas as pd

from . import method

EQUAL_AREA = ('equal area', 'equal earth', 'mollweide', 'sinusoidal', 'eckert iv', 'eckert vi', 'goode')
BYTES_PER_CELL = 150        # measured: memory per grid cell
WEIGHTS = ['weight_uniform', 'area', 'weight_proportional']
OVERLAP_CHECK_MAX_POLYGONS = 2000     # larger weighting maps are not checked for overlapping polygons (slow)
OVERLAP_TOLERANCE = 0.001             # the polygons overlap if their areas add up to this much more than their union


class InputError(ValueError):
    """An input that cannot work. The message says what to change."""


NOTES = {}


def note(name, text):
    """Keep a message about one map."""
    NOTES.setdefault(text, []).append(name)


def tell():
    """Print the kept messages, each once, with the maps it applies to."""
    for text, names in NOTES.items():
        who = ' and '.join(names)
        print(f"{who}: {text}")
    NOTES.clear()


def file_name(file):
    return os.path.basename(file) if isinstance(file, (str, os.PathLike)) else 'GeoDataFrame'


@dataclass
class Map:
    """One map: its file (any format geopandas reads) or a GeoDataFrame, and its column of unit IDs. For a file
    with several layers, layer names the one to read."""
    file: object
    id: str
    layer: str | None = None


@dataclass
class WeightingMap:
    """A weighting map: polygons that cover the territory, each with one number, the amount of the weighting variable
    in it, such as its number of people. Given as one of
      - a file or a GeoDataFrame of polygons, with the numbers in the named column. Polygons must not overlap. Every
        unit of the variable should be in exactly one row.
      - a grid file (a raster such as a GeoTIFF, column left out): its cells are the polygons.
    Points are not accepted: they give no number for the land between them."""
    file: object
    column: str | None = None
    layer: str | None = None


def crosswalk(reporting, reference, weighting=None, cell_size=500, min_area=0, area_crs=None, repair_geometry=True,
              max_memory_gb=12):
    """The crosswalk from the reporting map to the reference map, each a Map, as a DataFrame with one row per subunit.

    With the two maps alone, the crosswalk has the uniform weights (column weight_uniform): each subunit's share of
    the area of its reporting unit. With a weighting map (weighting, a WeightingMap), it also has the proportional
    weights (column weight_proportional): each subunit's share of the weighting variable of its reporting unit. A
    reporting unit in which the weighting variable is zero is split by the number of grid cells in each subunit.
    Other settings:
      cell_size        the side of each cell of the grid on which the weighting map is added up, in the units of the
                       projection (meters for most)
      min_area         drop subunits of this area or less (thin strips)
      area_crs         the projection in which areas are measured; by default the reporting map's own if it preserves
                       areas, and otherwise a Lambert azimuthal equal-area projection centered on the reporting map.
                       The maps may come in different projections: each is converted to this one
      repair_geometry  repair invalid polygons before measuring areas
      max_memory_gb    stop if the grid would need more memory than this"""
    weighting = as_weighting_map(weighting)
    check_inputs(reporting, reference, [weighting], cell_size)
    names = [f'reporting map ({file_name(reporting.file)})', f'reference map ({file_name(reference.file)})']
    try:
        rep, ref = (read_map(m, name, repair_geometry) for m, name in zip((reporting, reference), names))
        crs = area_projection(area_crs, rep)
        rep, ref = (convert(m, crs, name) for m, name in zip((rep, ref), names))
        cols = ['weight_proportional'] if weighting else []
        out = method.uniform_weights(rep, ref)
        if weighting:                                              # the weighting map is added up on a grid of cells
            grid = make_grid([rep, ref], cell_size, max_memory_gb)
            units, ref_units = grid.units(rep), grid.units(ref)
            if not (units > 0).any():
                raise InputError(f"No grid cell has its center in the reporting map: cell_size = {cell_size:g} is "
                                 f"too large for these maps. Choose a smaller cell_size.")
            values, small = on_grid(grid, weighting, f'weighting map ({file_name(weighting.file)})', crs)
            known = np.bincount(units, weights=~np.isnan(values))[units] > 0
            say_unknown(units, values, small, names[0])
            values = method.fill_unknown(units, values, np.ones(grid.n))       # unknown cells: their unit's average
            values = np.where(known, values, 0) + small                        # polygons smaller than a cell
            if not values[units > 0].sum() > 0:
                raise InputError(f"The weighting map ({file_name(weighting.file)}) holds nothing inside the reporting "
                                 f"map. Check that it covers the same territory and that its coordinate system is "
                                 f"right.")
            w = method.weights(method.subunits(units, ref_units, values))
            w['id_reporting'] = rep['id'].to_numpy()[w['unit'] - 1]
            w['id_reference'] = ref['id'].to_numpy()[w['ref'] - 1]
            out = add_grid_weights(out, w, cols, names[0])
        check_output(out, rep, cols, names[0])
        if min_area > 0:
            out = drop_slivers(out, cols, min_area, names[0])
    finally:
        tell()
    rep_id, ref_id = reporting.id, reference.id
    if rep_id == ref_id or {rep_id, ref_id} & set(WEIGHTS):
        rep_id, ref_id = rep_id + '_reporting', ref_id + '_reference'
    return out[['id_reporting', 'id_reference', 'weight_uniform', 'area'] + cols].rename(
        columns={'id_reporting': rep_id, 'id_reference': ref_id})


def as_weighting_map(s):
    """A WeightingMap from what the user gave: a WeightingMap, a pair (file, column), or a file alone."""
    if s is None or isinstance(s, WeightingMap):
        return s
    return WeightingMap(*s) if isinstance(s, (tuple, list)) else WeightingMap(s)


def check_files(maps, cell_size):
    for f in [x.file for x in maps if x]:
        if isinstance(f, (str, os.PathLike)) and '://' not in str(f) and not os.path.exists(f):
            raise InputError(f"Not found: {f}")
    if not cell_size > 0:
        raise InputError("cell_size must be positive.")


def check_inputs(reporting, reference, maps, cell_size):
    """Stop with a clear message on inputs that cannot work, before any slow step."""
    if not isinstance(reporting, Map) or not isinstance(reference, Map):
        raise InputError("Describe each map as Map(file, id), for example Map('reporting.shp', id='rep_id').")
    check_files([WeightingMap(reporting.file), WeightingMap(reference.file)] + maps, cell_size)


def read_file(m):
    """The map file or GeoDataFrame of a Map or a WeightingMap. Stops if a file has several layers and none is named."""
    if not isinstance(m.file, (str, os.PathLike)):
        return m.file.copy()
    try:
        layers = gpd.list_layers(m.file)
        layers = list(layers.loc[layers['geometry_type'].notna(), 'name'])       # tables without a map do not count
    except Exception:
        layers = []
    call, option = (('Map(file, id', '--reporting-layer or --reference-layer') if isinstance(m, Map)
                    else ('WeightingMap(file, column', '--weighting-layer'))
    if m.layer is None and len(layers) > 1:
        raise InputError(f"{file_name(m.file)} has several layers: {layers}. Name the one to read, for example "
                         f"{call}, layer='{layers[0]}') (on the command line: {option}), "
                         f"or save it as a file of its own.")
    if m.layer is not None and layers and m.layer not in layers:
        raise InputError(f"{file_name(m.file)} has no layer '{m.layer}'. Its layers are: {layers}.")
    return gpd.read_file(m.file, layer=m.layer or (layers[0] if len(layers) == 1 else None))


def polygons_only(shape):
    """The polygons of a shape, or None if it has none. Repairing an invalid polygon can leave lines and points."""
    import shapely
    parts = [p for p in shapely.get_parts(shape) if p.geom_type in ('Polygon', 'MultiPolygon')]
    return shapely.union_all(parts) if parts else None


def numbers(values, what):
    """values as numbers (NaN where empty); stops on values that are not numbers or are negative."""
    x = pd.to_numeric(values, errors='coerce')
    bad = x.isna() & pd.Series(values).notna().to_numpy()
    if bad.any():
        raise InputError(f"{what} holds values that are not numbers, e.g. {list(pd.Series(values)[bad][:3])}. Write "
                         f"numbers without thousands separators.")
    if (x < 0).any():
        raise InputError(f"{what} holds negative values, e.g. {list(x[x < 0][:3])}.")
    return x


def read_map(m, name, repair=True):
    """Read one map, keep its IDs (as column id) and its polygons, and check them. Rows without polygons are
    dropped, and rows that share an ID are merged into one unit."""
    try:
        shp = read_file(m)
    except InputError:
        raise
    except Exception:
        shp = None
    if not isinstance(shp, gpd.GeoDataFrame):
        raise InputError(f"{name} is not a map: it cannot be read as a file of polygons.")
    if m.id not in shp.columns:
        raise InputError(f"{name} has no column '{m.id}'. Its columns are: {list(shp.columns)}")
    if shp.crs is None:
        raise InputError(f"{name} has no coordinate system (.prj file). Set one with .set_crs() first.")
    x0, y0, x1, y1 = shp.total_bounds
    if shp.crs.is_geographic and (x0 < -181 or x1 > 181 or y0 < -91 or y1 > 91):
        raise InputError(f"{name}: its coordinate system is in degrees, but its coordinates are not. The coordinate "
                         f"system (.prj file) is wrong.")
    shp = gpd.GeoDataFrame({'id': shp[m.id].to_numpy()}, geometry=shp.geometry.values, crs=shp.crs)
    if shp['id'].isna().any():
        raise InputError(f"{name}: {int(shp['id'].isna().sum())} rows have no ID in column '{m.id}'.")
    empty = shp.geometry.isna() | shp.geometry.is_empty
    if empty.any():
        note(name, f"{int(empty.sum())} rows without polygons are left out: {list(shp.loc[empty, 'id'][:5])}")
        shp = shp[~empty]
    other = ~shp.geom_type.isin(['Polygon', 'MultiPolygon'])       # lines and points, as clipping a map leaves them
    if other.any():
        shp = shp.set_geometry(shp.geometry.where(~other, shp.geometry[other].apply(polygons_only)))
        gone = shp.geometry.isna() | shp.geometry.is_empty
        note(name, f"{int(other.sum())} rows hold lines or points; {int(gone.sum())} of them hold no polygon and are "
                   f"left out: {list(shp.loc[gone, 'id'][:5])}")
        shp = shp[~gone]
    invalid = ~shp.geometry.is_valid
    if invalid.any():
        ids = list(shp.loc[invalid, 'id'][:5])
        if repair:
            repaired = shp.geometry.make_valid()
            mixed = ~repaired.geom_type.isin(['Polygon', 'MultiPolygon'])       # the repair left lines or points
            repaired[mixed] = repaired[mixed].apply(polygons_only)
            shp = shp.set_geometry(repaired)
            note(name, f"repaired {int(invalid.sum())} invalid polygons, e.g. {ids}")
            gone = shp.geometry.isna() | shp.geometry.is_empty
            if gone.any():
                note(name, f"{int(gone.sum())} invalid polygons have no area and are left out: "
                           f"{list(shp.loc[gone, 'id'][:5])}")
                shp = shp[~gone]
        else:
            note(name, f"{int(invalid.sum())} invalid polygons, e.g. {ids}; their weights can be wrong.")
    if not len(shp):
        raise InputError(f"{name} holds no polygons.")
    merged = shp['id'].duplicated(keep=False)
    if merged.any():
        note(name, f"{shp.loc[merged, 'id'].nunique()} IDs have several rows, which are merged into one unit")
        shp = shp.dissolve(by='id', as_index=False)
    return shp.reset_index(drop=True)


def convert(shp, crs, name):
    """A map in the projection crs. Says so if the map came in another projection."""
    if shp.crs != crs:
        note(name, f"converted from the projection {shp.crs.name} to the one in which areas are measured.")
        shp = shp.to_crs(crs)
    return shp


def is_equal_area(crs):
    """True if the projection preserves areas (Albers, Lambert azimuthal, Mollweide, Equal Earth, ...)."""
    from pyproj import CRS
    try:
        crs = CRS(crs)
        crs = crs.source_crs if crs.is_bound else crs
        return crs.is_projected and any(k in crs.coordinate_operation.method_name.lower() for k in EQUAL_AREA)
    except Exception:
        return False


def area_projection(area_crs, shp):
    """The projection in which areas are measured: area_crs, or the reporting map's own if it preserves areas,
    or a Lambert azimuthal equal-area projection centered on the reporting map."""
    from pyproj import CRS
    if area_crs is not None:
        if CRS(area_crs).is_geographic:
            raise InputError(f"area_crs {area_crs} is in degrees; choose a projection in meters that preserves areas.")
        if not is_equal_area(area_crs):
            print(f"Warning: area_crs {area_crs} may not preserve areas; the weights can be distorted.")
        return area_crs
    if is_equal_area(shp.crs):
        return shp.crs
    b = shp.to_crs('EPSG:4326').bounds
    x0, y0, x1, y1 = b['minx'].min(), b['miny'].min(), b['maxx'].max(), b['maxy'].max()
    if x1 - x0 > 180:                                    # a map across the 180th meridian: center it there
        x0, x1 = (b['minx'] % 360).min(), (b['maxx'] % 360).max()
    lon = ((x0 + x1) / 2 + 180) % 360 - 180
    crs = f'+proj=laea +lat_0={(y0 + y1) / 2:.4f} +lon_0={lon:.4f} +datum=WGS84 +units=m'
    print(f"Measuring areas in a Lambert azimuthal equal-area projection centered on the reporting map ({crs}), "
          f"since its own projection ({shp.crs.name}) does not preserve areas. Set area_crs to choose another.")
    return crs


def is_grid_file(file):
    """True if the file is a grid file (a raster)."""
    import rasterio
    if not isinstance(file, (str, os.PathLike)):
        return False
    try:
        with rasterio.open(file) as src:
            return src.count > 0
    except Exception:
        return False


def read_shapes(weighting, name, crs=None):
    """The polygons of a weighting map (a file or a GeoDataFrame), in the projection crs if given, with their numbers
    in the column value (missing if the map has no column of numbers). Rows without a shape are left out and invalid
    polygons are repaired. Says so if its polygons overlap."""
    try:
        t = read_file(weighting)
        t.geometry
    except InputError:
        raise
    except Exception:
        raise InputError(f"The {name} must be a map: a file or a GeoDataFrame of polygons, or a grid "
                         f"file.") from None
    if t.crs is None:
        raise InputError(f"The {name} has no coordinate system. Set one with .set_crs() first.")
    t.columns = [c if c == t.geometry.name else str(c) for c in t.columns]
    if weighting.column is not None and str(weighting.column) not in t.columns:
        raise InputError(f"The {name} has no column '{weighting.column}'. Its columns are: {list(t.columns)}.")
    value = np.nan
    if weighting.column is not None:
        value = numbers(t[str(weighting.column)], f"The {name}: column '{weighting.column}'")
    t = gpd.GeoDataFrame({'value': pd.Series(value, index=t.index)}, geometry=t.geometry, crs=t.crs)
    empty = t.geometry.isna() | t.geometry.is_empty
    if empty.any():
        print(f"{name}: {int(empty.sum())} rows without a shape are left out")
    t = t[~empty].reset_index(drop=True)
    lines = t.geom_type.isin(['LineString', 'MultiLineString', 'LinearRing', 'GeometryCollection'])
    if lines.any():                                                # as clipping a map leaves them; points still stop
        t = t.set_geometry(t.geometry.where(~lines, t.geometry[lines].apply(polygons_only)))
        gone = t.geometry.isna() | t.geometry.is_empty
        note(name, f"{int(gone.sum())} rows hold lines and no polygon and are left out")
        t = t[~gone].reset_index(drop=True)
    invalid = ~t.geometry.is_valid
    if invalid.any():                                              # as for the two maps: repair, keep the polygons
        repaired = t.geometry.where(~invalid, t.geometry.make_valid())
        mixed = invalid & ~repaired.geom_type.isin(['Polygon', 'MultiPolygon'])
        repaired[mixed] = repaired[mixed].apply(polygons_only)
        t = t.set_geometry(repaired)
        t = t[~(t.geometry.isna() | t.geometry.is_empty)].reset_index(drop=True)
        note(name, f"repaired {int(invalid.sum())} invalid polygons")
    t = t if crs is None else convert(t, crs, name)
    area = t.geometry[t.geom_type.isin(['Polygon', 'MultiPolygon'])]
    if len(area) > OVERLAP_CHECK_MAX_POLYGONS:
        print(f"  The polygons of the {name} were not checked for overlaps (more than "
              f"{OVERLAP_CHECK_MAX_POLYGONS:,} polygons). They must not overlap.")
    elif len(area) and not t.crs.is_geographic and area.area.sum() > (1 + OVERLAP_TOLERANCE) * area.union_all().area:
        print(f"  Warning: the polygons of the {name} overlap. Each grid cell takes the number of one polygon only, "
              f"so cut overlapping polygons apart first (for example a county and the towns inside it).")
    return t


def on_grid(grid, weighting, name, crs):
    """A weighting map on the grid: the number of each cell from polygons or from a grid file (missing where unknown),
    and the number that polygons smaller than a cell add to the cell that contains them."""
    if is_grid_file(weighting.file):
        if weighting.column is not None:
            note(name, f"is a grid file, which has no columns; the name '{weighting.column}' is ignored.")
        if weighting.layer is not None:
            note(name, f"is a grid file, which has no layers; the name '{weighting.layer}' is ignored.")
        return read_grid(grid, weighting.file, name), np.zeros(grid.n)
    if weighting.column is None:
        raise InputError(f"The {name} is a map of polygons, so it needs a column with one number for each polygon: "
                         f"WeightingMap(file, column='name'), or --weighting FILE COLUMN on the command line.")
    t = read_shapes(weighting, name, crs)
    if not t.geom_type.isin(['Polygon', 'MultiPolygon']).all():
        raise InputError(f"The {name} must hold polygons, or be a grid file: the variable has to be known "
                         f"everywhere, and points say nothing about the land between them.")
    return shapes_on_grid(grid, t, name)


def shapes_on_grid(grid, t, name):
    """Polygons with numbers on the grid, in two parts. The number of each polygon is spread evenly over its
    cells. Cells of a polygon without a number, and cells outside every polygon, are unknown. A polygon too small
    to hold a cell center puts its number in the cell that contains it; these numbers are returned separately."""
    polygons = grid.units(t)                                       # the row of the polygon of each cell, from 1
    counts = pd.Series(t['value'].to_numpy(dtype=float), index=np.arange(1, len(t) + 1))
    small = (np.bincount(polygons, minlength=len(t) + 1)[1:] == 0) & (counts.to_numpy() > 0)
    values = method.evenly(polygons, counts.where(~small, 0))
    in_cell = np.zeros(grid.n)
    if small.any():
        in_cell, off = method.in_cell(grid, t.geometry[small], counts.to_numpy()[small])
        if off:
            print(f"  {name}: {off} polygons lie outside the grid and are left out")
    return values, in_cell


def read_grid(grid, file, name):
    """A weighting map given as a grid file: the numbers of its cells, added up into the cells of our grid. Cells
    without data are unknown (NaN)."""
    import rasterio
    from rasterio.warp import Resampling, reproject
    try:
        src = rasterio.open(file)
    except Exception:
        raise InputError(f"The {name} cannot be read as a grid file.") from None
    with src:
        if src.crs is None:
            raise InputError(f"The {name} has no coordinate system.")
        if src.crs != grid.crs:
            note(name, "converted from its projection to the one in which areas are measured.")
        people = np.full((grid.h, grid.w), np.nan)             # cells that the file does not cover stay unknown
        reproject(rasterio.band(src, 1), people, dst_transform=grid.transform, dst_crs=grid.crs.to_wkt(),
                  src_nodata=src.nodata, dst_nodata=np.nan, resampling=Resampling.sum)
    if (people < 0).any():
        raise InputError(f"The {name} holds negative values. If a negative number marks the cells without data, set "
                         f"it as the nodata value of the file.")
    return people.ravel()


def save_grid(path, grid, values):
    """Save the number of each grid cell as a GeoTIFF file, which a GIS program or crosswalk can read. Cells
    without information hold no data."""
    import rasterio
    with rasterio.open(path, 'w', driver='GTiff', height=grid.h, width=grid.w, count=1, dtype='float64',
                       nodata=np.nan, crs=grid.crs.to_wkt(), transform=grid.transform, compress='deflate') as f:
        f.write(values.reshape(grid.h, grid.w), 1)
    print(f"saved the number of each grid cell in {path}")


def make_grid(frames, cell_size, max_memory_gb):
    """The grid that covers the maps at cell_size. Stops if it would need more memory than max_memory_gb."""
    grid = method.Grid.covering(frames, cell_size)
    gb = grid.n * BYTES_PER_CELL / 1e9
    if gb > 1:
        print(f"Grid: {grid.h:,} by {grid.w:,} cells of {cell_size:g}; about {gb:.2g} GB of memory for the grid (the "
              f"overlay of the maps needs more)")
    if gb > max_memory_gb:
        raise InputError(f"The grid would need about {gb:.0f} GB, more than max_memory_gb = {max_memory_gb}. The "
                         f"grid covers the rectangle around all maps, so leaving out far-away parts (such as "
                         f"distant islands) helps most; a larger cell_size or a higher max_memory_gb also work.")
    return grid


def say_unknown(units, values, small, name):
    """Say how many reporting units the weighting map gives no number for, and how many it gives a number for on less
    than half of their land. Changes nothing."""
    cells = np.bincount(units)[1:]
    with_number = np.bincount(units, weights=~np.isnan(values))[1:]
    in_small = np.bincount(units, weights=small)[1:]
    none = (cells > 0) & (with_number == 0) & (in_small == 0)
    little = (with_number > 0) & (with_number < 0.5 * cells)
    if none.any():
        note(name, f"the weighting map gives no number for {int(none.sum())} reporting units; they are divided by the "
                   f"number of grid cells in each subunit, which is close to their uniform weights.")
    if little.any():
        note(name, f"the weighting map gives a number for less than half of the land of {int(little.sum())} reporting "
                   f"units; the rest of their land takes the average of the land with a number.")


def add_grid_weights(out, g, cols, name):
    """Add the proportional weights to the uniform ones, keeping their rows and order. Subunits that only the grid
    sees are added at the end with a uniform weight of 0. A reporting unit that contains no cell of the reference
    map keeps its uniform weights."""
    g = g[['id_reporting', 'id_reference', 'cells'] + cols]
    out = out.merge(g, on=['id_reporting', 'id_reference'], how='left')
    extra = g.merge(out[['id_reporting', 'id_reference']], how='left', indicator=True)
    extra = extra[extra['_merge'] == 'left_only'].drop(columns='_merge').assign(weight_uniform=0.0, area=0.0)
    out = pd.concat([out, extra], ignore_index=True)
    no_cells = ~out['id_reporting'].isin(g['id_reporting'])
    missed = ~no_cells & out[cols[0]].isna() & (out['weight_uniform'] >= 0.01)
    for c in cols:
        out[c] = out[c].where(~no_cells, out['weight_uniform']).fillna(0)
    if no_cells.any():
        note(name, f"{out.loc[no_cells, 'id_reporting'].nunique()} reporting units contain no grid cell inside the "
              f"reference map and keep their uniform weights; a smaller cell_size helps.")
    if missed.any():
        note(name, f"{int(missed.sum())} subunits with a uniform weight of 1% or more hold no grid cell (for "
              f"example reference units smaller than a cell) and get a proportional weight of 0, "
              f"e.g. {list(zip(out.loc[missed, 'id_reporting'], out.loc[missed, 'id_reference']))[:3]}; a smaller "
              f"cell_size helps.")
    few = g.groupby('id_reporting')['cells'].sum() < 20
    if few.any():
        note(name, f"{int(few.sum())} reporting units hold fewer than 20 grid cells; their proportional weights are "
              f"coarse. A smaller cell_size helps.")
    return out.drop(columns='cells')


def drop_slivers(out, cols, min_area, name):
    """Drop the subunits of min_area or less and rescale every weight of each reporting unit to sum to one. A weight
    that is zero on all the remaining subunits of a unit becomes the unit's uniform weight."""
    keep = out['area'] > min_area
    lost = sorted(set(out['id_reporting']) - set(out.loc[keep, 'id_reporting']))
    if lost:
        note(name, f"{len(lost)} reporting units have only subunits of min_area or less and are not in the crosswalk, "
                   f"e.g. {lost[:5]}")
    out = out[keep].copy()
    sums = out.groupby('id_reporting')[['weight_uniform'] + cols].transform('sum')
    out['weight_uniform'] = out['weight_uniform'] / sums['weight_uniform']
    for c in cols:
        out[c] = (out[c] / sums[c]).where(sums[c] > 0, out['weight_uniform'])
    return out


def check_output(out, rep, cols, name):
    """Report reporting units without any subunit or only partly covered by the reference map, and stop if a weight
    is missing or the weights of a unit do not sum to one."""
    lost = ~rep['id'].isin(out['id_reporting'])
    if lost.any():
        note(name, f"{int(lost.sum())} reporting units have no subunit in the reference map "
              f"and are not in the crosswalk, e.g. {list(rep.loc[lost, 'id'][:5])}")
    covered = out.groupby('id_reporting')['area'].sum() / rep.set_index('id').area
    partly = covered[covered < 0.99]
    if len(partly):
        note(name, f"{len(partly)} reporting units lie partly outside the reference map (less than 99% of their "
              f"area is covered); their weights split them over the covered part, e.g. {list(partly.index[:5])}")
    for c in ['weight_uniform'] + cols:
        nan = out[c].isna()
        if nan.any():
            raise InputError(f"{name}: {c} is missing for {out.loc[nan, 'id_reporting'].nunique()} reporting units, "
                             f"e.g. {list(out.loc[nan, 'id_reporting'].unique()[:5])}. Check their polygons.")
        sums = out.groupby('id_reporting')[c].sum()
        if not np.allclose(sums[sums > 0], 1):
            raise InputError(f"{name}: {c} does not sum to one for {int((~np.isclose(sums[sums > 0], 1)).sum())} "
                             f"reporting units.")
