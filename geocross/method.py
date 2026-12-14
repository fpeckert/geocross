"""The method of Section I of the paper, for any maps of the same territory.

Eckert, Gvirtz, Liang, Peters, "Constructing Geographical Crosswalks:
Method and Application to US Counties since 1790", working paper, 2026. www.fpeckert.me/eglp

A crosswalk holds a weight for each subunit, the part of a reporting unit that lies in one reference unit. The uniform
weight is the subunit's share of the area of its reporting unit; it comes from the exact overlay of the two maps
(uniform_weights). The proportional weight is the subunit's share of a weighting variable, such as the number of
people, in its reporting unit (equation 2 of the paper). The weighting variable is added up on a grid of square cells
(class Grid): each cell belongs to the unit of each map that contains its center, and each subunit gets the sum of
its cells (subunits, weights).

The number of each polygon of a weighting map is spread evenly over its cells (evenly). A missing number is unknown,
not zero: cells without information take the average of the rest of their reporting unit (fill_unknown).
"""
import numpy as np
import pandas as pd
import geopandas as gpd
# rasterio is needed only for the grid; it is imported where it is used, so that the uniform weights need
# geopandas alone.


def uniform_weights(reporting, reference):
    """Uniform weights. reporting and reference are GeoDataFrames with the columns 'id' and 'geometry', in
    one projection that preserves areas. Returns one row per subunit: id_reporting, id_reference, area (of the
    subunit) and weight, the subunit's share of the area of its reporting unit that the reference map covers."""
    rep = reporting.rename(columns={'id': 'id_reporting'})[['id_reporting', 'geometry']]
    ref = reference.rename(columns={'id': 'id_reference'})[['id_reference', 'geometry']]
    d = gpd.overlay(rep, ref, how='intersection', keep_geom_type=True)
    if d.empty:
        raise ValueError("The two maps do not overlap. Check that they cover the same territory and that their "
                         "coordinate systems are right.")
    d['area'] = d.area
    d = d[d['area'] > 0].copy()
    d['weight_uniform'] = d['area'] / d.groupby('id_reporting')['area'].transform('sum')
    return pd.DataFrame(d[['id_reporting', 'id_reference', 'area', 'weight_uniform']])


def shares(groups, w):
    """Each cell's share of its group's total of w (for example a unit's), or 1/n of it for the n cells of a group
    whose total is zero."""
    total, n = np.bincount(groups, weights=w)[groups], np.bincount(groups)[groups]
    return np.divide(w, total, out=1 / n, where=total > 0)


class Grid:
    """A grid of square cells, numbered row by row from the top left."""

    def __init__(self, transform, height, width, crs):
        self.transform, self.h, self.w, self.crs = transform, height, width, crs

    @property
    def n(self):
        return self.h * self.w

    @classmethod
    def covering(cls, maps, cell_size):
        """A grid with cells of cell_size (in the units of the projection) that covers the maps, GeoDataFrames
        in one projection. Its corner lies at a multiple of cell_size, so that grids of different calls line up."""
        from rasterio.transform import Affine
        if cell_size <= 0:
            raise ValueError("cell_size must be positive.")
        x0, y0, x1, y1 = pd.concat([m.geometry for m in maps]).total_bounds
        x0, y1 = np.floor(x0 / cell_size) * cell_size, np.ceil(y1 / cell_size) * cell_size
        w, h = int(np.ceil((x1 - x0) / cell_size)), int(np.ceil((y1 - y0) / cell_size))
        return cls(Affine(cell_size, 0, x0, 0, -cell_size, y1), h, w, maps[0].crs)

    def units(self, gdf, codes=None):
        """The unit of gdf that contains each cell's center, as a positive integer code (0 for none). The codes
        are given, one per row of gdf, or else count the rows from 1."""
        from rasterio.features import rasterize
        codes = np.arange(1, len(gdf) + 1) if codes is None else codes
        return rasterize(zip(gdf.geometry, codes), out_shape=(self.h, self.w), transform=self.transform, fill=0,
                         dtype='int32').ravel()

    def cells_of(self, x, y):
        """The cell that contains each point (projected coordinates), and whether the point lies on the grid."""
        t = self.transform
        col = np.floor((np.asarray(x) - t.c) / t.a).astype(int)
        row = np.floor((np.asarray(y) - t.f) / t.e).astype(int)
        on = (row >= 0) & (row < self.h) & (col >= 0) & (col < self.w)
        return np.where(on, row * self.w + col, 0), on


def in_cell(grid, geometry, people):
    """The numbers of polygons too small to hold a cell center, each put in the cell that contains it. geometry: a
    GeoSeries in the grid's projection. Returns the number per cell and the number of polygons that lie off the
    grid."""
    p = geometry.representative_point()
    cell, on = grid.cells_of(p.x.to_numpy(), p.y.to_numpy())
    people = np.asarray(people, dtype=float)
    return np.bincount(cell[on], weights=people[on], minlength=grid.n), int((~on).sum())


def fill_unknown(groups, values, area):
    """Missing is not zero. A cell without a number (NaN) gets the average of the known cells of its group per unit
    of area, times its own area. In a group whose known cells hold nothing, or that has no known cell, the cells
    without a number get their area. groups: the group of each cell (for example its polygon)."""
    known = ~np.isnan(values)
    if known.all():
        return values
    m = int(groups.max()) + 1
    total = np.bincount(groups, weights=np.where(known, values, 0), minlength=m)
    land = np.bincount(groups, weights=area * known, minlength=m)
    density = np.divide(total, land, out=np.zeros(m), where=land > 0)[groups]
    return np.where(known, values, np.where(density > 0, density * area, area))


def evenly(polygons, counts):
    """The number of each polygon spread evenly over its cells. polygons: the polygon of each cell (0 for none);
    counts: the number of each polygon, indexed by polygon. Returns the number of each cell, unknown (NaN) in the
    cells of a polygon without a number and outside every polygon."""
    m = int(polygons.max()) + 1
    count = pd.Series(counts).reindex(range(m)).to_numpy(dtype=float, copy=True)
    count[0] = np.nan                                                  # cells outside every polygon
    return shares(polygons, np.ones(len(polygons))) * count[polygons]


def subunits(units, ref, amount):
    """The cells of each subunit added up. units and ref: the unit of each cell on the reporting and the reference
    map; amount: the number of the weighting map in each cell. One row per subunit: unit, ref, cells and amount. Only
    cells that lie in a unit of both maps count."""
    keep = np.flatnonzero((units > 0) & (ref > 0))
    cells = pd.DataFrame({'unit': units[keep], 'ref': ref[keep], 'cells': 1, 'amount': amount[keep].astype(np.float64)})
    return cells.groupby(['unit', 'ref'], as_index=False).sum()


def weights(d):
    """Equation (2) of the paper on the grid: each subunit's share of its reporting unit's cells (weight_cells) and of
    its amount (weight_proportional). A unit whose amount is zero gets its cell shares as weight_proportional."""
    d = d.copy()
    total = d.groupby('unit').transform('sum')
    d['weight_cells'] = d['cells'] / total['cells']
    d['weight_proportional'] = (d['amount'] / total['amount']).where(total['amount'] > 0, d['weight_cells'])
    return d[['unit', 'ref', 'cells', 'weight_cells', 'weight_proportional']]
