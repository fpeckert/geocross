"""Draw the three maps of the example, one panel per file in data/, and save the picture as maps.png.

    python example/draw_maps.py

Needs matplotlib, which the package itself does not use. The maps are drawn as they are in the files. The thin white
lines are only a guide for the eye: the illustrative territory consists of 50 hexagons of equal size.
"""
import os

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
from shapely.geometry import Point, Polygon

HERE = os.path.dirname(os.path.abspath(__file__))
RADIUS = 10000                                               # of one hexagon, in meters
GRAY, INK = '#e4e4e2', '#222222'
BLUE, RED, GREEN = '#1f4e9c', '#b2182b', '#3b7a57'           # borders of the reporting, reference and weighting map
LIGHT, STRONG = np.array([0.93, 0.95, 0.98]), np.array([0.56, 0.69, 0.87])   # few and many people per square km


def read(name):
    return gpd.read_file(os.path.join(HERE, 'data', name + '.shp'))


def hexagons(territory):
    """The outlines of the hexagons of the territory."""
    angles = np.radians([30, 90, 150, 210, 270, 330])
    out = []
    for row in range(8):
        for col in range(8):
            x, y = np.sqrt(3) * RADIUS * (col + 0.5 * (row % 2)), -1.5 * RADIUS * row
            if territory.contains(Point(x, y)):
                out.append(Polygon([(x + RADIUS * np.cos(a), y + RADIUS * np.sin(a)) for a in angles]))
    return gpd.GeoSeries(out, crs=None)


def borders(ax, units, territory, color, seams):
    """The outlines of the hexagons, and on top the borders between the units of a map."""
    seams.boundary.plot(ax=ax, color='white', linewidth=0.8)
    inner = units.boundary.union_all().difference(territory.boundary.buffer(1))
    gpd.GeoSeries([inner]).plot(ax=ax, color=color, linewidth=2)


def label(ax, x, y, text, color=INK, bold=False, ha='center'):
    ax.text(x, y, text, color=color, ha=ha, va='center', fontsize=9, fontweight='bold' if bold else 'normal')


if __name__ == '__main__':
    reporting, reference, population = (read(n) for n in ('reporting', 'reference', 'population'))
    territory = reporting.union_all()
    seams = hexagons(territory)
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 3.6))
    a, b, d = axes

    reporting.plot(ax=a, color=GRAY)
    borders(a, reporting, territory, BLUE, seams)
    label(a, -42000, -45000, 'A', BLUE, True)
    label(a, -42000, -56000, '100 people')
    label(a, 165000, -45000, 'B', BLUE, True)
    label(a, 165000, -56000, '200 people')
    a.set_title('Reporting map: reporting.shp\nunits A and B, with their people', fontsize=10)

    reference.plot(ax=b, color=GRAY)
    borders(b, reference, territory, RED, seams)
    for name, (x, y) in {'X': (-12000, -12000), 'Y': (-12000, -85000), 'Z': (160000, -72000)}.items():
        label(b, x, y, name, RED, True)
    b.set_title('Reference map: reference.shp\nunits X, Y and Z', fontsize=10)

    density = population['pop'] / population.area
    shade = [tuple(LIGHT + (STRONG - LIGHT) * v / density.max()) for v in density]
    population.plot(ax=d, color=shade)
    borders(d, population, territory, GREEN, seams)
    label(d, 22000, 20000, 'dense part of A: 76 people')
    label(d, -12000, -72000, 'rest of A:\n24 people', ha='right')
    label(d, 150000, -60000, 'B:\n200 people', ha='left')
    d.set_title('Weighting map, people: population.shp\nthree polygons with their people (darker: more per square km)',
                fontsize=10)

    for ax in axes.flat:
        ax.set_xlim(-75000, 215000)
        ax.set_ylim(-120000, 28000)
        ax.set_aspect('equal')
        ax.set_axis_off()
    fig.tight_layout(h_pad=1.5)
    fig.savefig(os.path.join(HERE, 'maps.png'), dpi=150, facecolor='white')
