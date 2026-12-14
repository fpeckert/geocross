"""The command line: crosswalk --help (after pip install), or python -m geocross.cli --help.

Eckert, Gvirtz, Liang, Peters, "Constructing Geographical Crosswalks:
Method and Application to US Counties since 1790", working paper, 2026. www.fpeckert.me/eglp

    crosswalk reporting.shp rep_id reference.shp ref_id crosswalk.csv

Runs crosswalk() for the two maps and saves the result as a csv file. See README.md.
"""
import argparse
import os
import sys

from .main import Map, WeightingMap, crosswalk


def main(argv=None):
    p = argparse.ArgumentParser(
        description='Build a crosswalk between two maps of the same territory. See README.md.',
        usage='crosswalk REPORTING_FILE REPORTING_ID REFERENCE_FILE REFERENCE_ID OUTPUT [options]',
        epilog='Give the options after the five arguments.')
    p.add_argument('files', nargs=5, metavar='FILE_OR_ID',
                   help="the reporting map's file and ID column, the reference map's file and ID column, and the "
                        "csv file to save the crosswalk in")
    p.add_argument('--weighting', nargs='+', metavar=('FILE', 'COLUMN'),
                   help='a weighting map: polygons and their column of numbers, or a grid file (no column)')
    p.add_argument('--reporting-layer', help='the layer of the reporting map, if its file has several')
    p.add_argument('--reference-layer', help='the layer of the reference map, if its file has several')
    p.add_argument('--weighting-layer', help='the layer of the weighting map, if its file has several')
    p.add_argument('--cell-size', type=float, default=500, help='the side of each grid cell (default: 500)')
    p.add_argument('--min-area', type=float, default=0, help='drop subunits of this area or less (default: 0)')
    p.add_argument('--area-crs', help='the projection in which areas are measured')
    p.add_argument('--no-repair-geometry', action='store_true', help='do not repair invalid polygons')
    p.add_argument('--max-memory-gb', type=float, default=12, help='stop above this memory for the grid (default: 12)')
    a = p.parse_args(argv)
    output = a.files[4]
    if a.weighting is not None and len(a.weighting) > 2:
        p.error('--weighting takes a file and at most one column')
    if a.weighting is None and a.weighting_layer is not None:
        p.error('--weighting-layer needs --weighting')
    if os.path.isdir(output):
        p.error(f'{output} is a folder; give the name of the csv file to save the crosswalk in')
    if os.path.dirname(output) and not os.path.isdir(os.path.dirname(output)):
        p.error(f'the folder of {output} does not exist')
    try:
        weighting = None
        if a.weighting is not None:
            weighting = WeightingMap(*a.weighting, *[None] * (2 - len(a.weighting)), a.weighting_layer)
        cw = crosswalk(Map(a.files[0], a.files[1], a.reporting_layer), Map(a.files[2], a.files[3], a.reference_layer),
                       weighting=weighting, cell_size=a.cell_size,
                       min_area=a.min_area, area_crs=a.area_crs, repair_geometry=not a.no_repair_geometry,
                       max_memory_gb=a.max_memory_gb)
    except ValueError as e:
        sys.exit(f'Stopped: {e}')
    except Exception as e:
        sys.exit(f'Stopped: {type(e).__name__}: {e}')
    cw.to_csv(output, index=False)
    print(f'saved {len(cw)} rows to {output}')


if __name__ == '__main__':
    main()
