"""Build the crosswalks of the illustrative example of Section I of the paper.

Eckert, Gvirtz, Liang, Peters, "Constructing Geographical Crosswalks:
Method and Application to US Counties since 1790", working paper, 2026. www.fpeckert.me/eglp

    python example/build_crosswalks.py

Reads the maps in data/ and builds two crosswalks from the reporting map (A, B) to the reference map (X, Y, Z): the
uniform weights and the proportional weights of Rows B and C of Figure 1 of the paper. Saves them in output/ and prints their weights next to those of the
paper. The proportional weights differ from the paper's by less than 0.001, because square cells of 200 m only
approximate the hexagons.
"""
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from geocross import crosswalk, Map, WeightingMap  # noqa: E402

DATA = os.path.join(HERE, 'data')
REPORTING = os.path.join(DATA, 'reporting.shp')              # units A and B, with their people in the column pop
REFERENCE = os.path.join(DATA, 'reference.shp')              # units X, Y and Z, with their people at a later date
POPULATION = os.path.join(DATA, 'population.shp')            # A in two parts (76 and 24 people) and B (200)

# The weights of the paper, by reporting and reference unit: Rows B and C of Figure 1
PAPER = pd.DataFrame([('A', 'X', 0.40, 0.82), ('A', 'Y', 0.60, 0.18), ('B', 'X', 0.20, 0.20),
                      ('B', 'Y', 0.30, 0.30), ('B', 'Z', 0.50, 0.50)],
                     columns=['id_reporting', 'id_reference', 'uniform', 'population']
                     ).set_index(['id_reporting', 'id_reference'])


def build(output_path):
    """Build the crosswalks, save them in output_path, and return their weights, one column each."""
    reporting, reference = Map(REPORTING, 'id'), Map(REFERENCE, 'id')
    crosswalks = {                                          # each crosswalk, and the column of the weight it adds
        # Row B: the two maps alone give the uniform weights
        'uniform': (crosswalk(reporting, reference), 'weight_uniform'),
        # Row C: a weighting map of people, with the number of people of each of its areas in the column pop
        'population': (crosswalk(reporting, reference, weighting=WeightingMap(POPULATION, 'pop'), cell_size=200),
                       'weight_proportional'),
    }
    got = {}
    for name, (cw, column) in crosswalks.items():
        cw.to_csv(os.path.join(output_path, f'crosswalk_{name}.csv'), index=False)
        got[name] = cw.set_index(['id_reporting', 'id_reference'])[column]
    return pd.DataFrame(got).reindex(PAPER.index)


if __name__ == '__main__':
    os.makedirs(os.path.join(HERE, 'output'), exist_ok=True)
    got = build(os.path.join(HERE, 'output'))
    print('\nWeights of each subunit (rows: reporting and reference unit), computed and in the paper:')
    print(pd.concat({'computed': got.round(3), 'paper': PAPER}, axis=1).to_string())
    print(f'Largest difference: {(got - PAPER).abs().max().max():.4f}')
