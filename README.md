# geocross

geocross builds geographical crosswalks between two maps of the same territory. The **reporting map** divides the territory into the units for which a variable is reported. The **reference map** divides it into the units for which the variable is needed. Overlaying the two maps divides the territory into **subunits**: each subunit is the part of one reporting unit that lies in one reference unit. The crosswalk is a table with one row per subunit and a weight for each. The weights of each reporting unit sum to one.

The package computes two kinds of weights.

- **Uniform weights** assume that the variable is distributed uniformly over the area of each reporting unit. They need only the two maps.
- **Proportional weights** assume that the variable is distributed in proportion to a **weighting variable**, such as population. They need a third input, a **weighting map**, which gives the weighting variable everywhere on the territory.

The package implements Section I of Eckert, Gvirtz, Liang and Peters, "Constructing Geographical Crosswalks: Method and Application to US Counties since 1790" (2026).

## 1. Installation

geocross needs Python 3.12 or later. It installs geopandas and rasterio.

```
pip install git+https://github.com/fpeckert/geocross
```

The commands below use the illustrative maps of Figure 1 of the paper, which are in the folder `example/data` of the repository. To run them, get the repository and install from its folder instead:

```
git clone https://github.com/fpeckert/geocross
```

```
cd geocross
```

```
pip install .
```

The script `example/build_crosswalks.py` builds the uniform and proportional weights of Figure 1 and prints them next to the paper's.

![The example maps](example/maps.png)

## 2. Uniform weights from two maps

Each map is a file that geopandas reads or a GeoDataFrame. It needs a coordinate system and a column that identifies its units. The two maps may come in different projections. `Map(file, id)` names the file and the ID column.

The example maps are shapefiles. A GeoPackage (.gpkg), a GeoJSON file and the other formats geopandas reads work the same way. A shapefile is several files with the same name (.shp, .shx, .dbf, .prj and others): keep them in one folder and name the .shp file. Shapefiles cut column names to 10 characters.

```python
from geocross import crosswalk, Map

cw = crosswalk(Map('example/data/reporting.shp', id='id'), Map('example/data/reference.shp', id='id'))
cw.to_csv('crosswalk.csv', index=False)
```

On the command line, give the reporting map and its ID column, the reference map and its ID column, and the output file:

```
crosswalk example/data/reporting.shp id example/data/reference.shp id crosswalk.csv
```

The column `weight_uniform` holds the uniform weight of each subunit: its share of the area of its reporting unit.

## 3. Proportional weights from a weighting map

A weighting map gives the amount of a weighting variable everywhere on the territory. With it, the package adds a second weight: each subunit's share of the weighting variable of its reporting unit. Choose a weighting variable that is distributed like the variable you want to allocate. Population suits most counts.

`WeightingMap(file, column)` names the weighting map and its column of numbers. The column `weight_proportional` holds the proportional weights.

```python
from geocross import crosswalk, Map, WeightingMap

cw = crosswalk(Map('example/data/reporting.shp', id='id'), Map('example/data/reference.shp', id='id'),
               weighting=WeightingMap('example/data/population.shp', column='pop'), cell_size=200)
```

```
crosswalk example/data/reporting.shp id example/data/reference.shp id crosswalk.csv --weighting example/data/population.shp pop --cell-size 200
```

A weighting map takes one of two forms.

| Form | How to give it | Example |
|---|---|---|
| Polygons with a number each | `WeightingMap(file, column='name')` | census tracts with their population |
| A grid file (a GeoTIFF or another raster format) | `WeightingMap(file)` | gridded population counts |

The number of a polygon or of a grid cell is its total amount of the weighting variable, such as its number of people. It is not a density or a share. Polygons with numbers should not overlap, and together they should cover the territory. Where the weighting map gives no number (land outside every polygon, a polygon whose number is missing, a grid cell without data), the package gives each grid cell the average of the cells of its reporting unit that have a number. Overlapping polygons give a warning. The package does not accept points.

The package adds up the weighting variable on a grid of square cells of side `cell_size`. Choose a cell size well below the size of the smallest reporting units. The default is 500 meters; the example uses 200.

## 4. The crosswalk table and how to apply it to data

| Column | Contents |
|---|---|
| reporting ID | the ID of the reporting unit |
| reference ID | the ID of the reference unit |
| `weight_uniform` | the uniform weight: the subunit's share of the area of its reporting unit |
| `area` | the area of the subunit, in square meters for most projections |
| `weight_proportional` | with a weighting map, the proportional weight: the subunit's share of the weighting variable of its reporting unit |

The two ID columns keep the names of the ID columns of the maps. If the two names are the same, the package adds `_reporting` and `_reference` to them.

To compute a count for the reference units, merge your data onto the crosswalk by the reporting ID, multiply the count by a weight, and add up within reference units:

```python
import geopandas as gpd

data = gpd.read_file('example/data/reporting.shp')[['id', 'pop']]          # one row per reporting unit
df = data.merge(cw, left_on='id', right_on='id_reporting')
df['pop'] = df['pop'] * df['weight_proportional']                          # or weight_uniform
out = df.groupby('id_reference', as_index=False)['pop'].sum()
```

## 5. Options

`crosswalk --help` lists every option.

| In Python | On the command line | Default | What it does |
|---|---|---|---|
| `cell_size` | `--cell-size` | `500` | The side of each grid cell, in the units of the projection (meters for most). |
| `min_area` | `--min-area` | `0` | Drops subunits of this area or less, such as the thin subunits that arise where the two maps draw a shared border differently, and rescales the weights of each reporting unit to sum to one. |
| `area_crs` | `--area-crs` | none | The projection in which areas are measured. By default, the reporting map's own projection if it preserves areas, and otherwise a Lambert azimuthal equal-area projection centered on the reporting map. |
| `repair_geometry` | `--no-repair-geometry` turns it off | on | Repairs invalid polygons before measuring areas. |
| `max_memory_gb` | `--max-memory-gb` | `12` | Stops if the grid would need more memory than this. |
| `layer` in `Map` and `WeightingMap` | `--reporting-layer`, `--reference-layer`, `--weighting-layer` | none | The layer to read from a file with several layers. |

Report problems at https://github.com/fpeckert/geocross/issues.

## 6. Citation

Eckert, Fabian, Andrés Gvirtz, Jack Liang, and Michael Peters. 2026. "Constructing Geographical Crosswalks: Method and Application to US Counties since 1790." Working paper. https://www.fpeckert.me/eglp

```bibtex
@techreport{eckert2026crosswalks,
  author = {Eckert, Fabian and Gvirtz, Andr{\'e}s and Liang, Jack and Peters, Michael},
  title  = {Constructing Geographical Crosswalks: Method and Application to {US} Counties since 1790},
  year   = {2026},
  type   = {Working Paper},
  url    = {https://www.fpeckert.me/eglp}
}
```

## 7. License

MIT. See [LICENSE](LICENSE).
