# The Edge of the Desert

The Edge of the Desert shows how a desert town's choices about growth and water pull against each other from 2026 to 2100. The town is made up, and its numbers come from Tucson, Arizona. Visitors press buttons for a Colorado River future, a kind of growth, a kind of business, a water policy and a climate. The page then shows what happens to the town's water supply, the groundwater, the river, the plants, the birds and the wildfires. The results are not a forecast.

## The main idea

Colorado River water protects the groundwater, and losing it drains the groundwater. Tucson gets this water through the Central Arizona Project (CAP), a canal that carries it across the state. In the model the town needs 98,000 acre feet of water a year today, and 93 percent of that is Colorado River water. One acre foot is about 326,000 gallons. The river water the town does not use is stored underground in Avra Valley, a valley west of the city.

When the river supply is cut, the town first uses up what it stored. After that it pumps more groundwater, mostly from Avra Valley, and those wells cannot deliver enough. The table gives the middle estimate for 2100 in a town that adds 500,000 people, spread out, with the wells it has today.

| River water after 2028 | First year short | Shortage in 2100 | Water table under Avra Valley |
|---|---|---|---|
| Cuts end, 144,000 acre feet a year | never | none | up 100 feet |
| Cuts stay as they are, 124,000 | never | none | leans down, no number |
| Large cut, 72,000 | 2048 | 55,000 acre feet a year | down 141 feet |
| Severe cut, 22,000 | 2036 | 105,000 acre feet a year | down 164 feet |

[RESULTS.md](RESULTS.md) has the ranges, the other choices and the limits of the model.

## Run it

The project was built with Python 3.14. The model needs only NumPy, and the tests need pytest.

```bash
python -m venv .venv
.venv/bin/pip install numpy==2.4.6 pytest==9.0.2
.venv/bin/python -m models.build     # writes outputs/edge_of_the_desert.sqlite
.venv/bin/python -m models.serve     # then open http://127.0.0.1:8000
```

The build took about 6 minutes on a computer with 22 cores and writes a file of 925 MB. That file is not in this repository. The page opens on the town as it is today. Each press gets one combination of choices from the database.

The same helper that feeds the page also works on its own. Anything left out stays as it is today, and river water is set to the large cut.

```bash
.venv/bin/python -m models.lookup                              # the town today
.venv/bin/python -m models.lookup P-1 72                       # 500,000 more people after a large cut, in 2100
.venv/bin/python -m models.lookup P-1 72 valley --year 2060    # the same with new wells, in 2060
.venv/bin/python -m models.lookup P-1 72 --result shortage     # one result and the reason for it
```

The tests of the current model run with this command. The build test makes the whole database, so it takes a few minutes.

```bash
.venv/bin/python -m pytest tests/test_{results,local,extra,totals,summary,lookup,build}.py
```

## The choices

| Setting | Options |
|---|---|
| Colorado River water after 2028 | 144,000, 124,000, 72,000 or 22,000 acre feet a year. All four start with the real cuts of 2027 and 2028 |
| Growth | Today's town, ordinary growth, or P-1 to P-5 |
| Business | No change, or E-1 to E-5 |
| Water policy | No change, or W-1 to W-5 |
| Climate | Today's, wetter or dry |
| Wells | Today's wells inside the legal limit, or new wells across Avra Valley past it |

Together these make 6,048 combinations, and the database holds every one of them for every year.

## How it works

The model adds up the town's water for each year. It uses a small steady amount of groundwater first, then river water, then stored water, then more groundwater up to a legal limit. Whatever is still missing is the shortage. Groundwater levels follow the answers of the Arizona Department of Water Resources' own groundwater model of the Tucson basin. The rules for plants, birds, fires and river flow come from Tucson records.

A result has a number only when evidence backs it. Each rule was tested on records it was not built on, and failed tests are kept beside the ones that passed in `models/tests.toml`. Where no test backs a number, the page gives a direction and says why. Every input is in `models/amounts.toml` with its source and range, and the file says which inputs are assumed.

## Files

| Path | What it holds |
|---|---|
| `models/` | The model, the database build, the lookup helper and the page's server |
| `frontend/display.*` | The page |
| `rule_tests/` | The scripts that tested the rules. They need raw data that is not in the repository |
| `tests/` | The code tests |
| `RESULTS.md` | The results |

## Data

The records come from the Arizona Department of Water Resources, Tucson Water, Pima County, the U.S. Geological Survey, the U.S. Census, Landsat satellites and fire records. Bird records come from eBird, a project of the Cornell Lab of Ornithology. The terms of eBird forbid sharing its data, so only results are published here.

## Earlier versions

Earlier versions of this project used monthly machine learning models and then a yearly water budget. The folders `engine/`, `pipeline/`, `terrain/`, `config/` and `publication/`, the page `frontend/scenarios.html` and all other test files belong to them. The current model uses none of them. Versions 2 to 4 are on the branches `v2`, `v3` and `v4`.
