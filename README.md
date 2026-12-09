# Edge of the Desert (v5)

Edge of the Desert is an interactive museum table about water in a southwestern desert town. A 3D printed terrain model of the Tucson Basin and its mountain ranges surrounds a 75 inch screen. Visitors choose policy scenarios and a climate future, and a model projects what happens to groundwater, the river, greenness, wildfire risk and wildlife (birds, native fish and desert mammals) from 2026 to 2100. The model also sends its outputs over Open Sound Control (OSC), a network protocol for music software, so a sound team can turn them into audio.

Branch v5 rebuilds the model from the ground up. Versions 1 to 4 used monthly machine learning models trained on regional data from about 2000 to 2020. The monthly step limited the work to the few wells with daily records, which turned out to be shallow wells along the San Pedro River, and reviewers pointed out that these wells say little about a city. Version 4 also showed that policy inputs such as population and paving barely change from month to month, so the monthly models learned climate and not policy. v5 uses an annual water budget instead, in which pumping and recharge drive groundwater directly. The design below was agreed on December 6, 2026 after a review of other water models, planning tools and museum exhibits. The write up of methods and results lives in `publication/`.

## Design

### The town and the time frame

The town is an archetype, a typical southwestern desert town and not a portrait of Tucson. Its aquifer and water supply are calibrated on the Tucson Active Management Area (AMA), the groundwater district the Arizona Department of Water Resources (ADWR) manages around Tucson, because an aquifer needs a real basin to be tested against. Relationships that describe people and landscapes, such as how much water a household uses or how green a neighborhood stays, are fitted on data pooled from six desert cities (Tucson, Phoenix, Las Vegas, Albuquerque, El Paso and Las Cruces), which gives far more data than one city can. The model steps one year at a time, with a fixed split between winter and summer inside each year for recharge and outdoor water use. Runs go from 2026 to 2100.

### The model

The core is an annual water budget. Each year the change in stored groundwater equals recharge and imported water minus pumping and outflow, and a storage coefficient converts that change into feet of water level. The aquifer is split into three zones joined by underground flows that grow with the difference in water level between them. The recharge zone is Avra Valley, where the Central Arizona Project (CAP), the canal that brings Colorado River water to Phoenix and Tucson, stores water underground. The urban zone is the central Tucson Basin, where most city wells pump. The river zone is the corridor of the Santa Cruz River and Rillito, where the river and the aquifer exchange water. Keeping these zones apart matters because, in the gravity surveys of the United States Geological Survey (USGS) from 2003 to 2016, storage under Avra Valley rose while storage under the central basin rose and fell with pumping and wet or dry years.

Supply follows one rule in every run. CAP water is used first, reclaimed water second, and groundwater fills whatever demand is left. CAP deliveries are cut by shortage tiers tied to the chosen climate future. Recharge credits, the paper accounts that let a utility pump later for water stored earlier, are tracked apart from physical recharge, and only physical recharge changes water levels. Demand per person is an indoor floor plus outdoor use. Outdoor use depends on lot size through three density classes (core, suburb and exurb), rises about 1.4 percent per degree Fahrenheit of warming and falls with price at an elasticity of about 0.4. These values come from published studies and are refitted on utility data from the six cities where that data is good enough.

Machine learning is used only where data is plentiful and no physical law gives the answer. Urban greenness is a gradient boosted model of average summer NDVI, the Normalized Difference Vegetation Index measured by the Landsat satellites, fitted across the six cities with constraints that keep each input pushing in its physical direction (more irrigation never lowers greenness). Wildfire risk is a model of the yearly chance of a fire where homes meet wildland, trained on the Fire Program Analysis Fire Occurrence Database (FPA FOD, 1992 to 2024) for the six cities, with the previous winter's rain, how dry the air is in fire season, a slowly growing buffelgrass fuel term and the amount of housing next to wildland as inputs. Each machine learning piece must beat a naive baseline on cities it was not trained on and pass the same direction checks. Birds are a third machine learning model, fitted on eBird, the Cornell Lab of Ornithology's database of bird checklists, pooled across the six cities from about 2002 to 2024. Each eBird checklist records how long and how far the observer looked, so the model can separate observer effort from the number of birds. Its inputs include greenness, flowing river and depth to groundwater, and it faces the same test on cities left out of training. Riverside vegetation is classed with lookup tables from studies of the San Pedro River (Leenhouts and others), which use depth to groundwater, how often the river flows and how much the water table swings. Those classes and the bird changes Brand and others measured on the San Pedro are labeled as transferred and serve as a check on the bird model. Native fish habitat is the miles of the Santa Cruz River that flow all year, the reaches where Gila topminnow and longfin dace have returned since 2017, checked against fish surveys and the annual Living River reports. Desert mammals are an index that falls as wildland around the town turns into housing, based on camera studies around Tucson in which bobcat, coyote and javelina reach the suburbs but rarely the urban core. The mammal index responds to population and economic growth, not to water policy, and is checked against camera monitoring in Saguaro National Park. Birds may rise as the town grows greener while mammals fall as it spreads, and the table shows both.

### Outputs

The model reports eight outputs. These are the water table under the city together with the number and share of wells at risk, the water table in the recharge zone, miles of flowing river with a riverside condition class, urban greenness, a wildfire risk class (low, medium or high), an index of birds, miles of native fish habitat and an index of desert mammals. A well is at risk when the ADWR well registry lists it as shallower than the projected water level in its zone, which follows how ADWR measured wells going dry in its Phoenix model. GRACE, the satellite measure of water mass that v4 used, is dropped because it averages over areas hundreds of kilometers wide.

### Scenarios and climate

A scenario is data in `engine/scenarios.json`, with each lever written in physical units (people, acres, million gallons a day) and a written basis for every number. Levers ramp in over 25 years and then hold. There are three families. P scenarios change population growth, E scenarios change economic growth and W scenarios set water policy. The W family is planned as five scenarios, more CAP recharge in Avra Valley (`W-1`), more treated wastewater released to the Santa Cruz (`W-2`), urban pumping capped at safe yield (`W-3`), conservation pricing (`W-4`) and rainwater harvesting with green stormwater infrastructure at scale (`W-5`). A visitor may combine at most one scenario per family. The climate dial offers three futures at the 10th, 50th and 90th percentiles of the LOCA2 downscaled climate projections, and a separate switch inserts a replayed dry decade like the 1950s drought. That gives 216 policy combinations and 6 climate settings, 1,296 runs in all, and every one is computed and checked before the exhibit uses it. Before any model run, the team writes the direction it expects each output to move for each scenario in its expectation sheet, so that sheet stays independent of the model.

One choice from v4 is still open. v4 compared each scenario against business as usual under a steady climate, so that a hotter future shows up in the difference. The headline "helps in N of M futures" needs the scenario and business as usual under the same climate, so that only the policy differs. v5 will likely need both, and the scenarios page must say which one a number is.

### Validation

The budget must pass a test that was fixed before any data was pulled. It is calibrated on 1985 to 2010, uses 1940 to 1984 only to set starting storage, and is tested on 2011 to 2024, which it never sees during calibration. It passes only if all four of these hold on the test years. It beats the forecast "same as last year" on yearly water level change in both the urban and the recharge zone. It reproduces the observed direction of water level change in each zone. That criterion first required the urban zone to fall or stay flat, and was amended on December 6, 2026 after the measured levels showed the city's water table rising since about 2005, before any model was fitted. Its storage change falls inside the uncertainty of the USGS gravity surveys where they overlap. Every lever moves the outputs in the physically correct direction. Fit statistics such as the Nash and Sutcliffe efficiency are also reported so the model can be compared with published annual budgets, but they do not decide the test. The result is reported in the publication whether the model passes or fails.

### What visitors see

Each output is drawn as a line for the middle future with a band for the spread of the ensemble. Headlines say how many futures a policy helps in and how many years pass before a threshold is crossed, such as the year the share of wells at risk first passes 10 percent. There is no single overall score, because the table is meant to show tradeoffs.

### Build order

The work goes in this order. First the old pipeline is removed (done in commit e8de4f3). Then the groundwater data and the pumping and recharge records for the three zones are pulled, the three zone budget is built and the validation test is run. If the test fails, the design is reconsidered before anything is built on top of it. If it passes, demand comes next, then greenness and wildfire, then the river and wildlife outputs, then the scenario runs. The terrain work from branch `Display-Design` was merged into v5 on December 7, 2026. The test failed, and on December 7, 2026 the decision was to build on the tested budget anyway as a labeled stand in, since it matches or beats ADWR's own groundwater model in two of three zones (results, "Building on the tested budget"). Its water level outputs show direction and relative size, not feet. On December 8, 2026 ADWR's effluent records showed that two cells of ADWR's model counted CAP recharge near Marana a second time as effluent recharge, and a fourth revision without that double count was built and scored (results, "Effluent discharge and a double count"). On December 8, 2026 the team adopted that fourth revision (`publication/generated/budget_params_revised4.json`) as the stand in in place of the tested budget, with the same labels. Later that day a fifth revision, fitted to an urban water level series weighted by area because the measured urban wells cluster near the old central well field, replaced it by a rule fixed before fitting (`publication/generated/budget_params_revised5.json`).

### Reproducibility

`requirements.txt` pins exact versions, and every package is added pinned in the same commit as the code that first needs it. Every number and table in the publication's results is written by a script into `publication/generated/`, and every figure into `publication/figures/`, so rerunning the pipeline updates the paper. `python -m pipeline.fetch` downloads the raw data into `data/raw/v5/`, which is not tracked, `python -m pipeline.levels_report` rebuilds the water level series and figure, `python -m pipeline.stresses_report` rebuilds the 1940 to 2010 pumping and recharge per zone from ADWR's Tucson model, and `python -m pipeline.test_years_report` extends them through 2024 from ADWR's yearly accounting. `python -m pipeline.climate_report` builds winter and summer climate per zone from PRISM through Google Earth Engine (project `edge-of-the-dessert`, run `earthengine authenticate` once). `python -m pipeline.gravity_report` turns the USGS repeat gravity surveys into storage change per zone, after `levels_report`. `python -m pipeline.budget_report` assembles the budget inputs and calibrates the budget on 1985 to 2010. `python -m pipeline.validation_report` runs the held out test on 2011 to 2024 (after `test_years_report` and `gravity_report`). `python -m pipeline.diagnosis_report` describes where the measured wells are and how the zone totals depend on the statistic used. `python -m pipeline.adwr_model_report` runs ADWR's groundwater model extended to 2024 with MODFLOW NWT (install it with `.venv/bin/get-modflow .venv/modflow --subset mfnwt`) and scores it the same way. `python -m pipeline.input_check_report` checks the 2011 to 2024 recharge zone inputs against CAP's delivery reports, ADWR's credit accounting and Tucson Water's published Clearwater figures, after `adwr_model_report`. `python -m pipeline.nearfar_report` runs ADWR's model once more and compares it with the measured wells by distance from the two Avra Valley CAP facilities. `python -m pipeline.nearfar_attribution` reruns it with 2010 inputs held, with wells scaled by sector, and with Avra farm pumping held at 2010, to see what drives the excess rise. `python -m pipeline.flow_budget_report` sums the model's water budget for Avra Valley and compares the fixed heads at its north outlet with nearby wells. `python -m pipeline.benchmark_report` scores the tested budget against ADWR's model on the same wells, by the benchmark rule in the methodology. `python -m pipeline.urban_diagnosis_report` splits the budget's urban miss into the timing of channel recharge and a shortfall both models share. `python -m pipeline.revision3_report` fits the third revision, with channel recharge delayed in the recharge and urban zones, and scores it. `python -m pipeline.revision4_report` reads the daily effluent discharge of the Ina Road and Roger Road plants for 1989 to 2008, which ADWR sent on request and which goes in `data/raw/v5/adwr_effluent/` by hand, removes recharge at the Lower Santa Cruz Replenishment Project that ADWR's model also counted in the effluent reach, and refits and scores the budget as its fourth revision. `python -m pipeline.adwr_revision4_report` then runs ADWR's model to 2024 again without that double count and applies the benchmark to the two corrected models. `python -m pipeline.revision5_report` fits the fifth revision to that urban series weighted by area. `python -m pipeline.revision6_report` refits it with the urban to river flow response held at ADWR's transmissivity (not adopted). `python -m pipeline.urban_wells_report` compares the urban zone's measured wells with ADWR's corrected model by distance from Tucson's central well field. `python -m pipeline.loca2` downloads the LOCA2 climate model runs under SSP2 4.5 from UCSD, about 15 GB that is reduced to monthly zone means and then deleted, and `python -m pipeline.climate_futures_report` builds the six climate settings from them. The fetch step needs `pdftotext` from poppler to read one table of the ADWR report. The printed terrain is built with `python -m terrain fetch|tile|sources|preview|ring|tiles|handoff <config.toml>`, for example `python -m terrain tile config/test_tile.toml`, and needs GDAL's Python bindings at the same version as the system GDAL library (`gdal-config --version`).

## Repository

```
engine/
  scenarios.json   scenarios as data (P and E families; W to come)
  scenarios.py     combination rules and lever ramps
  contract.py      the eight outputs and the record each one carries
  osc.py           OSC output for the sound team
  server.py        API behind the scenarios page
frontend/          the scenarios page (scenarios.html, .css, .js)
terrain/           printed terrain: DEM download, tile meshes, screen
                   opening, outer rim, plywood templates, screen handoff
config/            terrain settings: test tiles, sources, build, layouts
tests/             tests for terrain/ (pipeline tests sit at the top level)
docs/previews/     terrain layout previews shared with the team
scripts/phase4/    parsers for official population projections and
                   Colorado River depletion schedules
pipeline/          data downloads, zone outlines (zones.geojson) and the
                   series the budget is calibrated and tested on
publication/       LaTeX write up: methodology, results, references;
                   figures/ and generated/ are written by pipeline scripts
EoD_Scenarios.xlsx the team's scenario table
```

Run the tests and the server with

```bash
pip install -r requirements.txt
python -m pytest
python -m engine.server   # http://localhost:8765/frontend/scenarios.html
```

Until the budget engine exists, the run endpoint answers 501 and the scenarios page cannot run a scenario. `scripts/scenario_vibe_check.py`, which compares model directions with the expectation sheet, also waits on the engine.

Build the publication with

```bash
cd publication
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

## Earlier versions

Versions 1 to 4 live on branches v2, v3 and v4, with the portfolio version on main. Their data pipeline, models and the reasoning behind them are in git history. Large local data under `data/raw` is not tracked and is kept until the v5 data pull shows what is still needed.
