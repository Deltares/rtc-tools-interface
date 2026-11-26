# Plot example (rtc-tools-interface)

This self-contained example, demonstrates how to configure
plots with the `PlotMixin` for optimization and simulation results.

## Description of the example

The simplified Electra boezem is represented by one storage basin
(`H = H_b + V / A`). Polder discharge (`Q_polders`) flows into the basin, and two
pumping stations (`Q_KGM155`, `Q_DenDeel`) drain it. Electricity is cheaper at night.

The optimization chooses pump discharges to keep the water level `H` within the
input bounds `H_min` and `H_max` (goal 1), then minimize the pump cost (goal 2).
The simulation uses a simple rule-based controller to switch the pumps on and off
based on the water level. The plot tables configure which results and inputs appear
in each subplot, including goal targets for the optimization and selected model
variables for the simulation.

## Adding a plot table to an example

Add the appropriate `PlotMixin` to the problem class and set `plot_table_file` to
the CSV file that describes its plots. The optimization example combines
`PlotMixin` with `GoalGeneratorMixin`; the simulation example uses the simulation
version of `PlotMixin`:

```python
# Optimization
from rtctools_interface.optimization.plot_mixin import PlotMixin
```

```python
# Simulation
from rtctools_interface.simulation.plot_mixin import PlotMixin
```

Use the optimization import in the optimization problem class and the simulation
import in the simulation problem class. Add the corresponding `PlotMixin` to the
class inheritance list and set `plot_table_file` to the relevant CSV path, as in
`example_opt.py` and `example_sim.py`.
For optimization plots tied to generated goals, each plot-table row uses
`specified_in=goal_generator` and an `id` matching the corresponding row in
`goal_table.csv`. The mixin then plots that goal's state and, where applicable,
its target data. Rows with `specified_in=python` instead plot the variables listed
in the row. The simulation table uses `python` rows, and its variables must be
model variables.

## Structuring and creating the CSV

Each row in a plot table defines one subplot. The CSV header contains the available
plot settings; leave a cell empty when a setting does not apply. The only required
column is `y_axis_title`.

| Column | Purpose |
|---|---|
| `y_axis_title` | Label for the subplot's y-axis. |
| `id` | Goal id; required for a `goal_generator` row and must match `goal_table.csv`. |
| `specified_in` | `goal_generator` to plot a generated goal and its targets, or `python` to plot listed variables. |
| `variables_style_1` | Comma-separated model variables to plot with the first style. |
| `variables_style_2` | Comma-separated model variables to plot with the second style. |
| `variables_with_previous_result` | Variables whose previous-priority results should also be shown, when available. |
| `custom_title` | Optional subplot title; use this for goals defined in Python. |

For example, the optimization table starts with rows like these:

```csv
id,y_axis_title,variables_style_1,variables_style_2,variables_with_previous_result,custom_title,specified_in
1,Water level [m NAP],,,,,Boezem level (goal 1),goal_generator
2,Pump cost [-],,,,,Pump cost (goal 2),goal_generator
,Discharge [m3/s],"Q_KGM155, Q_DenDeel",Q_polders,,Pump and polder discharges,python
```

The first two rows refer to goals in `goal_table.csv`, so the plot mixin can add
their states and targets automatically. The third row is an explicit variable
plot: it shows the two pump discharges and polder discharge. Since the pump names
contain a comma-separated list in one cell, that value is quoted in the CSV.

The simulation table follows the same format, but uses `python` rows because it
plots variables directly. For example, it plots `H` with `H_min` and `H_max` and
plots `pump_cost`, discharges, and price in separate subplots. `H_min` and `H_max`
are inputs in the simulation model, which makes them available as model variables.

## Structure

```
model/Example.mo             optimization model
model/ExampleSim.mo          simulation model (pumps set from Python)
input/timeseries_import.csv  Q_polders, price, H_min, H_max (48 h, hourly)
input/initial_state.csv      initial storage volume V
input/goal_table.csv         goals read by GoalGeneratorMixin
input/plot_table.csv         plot configuration for the optimization
input/plot_table_sim.csv     plot configuration for the simulation
src/example_opt.py           optimization (PlotMixin + GoalGeneratorMixin)
src/example_sim.py           rule-based simulation (simulation PlotMixin)
```

## Run

```powershell
cd src
python example_opt.py   # runs the optimization; its post() also runs the simulation
python example_sim.py   # (optional) run only the simulation
```

## Output

| Run | Figures |
|---|---|
| optimization | `output/optimization/figures/after_priority_10.html`, `after_priority_20.html`, `final_results.html` |
| simulation | `output/simulation/figures/final_results.html` |

Also written: `timeseries_export.csv`, `cached_results/*.json` (previous run, used for the
"show/hide results from previous run" button) and, for the optimization,
`performance_metrics/<goal id>.csv`.

Use `plotting_library="matplotlib"` in the scripts to get `.png` figures instead of `.html`.
