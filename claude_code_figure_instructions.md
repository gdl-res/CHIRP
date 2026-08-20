# Claude Code brief: publication-quality figures for the acoustic-platform manuscript

## Objective

Create a coherent set of publication-quality figures for the manuscript comparing **Static**, **UAV**, **UGV**, and **UGV array** acoustic survey architectures.

The visual language should be inspired by the clean figures in Bevan et al. (2025/2026, *Remote Sensing in Ecology and Conservation*): simple axes, a small number of treatments per panel, faint raw/simulation-level points behind a strong summary estimate, clear reference lines, compact multi-panel layouts, and captions that state the scientific question rather than merely describing the geometry.

Do **not** imitate the exact colors, fonts, or layout of Bevan et al. The goal is to adopt the same principles of clarity and ecological readability.

The figures should support the revised manuscript's main scientific story:

1. Static–UGV performance depends on **survey duration** and **response metric**.
2. The apparent Static–UGV overlap is much stronger for **support richness recall** than for **source recall** because richness saturates more strongly.
3. Much of the UGV-array advantage is attributable to **sensing inventory**, not mobility alone.
4. Increasing UGV waypoints redistributes a finite sampling opportunity between **space and time**.
5. The UAV deficit is driven much more strongly by **acoustic masking** than by behavioural suppression.
6. Operational ecological performance and **deployability** are distinct dimensions.

---

# 1. General implementation requirements

## Language and environment

Use Python 3 and preferably:

- `pandas`
- `numpy`
- `matplotlib`
- `scipy` only if needed
- optionally `statsmodels` only if already present in the project

Avoid Seaborn unless the repository already depends on it. The final plotting code should be transparent and easy to audit.

Create a dedicated script for each main figure, plus one shared plotting-style module if useful.

Recommended structure:

```text
analysis/
  figures/
    plot_style.py
    fig02_static_ugv_duration.py
    fig03_microphone_ladder.py
    fig04_space_time_allocation.py
    fig05_masking_behaviour.py
    fig06_feasibility.py          # optional main-text figure
  validation/
    validate_figure_inputs.py
figures/
  fig02_static_ugv_duration.pdf
  fig02_static_ugv_duration.png
  fig03_microphone_ladder.pdf
  fig03_microphone_ladder.png
  ...
```

Do not overwrite source data.

---

# 2. Global visual style

Use a consistent style across all figures.

## Page / export

For each figure export:

- vector PDF
- high-resolution PNG at 400–600 dpi
- optionally SVG

Use tight bounding boxes and embed fonts where possible.

## Typography

Use a clean sans-serif font that is available by default.

Suggested sizes for a two-column ecology journal:

- panel label `(a)`, `(b)`: 10–11 pt, bold
- panel title: 9–10 pt
- axis labels: 9–10 pt
- tick labels: 8–9 pt
- legend: 8–9 pt

Avoid oversized titles.

## Background and grid

- white background
- very light horizontal gridlines only when they aid reading
- no heavy box around each panel
- thin axis spines
- remove top and right spines where appropriate

## Platform visual identity

Use the same encoding everywhere.

Suggested platform colors:

```python
STATIC = "#555555"
UAV = "#3B78C8"
UGV = "#E86A33"
UGV_ARRAY = "#A6410B"
```

Suggested markers:

```python
Static     = "o"
UAV        = "s"
UGV        = "^"
UGV array  = "D"
```

The exact hex values may be adjusted slightly for print contrast, but keep the mapping fixed.

## Raw points and summaries

Where raw or scenario-level observations are available:

- raw/simulation points: alpha about 0.15–0.30, small markers
- summary point: alpha 1.0, larger marker
- interval/error bar: thin but clearly visible

Do not hide simulation variability.

## Practical-equivalence region

For paired-difference figures:

- horizontal reference line at `0`
- shaded practical-equivalence band from `-0.02` to `+0.02`
- light neutral gray fill
- label the band only once in the caption, not repeatedly inside every panel

Do not describe the band as a formal statistical equivalence test.

---

# 3. Data integrity rules

These rules are mandatory.

## Do not invent uncertainty

If a data file contains only already-aggregated means, do **not** fabricate confidence intervals.

Use error bars only when one of the following is available:

1. replication-level data from which the interval can be recomputed using the manuscript's paired bootstrap procedure; or
2. an existing table containing the correct lower/upper bootstrap interval for that exact plotted quantity.

If only scenario-level paired means are available, show the scenario-level distribution and a descriptive median or mean without an inferential interval.

## Preserve pairing

The manuscript uses matched ecological-realisation blocks.

Whenever uncertainty is recomputed, resample whole matched ecological-realisation blocks rather than individual platform observations.

Use 2,000 bootstrap resamples where the existing analysis does.

## Metric naming

Use **Support richness recall** everywhere.

Do not use `Species richness recall` in new figure labels if it refers to the same common-support metric.

The other metric names are:

- Source recall
- Rare-species detection probability
- False-absence rate

## Preference orientation

For paired difference `Static - UGV`:

- positive = Static better
- negative = UGV better

For false-absence rate, remember that **lower is better**. Do not reuse a generic direction rule without checking the metric.

## Validation before export

Every plotting script should include assertions or produce a validation printout.

At minimum verify the known core totals:

### Support richness recall

- Static vs UAV: 69 Static, 0 equivalent, 12 UAV
- Static vs UGV: 28 Static, 37 equivalent, 16 UGV
- UGV vs UGV array: 0 UGV, 37 equivalent, 44 UGV array

### Source recall

- Static vs UAV: 69 Static, 9 equivalent, 3 UAV
- Static vs UGV: 49 Static, 7 equivalent, 25 UGV
- UGV vs UGV array: 0 UGV, 5 equivalent, 76 UGV array

### Static vs UGV by duration

Support richness recall:

- 1 day: 19 Static / 8 equivalent / 0 UGV
- 7 days: 8 / 15 / 4
- 30 days: 1 / 14 / 12

Source recall:

- 1 day: 25 Static / 1 equivalent / 1 UGV
- 7 days: 18 / 2 / 7
- 30 days: 6 / 4 / 17

### Ceiling frequencies

- Support richness recall: 42.1%
- Source recall: 7.8%
- Rare-species detection probability: 49.7%
- False-absence rate: 0%

Stop and report an error if the source files do not reproduce these totals.

---

# 4. Figure 2 — Static–UGV difference through time

## Scientific question

**How does the Static–UGV comparison change with survey duration, and does that conclusion depend on the response metric?**

This should be the principal results figure.

## Preferred data source

Start from the final core pairwise-comparison table, expected to be similar to:

```text
tableS04_core_comparison.csv
```

If the exact filename differs, locate the final table containing:

- platform pair
- metric
- survey duration
- vegetation attenuation
- ecological/operational context
- mean paired difference
- bootstrap lower interval
- bootstrap upper interval
- practical-equivalence classification

Filter to:

```text
Static vs UGV
```

and to the two principal metrics:

```text
Support richness recall
Source recall
```

## Layout

Two panels:

```text
(a) Support richness recall
(b) Source recall
```

Shared y-axis if sensible.

x-axis:

```text
1 day
7 days
30 days
```

y-axis:

```text
Paired difference, Static − UGV
```

## What to plot

Each x-position should contain the **27 scenario-level paired means**:

- 9 ecological/operational contexts
- × 3 attenuation values

Use faint small points with horizontal jitter.

Do not collapse those 27 points into only one point.

Overlay a large descriptive summary at each duration:

- preferred: median
- alternative: mean

Choose one and use it consistently.

If using the mean, label it clearly as a descriptive mean across scenario cells, not the manuscript's per-scenario paired-bootstrap estimate.

If the raw replication-level data are readily available and it is statistically meaningful to summarize across the 27 heterogeneous cells, discuss this in a code comment before creating any new inferential CI. Do not silently create a pooled CI.

## Reference elements

Add:

```text
y = 0
```

and shade:

```text
-0.02 <= y <= +0.02
```

## Optional attenuation encoding

Do not create three separate panels for attenuation.

If attenuation needs to remain visible, use:

- small horizontal offsets, or
- marker edge shade

but keep the figure readable.

The manuscript result is that attenuation has only a small effect, so duration and metric should dominate the visual hierarchy.

## Annotation

In the upper corner of each panel add a small line of text:

```text
Ceiling frequency: 42.1%
```

for richness and:

```text
Ceiling frequency: 7.8%
```

for source recall.

Also consider a small below-axis annotation with the preference counts:

Richness:

```text
1 d: 19 / 8 / 0
7 d: 8 / 15 / 4
30 d: 1 / 14 / 12
```

Source:

```text
1 d: 25 / 1 / 1
7 d: 18 / 2 / 7
30 d: 6 / 4 / 17
```

where the order is:

```text
Static / equivalent / UGV
```

If this makes the figure too busy, put these counts only in the caption.

## Desired visual message

A reader should see within five seconds:

- Static is clearly favoured at 1 day.
- The distribution shifts downward with duration.
- By 30 days many cells favour UGV.
- Richness values are compressed toward the equivalence band much more than source recall.

---

# 5. Figure 3 — Microphone inventory and the UGV-array advantage

## Scientific question

**Does matching microphone inventory remove the UGV-array advantage?**

## Preferred data sources

Use the final microphone-ladder outputs, expected to correspond to Tables S5/S5b.

Locate files containing:

- static microphone count: 1, 2, 4
- microphone self-noise: 20 dB, 14 dB
- UGV-array gain model: physical vs optimistic
- metric
- paired difference Static − UGV array
- scenario/context
- bootstrap interval if available

## Layout

Recommended 2 × 2:

```text
(a) Support richness recall, 20 dB self-noise
(b) Support richness recall, 14 dB self-noise
(c) Source recall, 20 dB self-noise
(d) Source recall, 14 dB self-noise
```

x-axis:

```text
Microphones per static station
1, 2, 4
```

y-axis:

```text
Paired difference, Static − UGV array
```

## Visual style

Use the Bevan-style idea:

- faint condition-level points behind
- strong summary line/point in front

Use two line types for array assumptions:

```text
physical gain = solid
optimistic gain = dashed
```

Keep the same color for both because the platform pair is the same; distinguish the gain model primarily by line style/marker fill.

Add:

- y = 0 reference line
- ±0.02 practical-equivalence band

## Important statistical distinction

Do not confuse the manuscript's ordinary practical-equivalence classification:

```text
abs(mean paired difference) < 0.02
```

with the stricter microphone-crossover criterion:

```text
the entire 95% bootstrap interval lies inside ±0.02
```

If crossover microphone count is annotated, label it explicitly as:

```text
95% interval fully inside tolerance
```

Do not simply write `equivalent`.

## Validation anchors

The final manuscript reports that, against the physically modelled UGV array:

Source recall:

- 1 microphone: 6 Static / 12 equivalent / 14 array
- 4 microphones: 14 Static / 8 equivalent / 10 array

Support richness recall at 4 microphones:

- 16 Static / 12 equivalent / 4 array

Ensure the plotted source data reproduce those values.

---

# 6. Figure 4 — Space–time allocation of UGV effort

## Scientific question

**Do more waypoints add sampling opportunity, or redistribute a finite sampling budget?**

## Preferred data source

Use the final waypoint experiment, expected to correspond to Table S6 or equivalent.

Required fields:

- landscape size
- duration
- waypoint multiplier
- planned waypoints
- realised sites visited
- passes per site
- sites × passes
- travel distance
- feasibility
- ideally replication-level values

## Main-text layout

Use four panels in a 2 × 2 layout:

```text
(a) Sites visited
(b) Passes per site
(c) Sites × passes
(d) Travel distance
```

x-axis:

```text
Waypoint multiplier
1×, 2×, 4×
```

Use line/marker encoding for:

```text
7 days
30 days
```

Facet or line-style by landscape:

```text
2 km landscape
400 m landscape
```

Do not overload both color and marker unnecessarily.

A clean option:

- columns = landscape size
- rows = metric family

If that becomes too large, create:

Main Figure 4:
- sites visited
- passes per site
- sites × passes

and move travel distance to SI.

## Known validation values

For the 2-km landscape, 30-day, coverage-routing condition:

waypoint sets:

```text
45, 90, 180
```

passes per site:

```text
23.8, 12, 6
```

sites × passes:

```text
1071, 1080, 1080
```

For the same large landscape at 7 days:

```text
225, 234, 180
```

site-pass combinations.

For the 400-m landscape:

- approximately 9 sites at 1×
- approximately 16 sites at 2×
- approximately 16 sites at 4×

so the spatial lever saturates.

## Raw points

If replication-level values are available:

- plot faint replicate-level points
- overlay mean and 95% bootstrap or percentile interval

If not, show only the supplied aggregated values.

## Desired visual message

The reader should immediately see:

- more waypoints = more sites
- more waypoints = fewer repeat passes
- total sampling opportunity is approximately conserved in the large 30-day case
- the small landscape saturates spatially

---

# 7. Figure 5 — Acoustic masking versus behavioural disturbance

## Scientific question

**Is the UAV detection deficit driven mainly by acoustic masking or behavioural suppression?**

## Preferred data source

Use the final mechanism file:

```text
disturbance_mechanism_split.csv
```

or the equivalent final output.

Treatments:

```text
Acoustic masking only
Behavioural suppression only
Both mechanisms
```

Platforms:

```text
Static
UAV
UGV
UGV array
```

## Recommended layout

Use two panels only:

```text
(a) Number of detections
(b) Source recall
```

The previous three-panel version included a relative-detections panel. Remove it unless it adds information not already obvious from the raw detection panel.

## Panel (a)

y-axis:

```text
Detections
```

Because the platform counts span from hundreds to >10,000, either:

- use a log10 y-axis, or
- plot UAV separately/inset

Preferred: log10 y-axis, because it keeps all platforms in one common panel.

Show:

- faint replication-level points if available
- large mean point
- 95% bootstrap interval if correctly available

## Panel (b)

y-axis:

```text
Source recall
```

Use linear scale.

## Validation anchors

Mean detections must match:

```text
Static:
5197 / 5197 / 5197

UAV:
273 / 1160 / 215

UGV:
4046 / 3967 / 3855

UGV array:
11949 / 11898 / 11631
```

where the order is:

```text
masking only / behavioural only / both
```

Derived checks:

```text
UAV:
adding masking with behavioural suppression active
1160 -> 215
≈ 81% decrease

adding behavioural suppression with masking active
273 -> 215
≈ 21% decrease
```

UGV behavioural effect with masking present is about 4.7%.

Add a small annotation above the UAV series if useful:

```text
Masking: −81%
Behaviour: −21%
```

Do not over-annotate all platforms.

## Desired visual message

The UAV should visually stand out as the only platform with a large treatment effect.

---

# 8. Optional Figure 6 — Deployability versus conditional performance

## Scientific question

**How does terrain stress affect whether a platform can be deployed, separately from how well it performs once deployed?**

This is optional for the main text but valuable if operational robotics is a major emphasis.

## Preferred data source

Use the core feasibility table plus the dedicated 50-replication stress experiment.

Required fields:

- platform
- terrain/access condition
- resource condition
- deployability / feasibility probability
- source recall conditional on completed missions
- scenario identifier

## Preferred layout

Two panels:

```text
(a) P(deployable)
(b) Source recall conditional on deployment
```

x-axis:

```text
Accessible
Low access
Extreme
Extreme + short-distance/resource stress
```

Plot each platform with:

- faint scenario-level points
- strong summary point/interval

Use the fixed platform palette and marker mapping.

## Known validation anchors

Core comparison:

```text
Static: all 2430 feasible
UAV: all 2430 feasible
UGV: 72 / 2430 infeasible
UGV array: 72 / 2430 infeasible
```

Stress arm:

```text
2400 scheduled
1876 completed
524 operationally infeasible
0 computational failures
```

All 524 infeasible runs belong to UGV configurations, split equally between UGV and UGV array.

UGV feasibility can fall to:

```text
0.20
```

in extreme traversability and:

```text
0.02
```

in the most restrictive extreme + short-distance condition.

## Avoid

Do not use a Pareto/non-dominated plot in the main text unless Pareto analysis is formally introduced in Methods.

---

# 9. Supplementary figures

Create the following as SI if the data are available.

## S1 — Metric saturation

Four panels:

- False-absence rate
- Rare-species detection probability
- Source recall
- Support richness recall

x-axis = 1, 7, 30 days

y-axis = share of completed replications at the metric's upper bound

platform series shown with the common palette.

Overall reference values:

```text
False absence: 0%
Rare species: 49.7%
Source recall: 7.8%
Support richness recall: 42.1%
```

## S2 — Attrition thresholds

2 × 3 grid:

columns:

```text
1 day
7 days
30 days
```

rows:

```text
Support richness recall
Source recall
```

y-axis:

```text
Static − UGV paired difference
```

x-axis:

```text
Daily station-loss probability
```

Use:

- y = 0 line
- ±0.02 band
- four condition lines:
  - accessible, equal total cost
  - accessible, equal human labour
  - difficult, equal total cost
  - difficult, equal human labour

Important: x-axis label is **probability**, not `d^-1`.

## S3 — Practical-equivalence tolerance sensitivity

x-axis:

```text
Tolerance from 0 to 0.05
```

y-axis:

```text
Proportion of contrasts classified as practically equivalent
```

One line per metric.

Vertical dotted line at 0.02 labelled:

```text
Reported tolerance
```

## S4 — Absolute paired-effect distribution

ECDF of:

```text
abs(mean paired difference)
```

by metric.

Vertical reference lines at:

```text
0.01
0.02
0.05
```

This should be a clean diagnostic figure, not a main-text result.

## S5 — Route policy

Panels:

- sites visited
- passes per site
- travel distance
- sorties

x-axis:

```text
Coverage
Random
Habitat-stratified
```

separate 2-km and 400-m landscapes.

Expected result:

- sites visited similar
- passes/sorties similar
- travel distance differs strongly
- habitat-stratified ≈ 2.4 × coverage distance
- random farther still

## S6 — Seed stability

Grouped bars or points:

x-axis:

```text
1 day
7 days
30 days
```

y-axis:

```text
Fraction of contrasts with same preferred platform across master seeds
```

one series per metric.

Prefer points + thin intervals or bars only if the source analysis is itself a proportion summary.

## S7 — Propagation robustness

Small multiples across ecological/terrain regimes.

x-axis:

```text
Vegetation attenuation
```

y-axis:

```text
Static − UGV source recall
```

overlay:

```text
midpoint
path-integrated
```

Known global check:

```text
7 of 1200 matched contrasts change preferred platform
= 0.6%
```

---

# 10. Captions

Write captions in the style:

1. first sentence = scientific conclusion/question
2. second sentence = what is plotted
3. third sentence = statistical/graphical details
4. final sentence = interpret special symbols/bands if needed

Example for Figure 2:

```text
Figure 2. Static and UGV survey performance shifted with survey duration, and
the apparent overlap depended strongly on the response metric. Panels show
scenario-level mean paired differences (Static − UGV) for (a) support richness
recall and (b) source recall across 1-, 7-, and 30-day survey windows. Points
represent the 27 ecological/operational-by-attenuation cells evaluated at each
duration; large symbols show the descriptive median across cells. The horizontal
line denotes no difference and the shaded region denotes the predefined
±0.02 practical-equivalence tolerance. Support richness recall reached its upper
bound in 42.1% of completed replications, compared with 7.8% for source recall.
```

Do not call the shaded band a statistical equivalence interval.

---

# 11. Final validation report

Before finishing, produce a small text report:

```text
figures/figure_validation_report.txt
```

It should list:

- source file used for each figure
- row count after filtering
- metrics present
- platform pairs present
- durations present
- attenuation values present
- known preference totals reproduced
- ceiling rates reproduced
- mechanism means reproduced
- waypoint validation values reproduced
- any missing or ambiguous fields
- whether any uncertainty was recomputed
- bootstrap method used if recomputed

If a number disagrees with the manuscript, stop and flag it rather than silently changing either the graph or manuscript.

---

# 12. Priority order

Implement in this order:

```text
1. Figure 2 — Static–UGV duration × metric
2. Figure 3 — microphone inventory
3. Figure 4 — space–time allocation
4. Figure 5 — masking vs behavioural disturbance
5. Figure 6 — feasibility, if retained in main text
6. supplementary figures
```

The first figure is the most important. It should communicate the revised central conclusion of the paper without requiring the reader to inspect the detailed preference table.

---

# 13. Aesthetic reference

Use the Bevan et al. paper as a **visual reference only**:

- simple experimental x-axes
- restrained panel counts
- raw simulation points retained in the background
- summary estimates prominent
- reference thresholds/limits drawn directly on plots
- concise legends
- captions that interpret the scientific result

Do not replicate their exact palette, typography, or panel arrangement.

The target is a visually coherent figure set that looks at home in *Remote Sensing in Ecology and Conservation* while remaining clearly distinct and tailored to this manuscript.
