# From analysis verbs to one derived dataset

`run.py` answers a verb call over `/v2` frames. It reads each frame's facts (`sources.py`), compiles the call (`compile.py`), builds the derive through `common.apis.derive`, stores the frame under the derived dataset's pair, and writes the result and its digest (`answer.py`). `refusals.py` names the call's own argument in a refusal of dfo-apis or of the compiler, and `common.reading.v2_refusals` words each cause. A cause whose facts only dfo-apis has quotes its text as it stands, with what each name in it is in the call. One call is one derived dataset, and a later call reads its result by the dataset's id. The inputs are bare dataset ids, so the build can read a later version than the call named, and the answer then says so. Where dfo-apis warns that one side of a `sum_of` holds the other, its warning opens with the larger side's own figure.

`compile_derive` writes the `{"derive": {"inputs", "steps"}}` body of `POST /v2/datasets` for one result of a unit of verbs, or names what stops it. It reads nothing itself. The caller reads each frame's facts first and passes them as a `SourceFrame`. A sum or a breakdown that `get_data` read is a derived dataset of its own, at depth 1.

```python
lines = read_as_input(input_facts(dataset))
frame = SourceFrame(
    dataset_id=facts["dataset"]["id"],
    version_id=facts["id"],
    lines=lines,
    rows=dataset_rows(lines, columns=role_columns, unit=unit),
)
outcome = compile_derive(steps, frames={(ref.spec_id, ref.content_version): frame}, result=last)
```

`facts` is a version's facts (`GET /v2/datasets/{id}/versions/{cv}`). `dataset` is the dataset (`GET /v2/datasets/{id}`).

## What to pass for each frame

| Field | Value | Where it is read |
|---|---|---|
| `dataset_id` | the bare dataset id | facts `dataset.id` |
| `version_id` | the version the frame holds | facts `id` |
| `lines` | `read_as_input(input_facts(dataset))` | the dataset's `as_input` |
| `rows` | `dataset_rows(lines, columns=..., unit=...)` | the version's columns and unit |
| `depth` | 0 for a base dataset, one more than the deepest input's for a derived one | `as_input.depth` |
| `definition` | for a frame at `MAX_DEPTH`, its steps and the `SourceFrame` of each input | `definition`, and the version of each input in facts `inputs` |

A dataset with no `as_input` is one no calculation can read, and `input_facts` raises `NotAnInputError`, which `run.py` answers as a refusal.

`columns` is the role columns of the rows, such as `origin` or `stat_var_crsPurpose`, which `analysis_mcp.derive.sources` takes from the version's `dimensions`. A `preview` row also has members that are no column, such as the `part_value` and `whole_value` of a share. Those that `as_input` gives no line to are the ones the definition leaves unbound.

`unit` is the one unit of the rows: the `ref` of the facts' `unit`, or its `currency`, `prices` and `base_year` as a `UnitRequest`. A ratio is a `ComposedUnit` of its `numerator` and `denominator`, which also tells values with no sum where `as_input` leaves out `values`, so that a single one is read by a mean. It is `None` where the facts state none. `series[].unit` in the facts is a label for readers and matches no pin.

A derived dataset is read the same way, from its own `as_input` and version. `dfo_analysis_engine.definition.lines.step_lines` gives the lines of a step that is being compiled, `step_rows` its unit and unbound columns, and a `Derive` holds the `lines`, `rows` and `depth` of its result, so a process that built one reads nothing to calculate over it.

## A frame that nests too deep

dfo-apis nests derived datasets to a depth of 3 (`MAX_DEPTH`), so a frame at that depth is no input of another one. `compile_derive` writes such a frame's own steps into the definition, over the inputs that frame read. A frame at a lower depth stays an input: its definition, its dataset id and its build stay the same. The result of a calculation written out this way is at depth 3 again, and the next step over it takes all its steps, so a chain goes on until it passes 20 steps, 8 inputs or 64 nodes. Equal steps are written once, so a frame both sides read is too.

The inputs are bare dataset ids here as well, so a chart follows their latest data. `Derive.versions` holds the versions the frame was built from, and the answer says so when the build read a later one. Relative years count from one latest year over the whole definition, the written-out steps included, and the answer names that year.

The steps come from what the process kept of the calculation (`run._keep_source`). For a frame that another process built, `read_source` reads the frame's inputs too, which it does for no frame at a lower depth. Its own build is not used again: dfo-apis computes the steps over the builds of its inputs.

A calculation past a bound is refused `calculation_too_long`, with the bound in `fix.reason`. So is one over a frame at `MAX_DEPTH` whose definition fixes an input to one version, since `build_derived` posts bare ids alone.

## Refusals the caller can act on

`role_not_open` names in `columns` the roles a step needs and the definition leaves unbound, and in `dataset_id` the dataset that does. `run.py` opens a provider or a recipient itself: `sources.opened` posts `{"base": id, "set": {"open_roles": [...]}}`, listing the roles already open too, because the edit replaces the list, and the call compiles again over the dataset that gives. That dataset is not built on its own. The refusal reaches the caller where dfo-apis refuses the edit, and for a column that is no provider or recipient. The place of a definition that names no role needs no edit. Neither does a breakdown by a code system the definition leaves out: the `aggregate` that `get_data` posts names the system directly over the dataset, and dfo-apis refuses a system whose codes do not add up.

`column_unknown` names in `columns` a provider or a recipient that the frame of `dataset_id` lacks. `run.py` then reads the datasets under that frame (`sources.stated_by`), and the refusal names the base dataset to pass where one states the column. No other call reads them.

`several_series` names in `differing_columns` the columns that tell the series of one side apart, by that side's own names, and in `several_in` the side's dataset where the call reads more than one.

`pairing_incomplete` means that `denominator_by` of a `share_of` leaves out a column of `numerator_by`.

`unit_pin` means that the verb picks a unit the frame is not known to hold alone. A derive has no step for a unit, because the unit belongs to the input dataset. Pass `unit` when the rows hold one. When they hold several, set `unit` or `facets.unit` on the dataset, and pass the frame of the dataset that gives.

`several_periods` means that a rank names neither a year nor a way to reduce years, over a frame whose window can hold several. Name one.

dfo-apis refuses `coverage_insufficient` where an `aggregate` that adds rows has a value in under half of its groups and years, unless the step states `allow_sparse`. The `aggregate` a call asks for states it only when the call sets `allow_sparse_breakdowns`. One the compiler adds under a `rank` always does: the figures are the same, and the version warns `combinations_missing` with the counts. A side that `compare` or `sum_of` narrows to its paired columns adds no rows, so no floor applies to it.

`positions`, `rate_sum` and `rate_divided` mean that a step adds, divides or ranks values that may not be used so. The engine's `barred` says it of each step the compiler writes, as it does of a posted one in dfo-apis, and the refusal has the code dfo-apis gives as its `cause`.

`API_GAPS` lists the forms `/v2` has no step for. A party's class and type are read by an `aggregate` and a `filter` alone, so a rank, a share, a comparison or a growth by one reads the sum by it. A join by one takes two sides with one line for each group, such as two sums by class, and refuses `several_series` otherwise. `leave_out` names parties or places, so a class or type is left out with a `filter` that keeps the others (`leave_out_attribute`).
