# From analysis verbs to one derived dataset

`run.py` answers a verb call over `/v2` frames. It reads each frame's facts (`sources.py`), compiles the call (`compile.py`), builds the derive through `common.apis.derive`, stores the frame under the derived dataset's pair, and writes the result and its digest (`answer.py`). `refusals.py` puts a refusal of dfo-apis or of the compiler in the call's own argument and column names. One call is one derived dataset, and a later call reads its result by the dataset's id. The inputs are bare dataset ids, so the build can read a later version than the call named, and the answer then says so.

`compile_derive` writes the `{"derive": {"inputs", "steps"}}` body of `POST /v2/datasets` for one result of a unit of verbs, or names what stops it. It reads nothing itself. The caller reads each frame's facts first and passes them as a `SourceFrame`. A sum or a breakdown that `get_data` read is a derived dataset of its own, whose lines `derived_lines` takes from its definition.

```python
frame = SourceFrame(
    dataset_id=facts["dataset"]["id"],
    version_id=facts["id"],
    lines=base_lines(definition, columns=role_columns, unit=unit),
)
outcome = compile_derive(steps, frames={(ref.spec_id, ref.content_version): frame}, result=last)
```

`facts` is a version's facts (`GET /v2/datasets/{id}/versions/{cv}`). `definition` is the dataset's `definition` (`GET /v2/datasets/{id}`), which the facts do not hold.

## What to pass for each frame

| Field | Value | Where it is read |
|---|---|---|
| `dataset_id` | the bare dataset id | facts `dataset.id` |
| `version_id` | the version the frame holds | facts `id` |
| `lines` | `base_lines(...)` for a base dataset, `derived_lines(...)` for a derived one | `definition` |
| `depth` | 0 for a base dataset, one more than the deepest input's for a derived one | `inputs` of `definition`, one dataset at a time |

`base_lines` takes two more facts.

`columns` is the role columns of the rows, such as `origin` or `stat_var_crsPurpose`. They show which roles the definition leaves unbound. Always include `observationAbout` when the rows have it: a definition that names no role, bound or open, holds every place, and `base_lines` then makes `place` a key with no edit.

`unit` is the one unit of the rows. Leave it out when the definition binds it: `unit` for a converted currency, or `facets.unit` for a unit named by id. Otherwise pass the `ref` of the `unit` entry in the facts' `trace.facets`, unless the series name several units. `series[].unit` in the facts is a label for readers and matches no pin. `analysis_mcp.derive.sources` takes both facts from the version, `columns` from its `preview`, and reads no row.

`one_period` comes from the definition's `window`. `coverage.from` and `coverage.to` describe one version, and the dataset can gain a year later, so they do not decide it.

## A derived dataset as a frame

A `Derive` holds the `lines` and `depth` of its result. Keep them to read that result in a later unit. Without them, walk the definition: `derived_lines(definition, inputs)` takes the lines of each input by its name in `definition["inputs"]`.

## Refusals the caller can act on

`role_not_open` names in `columns` the roles a step needs and the definition leaves unbound, and in `dataset_id` the dataset that does. `run.py` opens a provider or a recipient itself: `sources.opened` posts `{"base": id, "set": {"open_roles": [...]}}`, listing the roles already open too, because the edit replaces the list, and the call compiles again over the dataset that gives. That dataset is not built on its own. The refusal reaches the caller where dfo-apis refuses the edit, and for a column that is no provider or recipient. The place of a definition that names no role needs no edit. Neither does a breakdown by a code system the definition leaves out: the `aggregate` that `get_data` posts names the system directly over the dataset, and dfo-apis refuses a system whose codes do not add up.

`unit_pin` means that the verb picks a unit the frame is not known to hold alone. A derive has no step for a unit, because the unit belongs to the input dataset. Pass `unit` when the rows hold one. When they hold several, set `unit` or `facets.unit` on the dataset, and pass the frame of the dataset that gives.

`several_periods` means that a rank names neither a year nor a way to reduce years, over a frame whose window can hold several. Name one.

dfo-apis refuses `coverage_insufficient` where an `aggregate` that adds rows has a value in under half of its groups and years, unless the step states `allow_sparse`. The `aggregate` a call asks for states it only when the call sets `allow_sparse_breakdowns`. One the compiler adds under a `rank` always does: the figures are the same, and the version warns `combinations_missing` with the counts. A side that `compare` or `sum_of` narrows to its paired columns adds no rows, so no floor applies to it.

`API_GAPS` lists the forms `/v2` has no step for.
