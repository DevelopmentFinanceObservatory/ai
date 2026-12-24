# From analysis verbs to one derived dataset

`run.py` answers a verb call over `/v2` frames. It reads each frame's facts (`sources.py`), compiles the call (`compile.py`), builds the derive through `common.apis.derive`, stores the frame under the derived dataset's pair, and writes the result and its digest (`answer.py`). `refusals.py` puts a refusal of dfo-apis or of the compiler in the call's own argument and column names. One call is one derived dataset, and a later call reads its result by the dataset's id. The inputs are bare dataset ids, so the build can read a later version than the call named, and the answer then says so.

`compile_derive` writes the `{"derive": {"inputs", "steps"}}` body of `POST /v2/datasets` for one result of a unit of verbs, or names what stops it. It reads nothing itself. The caller reads each frame's facts first and passes them as a `SourceFrame`.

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
| `levels` | `{code_system: level}` | the `breakdown` of the `get_data` call. No fact of the version states it |
| `summed` | `lines.slots` less the keys of `levels`, when the call states `stat_vars: "sum"`, else empty | the same call |

`base_lines` takes two more facts.

`columns` is the role columns of the rows, such as `origin` or `stat_var_crsPurpose`. They show which roles the definition leaves unbound. Always include `observationAbout` when the rows have it: a definition that names no role, bound or open, holds every place, and `base_lines` then makes `place` a key with no edit.

`unit` is the one unit of the rows. Leave it out when the definition binds it: `unit` for a converted currency, or `facets.unit` for a unit named by id. Otherwise pass the `ref` of the `unit` entry in the facts' `trace.facets`, unless the series name several units. `series[].unit` in the facts is a label for readers and matches no pin. `analysis_mcp.derive.sources` takes both facts from the version, `columns` from its `preview`, and reads no row.

`one_period` comes from the definition's `window`. `coverage.from` and `coverage.to` describe one version, and the dataset can gain a year later, so they do not decide it.

## A derived dataset as a frame

A `Derive` holds the `lines` and `depth` of its result. Keep them to read that result in a later unit. Without them, walk the definition: `derived_lines(definition, inputs)` takes the lines of each input by its name in `definition["inputs"]`.

## Refusals the caller can act on

`role_not_open` names in `columns` the roles a step needs and the definition leaves unbound. Edit the dataset with `{"base": id, "set": {"open_roles": [...]}}`, listing the roles already open too, because the edit replaces the list. Then pass the frame of the dataset that gives. A breakdown by a code system the definition does not bind needs this edit. The place of a definition that names no role does not.

`unit_pin` means that the verb picks a unit the frame is not known to hold alone. A derive has no step for a unit, because the unit belongs to the input dataset. Pass `unit` when the rows hold one. When they hold several, set `unit` or `facets.unit` on the dataset, and pass the frame of the dataset that gives.

`several_periods` means that a rank names neither a year nor a way to reduce years, over a frame whose window can hold several. Name one.

dfo-apis refuses `coverage_insufficient` where an `aggregate` has a value in under half of its groups and years. No step can state another floor: `allow_sparse` leaves breakdown columns out of the count, and the years, places and parties stay in. Version 1 checks no floor in these calls, so each can be refused where version 1 answers:

- `compare` and `sum_of` over a side with a key the call does not pair on, such as two donors by recipient, since that side takes an `aggregate`.
- `growth`, `share_of`, `quotient_of`, `compare`, `sum_of`, `join` and `filter` over a frame read at a breakdown level or summed over some of its series.
- `rank` over a frame read at a breakdown level, whose sum reads every year.

`API_GAPS` lists the forms `/v2` has no step for.
