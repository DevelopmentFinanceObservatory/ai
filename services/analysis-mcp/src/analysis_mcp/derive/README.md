# What the compiler is given

`compile_derive` reads nothing itself. Its caller reads each frame's facts first and passes them as a `SourceFrame`, as `sources.py` does. `facts` is the version (`GET /v2/datasets/{id}/versions/{cv}`) and `dataset` is the dataset (`GET /v2/datasets/{id}`).

| Field        | Value                                                                                                                                                     |
| ------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `dataset_id` | `facts["dataset"]["id"]`                                                                                                                                  |
| `version_id` | `facts["id"]`                                                                                                                                             |
| `lines`      | `read_as_input(input_facts(dataset))`, from the dataset's `as_input`. A dataset without one raises `NotAnInputError`, because no calculation can read it. |
| `rows`       | `dataset_rows(lines, columns=..., unit=...)`                                                                                                              |
| `depth`      | 0 for a base dataset, and one more than the deepest input's for a derived one. A sum or breakdown from `get_data` is derived.                             |
| `definition` | Only for a frame at `MAX_DEPTH`: its steps, and the `SourceFrame` of each input at the version in the facts' `inputs`.                                    |

- Take `columns` from the version's `dimensions`. A `preview` row also has members that are no column, such as the `part_value` of a share.
- Take `unit` from the facts' `unit`, and pass `None` where they state none. `series[].unit` is a label for readers and matches no unit pin.
- To calculate over a `Derive` the process has built, pass its `lines`, `rows` and `depth`.
