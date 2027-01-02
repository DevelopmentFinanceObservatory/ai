# analysis-mcp

`analysis-mcp` provides analytical operations over tabular data frames. The service exposes nine analytical tools over Model Context Protocol (MCP). Each tool builds a structured operation specification from its arguments and sends it to dfo-apis' analysis runner (`POST /api/datasets/analysis`), which computes and stores the result, and the tool renders the runner's summary as a model-facing text digest.

## Analytical tools

The service registers nine analytical tools.

| Tool          | Operation                                                                                                                                                                                                  |
| ------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `aggregate`   | Groups rows by specified dimensions and computes a sum, mean, max, or min reduction, reporting the winning period for max and min                                                                          |
| `compare`     | Computes period-aligned values and absolute differences across entities or frames, member by member with `on`, or with `operation` set to `sum` hands the call to `sum_of`                                 |
| `growth`      | Computes each entity's change between the window's two endpoint years, excluding and reporting any entity it cannot compute                                                                                |
| `rank`        | Orders entities by observed values or windowed aggregations                                                                                                                                                |
| `share_of`    | Calculates proportional shares between numerator and denominator definitions across time periods, or with `operation` set to `quotient` hands the call to `quotient_of`                                    |
| `join`        | Merges two distinct frames on matching time periods and shared role dimensions, or role columns paired by `right_keys`                                                                                     |
| `filter`      | Selects rows by an ordered threshold, including a bound on `time_period`, by a category set, or by a level of place                                                                                        |
| `sum_of`      | Adds two slices for each period both report, one series a side or member by member with `on`, leaving out a period only one side reports                                                                   |
| `quotient_of` | Divides one measure by another at each period both report and states a composed unit, leaving out and recording unmatched periods, unmatched keys and zero denominators, and refusing when nothing is left |

It also registers `resolve_anchor`, which computes no frame. A `growth`, `rank` or `filter` call can state a period as rolling: relative to the latest period of the data, the newest calendar year at least half of the series hold. `resolve_anchor` takes the populations of a question (each root dataset with the bindings that narrow its series) and the root frames, finds that period, stores it as an anchor record in the materialisation store, and returns an `anchor_key`, the period, and the series that hold no value at it. A rolling call carries the key and the literal periods written from the period, and runs only when the record covers it: the same populations, every root frame the input was computed from, and each literal equal to the period moved by its offset. Anything else refuses `rolling_anchor_unresolved`, with the failed check in `fix.detail`.

It also registers `calculate`, for a share, a comparison or a join whose two sides each count their own latest year. It takes the verbs of both sides and the one that pairs them, computes them as one derived dataset whose relative years all count from one latest year, and returns the frame of the last verb.

The combined server at `/mcp/` (`harness.public_mcp.combined`) lists none of this server's tools. An outside client runs the verbs as `run_steps` steps (`harness.public_mcp`), which call them on this server in process. The `run_steps` catalogue lists `compare` and `share_of` with their `operation` argument, `growth`, `rank` and `filter` without their `rolling` and `anchor_key` arguments, and leaves out `sum_of`, `quotient_of`, `resolve_anchor` and `calculate`, which the harness calls on this server in process.

Each frame argument (`frame_ref`, `right_frame_ref`, `denominator_frame_ref`) is declared as an object with `spec_id` required and `content_version` optional. A frame read from a dfo-apis `/v2` dataset version, or a bare id that names a `/v2` dataset, is computed as one derived dataset (`analysis_mcp.derive`), and the result is `{derived dataset id, version}`. A call that reads such a frame beside a version 1 frame refuses `derived_dataset_unavailable`. A frame whose version dfo-apis no longer serves refuses `version_expired`, `version_replaced` or `version_withdrawn`, whose fix names `get_data`. What follows is of version 1 frames. A bare `spec_` id is sent to the runner as the Spec itself, which reads its newest version with the type columns the public `get_data` adds, so the result has the `ops_` id the same call over the frame `get_data` returns would have. The frame it read is recorded in the shared store as the mint record `get_data` writes, read from the result's stored recipe, and the digest names its pair, so a later call passing that pair reads the same frame. Any other id without its `content_version` refuses `frame_ref_incomplete` before any call to the runner. On the public server, which sets the hidden `rebuild_lost_frames` argument on every verb, a frame the runner no longer holds is rebuilt and the call sent again, once for each lost side: a `spec_` frame is fetched at its newest version in the rendering its mint record states, and an `ops_` frame is computed again from its stored recipe on current data (`latest: true`). A `spec_` frame with no readable record refuses `rendering_not_recorded`, whose fix names `get_data`, since another rendering holds other rows, and a failed read of the record refuses `service_unavailable`. The digest names the old and new pair when they differ. A replay the runner cannot run yet refuses `service_unavailable` with its delay, and a transient failure of the call sent again keeps its own retryable refusal. When any other rebuild fails the call refuses with the lost frame's code and retry mode, and the message says the server could not rebuild the frame. The public server also sends a call once more at once when the runner refuses `upstream_version_changed`, which a source refreshing under the read gives, when a call as long as the first, then the record write and label read after it, still ends before the deadline the combined server starts 3 s short of its 45 s call limit (`common.service.call_limit.current_call_deadline`). The second send runs only until the time for that work is left. It answers a second such refusal, or the first when too little time is left or the second send runs over, as the runner wrote it. The record write, derived-manifest read included, gives way to the deadline before the label read does, and a read cut short costs the record or the labels, not the answer. The harness's calls leave the argument unset and get the runner's refusal: its executor sends again a step bound to no evidence and refers a bound one to the planner.

## Operation specifications and execution pipeline

Every analytical request runs through one pipeline.

1. The tool parses incoming arguments into a typed `OpSpec` model with strict field validation (`analysis_mcp.runner.pipeline.build_op_spec_or_refusal`).
1. The tool sends the op-spec to the analysis runner as a one-node tree over its frame arguments (`analysis_mcp.runner.tree.verb_tree`, `analysis_mcp.runner.client.run_tree`).
1. The runner normalises the op-spec, computes the result, mints its `ops_`/`ocv_` pair, and stores the frame with its trace in dfo-apis.
1. The tool renders the runner's summary as the digest (`digest.render_summary_digest`) and returns it with the structured result (`result.VerbResult`).

## Refusal codes

A tool call that fails returns a typed refusal, carrying a `code`, a `message`, and a machine-readable `fix`. Each code maps to exactly one retry mode. `correct_and_retry` means a different argument value can succeed. `do_not_retry` means the identical call reaches the identical outcome, so the caller needs a different approach. `retry_after_delay` means the identical call can succeed after the wait `retry_after_s` names.

The runner refuses with its own codes, retry modes and fixes, and a refusal reaches the caller under the runner's code. `op_spec_invalid` comes from op-spec validation before the call, `frame_ref_incomplete` from a frame argument without its `content_version`, and `internal_error` from the registration-site backstop that catches an unanticipated failure at the wire. `frame_not_held` and `frame_expired` name a frame the runner does not hold. `service_unavailable` fires when the runner is busy or a root dataset of the call is still building, and the same call succeeds after the wait it names. A code this service defines for its own failures that arrives in a runner reply becomes `upstream_error` naming it.

| Code                                 | Retry               | Returned by                                                                           |
| ------------------------------------ | ------------------- | ------------------------------------------------------------------------------------- |
| `op_spec_invalid`                    | `correct_and_retry` | every verb                                                                            |
| `stat_var_unresolved`                | `correct_and_retry` | `aggregate`, `growth`, `join`, `quotient_of`, `rank`, `share_of`                      |
| `role_ambiguous`                     | `correct_and_retry` | every verb                                                                            |
| `operation_uncovered`                | `correct_and_retry` | `aggregate`, `rank`                                                                   |
| `frame_too_large`                    | `correct_and_retry` | every verb                                                                            |
| `calculation_too_long`               | `correct_and_retry` | every verb                                                                            |
| `frame_ref_incomplete`               | `correct_and_retry` | every verb                                                                            |
| `unit_heterogeneous`                 | `correct_and_retry` | `aggregate`, `compare`, `growth`, `join`, `quotient_of`, `rank`, `share_of`, `sum_of` |
| `facet_heterogeneous`                | `correct_and_retry` | `aggregate`, `compare`, `growth`, `join`, `quotient_of`, `rank`, `share_of`, `sum_of` |
| `coverage_insufficient`              | `correct_and_retry` | `aggregate`, `rank`                                                                   |
| `non_finite_result`                  | `do_not_retry`      | `aggregate`, `compare`, `growth`, `quotient_of`, `rank`, `share_of`, `sum_of`         |
| `frame_not_held`                     | `correct_and_retry` | every verb                                                                            |
| `frame_expired`                      | `correct_and_retry` | every verb                                                                            |
| `mixed_time_grain`                   | `do_not_retry`      | every verb                                                                            |
| `comparison_periods_disjoint`        | `correct_and_retry` | `compare`, `quotient_of`, `sum_of`                                                    |
| `growth_gap_year`                    | `correct_and_retry` | `growth`                                                                              |
| `period_ends_before_it_starts`       | `correct_and_retry` | `growth`, `rank`                                                                      |
| `series_counted_twice`               | `correct_and_retry` | every verb but `growth`, `join` and `filter`                                          |
| `stock_added_over_years`             | `correct_and_retry` | `aggregate`, `rank`                                                                   |
| `share_of_itself`                    | `correct_and_retry` | `share_of`                                                                            |
| `share_part_outside`                 | `correct_and_retry` | `share_of`                                                                            |
| `cross_frame_unit_mismatch`          | `correct_and_retry` | `compare`, `share_of`, `sum_of`                                                       |
| `cross_frame_unit_unbound`           | `correct_and_retry` | `compare`, `share_of`, `sum_of`                                                       |
| `cross_frame_facet_mismatch`         | `correct_and_retry` | `compare`, `share_of`                                                                 |
| `share_of_grain_mismatch`            | `correct_and_retry` | `share_of`                                                                            |
| `filter_predicate_type_mismatch`     | `correct_and_retry` | `filter`                                                                              |
| `filter_unit_conversion_unsupported` | `correct_and_retry` | `filter`                                                                              |
| `share_of_zero_denominator`          | `correct_and_retry` | `share_of`                                                                            |
| `quotient_of_zero_denominator`       | `correct_and_retry` | `quotient_of`                                                                         |
| `quotient_of_no_key_matched`         | `correct_and_retry` | `quotient_of`                                                                         |
| `compare_no_key_matched`             | `correct_and_retry` | `compare`                                                                             |
| `sum_of_no_key_matched`              | `correct_and_retry` | `compare`, `sum_of`                                                                   |
| `quotient_of_side_unit_unsupported`  | `correct_and_retry` | `quotient_of`                                                                         |
| `composed_unit_sum_unsupported`      | `correct_and_retry` | `aggregate`, `rank`, `share_of`, `sum_of`                                             |
| `join_output_collision`              | `correct_and_retry` | `join`                                                                                |
| `join_no_common_key_columns`         | `correct_and_retry` | `join`                                                                                |
| `derived_input_unusable`             | `correct_and_retry` | `growth`                                                                              |
| `derived_input_ordinal`              | `correct_and_retry` | `growth`, `quotient_of`, `rank`, `share_of`                                           |
| `derived_input_unrecoverable`        | `do_not_retry`      | every verb                                                                            |
| `place_levels_mixed`                 | `correct_and_retry` | `aggregate`, `quotient_of`, `rank`, `share_of`                                        |
| `left_out_member_absent`             | `correct_and_retry` | `aggregate`                                                                           |
| `left_out_group_without_members`     | `correct_and_retry` | `aggregate`                                                                           |
| `left_out_member_held`               | `correct_and_retry` | `aggregate`                                                                           |
| `breakdown_label_ambiguous`          | `correct_and_retry` | `aggregate`, `filter`, `growth`, `rank`, `share_of`                                   |
| `several_members`                    | `correct_and_retry` | every verb                                                                            |
| `rolling_anchor_unresolved`          | `correct_and_retry` | `resolve_anchor`, `growth`, `rank`, `filter`                                          |
| `rolling_grain_unsupported`          | `do_not_retry`      | `resolve_anchor`                                                                      |
| `rolling_populations_differ`         | `correct_and_retry` | `compare`, `join`, `quotient_of`, `share_of`, `sum_of`                                |
| `service_unavailable`                | `retry_after_delay` | every verb                                                                            |
| `allowance_exhausted`                | `do_not_retry`      | every verb                                                                            |
| `internal_error`                     | `do_not_retry`      | every verb                                                                            |

`unit_heterogeneous` covers both a frame that carries more than one declared unit and a pinned unit absent from the frame's declared units. `derived_input_unusable` fires when `growth` reads a frame whose rows carry one span, such as the `2018/2022` a sum over years or a collapsed `rank` writes, and its `fix` names that span. Growth reads one row per period, so the retry is growth over the frame that result was computed from. The other verbs accept a span frame: `rank` and `aggregate` keep the span, `compare`, `sum_of`, `share_of`, `quotient_of` and `join` match on the span string, and `filter` refuses only an `ordered_threshold` on `time_period` (`filter_predicate_type_mismatch`). Over any frame, an `ordered_threshold` on `time_period` takes a point such as `2018`, and an interval operand refuses with the same code. `derived_input_ordinal` fires when an input frame's `value` is a rank position, which a per-period `rank` with no `limit` writes, or a result derived from one: `share_of` and `quotient_of` refuse it on either side, `growth` refuses it with `change="relative"` and computes a change in places with `change="absolute"`, and `rank` refuses it in either mode, since highest first over positions puts the last-placed entity first. A top or bottom N per period is one `rank` call with `per_period` and `limit` set. `derived_input_unrecoverable` fires on a derived input computed from a dataset version dfo-apis does not hold. Its `fix` names the input and its root, and the analysis has to run again from the source data.

`share_of` and `quotient_of` divide each numerator key over the periods it shares with its denominator group, and record each period one side holds alone as a `period_unmatched` exclusion on that side. Debt service reported for 1970-2024 over GDP reported for 1960-2025 gives 55 shares, and the 11 GDP years outside them are recorded. Both digests name the periods left out and each side's coverage. A numerator key that shares no period with its group, such as France reporting to 2026 against a denominator holding only 2027, is left out of the result, named in the digest's `numerator keys left out` line, counted in the result's `dropped_key_count` and in `applied_policy.detail["keys_without_shared_period_count"]`, and counted as entities under `period_unmatched` in the step, while every other key keeps its shares. A numerator key with no denominator group under `denominator_by` is left out the same way, in both verbs: named in the same line, counted in `dropped_key_count` and in `applied_policy.detail["unmatched_key_count"]`, recorded as an `unmatched_key` exclusion, and counted as entities under `unmatched_key` in the step. `share_of_grain_mismatch` fires only when no key shares a period, and its `fix` names both sides' periods and, for a call with one key, that key. `share_of_key_unmatched` fires only when no numerator key has a group, and its `fix` samples each side's keys and counts them, as `quotient_of_no_key_matched`'s does. A `join` keeps the keys both sides hold in a period and records each side's other rows as an `unmatched_key` exclusion on that side. An entity that matches in no period is counted in the result's `dropped_key_count` for the left side and `right_dropped_key_count` for the right, so a join of a series for Kenya, Uganda and Tanzania with one for Kenya and Ghana counts 2 and 1.

A `share_of` result holds the share in per cent: debt service of 5.33 billion dollars over GDP of 100 billion is stored as `5.33`, with unit `Percent`, the ref apis writes on a published share such as World Development Indicators' "% of GDP" series. A computed share therefore compares and plots with a published one. Its rows sit under the operation's own StatVar, `dcid:<op_spec_hash>`, which the trace describes as a `share` of the numerator's StatVar by the denominator's. The digest names the unit in its header and states the first and latest share on the next line, before the per-period list. An absolute `growth` over a `Percent` series reads in percentage points, and `quotient_of` refuses a share as a side with reason `dimensionless`.

`cross_frame_facet_mismatch` fires when the two sides of `share_of` or `compare` hold the same StatVar and declare different values on a facet axis (`provenance` or `measurementMethod`). That is one measure from two sources or methods, and its values do not combine. Its message asks for that measure read under one of the two refs on both sides, for example by binding `scope.facets` in `get_data`. Two sides holding different StatVars, such as IDS debt service over WDI GDP, keep their own selections and run with a warning naming both values, and a `compare` result leaves that axis unbound. `share_of` records the numerator's selections as `resolved_facets` and the denominator's as `denominator_resolved_facets`, and `compare` records the left side's as `resolved_facets` and the right side's as `right_resolved_facets`. One measure published under two StatVar dcids, such as an IDS and a WDI copy of one series, also runs with that warning, since the engine sees only the `stat_var` column.

`quotient_of` divides any pair of units, so it never raises `cross_frame_unit_mismatch`, `cross_frame_unit_unbound` or `cross_frame_facet_mismatch`. A unit the two sides disagree on becomes the composed unit, and a facet axis they disagree on becomes a warning. A matched period whose denominator sums to zero is left out and recorded, and `quotient_of_zero_denominator` fires when every matched period is. `quotient_of_no_key_matched` fires when no numerator key has a denominator group, and its `fix` samples each side's keys. `quotient_of_side_unit_unsupported` fires when a side can be no part of a composed unit. Its `fix["reason"]` is `dimensionless` for a `share_of` or relative `growth` result, `composed` for a `quotient_of` result, and `operation_stat_var` for unit-less rows under a `sum_of` result's own stat_var.

`compare` and `sum_of` with `on` pair the two sides member by member: `on` maps each left-side column to the right-side column holding the same entities, or lists columns both sides name alike. A member one side lacks is left out and named in the digest. `compare_no_key_matched` fires when no member of one side has a partner on the other, and `sum_of_no_key_matched` does for a sum, `compare` with `operation` set to `sum` included. Its `fix` samples each side's members as `left_members` and `right_members` and counts them as `left_member_count` and `right_member_count`. Members that pair but share no period refuse `comparison_periods_disjoint`. An `on` that names a column twice in its list, or pairs two left-side columns with one right-side column, refuses `op_spec_invalid`.

The label line of a `compare` or `sum_of` digest, paired or not, names each entity column on which the sides differ, such as `donor=FRA minus donor=GBR`, and names a column one side does not hold to one value as `not narrowed to one <column>` on that side. A paired side states nothing of its own key columns, since each cell names its member, and still names its narrowing of a column the other side keys on. When every cell pairs one StatVar with itself, as the engine's `same_stat_var_cell_count` states, the label names the StatVars once: `difference in X` or `sum of X`, or `each of 3 StatVars (...)`. Otherwise it names each side's StatVars beside its entities, joined by `minus` or `plus`, and adds that each cell pairs one StatVar from each side, never the same one or the same one in k of n cells. A side names up to five StatVars in full, and past five its first and a count.

`composed_unit_sum_unsupported` fires when a verb is asked to add values in a composed unit, the unit a `quotient_of` result carries: `aggregate` and `rank` with `aggregation="sum"`, `sum_of` when either side resolves to one, and `share_of` when a side resolving to one holds more than one row in a (key, period) cell. Two figures per head added together are not a figure per head. Its `fix` names the verb, the unit and, for `sum_of` and `share_of`, the side. A `share_of` side of one row per cell computes, as does a mean, max or min over the same frame, and one figure pooled across entities comes from totalling each measure across them and dividing the totals with `quotient_of`. A frame that holds a composed unit beside another unit refuses `unit_heterogeneous` first.

`place_levels_mixed` fires over a frame carrying a place column's type enrichment, `observationAbout_type` from `get_data(place_types=true)`, whose several places share no level a `place_level` filter can keep (`dfo_analysis_engine.vocabulary.place_type.PLACE_LEVELS`): a frame that names no place holds the world, regions, World Bank groups, countries and their subdivisions side by side. `rank` refuses it over the places it ranks, `aggregate` when `group_by` leaves out both the place and its type, and `share_of` and `quotient_of` on either side, whether the side sums across places or keys by them. `rank`, `aggregate` and `share_of` take `place_level`, which puts a `filter` keeping that level under the verb on each input, so the result has the ids an explicit `filter` and the verb would give. The predicate reads the type column of the first typed role the side keys by, else `observationAbout_type`. The refusal's `fix.place_level` names a level some of the places sit at. A frame whose places share such a level, such as the countries apis serves when it cannot list every place, runs with no filter, and so does a frame holding one place, whatever its type. A type outside those levels names no level: Earth (`Place`) beside countries typed `Country,Place` is refused, and so are several World Bank groups sharing `ProvisionalNode` or UN regions sharing `UNGeoRegion`, which overlap and which no `place_level` filter keeps: Data Commons types both Sub-Saharan Africa and the Eastern Africa it contains `UNGeoRegion`.

A flow party role (`financingProvider`, `financingRecipient`) with its kind column (`financingRecipient_party_kind`, which `get_data(place_types=true)` adds to a flow frame beside `financingRecipient_party_class` and `financingRecipient_party_whole`) follows a different rule, since DAC tables publish group totals as parties of their own. `aggregate`, `rank`, `share_of` and `quotient_of` leave out every party of kind `total` (a DAC regional total, an income group, the G7) and record those rows as one `party_total` exclusion naming them. Parties of kind `party` and `residual`, such as "Africa, regional", add up. A role of totals alone whose `{role}_party_whole` cell is `true` on every row, such as "Official Donors, Total" beside "Private Donors, Total", is summed, since whole totals on one axis hold disjoint populations. A whole total beside members stays when no member lies in its class: it is summed with them on a pooled role and keeps its own row on a role a verb groups by. A whole total that may hold a member (it has no class, or a member is of its class or of none) refuses on a pooled role and is left out of a grouped one. A role `rank` ranks keeps only parties of kind `party` where it holds any, and records its residuals as one `party_residual` exclusion. A sum's digest counts the private parties it pooled, the rows whose `{role}_party_class` cell is `private`, members and whole totals alike, with their value, and a rank tags each private party. A frame with no `{role}_party_class` column says nothing about private parties. `place_levels_mixed` fires there when several parties include one with no kind, when every party on a pooled role is a total and not every one is whole, or when a role holding several parties, pooled or ranked, carries no kind column. Over a kind column the refusal names a search naming the population ("all donors") for a total across the side, and a filter keeping `party` and `residual` for a sum of members; its `fix.member_kinds` lists the kinds a filter keeps to compare or rank members (`party`). A `share_of` whose share exceeds 100 per cent carries a `share_exceeds_whole` warning.

A place sits at each level its Data Commons types name (`dfo_analysis_engine.vocabulary.place_type.levels_of`), with one exception: a place carrying a Eurostat NUTS type is not at `Country`. NUTS divides the territory of an EU or EFTA state, so the place's figures sit inside that state's. Data Commons types Åland (`nuts/FI2`) both `Country` and `EurostatNUTS1`, and Finland's figures include it, so a `Country` filter leaves it out and a total across countries counts it once. A territory typed `Country` and `AdministrativeArea1` with no NUTS type, such as Hong Kong, Guam or Greenland, stays a country, since its sovereign state's figures leave it out. Across GDP's 1,996 places and female life expectancy's 1,885 on the development mixer, 14 places carry `Country` beside another level type: 13 such territories, and Åland, which only GDP holds.

## Digests and trace metadata

Every successful tool execution produces two outputs.

### Model digest

The primary tool response is a text digest designed for language model consumption. Digests contain structured summaries, formatted numbers, group breakdowns, realised coverage statistics, and active warnings.

### Trace record

The runner stores an execution trace with lineage and replay metadata beside each result.

- `upstream_trace`: Original materialisation lineage, including dataset revisions and applied facets.
- `op_spec_hash`: Cryptographic digest of the canonical operation specification.
- `execution_record`: Canonical JCS serialisation of the operation specification for replay.
- `applied_policy`: Record of coverage fractions, skipped cells, and derived metadata flags.
- `content_version`: Minted toolkit content version for the output frame.
- `input_content_versions`: Content versions of all consumed input frames.
- `steps`: The step record of the verb's own operation: its inputs, policy, the caller's parameters, what it kept and left out, and the unit it produces. dfo-apis' analysis runner records the step list of each frame it stores (`datasets_api.analysis.described_steps`).
- `execution_identity`: The engine version, frame grammar version and reduction policy version that computed the result.

## Configuration and environment variables

The service reads configuration through `Settings`.

| Variable                 | Type    | Default | Description                                                                               |
| ------------------------ | ------- | ------- | ----------------------------------------------------------------------------------------- |
| `SEED_FIXTURE_FRAMES`    | Boolean | `false` | Seeds the materialisation store with development finance fixture frames on startup        |
| `DERIVED_READ_TIMEOUT_S` | Float   | `15.0`  | Seconds one read of a frame the runner stored (manifest or file) may take before it fails |

## Testing and baseline updates

Run the test suite using `uv`.

```bash
uv run pytest services/analysis-mcp/tests
```

A recipe in `justfile` runs the package tests.

```bash
just test-analysis-mcp
```

Digest outputs are verified against committed test baselines. When changes to digest formatting are intended, update the baseline file.

```bash
just analysis-digest-baseline
```
