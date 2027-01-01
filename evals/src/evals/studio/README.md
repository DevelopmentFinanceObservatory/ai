# Studio eval

`harness-studio-orchestrator-v1` drives the Studio's HTTP routes and scores two things:

- **The contract**, with no model: every frame is valid, the stream keeps the promises of `docs/studio-contract-v1.md`, each number in a reply can be traced, and each case's `expect` and `checks` pass.
- **The agent's behaviour**, in live runs only: a judge model scores each case's `rubrics`. `test_config.json` sets the judge, the samples and the threshold.

## Run it

```bash
just eval-studio-contract   # scripted: no key and no server, but Docker for Postgres
```

Scripted runs use the real graph, agents and planner, with the model's and dfo-apis' answers written in the case. CI runs the same cases.

A live run needs `GOOGLE_API_KEY` in `.env` and costs model spend. It also needs dfo-apis at `http://localhost:8083`, and the principals `just env` writes. Start each of these in a separate terminal:

```bash
just apis-proxy
just studio-live
just eval-studio
```

The runner reads sources again from dfo-apis to check replies, so it has to use the same dfo-apis as the harness. The two recipes do.

To run some cases only, call the runner. `--case` can be repeated, and without `--judge` a live run checks the contract alone:

```bash
uv run --env-file .env --package evals python -m evals.studio.run \
    --mode live --url http://localhost:8080 --judge --case <id>
```

Results go to `.results/<mode>-<time>.json`, one record for each case. The run exits 0 only when every case passes or misses as its `xfail` marker expects.

## Read the result

| Status         | Meaning                                                                                                            |
| -------------- | ------------------------------------------------------------------------------------------------------------------ |
| `PASS`, `FAIL` | The contract, the case's expectations and, when judged, its rubrics.                                               |
| `XFAIL`        | The case missed in the way its marker lists: a known gap. Any other miss, and any contract violation, is a `FAIL`. |
| `XPASS`        | The gap has closed. Remove the marker so that the behaviour is checked from then on.                               |
| `JUDGE_ERROR`  | The judge still answered 503 or 429 after its retries. The run does not pass. Run the case again with `--case`.    |

### The reply check

Each closing message is compared with the figures of the turn's cards, and the case prints a `reply check:` verdict.

| Rule broken                    | Meaning                                                                                                                 |
| ------------------------------ | ----------------------------------------------------------------------------------------------------------------------- |
| `figure_missing`               | A figure the case requires in `reply.states` is not stated.                                                             |
| `value_outside_reply_figures`  | The message states a drawn value that the card did not give it, or puts a figure beside the wrong series or price base. |
| `figure_without_period`        | A figure is beside the wrong year, or has no period anywhere.                                                           |
| `series_outside_reply_figures` | The message names a series, of a card with more than four, that it may state no figure of.                              |
| `number_in_no_frame`           | A number comes from nowhere. This is a contract violation.                                                              |

`undecided` fails nothing. It means that the check could not pair a value with one series and one year, which is common in ordinary prose, as in "68.5 years in Uganda and 63.8 years in Kenya". Read the quoted sentences by hand.

The check has accepted gaps, so a `pass` is no proof in these cases:

- A year stays in force over a paragraph break, so a later sentence with no year can pass with an old year's value.
- A card's series count and the counts in a cut card's title pass wherever the reply writes them.
- A reply that swaps the part and the whole of a share passes.
- A change stated with a verb missing from the lists in `checks.py` passes in either direction.
- A last paragraph worded like one the harness writes is not checked (`closing_lines.py`).

`reply_check.py`, `checks.py` and `source_facts.py` state what grounds a number and how values are paired.

## Write a case

Cases are in `harness-studio-orchestrator-v1.cases.json`, each with `modes` of `["scripted"]` or `["live"]`. `TURN_EXPECT_KEYS` in `run.py` lists the `expect` keys, and `CASE_CHECKS` in `case_checks.py` the named checks. CI fails a case that cannot fail, has an unknown key or an unexplained `xfail`, or is live and names a check that reads model requests.

A scripted case has a `scenario`, inline or the name of an entry in `scenarios`:

| Key                 | Value                                                                                                                                          |
| ------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| `orchestrator`      | The model's replies in order across all turns, each `{"call": tool, "args": {...}}` or `{"text": ...}`. A script that runs out fails the case. |
| `search`            | What each `search` returns in order, as lists of `parts`.                                                                                      |
| `planner`           | The planner's replies, in the same form as the orchestrator's.                                                                                 |
| `translator_search` | What each search of the plan's translation returns, in the form of `search`.                                                                   |
| `get_data_refusals` | Spec id to the `code` and `retry_mode` its `get_data` is refused with.                                                                         |

- **Plan cards.** `plan_decision` is spent on the first card. One more card is approved, because the harness allows itself one new plan in a turn. A card after that ends the turn and counts as a miss.
- **Plan content.** `plan.operations_contain` matches what a plan does, such as a source's sentence or a grouping. It ignores the labels that repeat the user's words, since those stay whatever the plan keeps.
- **Steps.** `step_tools` counts completed steps only. Give `seed_spec` to start a turn from Search results.
- **Reply figures.** `reply` takes `{"states": [{"series", "which", "period"}]}`. `which` is `first`, `last`, `at` with a `period`, `largest` or `smallest`. The last two take no `series`. Leave `series` out to accept any drawn series. With an empty list, the reply may still state only the figures its cards give unasked. With no `reply` key, the reply may state any point a card draws.
- **Wording.** Use `message_contains` and `message_excludes` in scripted cases, whose text is fixed. Use a rubric in live cases. State when the property applies, keep properties independent, and leave the judge no way to excuse a miss.
- **Known gaps.** `xfail` says which gap it is and when to remove it. `xfail_misses` lists the only misses it excuses: `rubric <id>`, a check's name, or `failed_step_proposed_again`.

The set does not cover cancellation, a client that disconnects, or heartbeats. The first two depend on timing and are tested in `services/harness/tests/studio/routes/test_routes.py`.
