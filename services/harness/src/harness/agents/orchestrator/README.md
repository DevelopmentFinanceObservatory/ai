# orchestrator

The Orchestrator Agent answers a studio turn by calling tools itself. It
decides what a question needs -- search and fetch data, draw charts, ask the
user, load a skill, or hand a question that needs construction or synthesis
to the planner. It is a Pydantic AI agent on Gemini, run once per turn and
again after each hand-back.

The package is `harness.agents.orchestrator` (`services/harness/src/harness/agents/orchestrator/`),
and its tests live in `services/harness/tests/agents/orchestrator/`.

## What it does

`orchestrator_agent()` (`agent.py`) builds the agent on the tools it is given,
each declared from its signature and docstring (`declarations.py`) and run over
an `OrchestratorCall` (`harness.tools.call`) holding the turn's state and id. The harness
gives it these (`harness.tools.build`):

| Tool           | Behaviour                                                                                                                                                                                                      |
| -------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `search`       | Sends every part of the question to Search in one call, or `text` for Search to read itself; returns each part's reading                                                                                       |
| `fetch`        | Retrieves one dataset, summing a family of indicators, and returns frame ids with their views                                                                                                                  |
| `make_charts`  | Draws charts from those frames on the canvas and returns what each holds and its reply figures, or why it failed                                                                                               |
| `ask_user`     | Records one to three questions for the user; the workflow pauses once for all of them and hands every answer back                                                                                              |
| `plan`         | Records a brief and the outputs asked for; the plan path runs and hands back its frames and each ask's status                                                                                                  |
| `get_skill`    | Loads a skill a search result named, or with `path` one file it links, through data-mcp                                                                                                                        |
| `explain_dfo`  | What DFO is and what can be asked, from the `dfo-faq` skill read through data-mcp (`harness.tools.reference`)                                                                                                  |
| `sources`      | The catalogue of every dataset DFO holds, by publisher, or with `ref` one dataset's documentation, through data-mcp's `sources`. It shows each dataset under one name, so no absence is read from it           |
| `recall`       | An earlier turn's plan records or readings, or a canvas component's entry, in full; a typed refusal names the legal turns or ids                                                                               |
| `remove_cards` | Takes cards off the canvas: those the user names, every unpinned card with `all_cards`, or the earlier subject's cards when the conversation changes subject; pinned cards stay and come back as `kept_pinned` |

The model sees digests only: part readings, frame views, one-line summaries
and a drawn card's reply figures, with no rows. Each turn's first request
opens with the date, the canvas digest and the conversation digest, then the
user's message (`run.Opening`), so the instruction stays the same on every
call and its prefix is one Gemini's implicit cache can match.
Within a turn it sees its own calls and every hand-back.

Where a search answers with the meanings of one name (`SearchReading.users_choice`),
which one is meant is the user's to say. `fetch` refuses each of them
(`choice_is_the_users`) until an `ask_user` call made since has its answer. With no
question left, the turn ends on what the name can mean. A dataset an earlier turn read
passes.

## How a run goes

`run_orchestrator()` (`run.py`) drives one run on the model
`harness.agents.models.gemini_model.gemini_model()` builds, and yields events as they happen:
answer text as it streams, each model response, each response's tool answers
with the state they wrote, and how the run ended. A `plan` or `ask_user` call
ends the run deferred (`HandedOff`), with the conversation to store
(`StoredHistory`) until the planner's result or the user's answer comes back
and the next run resumes it. A reply ends the run (`Answered`). The model
streams answer text as it arrives and holds a function call to its end, so a
call the turn's budget cuts runs no tool and ends on the bound's sentence
(`harness.agents.models.gemini_wire`).
