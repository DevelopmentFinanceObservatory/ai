# orchestrator

The orchestrator answers a Studio turn by calling tools. It runs once for each turn and again after each hand-back. Its tools are in `harness.tools`, and `run.py` drives the run.

## Decisions

- **`plan` and `ask_user` end the run.** The result or the answer comes back as that call's result, perhaps on another instance, so the conversation is stored with the turn.
- **The user chooses between the meanings of a name.** `fetch` refuses each of them (`choice_is_the_users`) until an `ask_user` call has an answer. A dataset that an earlier turn read passes.
- **`sources` cannot prove that data is missing.** It shows each dataset under one name.
- **Pinned cards stay on the canvas** when `remove_cards` takes the others off.
