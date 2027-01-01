# testkit

Test support that the suites share. It imports only `common`, apart from `testkit.harness`, which imports the harness and the three MCP services.

Use these instead of writing another:

- `testkit.net.no_network` refuses outbound sockets in every test.
- `testkit.stub_transport.StubTransport` serves stub replies, and `testkit.apis_clients.replies_held` checks every reply that an API client receives against the `/v2` contract. A reply that states what the contract lacks fails its test. Mark one that breaks the contract on purpose with `off_contract`.
- `testkit.derives.RecordedDerives` answers calculations from recorded replies. `just record-calculations` records them.
- `testkit.postgres` and `testkit.harness` give the database fixtures, which need `just pg-up`, and the harness's test doubles.
