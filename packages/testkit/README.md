# testkit

Test support the workspace's suites share.

| Module                  | Provides                                                                                          |
| ----------------------- | ------------------------------------------------------------------------------------------------- |
| `testkit.net`           | `no_network`, the autouse fixture that refuses outbound sockets                                   |
| `testkit.gcs`           | `FakeBlob` and `FakeBucket`, an in-memory stand-in for a GCS bucket                               |
| `testkit.asgi`          | `run_lifespan`, which drives an ASGI app's lifespan by hand                                       |
| `testkit.clock`         | `FakeClock`, and `until`, which polls a condition                                                 |
| `testkit.env`           | `clean_env`, which builds a fixture that unsets variables, and `no_jev_key`                       |
| `testkit.digest_budget` | the baseline writer and the id-match gate both MCP digest suites run                              |
| `testkit.frames`        | `mixed_unit_frame`, a `Frame` over every unit shape                                               |
| `testkit.stub_transport` | `StubTransport` and `off_contract`, which serve stub replies held to the `/v2` contract           |
| `testkit.apis_clients`  | `replies_held`, which holds every reply a dfo-apis client receives to the `/v2` contract          |
| `testkit.derives`       | `RecordedDerives`, a fake of dfo-apis' derived datasets over recorded replies, and the script that records them |
| `testkit.refusals`      | the record of refused replies, and `testkit.refusals_plugin`, which fails the test of each        |
| `testkit.v2_contract`   | the checks on bodies and replies, and builders of answers, version facts and problems             |
| `testkit.postgres`      | the pytest plugin giving `pg_empty_engine` and the helpers behind the harness's Postgres fixtures |
| `testkit.harness`       | the harness test doubles, the harness suites' autouse guards, `helium_studio` and `pg_engine`     |

`testkit` imports only `common`, apart from `testkit.harness`, which imports the harness and the three MCP services.
