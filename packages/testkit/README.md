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
| `testkit.postgres`      | the pytest plugin giving `pg_empty_engine` and the helpers behind the harness's Postgres fixtures |
| `testkit.harness`       | the harness test doubles, the harness suites' autouse guards, `hydrogen_studio` and `pg_engine`   |

`testkit` imports only `common`, apart from `testkit.harness`, which imports the harness and the three MCP services.
