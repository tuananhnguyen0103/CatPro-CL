# Protocol locks

| File | Version | Commit | Date (UTC) | Locked before |
|---|---|---|---|---|
| `revision/protocol.md` | v1 | `5b63c400ad38b4c1b013ff4a92f799e32eba472b` | 2026-11-06 | every run of the corrected pipeline |
| `revision/protocol.md` | v2 | `4fddf4951512eff59697f9946a57a8d6c475a219` | 2026-11-06 | every selection run on the validation-cold protocol |
| `revision/protocol.md` (v3) and `revision/locked_config.json` | v3 | `dd8f2ced95a58729892b5ba723b1d6bf9fb30f70` | 2026-11-08 | generation of the ten cold-item partitions (`locked_config.json` sha256 `2b6c61a66f59e52852052eb4604e172c2e961e30b213761aedd29a2cbb3d5ea5`) |

`git log -- revision/protocol.md revision/locked_config.json` lists the three commits with their dates. The approval records and the decision log that `revision/protocol.md` mentions are internal documents of the authors and are not part of this release.
