# Contributing

Use a local virtual environment and run staged tests before proposing changes. Add a synthetic fixture when testing dataset contracts. Maintain stable identifiers and the observation-time boundary. Include actual command output and run IDs when claiming experimental or performance changes. Keep real inputs and derived record-level artifacts local.

Proposed data adapters should document source terms, schemas, label availability, observation rules, split definitions, and dataset overlap. Design changes should preserve CLI and API consumers or explain intentional migrations.

Use the [documentation index](docs/README.md) to find the appropriate research, audit, or development page. Keep generated data under the ignored dataset directory. Stage intentional file moves before regenerating the release manifest with `python -m scripts.prepare_release`, then run `python -m scripts.prepare_release --verify`.
