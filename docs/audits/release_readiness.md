# ARGUS v0.1.0-alpha release readiness

This audit covers the v0.1.0-alpha source candidate and its synthetic quickstart. Python packages represent the version as `0.1.0a0`. Public release publication requires approval.

## Candidate file audit

The [release manifest](../../RELEASE_MANIFEST.json) lists the exact Git-eligible candidate paths and SHA-256 hashes, with LF-normalized text and byte-exact PNGs. The manifest excludes its own hash. The audit considered tracked and non-ignored untracked paths. The initial inventory audit started from an empty Git index. Credential-signature checks found no matches in eligible source, configuration, documentation or metadata. The audit also checked common credential filenames, binary and archive suffixes, symlinks, repository scope and file size.

The candidate includes source, configurations, tests, aggregate model metrics, dataset acquisition metadata and two fixture screenshots. It excludes raw and processed datasets, record-level predictions, checkpoints, environment files, local databases, logs, installed dependencies, and real-data images. Ignore checks covered those paths and common credential and model artifact extensions. The two refreshed screenshots were captured from the same synthetic workflow verified in Chromium.

The code license is [MIT](../../LICENSE). IBM documents the IBM AML CSVs under CDLA-Sharing-1.0. Redistribution permission was not verified for the other publisher datasets. The source candidate contains none of the publisher datasets. [Dataset license and access review](../research/datasets.md#release-redistribution-review)

## Verification

| Check | Evidence |
|---|---|
| Python tests | 47 passed in a source-only copy using the installed Python 3.11 environment. |
| Native quickstart | A clean synthetic run exercised doctor, schema validation, preprocessing, graph construction, logistic and GCN training, evaluation, explanation, replay, benchmark and adaptation CLI commands. |
| Python package | Built and installed the `argus_ml-0.1.0a0` wheel in an isolated target, verified the version and inspected the wheel for dataset and checkpoint files. |
| Frontend | Clean `npm ci` from the existing package cache, TypeScript/Vite production build and native API proxy passed. Vite reported its bundle-size advisory. |
| Browser | Chromium verified the synthetic overview, narrow viewport, investigation review persistence, network and evidence, model lab, drift and CSV batch scoring. |
| Research evidence | All 1,720 frozen Elliptic artifacts and 91 historical selection records reverified. Verified the publishable aggregate against all 68 recorded Phase 2 runs. The original Elliptic and Elliptic++ validation commands and the Elliptic graph-build command also passed with local publisher inputs. The completed research experiments are historical evidence and were not rerun as part of this packaging audit. |
| Installation instructions | The Windows virtual environment was created. The PyTorch index returned no CPU wheel to this shell. The clean check used locally installed dependencies. The Bash installer syntax passed. |
| Dependency compatibility | `pip check` passed. The frontend lockfile installed cleanly from cache. |
| Compose configuration | Configuration validation passed. Engine execution is outstanding. |
| GitHub Actions | Read-only checkout workflows cover Windows and Linux fixture tests, synthetic CLI smoke, frontend build, source manifest verification, external advisory checks, and container smoke. |

[Synthetic overview](../development/screenshots/fixture-overview.png) · [Synthetic network](../development/screenshots/fixture-network.png) · [Benchmarks](../research/benchmark_summary.json) · [Changelog](../../CHANGELOG.md)

## Outstanding items

| Item | Status and evidence needed |
|---|---|
| Docker runtime | Outstanding. Configure a reachable Linux Docker engine and run the fixture container job. The current Windows engine pipe is absent, and the earlier approved WSL administrator request was rejected by the execution environment. |
| Current dependency vulnerability coverage | Outstanding. The npm advisory endpoint was unreachable. The Python advisory tool was unavailable locally. Run the prepared advisory jobs with registry access. |
| DGraph-Fin | Externally blocked. Real-data validation requires an authorized publisher release. Synthetic adapter tests remain in the suite. |
| Publication | Awaiting approval of the candidate files and this audit. |

Risk estimates support human investigation under the stated research protocols. The preview is unsuitable for production financial decisions or independent attribution of criminal conduct. [Limitations](../research/ethics_and_limitations.md) · [Security](../../SECURITY.md)
