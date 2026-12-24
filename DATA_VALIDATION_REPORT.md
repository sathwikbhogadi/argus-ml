# Elliptic release validation

The user-provided Kaggle archive at `Downloads/archive.zip` contained exactly the three expected Elliptic CSVs. All members passed ZIP CRC32 verification while extracting. The archive SHA-256 before and after extraction was `70ed052c52002392720615a03261039b62d1ad594f6081ad021cb174a8ad5717`. The archive remains at its original location.

| Required member | Bytes | CRC32 | SHA-256 |
|---|---:|---|---|
| elliptic_txs_classes.csv | 3,305,144 | a0d598c5 | 93e2e7b2405c735ba752bf6ba06b947561deddd1f5a8fc91e46f6a4c0e439493 |
| elliptic_txs_edgelist.csv | 4,470,584 | 1690443 | a35053ba68a98e4382cae2ba65b9d9e36b23b6439e02dff084971b1b72a5156e |
| elliptic_txs_features.csv | 689,683,771 | f62b0d9d | fd7f83573443c9e302e371d3f110e3b6224160f5d1ed8a287757936127800ff0 |

The adapter validated 203,769 unique transaction IDs, exactly one allowed label per transaction, 234,355 unique directed edges with resolved endpoints, 49 snapshots with a maximum of 7,880 transactions, and the headerless 166-column feature layout excluding ID. Checks passed for missing and nonfinite values, invalid labels, self-loops, and cross-snapshot endpoints. Published node, edge, and label counts reconcile. [Elliptic paper, section 2.1](https://arxiv.org/pdf/1908.02591)

| Window | Illicit | Licit | Unknown | Illicit among known |
|---|---:|---:|---:|---:|
| 1–30 | 2,954 | 23,951 | 96,382 | 10.98% |
| 31–34 | 508 | 2,481 | 9,989 | 17.00% |
| 35–49 | 1,083 | 15,587 | 50,834 | 6.50% |
| All | 4,545 | 42,019 | 157,205 | 9.76% |

[Release manifest](data_manifest.json) records per-snapshot counts and provenance. The archive had no numeric publisher version. The local version is the combined CSV fingerprint. Two local, gitignored Parquet views were generated under the content fingerprint.

## Make-up of validated Phase 2 inputs

| Dataset | Rows or nodes | Edges stored | Positive labels | Features and data quality |
|---|---:|---:|---:|---|
| IBM AML HI-Small | 5,078,345 transactions | 5,078,345 directed transaction edges / 515,088 bank-account keys | 5,177 | All 11 input columns present, no nulls. Nine exact duplicate rows beyond the first were retained as released, as the source provides no transaction ID. There were 2,418,736 backwards timestamp transitions in raw file order. The split and graph history use parsed timestamps. |
| T-Finance | 39,357 nodes | 42,445,086 directed entries | 1,804 | 10 finite features, one-hot binary labels, no invalid endpoints, no repeated directed entries, and no self-loops. |
| T-Social | 5,781,065 nodes | 146,211,016 directed entries | 174,280 | 10 finite features, binary labels and valid memory-mapped CSR indices. Duplicate graph entries were not exhaustively counted. |

IBM data spans 2022-09-01 00:00 to 2022-09-18 16:18, with 591,212 directed self-transactions. T-graph reports describe the actual stored directed entries. The authors' paper uses smaller edge counts for the corresponding graphs, so report the storage convention and the exact entries consumed by this implementation. The local loader pins the byte length and SHA-256 of each DGL release, validates tensor metadata, reads graph arrays using memory mapping, and does not take arbitrary external binary inputs from the web API. The original archives remain in Downloads. Complete layouts, counts and hashes are linked from the [Phase 2 manifest](data_manifest_phase2.json). [T-Finance and T-Social authors' paper](https://proceedings.mlr.press/v162/tang22b.html)

## Elliptic++ full release

The later Downloads archive contained nine complete CSV payloads. CRC and all nine publisher Git LFS SHA-256 hashes matched during bounded extraction. The original ZIP remains in Downloads. The [acquisition inventory](datasets/metadata/elliptic-plus-acquisition.json) records the package and member hashes.

The release covers snapshots 1?49 with 203,769 transactions and 822,942 unique wallet addresses. Transaction labels contain 4,545 illicit, 42,019 licit and 157,205 unknown observations. Wallet labels contain 14,266 illicit, 251,088 licit and 557,588 unknown observations. The exact transaction ID and edge overlap with Elliptic is 203,769 IDs and 234,355 directed edges, with zero label or snapshot disagreements.

Of 1,268,260 wallet-feature rows, 347,569 rows repeat earlier values exactly by address and snapshot. They occur across 246,545 duplicate keys. The combined wallet feature/class CSV matches the feature and label source tables. The 17 transaction columns added after the original Elliptic features each have 965 missing values. Published feature aggregations are excluded from the observed-structure wallet benchmark.

The four validated edge populations have 234,355 transaction-to-transaction, 477,117 wallet-to-transaction, 837,124 transaction-to-wallet, and 2,868,964 wallet-to-wallet records. The last relation has no observation timestamp and is preserved for static analysis only. Endpoint validation, duplicate-edge counts, per-relation timestamps, label counts and snapshot construction checks are in the [full validation manifest](datasets/metadata/elliptic-plus-validation.json). [Publisher release](https://github.com/git-disl/EllipticPlusPlus)
