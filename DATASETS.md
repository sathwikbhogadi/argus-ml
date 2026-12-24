# Datasets

## Elliptic

The user supplied the official Kaggle download as `Downloads/archive.zip`. Its three original CSV files were extracted under `datasets/raw/elliptic` and validated. The unmodified archive remains in Downloads. The release identifies no numeric publisher version in its members. The [manifest](data_manifest.json) records the raw SHA-256 fingerprints and the combined local version. [Publisher's Elliptic Data Set](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set)

The publisher listing's license field could not be read in this session. Secondary metadata reports CC BY-NC-ND 4.0. Verify the current terms before use. Keep raw inputs, processed tables, record-level predictions, and trained artifacts local pending a permissions review. [Secondary metadata](https://nichedb.dev/i/752355945) · [License text](https://creativecommons.org/licenses/by-nc-nd/4.0/legalcode)

Weber et al. (2019), *Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics*, arXiv:1908.02591. The paper reports 203,769 transactions and 234,355 directed relationships across 49 snapshots. Its 166 features include the snapshot index. The labeled subset is selected and the label arrival dates are unavailable. Anonymous attributes and benchmark selection limit prospective interpretation. [Paper](https://arxiv.org/abs/1908.02591)

| File | Expected schema |
|---|---|
| elliptic_txs_features.csv | Headerless transaction ID, snapshot index 1–49, 93 anonymous local values, 72 anonymous forward/backward neighborhood aggregates |
| elliptic_txs_classes.csv | txId, class. Class values 1, 2, unknown |
| elliptic_txs_edgelist.csv | txId1, txId2. Directed payment relationship within a single snapshot |

[IBM's Elliptic preparation notes](https://github.com/IBM/EvolveGCN/blob/master/elliptic_construction.md) · [Published dataset description](https://arxiv.org/pdf/1908.02591)

The adapter records SHA-256 for each source file. Its content fingerprint represents the exact local inputs. Supply the published version separately when validating. Generated synthetic fixtures are marked and require explicit opt-in.

## Planned adapters

Elliptic++ extends the original collection and shares its transactions. IBM AML is simulated bank data. DGraph-Fin is a financial user relationship graph. Elliptic2 is a labeled-subgraph research extension. [Advanced source and terms records](docs/dataset_sources.md)

## Phase 2 releases

| Dataset | Local inputs and task | Verified permissions and provenance |
|---|---|---|
| IBM AML HI-Small | Full simulator release transaction table, directed account interactions and transaction-edge labels | IBM distributes the data under CDLA-Sharing-1.0. Keep data and record-level artifacts local to this research workspace. [IBM dataset](https://github.com/IBM-Labs/AML-Data) ? [License](https://cdla.dev/sharing-1-0/) |
| T-Finance | Supplied DGL binary, static financial account anomaly classification, 39,357 nodes | Tang et al. publish the archive through their project. Separate redistribution terms were not located. [Publisher repository](https://github.com/squareRoot3/Rethinking-Anomaly-Detection) ? [ICML paper](https://proceedings.mlr.press/v162/tang22b.html) |
| T-Social | Supplied DGL binary, static social-network anomaly labels, 5,781,065 nodes | Same publisher and terms status as T-Finance. This social graph is useful for scalability testing. [ICML paper](https://proceedings.mlr.press/v162/tang22b.html) |
| Elliptic++ | Nine complete publisher CSVs validated against their Git LFS SHA-256 values. | The original Elliptic transaction inventory, timestamps, labels and directed edges overlap exactly. Dataset redistribution terms remain unverified. [Publisher repository](https://github.com/git-disl/EllipticPlusPlus) |
| DGraph-Fin | No complete release or compatible NPZ was located. | Consult the publisher access terms before acquisition. Existing adapter tests use synthetic fixtures. [DGraph](https://dgraph.xinye.com/dataset) |

IBM received/paid amount, role-specific earlier account counts and minute of day were the numeric features in the initial protocol. A bank and its account identifier form the account key. Product currency and payment-format fields were validated but excluded from this benchmark. Simulator labels are disjoint in meaning from both Elliptic's illicit class and the T-graph anomaly labels. The [Phase 2 manifest](data_manifest_phase2.json) links the archive/member inventories and data validation reports. The published versions supply no acquisition version identifier in the local archive names beyond the dataset/variant names, so the manifests identify the exact bytes by SHA-256.

## Release redistribution review

The preview distributes ARGUS source and aggregate research statistics. Download each research dataset directly under the publisher's terms. The source candidate excludes archives, raw and processed records, model checkpoints, record-level outputs and real-data screenshots.

| Dataset | License or access finding | Release treatment |
|---|---|---|
| Elliptic | The Kaggle listing is the official access route. Its license field could not be verified in this audit. [Kaggle release](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set) | Cite the source and keep all release data local. |
| Elliptic++ | The publisher repository and payload hashes establish provenance. A separate dataset redistribution grant was not established. [Publisher data and paper](https://github.com/git-disl/EllipticPlusPlus) | Include aggregate counts and hashes, with no address or transaction records. |
| IBM AML | IBM explicitly assigns CDLA-Sharing-1.0 to the synthetic data, with Apache-2.0 for project code. [IBM release](https://github.com/IBM-Labs/AML-Data) ? [Data license](https://cdla.dev/sharing-1-0/) | Include aggregate research results and synthetic fixtures generated by ARGUS. Keep publisher records local. |
| T-Finance and T-Social | The authors publish access links. A separate dataset redistribution license was not verified. [Publisher repository](https://github.com/squareRoot3/Rethinking-Anomaly-Detection) | Include only aggregate metrics and technical metadata. |
| DGraph-Fin | Access and redistribution terms could not be verified against a local publisher release. [Dataset portal](https://dgraph.xinye.com/dataset) | Keep real data validation externally blocked. The adapter ships with synthetic tests. |

MIT applies to ARGUS code. Runtime dependencies remain under their respective licenses and are installed separately.
