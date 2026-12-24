# Advanced dataset source records

| Dataset | Verified source details | Current task and access status |
|---|---|---|
| Elliptic++ | Official repository provides transaction and wallet-address graph files. | Dataset terms and raw release access remain unverified. Transaction provenance overlaps Elliptic. [Repository](https://github.com/git-disl/EllipticPlusPlus) |
| IBM AML | IBM identifies its repository license as Apache-2.0 and CSV data license as CDLA-Sharing-1.0. | Synthetic labeled bank-style interactions. Release-specific schema and distribution terms require checking at download. [IBM repository](https://github.com/IBM-Labs/AML-Data) · [Kaggle distribution](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml) |
| DGraph-Fin | NeurIPS 2022 paper verifies a dynamic financial graph with labeled and background nodes. | Official portal inaccessible during this session. The adapter should preserve the benchmark split and verify raw timestamp and label semantics. [Official portal](https://dgraph.xinye.com/dataset) · [Publication](https://proceedings.neurips.cc/paper_files/paper/2022/hash/8f1918f71972789db39ec0d85bb31110-Abstract-Datasets_and_Benchmarks.html) |
| Elliptic2 | Official guide lists background nodes, background edges, components, subgraph edges, and subgraph nodes. The guide's code license is Apache-2.0. | Dataset terms need verification on the publisher's download page. Bounded subgraph training and overlap audit remain pending. [Official guide](https://github.com/MITIBMxGraph/Elliptic2) · [Paper](https://arxiv.org/abs/2404.19109) |

Additional release artifacts require individual download, integrity, schema, and permissions verification. The active core implementation exposes the Elliptic transaction task.
