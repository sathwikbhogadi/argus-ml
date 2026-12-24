# Advanced adapters and external release validation

The new adapters parse the publisher's schema, validate labels and relationships, and fingerprint inputs. Automated tests use marked local fixtures. Subsequent phases validated IBM AML, T-Finance, T-Social, and Elliptic++ locally. DGraph-Fin still lacks a verified publisher release. See the [research report](../FINAL_RESEARCH_REPORT.md) for the completed comparisons.

| Release | Unit and target | Permitted protocol |
|---|---|---|
| Elliptic++ | Bitcoin transaction and wallet-address labels from related source material | Validate the publisher tables and report exact shared transaction IDs, exact directed payment edges, and disagreement counts with Elliptic. This is related data. |
| IBM AML | Simulator-labeled laundering on transaction events between accounts | Priority independent data-source test. Use chronological 60/20/20 partitions without splitting equal timestamps, observable amounts, earlier account counts, and daily time-of-day. The target is synthetic and differs from analyst-labeled Bitcoin transactions. |
| DGraph-Fin | Publisher fraud status of financial-service users | Use the official node splits and exclude background labels 2 and 3 from training and metrics. Supplied node attributes and official splits provide transductive benchmark evidence. |

IBM AML is independent of Elliptic as a source of transactions and labels. The runner trains on IBM AML and evaluates its later transactions. This measures independent-source method behavior without transferring an Elliptic checkpoint to an incompatible task. DGraph-Fin gives a second, real-source test at a different entity unit. Because its official splits and labels lack prospective event timing, its evidence is separate from IBM chronology and Elliptic forecasting. [IBM publisher and license](https://github.com/IBM-Labs/AML-Data) · [DGraph-Fin benchmark and access](https://github.com/DGraphXinye/DGraphFin_baseline)

Elliptic++ reuses Elliptic's transaction graph and modifies transaction feature coverage. The related actor tables also depend on the same source network. When both releases are available the adapter joins IDs and directed endpoint pairs, compares labels and snapshots on shared IDs, and records counts in the manifest. It always marks related lineage, including when files are unavailable or ID overlap is low. The independent-validation CLI rejects Elliptic++. Keep original Elliptic holdout transactions outside any training or selection with related Elliptic++ features. [Elliptic++ release and paper](https://github.com/git-disl/EllipticPlusPlus)

## Local input paths and commands

Obtain the data under publisher terms. Extract IBM's HI-Small transaction CSV locally. The DGraph-Fin command still requires a verified NPZ. Preserve the `Transactions Dataset` and `Actors Dataset` folders under `datasets/raw/elliptic-plus` when importing Elliptic++. Flat files are also accepted. Large data files remain ignored by Git.

```powershell
$argusPython = '.\.venv\Scripts\python.exe'
& $argusPython -m argus.cli data validate --dataset ibm-aml --raw datasets/raw/ibm-aml/HI-Small_Trans.csv
& $argusPython -m argus.cli independent --dataset ibm-aml --raw datasets/raw/ibm-aml/HI-Small_Trans.csv --output artifacts/ibm-aml-independent.json
& $argusPython -m argus.cli data validate --dataset elliptic-plus --raw datasets/raw/elliptic-plus --compare-elliptic datasets/raw/elliptic
& $argusPython -m argus.cli independent --dataset dgraph-fin --raw datasets/raw/dgraph-fin/dgraphfin.npz --output artifacts/dgraph-fin-independent.json
```

The independent baseline runner fixes a constant training-prior baseline, Logistic Regression, and histogram boosting. Each model selects its operating threshold on the independent release's validation portion. Final estimates are reported separately with release provenance, class counts and dates where available. Keep test partitions locked during future model selection. Local console upload accepts a schema-compatible IBM CSV and records its checksum. Upload validation does not attest that the file came from the publisher or substitute that dataset into the current Elliptic model.
