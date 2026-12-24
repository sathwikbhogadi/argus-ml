"""Dataset task declarations independent of numerical dependencies."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Task:
    unit: str
    positive: str
    negative: str
    unknown: str
    time: str
    label_availability: str
    inference_features: str


TASKS = {
    "elliptic": Task(
        "node", "1: illicit", "2: licit", "unknown: excluded from supervised loss",
        "Coarse snapshot index, no event order",
        "Release labels, arrival dates unavailable",
        "Prospective: snapshot index and observed directed graph. Benchmark: original release.",
    ),
    "elliptic-plus": Task("transaction and wallet", "1: illicit", "2: licit",
                          "3 or unknown", "Coarse snapshots", "Publisher labels",
                          "Availability of opaque aggregates requires separate review"),
    "ibm-aml": Task("simulated transaction", "1: simulator-labelled laundering",
                    "0: simulator negative", "none in the transaction table", "Transaction time",
                    "Simulator ground truth", "Observable amounts and strictly prior account activity"),
    "dgraph-fin": Task("user", "1: publisher fraud", "0: publisher normal", "2/3: background",
                       "Relative edge timestamps", "Publisher node labels and official splits",
                       "Release attributes for transductive validation"),
}
