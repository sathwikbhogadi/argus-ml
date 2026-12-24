"""Read the IBM AML transaction table with strict time-safe history features."""

import csv
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.csv as arrow_csv

from argus.utils import digest, sha256

SOURCE = "https://github.com/IBM-Labs/AML-Data"
HEADER = (
    "Timestamp", "From Bank", "Account", "To Bank", "Account", "Amount Received",
    "Receiving Currency", "Amount Paid", "Payment Currency", "Payment Format", "Is Laundering",
)
COLUMNS = (
    "timestamp", "from_bank", "from_account", "to_bank", "to_account", "received",
    "receiving_currency", "paid", "payment_currency", "payment_format", "label",
)


def load(path: Path) -> tuple[pa.Table, dict]:
    if path.suffix == ".parquet":
        return _load_parquet(path)
    with path.open(newline="", encoding="utf-8-sig") as file:
        header = tuple(next(csv.reader(file), ()))
    if header != HEADER and header != HEADER[:4] + ("Account.1",) + HEADER[5:]:
        raise ValueError("Expected the IBM AML 11-column transaction header")
    checksum = sha256(path)
    types = dict.fromkeys(COLUMNS, pa.string())
    types.update(timestamp=pa.timestamp("s"), received=pa.float64(), paid=pa.float64(), label=pa.int8())
    table = arrow_csv.read_csv(
        path, read_options=arrow_csv.ReadOptions(skip_rows=1, column_names=list(COLUMNS)),
        convert_options=arrow_csv.ConvertOptions(
            column_types=types, strings_can_be_null=True,
            timestamp_parsers=["%Y/%m/%d %H:%M", "%Y/%m/%d %H:%M:%S",
                               "%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S"],
        ),
    )
    return _validate(table, path, checksum)


def _load_parquet(path: Path) -> tuple[pa.Table, dict]:
    import pyarrow.parquet as pq

    checksum = sha256(path)
    with path.open('rb') as stream:
        file = pq.ParquetFile(stream, thrift_string_size_limit=8 * 1024 * 1024,
                              thrift_container_size_limit=100_000)
        types = dict.fromkeys(COLUMNS, pa.string())
        types.update(timestamp=pa.timestamp("s"), received=pa.float64(), paid=pa.float64(), label=pa.int8())
        expected = pa.schema(list(types.items()))
        schema = file.schema_arrow.remove_metadata()
        if schema.names != list(COLUMNS):
            raise ValueError("Expected canonical IBM AML Parquet column order")
        time_type = schema.field("timestamp").type
        if not pa.types.is_timestamp(time_type) or time_type.tz is not None:
            raise ValueError("Expected a timezone-naive publisher timestamp")
        if schema.set(0, pa.field("timestamp", pa.timestamp("s"))) != expected:
            raise ValueError("Expected canonical IBM AML Parquet column types")
        metadata = file.metadata
        if metadata.num_rows > 5_500_000 or metadata.num_row_groups > 8192:
            raise ValueError("IBM AML Parquet row or row group limit exceeded")
        if sum(metadata.row_group(index).total_byte_size
               for index in range(metadata.num_row_groups)) > 750 * 1024 * 1024:
            raise ValueError("IBM AML Parquet decoded size limit exceeded")
        table = file.read(use_threads=False).cast(expected, safe=True)
    return _validate(table, path, checksum)


def _validate(table: pa.Table, path: Path, checksum: str) -> tuple[pa.Table, dict]:
    if len(table) > 5_500_000:
        raise ValueError("IBM AML transaction row limit exceeded")
    if not len(table) or any(col.null_count for col in table.columns):
        raise ValueError("IBM AML has no rows or has missing fields")
    y = table["label"].to_numpy()
    if not np.isin(y, (0, 1)).all():
        raise ValueError("IBM AML laundering flags must be 0 or 1")
    for column in ("received", "paid"):
        values = table[column].to_numpy()
        if not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError("IBM AML amounts must be finite and nonnegative")
    if sha256(path) != checksum:
        raise ValueError("IBM AML input changed while reading")
    manifest = {
        "dataset": "ibm-aml", "source": SOURCE, "synthetic": True,
        "unit": "simulated transaction", "positive": "simulator flagged laundering",
        "negative": "simulator did not flag laundering", "rows": len(table),
        "positives": int(y.sum()), "sha256": checksum, "version": digest({"csv": checksum}),
        "minimum_timestamp": str(table["timestamp"].to_numpy().min()),
        "maximum_timestamp": str(table["timestamp"].to_numpy().max()),
    }
    return table, manifest


def prior_count(entity: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Count rows for this entity at strictly earlier timestamps."""
    if len(entity) != len(times):
        raise ValueError("Entity and timestamp lengths differ")
    if not len(times):
        return np.empty(0, dtype=np.int64)
    order = np.lexsort((times, entity))
    sorted_entity, sorted_time = entity[order], times[order]
    positions = np.arange(len(order))
    group_start = np.maximum.accumulate(np.where(np.r_[True, sorted_entity[1:] != sorted_entity[:-1]],
                                                 positions, 0))
    new_time = np.r_[True, (sorted_time[1:] != sorted_time[:-1]) |
                     (sorted_entity[1:] != sorted_entity[:-1])]
    time_start = np.maximum.accumulate(np.where(new_time, positions, 0))
    result = np.empty(len(order), dtype=np.int64)
    result[order] = time_start - group_start
    return result


def account_keys(table: pa.Table, direction: str) -> pa.Array:
    import pyarrow.compute as pc

    return pc.binary_join_element_wise(
        table[f"{direction}_bank"], table[f"{direction}_account"], chr(31)
    ).combine_chunks()


def account_endpoints(table: pa.Table) -> tuple[np.ndarray, int]:
    encoded = pa.concat_arrays([account_keys(table, role) for role in ("from", "to")]).dictionary_encode()
    return encoded.indices.to_numpy().reshape(2, -1), len(encoded.dictionary)


def arrays(table: pa.Table) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return observable numeric features and raw label/order arrays."""
    times = table["timestamp"].to_numpy().astype("int64")
    columns = [np.log1p(table[name].to_numpy()) for name in ("received", "paid")]
    for direction in ("from", "to"):
        packed = account_keys(table, direction).dictionary_encode().indices.to_numpy()
        columns.append(np.log1p(prior_count(packed, times)))
    columns.append((times % 86_400) / 86_400)
    return np.column_stack(columns).astype(np.float32), table["label"].to_numpy(), times
