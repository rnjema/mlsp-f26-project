# Results registry

`results.csv` is the append-only aggregate used by report figures. Each invocation first writes an immutable directory under `reports/runs/<run_id>/` containing the resolved configuration, metadata, per-frame metrics, byte accounting, and artifact hashes. A separate aggregation step adds successful runs to the CSV so concurrent experiments never write it directly.

The registry distinguishes theoretical index rate from serialized and transmitted rates. Only `total_transmitted_bytes` is used for headline bpp/kbps figures. Lost packets remain part of the transmitted byte count.

Test-set runs must use a frozen validation-selected configuration. Failed and incomplete runs stay in their run directories and are not silently removed.
