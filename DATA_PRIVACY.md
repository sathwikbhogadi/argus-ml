# Data privacy

Store authorized raw inputs, processed identifiers, prediction Parquet files, checkpoints, and case history in protected local storage. These paths are gitignored. Keep access minimal and avoid copying sensitive raw rows, review notes, or linked wallet identities into logs, issue trackers, screenshots, or release bundles. Use marked synthetic fixtures for public examples.

Reviewers should avoid personal information in notes. SQLite files include review metadata and replay outputs. Apply local retention and encryption policies before handling restricted records. Store secrets in environment variables or an approved secret store. Use aggregate reports with license clearance when sharing results.
