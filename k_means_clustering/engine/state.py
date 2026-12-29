"""Per-run result records and cache keys."""


def cache_key(dataset: str, x_col: str, y_col: str, strategy: str, standardize: bool, n_rows: int) -> tuple:
    """Key identifying a run so cached elbow results can be reused."""
    return (dataset, x_col, y_col, strategy, bool(standardize), int(n_rows))


def run_record(labels, centroids, wcss, sampled, rows_affected, config, seed) -> dict:
    """Build the stored per-run dict."""
    return {
        "labels": labels,
        "centroids": centroids,
        "wcss": wcss,
        "sampled": bool(sampled),
        "rows_affected": int(rows_affected),
        "config": dict(config),
        "seed": seed,
    }
