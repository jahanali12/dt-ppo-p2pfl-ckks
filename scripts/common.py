"""Shared helpers for the run_*.py scripts: build a ClientData dict from a
raw-partition directory, used by every experiment-matrix script."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from typing import Dict

import numpy as np

from dtppofl.config import ExperimentConfig
from dtppofl.data import build_client_dataset, chronological_split
from dtppofl.fl_experiment import ClientData
from dtppofl.forecaster import fit_normalization, make_windows


def build_clients(
    data_dir: str, cfg: ExperimentConfig, window_start: str | None = None, window_end: str | None = None,
    max_clients: int | None = None,
) -> Dict[str, ClientData]:
    # Fix (2026-12-14): the analysis window used to be hardcoded here to the
    # real LCL partition files' 2012-01-01/2014-01-31 span, so any dataset
    # that doesn't cover that ~2-year window (e.g. the short-lived synthetic
    # CI fixture, which only spans n_days from 2012-01-01) had its coverage
    # ratio computed against a window far longer than the data itself,
    # dropping every household and crashing PPO init on a zero-dim
    # observation space. The window now comes from cfg.fl (overridable per
    # config file, e.g. configs/quick_test.yaml), with the real-data range
    # as the default so main/ablation/scalability/robustness runs against
    # the real dataset are unaffected.
    if window_start is None:
        window_start = cfg.fl.window_start
    if window_end is None:
        window_end = cfg.fl.window_end
    import pickle, hashlib
    cache_key = hashlib.md5(
        f"{data_dir}|{window_start}|{window_end}|{cfg.fl.coverage_threshold}|{cfg.forecaster.lookback}|{cfg.forecaster.horizon}".encode()
    ).hexdigest()[:12]
    cache_path = Path("results") / f"clients_cache_{cache_key}.pkl"
    if cache_path.is_file():
        with open(cache_path, "rb") as f:
            cached = pickle.load(f)
        client_ids = list(cached.keys())
        if max_clients is not None:
            client_ids = client_ids[:max_clients]
            cached = {cid: cached[cid] for cid in client_ids}
        print(f"[data] loaded {len(cached)} clients from cache {cache_path}")
        return cached
    per_household, stats, het = build_client_dataset(
        data_dir, window_start, window_end, coverage_threshold=cfg.fl.coverage_threshold
    )
    print(
        f"[data] {stats.raw_files_used} files, {stats.raw_rows} raw rows, "
        f"{stats.households_meeting_coverage}/{stats.households_candidate} households kept "
        f"({stats.final_std} std / {stats.final_tou} ToU), {stats.final_rows} clean rows"
    )

    client_ids = list(per_household.keys())
    if max_clients is not None:
        client_ids = client_ids[:max_clients]

    lookback = cfg.forecaster.lookback
    horizon = cfg.forecaster.horizon
    clients: Dict[str, ClientData] = {}
    for cid in client_ids:
        g = per_household[cid]
        splits = chronological_split(g)
        mu = float(g["consumption_kwh"].mean())
        sigma = float(g["consumption_kwh"].std())
        js = float(het["js_divergence_per_household"].get(cid, 0.0))

        norm = fit_normalization(splits["train"]["consumption_kwh"].to_numpy())

        def _windows(split_df):
            series = norm.transform(split_df["consumption_kwh"].to_numpy())
            return make_windows(series, lookback, horizon)

        train_X, train_y = _windows(splits["train"])
        val_X, val_y = _windows(splits["val"])
        test_X, test_y = _windows(splits["test"])

        if len(train_X) == 0:
            continue  # not enough history for even one window; skip this client

        clients[cid] = ClientData(
            client_id=cid, train_X=train_X, train_y=train_y, val_X=val_X, val_y=val_y,
            test_X=test_X, test_y=test_y, mu=mu, sigma=sigma, js_div=js,
        )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "wb") as f:
        pickle.dump(clients, f)
    return clients
