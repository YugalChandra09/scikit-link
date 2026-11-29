"""The benchmark harness (benchmarks/) end to end, without network.

Only scikit-learn learners run, so the tests need neither LightGBM, Optuna nor
Featuretools. They check the written file against the results format, that a
rerun replaces only its own entry, that incomparable runs are refused, the
temporal and official protocols, and the loaders of the real datasets on tiny
files written in their published layouts.
"""

import copy
import dataclasses
import json
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("pandas")

import pandas as pd

from benchmarks import run
from benchmarks.datasets import LoadOptions, get_task
from benchmarks.schema import (
    read_results,
    results_path,
    validate,
    write_results,
)

METHODS = [
    "entity_only_hgb",
    "manual_hgb",
    "sklink_featurizer_hgb",
    "sklink_forest",
    "sklink_gb",
    "sklink_tree",
]
REPORTED = {
    "method": "kaggle_private_lb",
    "label": "Reported score",
    "family": "literature",
    "source": "reported",
    "reference": "A paper, table 2",
    "params": {},
    "score_mean": 0.9,
    "score_std": None,
    "scores": [],
    "fit_seconds": None,
    "predict_seconds": None,
    "peak_memory_mb": None,
    "n_features": None,
    "tuning": None,
}


def cli(out, *extra):
    return [
        "synthetic",
        "--seeds",
        "1",
        "--n-splits",
        "2",
        "--n-trials",
        "2",
        "--n-jobs",
        "1",
        "--dataset-option",
        "n_entities=300",
        "--set",
        "sklink_forest.n_estimators=5",
        "--set",
        "sklink_gb.n_estimators=5",
        "--set",
        "*_hgb.learner.n_estimators=20",
        "--out",
        str(out),
        *extra,
    ]


def test_benchmark_run_writes_valid_results_and_reruns_merge(tmp_path):
    assert run.main(cli(tmp_path, "--methods", *METHODS)) == 0
    path = results_path(tmp_path, "synthetic", "classification")
    document = read_results(path)

    assert document["format_version"] == 1
    assert document["metric"] == {"name": "roc_auc", "higher_is_better": True}
    assert document["protocol"]["split"] == "kfold"
    assert (document["protocol"]["n_splits"], document["protocol"]["seeds"]) == (2, 1)
    assert document["dataset"]["n_entities"] == 300
    assert {t["name"] for t in document["dataset"]["tables"]} >= {"customers", "orders"}
    entries = {r["method"]: r for r in document["results"]}
    assert list(entries) == METHODS
    for entry in entries.values():
        assert entry["source"] == "run"
        assert len(entry["scores"]) == 2
        assert entry["fit_seconds"] > 0
        assert entry["n_features"] > 0
    assert entries["manual_hgb"]["family"] == "flatten+gbdt"
    # Rule 3: every method, the relational models included, gets the same search.
    for entry in entries.values():
        assert entry["tuning"] == entries["manual_hgb"]["tuning"]
        assert entry["tuning"]["n_trials"] == 2
        assert len(entry["params"]["tuned"]) == 2
    # The relational features carry the signal the entity table lacks.
    for method in ("manual_hgb", "sklink_featurizer_hgb", "sklink_forest"):
        assert (
            entries[method]["score_mean"]
            > entries["entity_only_hgb"]["score_mean"] + 0.05
        )

    # A reported result from the literature, added by hand, survives reruns.
    document["results"].append(REPORTED)
    write_results(path, document)
    assert (
        run.main(
            cli(
                tmp_path, "--methods", "sklink_tree", "--set", "sklink_tree.max_depth=3"
            )
        )
        == 0
    )
    rerun = read_results(path)
    assert [r["method"] for r in rerun["results"]] == [*METHODS, REPORTED["method"]]
    rerun_entries = {r["method"]: r for r in rerun["results"]}
    # A parameter set on the command line is fixed: out of the search.
    tree = rerun_entries["sklink_tree"]["params"]
    assert tree["fixed_params"] == {"max_depth": 3}
    assert all(tuned["max_depth"] == 3 for tuned in tree["tuned"])
    expected = {**entries, REPORTED["method"]: REPORTED}
    for method, entry in expected.items():
        if method != "sklink_tree":
            assert rerun_entries[method] == entry

    # Every method was scored on the same folds.
    digests = {r["params"]["splits_digest"] for r in rerun["results"][:-1]}
    assert len(digests) == 1

    # Results under another protocol, other folds (other data) or another tuning
    # budget are refused, and the file is left alone.
    before = path.read_text(encoding="utf-8")
    for change in (
        ["--seeds", "2"],
        ["--dataset-option", "n_entities=200"],
        ["--n-trials", "3"],
    ):
        assert run.main([*cli(tmp_path, "--methods", "manual_hgb"), *change]) == 1
        assert path.read_text(encoding="utf-8") == before
    assert run.main(["--validate", "--out", str(tmp_path)]) == 0


def test_temporal_protocol_keeps_training_labels_before_the_test_period(tmp_path):
    spec = get_task("synthetic", "temporal")
    data = spec.load(LoadOptions(tmp_path, extra={"n_entities": 60}))
    cutoffs = data.X["cutoff"].to_numpy(dtype="datetime64[ns]")
    keys = data.X["customer_id"].to_numpy()
    config = run.RunConfig(seeds=1, n_splits=2)
    horizon = np.timedelta64(120, "D")
    plain = run.make_splits(spec, data, config)
    splits = run.make_splits(
        dataclasses.replace(spec, label_horizon="120D"), data, config
    )
    assert len(splits) == len(plain) == 2
    for split, without in zip(splits, plain, strict=True):
        assert np.array_equal(split.test, without.test)
        assert set(split.fit) < set(without.fit)
        assert cutoffs[split.fit].max() + horizon <= cutoffs[split.test].min()
        assert set(split.inner_train) | set(split.inner_valid) <= set(split.fit)
        if np.unique(cutoffs[split.fit]).size == 1:
            # One cutoff only: a holdout of whole customers.
            assert not set(keys[split.inner_train]) & set(keys[split.inner_valid])
        else:
            last = cutoffs[split.inner_train].max()
            assert last + horizon <= cutoffs[split.inner_valid].min()

    assert (
        run.main(
            [
                *cli(tmp_path, "--methods", "manual_hgb", "sklink_tree"),
                "--task",
                "temporal",
                "--n-trials",
                "0",
                "--dataset-option",
                "n_entities=80",
            ]
        )
        == 0
    )
    document = read_results(results_path(tmp_path, "synthetic", "temporal"))
    assert document["protocol"]["split"] == "temporal"
    assert any(n.startswith("Temporal protocol") for n in document["protocol"]["notes"])
    assert all(len(r["scores"]) == 2 for r in document["results"])


def test_results_format_rejects_invalid_documents(tmp_path):
    document = {
        "format_version": 1,
        "dataset": {
            "name": "d",
            "display_name": "D",
            "task": "t",
            "source": "s",
            "url": "u",
            "license": "l",
            "n_entities": 1,
            "n_samples": 1,
            "tables": [{"name": "a", "rows": 1, "columns": 1}],
        },
        "metric": {"name": "rmse", "higher_is_better": False},
        "protocol": {"split": "kfold", "n_splits": 5, "seeds": 5, "notes": []},
        "environment": dict.fromkeys(
            ("sklink_version", "python", "platform", "cpu", "date"), "x"
        ),
        "results": [copy.deepcopy(REPORTED)],
    }
    validate(document)

    bad = copy.deepcopy(document)
    bad["results"][0].update(family="tabular", reference=None)
    bad["metric"]["higher_is_better"] = True
    with pytest.raises(ValueError, match="family") as info:
        validate(bad)
    assert "needs a reference" in str(info.value)
    assert "higher_is_better" in str(info.value)

    nan = copy.deepcopy(document)
    nan["results"][0]["score_mean"] = float("nan")
    with pytest.raises(ValueError, match="score_mean"):
        write_results(tmp_path / "x.json", nan)
    assert not (tmp_path / "x.json").exists()
    written = write_results(tmp_path / "ok.json", document)
    assert json.loads(written.read_text(encoding="utf-8")) == document


# ------------------------------------------------------------ real loaders
def _write_pkdd99(folder, *, original, n_accounts=200, seed=0):
    """Tiny PKDD'99 files: the original ``.asc`` or a CTU-style CSV export."""
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True)

    def dates(values):
        values = pd.to_datetime(np.asarray(values, dtype="datetime64[D]"))
        return values.strftime("%y%m%d").astype(int) if original else values.astype(str)

    ids = np.arange(1, n_accounts + 1)
    opened = np.datetime64("1993-01-01") + rng.integers(0, 300, n_accounts)
    granted = opened + rng.integers(200, 900, n_accounts)
    bad = rng.random(n_accounts) < 0.3
    district = pd.DataFrame(
        {"A1": [1, 2, 3], "A2": ["Praha", "Brno", "Kladno"], "A3": ["a", "b", "c"]}
        | {f"A{i}": rng.integers(1, 100, 3) for i in range(4, 17)}
    ).assign(A12=["1.5", "?", "2.5"])
    born = pd.Timestamp("1950-01-01") + pd.to_timedelta(
        rng.integers(0, 9000, n_accounts), "D"
    )
    women = rng.random(n_accounts) < 0.5
    client = pd.DataFrame(
        {"client_id": ids, "district_id": rng.integers(1, 4, n_accounts)}
    )
    if original:
        month = born.month + np.where(women, 50, 0)
        client["birth_number"] = [
            f"{b.year % 100:02d}{m:02d}{b.day:02d}"
            for b, m in zip(born, month, strict=True)
        ]
    else:
        district = district.rename(columns={"A1": "district_id"})
        client["gender"] = np.where(women, "F", "M")
        client["birth_date"] = born.strftime("%Y-%m-%d")
    n_trans = 25 * n_accounts
    owner = np.repeat(ids, 25)
    when = np.repeat(opened, 25) + rng.integers(0, 1500, n_trans)
    early = np.repeat(bad, 25) & (when < np.repeat(granted, 25))
    issued = dates(opened[::3] + rng.integers(0, 1200, len(ids[::3])))
    tables = {
        "account": pd.DataFrame(
            {
                "account_id": ids,
                "district_id": rng.integers(1, 4, n_accounts),
                "frequency": rng.choice(["POPLATEK MESICNE", "TYDNE"], n_accounts),
                "date": dates(opened),
            }
        ),
        "card": pd.DataFrame(
            {
                "card_id": ids[::3],
                "disp_id": ids[::3],
                "type": "classic",
                "issued": [f"{d} 00:00:00" for d in issued],
            }
        ),
        "client": client,
        "disp": pd.DataFrame(
            {"disp_id": ids, "client_id": ids, "account_id": ids, "type": "OWNER"}
        ),
        "district": district,
        "loan": pd.DataFrame(
            {
                "loan_id": 5000 + ids,
                "account_id": ids,
                "date": dates(granted),
                "amount": rng.integers(5000, 500000, n_accounts),
                "duration": rng.choice([12, 24, 36], n_accounts),
                "payments": rng.uniform(300, 9000, n_accounts).round(1),
                "status": np.where(bad, "D", "A"),
            }
        ),
        "order": pd.DataFrame(
            {
                "order_id": ids,
                "account_id": ids,
                "bank_to": "AB",
                "account_to": rng.integers(10**6, 10**7, n_accounts),
                "amount": rng.uniform(100, 5000, n_accounts).round(1),
                "k_symbol": rng.choice(["SIPO", "UVER", " "], n_accounts),
            }
        ),
        "trans": pd.DataFrame(
            {
                "trans_id": np.arange(1, n_trans + 1),
                "account_id": owner,
                "date": dates(when),
                "type": rng.choice(["PRIJEM", "VYDAJ"], n_trans),
                "operation": rng.choice(["VKLAD", "VYBER", ""], n_trans),
                "amount": rng.uniform(100, 9000, n_trans) * np.where(early, 0.5, 1),
                "balance": rng.uniform(-500, 60000, n_trans).round(1),
                "k_symbol": rng.choice(["SLUZBY", "UROK", " "], n_trans),
                "bank": "",
                "account": "",
            }
        ),
    }
    for name, frame in tables.items():
        if original:
            frame.to_csv(folder / f"{name}.asc", sep=";", index=False)
        else:
            frame.to_csv(folder / f"{name}.csv", index=False)


def _write_home_credit(folder, *, n_applicants=120, seed=0):
    """Tiny Home Credit CSV files with the columns the recipes read."""
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True)
    ids = np.arange(100001, 100001 + n_applicants)
    target = (rng.random(n_applicants) < 0.3).astype(int)
    sentinel = 365243

    def days(n):
        return np.where(rng.random(n) < 0.2, sentinel, -rng.integers(0, 3000, n))

    owner, prev_owner = np.repeat(ids, 4), np.repeat(np.repeat(ids, 4), 2)
    n = len(owner)
    bureau, prev = (
        np.arange(5 * 10**6, 5 * 10**6 + n),
        np.arange(2 * 10**6, 2 * 10**6 + n),
    )
    status = {"NAME_CONTRACT_STATUS": rng.choice(["Active", "Completed"], 2 * n)}
    files = {
        "application_train": {
            "SK_ID_CURR": ids,
            "TARGET": target,
            "CODE_GENDER": rng.choice(["M", "F"], n_applicants),
            "AMT_INCOME_TOTAL": rng.uniform(2e4, 3e5, n_applicants),
            "AMT_CREDIT": rng.uniform(5e4, 1e6, n_applicants),
            "AMT_ANNUITY": rng.uniform(5e3, 5e4, n_applicants),
            "CNT_FAM_MEMBERS": rng.integers(1, 5, n_applicants).astype(float),
            "DAYS_BIRTH": -rng.integers(7000, 25000, n_applicants),
            "DAYS_EMPLOYED": days(n_applicants),
        },
        "bureau": {
            "SK_ID_CURR": owner,
            "SK_ID_BUREAU": bureau,
            "CREDIT_ACTIVE": rng.choice(["Active", "Closed"], n),
            "DAYS_CREDIT": -rng.integers(0, 3000, n),
            "AMT_CREDIT_SUM": rng.uniform(0, 1e6, n) * (1 + np.repeat(target, 4)),
        },
        "bureau_balance": {
            "SK_ID_BUREAU": np.repeat(bureau, 3),
            "MONTHS_BALANCE": np.tile([-2, -1, 0], n),
            "STATUS": rng.choice(["0", "1", "C", "X"], 3 * n),
        },
        "previous_application": {
            "SK_ID_PREV": prev,
            "SK_ID_CURR": owner,
            "NAME_CONTRACT_STATUS": rng.choice(["Approved", "Refused"], n),
            "AMT_APPLICATION": rng.uniform(0, 5e5, n),
            "AMT_CREDIT": rng.uniform(1e3, 5e5, n),
        }
        | {
            f"DAYS_{c}": days(n)
            for c in (
                "FIRST_DRAWING",
                "FIRST_DUE",
                "LAST_DUE_1ST_VERSION",
                "LAST_DUE",
                "TERMINATION",
            )
        },
        "POS_CASH_balance": {
            "SK_ID_PREV": np.repeat(prev, 2),
            "SK_ID_CURR": prev_owner,
            "MONTHS_BALANCE": np.tile([-2, -1], n),
            "SK_DPD": rng.integers(0, 5, 2 * n),
        }
        | status,
        "installments_payments": {
            "SK_ID_PREV": np.repeat(prev, 2),
            "SK_ID_CURR": prev_owner,
            "DAYS_INSTALMENT": -rng.integers(0, 2000, 2 * n).astype(float),
            "DAYS_ENTRY_PAYMENT": -rng.integers(0, 2000, 2 * n).astype(float),
            "AMT_INSTALMENT": rng.uniform(1e3, 1e4, 2 * n),
            "AMT_PAYMENT": rng.uniform(0, 1e4, 2 * n),
        },
        "credit_card_balance": {
            "SK_ID_PREV": np.repeat(prev, 2),
            "SK_ID_CURR": prev_owner,
            "AMT_BALANCE": rng.uniform(0, 1e5, 2 * n),
        }
        | status,
    }
    for name, columns in files.items():
        pd.DataFrame(columns).to_csv(folder / f"{name}.csv", index=False)


LOADER_METHODS = ["entity_only_hgb", "manual_hgb", "sklink_featurizer_hgb"]
WRITERS = {
    "pkdd99": lambda root: _write_pkdd99(root / "pkdd99", original=True),
    "home_credit": lambda root: _write_home_credit(root / "home-credit-default-risk"),
    "elo": lambda root: _write_elo(root / "elo-merchant-category-recommendation"),
}


def _frames_equal(left, right):
    assert left.keys() == right.keys()
    for name in left:
        pd.testing.assert_frame_equal(left[name], right[name], check_dtype=False)


def test_dataset_loaders_read_the_published_file_layouts(tmp_path):
    # No data and no --download: a clean error, without network access.
    for dataset in WRITERS:
        assert run.main([dataset, "--cache", str(tmp_path / "empty")]) == 1

    # PKDD'99: the original .asc files and the CTU export decode to the same data.
    _write_pkdd99(tmp_path / "asc" / "pkdd99", original=True)
    _write_pkdd99(tmp_path / "ctu" / "pkdd99", original=False)
    spec = get_task("pkdd99")
    asc = spec.load(LoadOptions(tmp_path / "asc"))
    ctu = spec.load(LoadOptions(tmp_path / "ctu"))
    _frames_equal({"X": asc.X, **asc.tables}, {"X": ctu.X, **ctu.tables})
    assert np.array_equal(asc.y, ctu.y)
    assert asc.X["cutoff"].dtype.kind == "M"
    assert asc.tables["client"]["birth_date"].dtype.kind == "M"
    # The first read cached every table as Parquet; reading it back is the same.
    for name in ("account", "client", "trans"):
        (tmp_path / "asc" / "pkdd99" / f"{name}.asc").unlink()
    cached = spec.load(LoadOptions(tmp_path / "asc"))
    _frames_equal({"X": asc.X, **asc.tables}, {"X": cached.X, **cached.tables})

    # Elo: Y/N flags, repeated merchants, infinite averages, test cards' rows.
    WRITERS["elo"](tmp_path / "elo")
    elo = get_task("elo").load(LoadOptions(tmp_path / "elo"))
    assert len(elo.X) == 120
    assert elo.tables["merchants"]["merchant_id"].is_unique
    assert np.isfinite(elo.tables["merchants"]["avg_sales_lag3"].dropna()).all()
    for name in ("historical_transactions", "new_merchant_transactions"):
        rows = elo.tables[name]
        assert rows["card_id"].isin(elo.X["card_id"]).all()
        assert set(rows["authorized_flag"]) <= {0.0, 1.0}

    # Every loader feeds the same rows to the database and to its recipe.
    WRITERS["home_credit"](tmp_path / "hc")
    for data in (
        asc,
        elo,
        get_task("home_credit").load(LoadOptions(tmp_path / "hc")),
    ):
        database = data.get_database()
        for name, frame in data.tables.items():
            assert database.n_rows(name) == len(frame)
        rows = np.arange(len(data.X) // 2)
        features = data.manual(data).fit(data.X.iloc[rows], data.y[rows])
        flat = features.transform(data.X.iloc[::-1])
        assert len(flat) == len(data.X)
        assert flat.index.equals(data.X.index[::-1])


# Each case fits every model; the loading itself is checked by the test above.
@pytest.mark.slow
@pytest.mark.parametrize("dataset", sorted(WRITERS))
def test_dataset_runs_end_to_end_on_tiny_files(tmp_path, dataset):
    WRITERS[dataset](tmp_path / "cache")
    argv = [
        dataset,
        "--cache",
        str(tmp_path / "cache"),
        "--seeds",
        "1",
        "--n-splits",
        "2",
        "--n-trials",
        "0",
        "--n-jobs",
        "1",
        "--methods",
        *LOADER_METHODS,
        "--out",
        str(tmp_path),
    ]
    assert run.main(argv) == 0
    (path,) = tmp_path.glob(f"{dataset}__*.json")
    document = read_results(path)
    higher = document["metric"]["higher_is_better"]
    scores = {
        r["method"]: r["score_mean"] * (1 if higher else -1)
        for r in document["results"]
    }
    # The relational features carry the signal the entity table lacks.
    for method in ("manual_hgb", "sklink_featurizer_hgb"):
        assert scores[method] > scores["entity_only_hgb"] + 0.05


def test_relbench_task_runs_on_its_official_split(tmp_path, monkeypatch):
    # RelBench itself downloads from the network: fake it with the temporal shop
    # data, in RelBench's shape (tables, keys, and train/val/test label tables).
    from benchmarks.datasets import relbench_tasks

    shop = get_task("synthetic", "temporal").load(
        LoadOptions(tmp_path, extra={"n_entities": 60})
    )
    fkeys = {}
    for child, column, parent, _ in shop.relationships:
        fkeys.setdefault(child, {})[column] = parent
    db = SimpleNamespace(
        table_dict={
            name: SimpleNamespace(
                df=frame,
                pkey_col=shop.primary_keys[name],
                time_col=shop.time_columns.get(name),
                fkey_col_to_pkey_table=fkeys.get(name, {}),
            )
            for name, frame in shop.tables.items()
        }
    )
    labels = shop.X.assign(label=shop.y)
    days = sorted(labels["cutoff"].unique())
    parts = {
        "train": labels[labels["cutoff"] < days[4]],
        "val": labels[labels["cutoff"] == days[4]],
        "test": labels[labels["cutoff"] == days[5]],
    }
    task = SimpleNamespace(
        entity_col="customer_id",
        entity_table="customers",
        time_col="cutoff",
        target_col="label",
        get_table=lambda split, mask_input_cols=None: SimpleNamespace(df=parts[split]),
    )
    monkeypatch.setattr(relbench_tasks, "_open", lambda *args: (db, task))

    spec = get_task("rel-f1", "driver-dnf")
    data = spec.load(LoadOptions(tmp_path))
    (split,) = run.make_splits(spec, data, run.RunConfig(seeds=1))
    n_train, n_val = len(parts["train"]), len(parts["val"])
    assert np.array_equal(split.fit, np.arange(n_train))
    assert np.array_equal(split.inner_train, split.fit)
    assert np.array_equal(split.inner_valid, np.arange(n_train, n_train + n_val))
    assert np.array_equal(split.test, np.arange(n_train + n_val, len(data.X)))
    # train+val refits on every row before the test period, tuning stays on val.
    config = run.RunConfig(seeds=1, refit="train+val")
    (late,) = run.make_splits(spec, data, config)
    assert np.array_equal(late.fit, np.arange(n_train + n_val))
    assert np.array_equal(late.inner_valid, split.inner_valid)
    assert np.array_equal(late.test, split.test)

    argv = [
        "rel-f1",
        "--task",
        "driver-dnf",
        "--seeds",
        "2",
        "--n-trials",
        "0",
        "--n-jobs",
        "1",
        "--set",
        "*_hgb.learner.n_estimators=20",
        "--methods",
        "sklink_featurizer_hgb",
        "sklink_tree",
        "--out",
        str(tmp_path),
        "--predictions",
        str(tmp_path / "predictions"),
    ]
    assert run.main(argv) == 0
    document = read_results(results_path(tmp_path, "rel-f1", "driver-dnf"))
    assert document["protocol"]["split"] == "official"
    assert document["protocol"]["n_splits"] == 1
    assert document["dataset"]["n_samples"] == len(labels)
    assert all(len(r["scores"]) == 2 for r in document["results"])

    # One RelBench leaderboard prediction table per method and seed: the keys
    # of the official test table in its order, and a probability per row.
    test = parts["test"].reset_index(drop=True)
    for method in ("sklink_featurizer_hgb", "sklink_tree"):
        for seed in (0, 1):
            path = tmp_path / "predictions" / method / f"seed{seed}"
            table = pd.read_csv(path / "rel-f1__driver-dnf.csv", parse_dates=["cutoff"])
            assert list(table.columns) == ["customer_id", "cutoff", "label"]
            pd.testing.assert_frame_equal(
                table[["customer_id", "cutoff"]],
                test[["customer_id", "cutoff"]],
                check_dtype=False,
            )
            assert table["label"].between(0, 1).all()


def test_leaderboard_passes_run_options_and_resumes(tmp_path, monkeypatch):
    # RelBench's task list and checker are faked: only the driver is tested.
    from benchmarks import leaderboard

    tasks = [("rel-f1", "driver-dnf"), ("rel-f1", "driver-top3")]
    monkeypatch.setattr(leaderboard, "leaderboard_tasks", lambda family: tasks)
    calls = []

    def fake_run(argv):
        calls.append(argv)
        root = argv[argv.index("--predictions") + 1]
        task = argv[argv.index("--task") + 1]
        for seed in range(int(argv[argv.index("--seeds") + 1])):
            folder = leaderboard.predictions_dir(root, "sklink_tree", seed)
            folder.mkdir(parents=True, exist_ok=True)
            (folder / f"rel-f1__{task}.csv").write_text("x\n")
        return 0

    def fake_check(root, methods, seeds):
        return {
            f"{m}/seed{s}": {"validated": ["classification"]}
            for m in methods
            for s in range(seeds)
        }

    monkeypatch.setattr(leaderboard.run, "main", fake_run)
    monkeypatch.setattr(leaderboard, "check", fake_check)
    argv = [
        "classification",
        "--methods",
        "sklink_tree",
        "--n-trials",
        "30",
        "--n-jobs",
        "-1",
        "--seeds",
        "2",
        "--predictions",
        str(tmp_path),
    ]
    assert leaderboard.main(argv) == 0
    assert len(calls) == 2
    first = calls[0]
    assert first[:3] == ["rel-f1", "--task", "driver-dnf"]
    assert first[first.index("--seeds") + 1] == "2"
    assert first[first.index("--n-trials") + 1] == "30"
    assert first[first.index("--n-jobs") + 1] == "-1"
    assert first[first.index("--methods") :] == ["--methods", "sklink_tree"]

    # Every prediction file exists: the rerun only checks.
    calls.clear()
    assert leaderboard.main(argv) == 0
    assert calls == []
    assert leaderboard.main([*argv, "--tasks", "rel-f1/no-such-task"]) == 2


def _write_elo(folder, *, n_cards=120, seed=0):
    """Tiny Elo CSV files in the competition's layout and value formats."""
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True)
    cards = np.array([f"C_ID_{i:010x}" for i in range(n_cards + 20)])
    train, test = cards[:n_cards], cards[n_cards:]
    spend = rng.normal(0, 1, len(cards))
    merchants = np.array([f"M_ID_{i:010x}" for i in range(40)])
    months = pd.period_range("2016-01", "2017-12", freq="M").astype(str)
    common = {
        "first_active_month": rng.choice(months, n_cards),
        "feature_1": rng.integers(1, 6, n_cards),
        "feature_2": rng.integers(1, 4, n_cards),
        "feature_3": rng.integers(0, 2, n_cards),
    }
    pd.DataFrame({"card_id": train, **common, "target": 2 * spend[:n_cards]}).to_csv(
        folder / "train.csv", index=False
    )
    pd.DataFrame({"card_id": test, **{k: v[:20] for k, v in common.items()}}).to_csv(
        folder / "test.csv", index=False
    )
    for name, per, flags in (
        ("historical_transactions", 12, ["Y", "N"]),
        ("new_merchant_transactions", 3, ["Y"]),
    ):
        owner = np.repeat(np.arange(len(cards)), per)
        n = len(owner)
        merchant = rng.choice(merchants, n).astype(object)
        merchant[rng.random(n) < 0.05] = np.nan
        lag = -rng.integers(0, 12, n) if per == 12 else rng.integers(1, 3, n)
        pd.DataFrame(
            {
                "authorized_flag": rng.choice(flags, n),
                "card_id": cards[owner],
                "city_id": rng.integers(1, 20, n),
                "category_1": rng.choice(["Y", "N"], n),
                "installments": rng.integers(0, 4, n),
                "category_3": rng.choice(["A", "B", "C", None], n),
                "merchant_category_id": rng.integers(1, 30, n),
                "merchant_id": merchant,
                "month_lag": lag,
                "purchase_amount": spend[owner] + rng.normal(0, 0.5, n),
                "purchase_date": (
                    pd.Timestamp("2017-03-01") + pd.to_timedelta(30 * lag, "D")
                ).strftime("%Y-%m-%d %H:%M:%S"),
                "category_2": rng.choice([1.0, 2.0, 3.0, np.nan], n),
                "state_id": rng.integers(1, 10, n),
                "subsector_id": rng.integers(1, 15, n),
            }
        ).to_csv(folder / f"{name}.csv", index=False)
    pd.DataFrame(
        {
            # The real file repeats some merchant ids.
            "merchant_id": np.r_[merchants, merchants[:2]],
            "merchant_group_id": rng.integers(1, 5, 42),
            "numerical_1": rng.normal(0, 1, 42),
            "category_1": rng.choice(["Y", "N"], 42),
            "most_recent_sales_range": rng.choice(list("ABCDE"), 42),
            "avg_sales_lag3": np.r_[rng.normal(1, 0.1, 41), np.inf],
            "category_4": rng.choice(["Y", "N"], 42),
        }
    ).to_csv(folder / "merchants.csv", index=False)
