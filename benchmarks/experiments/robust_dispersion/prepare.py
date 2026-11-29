"""Prepare the two public UCI sources outside the repository before fitting."""

import argparse
import hashlib
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


def har(source: ZipFile, out: Path) -> None:
    """Keep the official split, and each overlapping window's private readings."""
    with ZipFile(BytesIO(source.read("UCI HAR Dataset.zip"))) as data:
        windows = []
        signals = []
        engineered = []
        for part in ("train", "test"):
            folder = f"UCI HAR Dataset/{part}/"
            labels = np.loadtxt(data.open(f"{folder}y_{part}.txt"), dtype=int)
            subjects = np.loadtxt(data.open(f"{folder}subject_{part}.txt"), dtype=int)
            engineered.append(np.loadtxt(data.open(f"{folder}X_{part}.txt")))
            features = {}
            for sensor in ("body_acc", "body_gyro", "total_acc"):
                for axis in "xyz":
                    name = f"{sensor}_{axis}"
                    matrix = np.loadtxt(
                        data.open(f"{folder}Inertial Signals/{name}_{part}.txt")
                    )
                    assert matrix.shape == (len(labels), 128)
                    features[name] = matrix.ravel()
            signals.append(pd.DataFrame(features))
            windows.append(
                pd.DataFrame({"y": labels, "block": subjects, "train": part == "train"})
            )
    pop = pd.concat(windows, ignore_index=True).rename_axis("id").reset_index()
    assert set(pop.loc[pop.train, "block"]).isdisjoint(pop.loc[~pop.train, "block"])
    events = pd.concat(signals, ignore_index=True).assign(
        owner=np.repeat(pop.id.to_numpy(), 128)
    )
    events.to_parquet(out / "har-events.parquet", index=False)
    pop.to_parquet(out / "har-pop.parquet", index=False)
    np.save(out / "har-reference.npy", np.vstack(engineered))


def power(source: ZipFile, out: Path) -> None:
    """Pair consecutive calendar days and purge unfinished training labels."""
    events = pd.read_csv(
        source.open("household_power_consumption.txt"), sep=";", na_values="?"
    )
    events["time"] = pd.to_datetime(
        events.pop("Date") + " " + events.pop("Time"), format="%d/%m/%Y %H:%M:%S"
    )
    events["owner"] = events.time.dt.floor("D")
    grouped = events.groupby("owner").Global_active_power
    daily = grouped.agg(["count", "size", "mean"])
    daily = daily[(daily["size"] == 1440) & (daily["count"] >= 1296)]
    cutoff = daily.index + pd.Timedelta(days=1)
    pop = pd.DataFrame(
        {
            "day": daily.index,
            "cutoff": cutoff,
            "y": daily["mean"].reindex(cutoff).to_numpy(),
            "reference": daily["mean"].to_numpy(),
            "block": cutoff.strftime("%Y-%m"),
        }
    ).dropna(subset=["y"])
    boundary = pd.Timestamp("2010-01-01")
    pop["train"] = pop.cutoff + pd.Timedelta(days=1) <= boundary
    pop = pop[pop.train | (pop.day >= boundary)].reset_index(drop=True)
    assert (pop.loc[pop.train, "cutoff"] + pd.Timedelta(days=1)).max() <= pop.loc[
        ~pop.train, "day"
    ].min()
    pop["id"] = np.arange(len(pop))
    events["owner"] = events.owner.map(pop.set_index("day").id)
    events = events.dropna(subset=["owner"]).astype({"owner": "int64"})
    assert (events.time < events.owner.map(pop.set_index("id").cutoff)).all()
    events.to_parquet(out / "power-events.parquet", index=False)
    pop.to_parquet(out / "power-pop.parquet", index=False)


def main() -> None:
    """Verify original archive hashes and materialize cached inputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    for name, sha, prepare in (
        (
            "har",
            "c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031",
            har,
        ),
        (
            "power",
            "9f84b46ade8a2d8e1286ec4b2b6c2987a45a755c59f263be3b3b3d10dfbda3ff",
            power,
        ),
    ):
        archive = args.archive_dir / f"uci-{name}.zip"
        if hashlib.sha256(archive.read_bytes()).hexdigest() != sha:
            raise ValueError(f"Unexpected {name} archive hash")
        with ZipFile(archive) as source:
            prepare(source, args.output)


if __name__ == "__main__":
    main()
