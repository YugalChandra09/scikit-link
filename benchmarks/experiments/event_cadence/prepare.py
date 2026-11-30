"""Normalize the pinned public archives once, outside all timed phases."""

import argparse
import hashlib
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

FILES = {
    "retail": (
        "online-retail-cadence.zip",
        "f5385cbb54bbebf7196389109c6b0621faab0c304e3702548165e71c84aede8b",
    ),
    "messages": (
        "college-msg-cadence.gz",
        "50ae2d98ed3bad9ddb18dbd495a89e5e10cfb8f7e86932827db29fc41b41f9fa",
    ),
}


def main() -> None:
    """Use one event per known entity and distinct event instant."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    args = p.parse_args()
    for case, (name, expected) in FILES.items():
        path = args.cache / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected {name} archive")
        if case == "retail":
            with (
                ZipFile(path) as archive,
                archive.open("Online Retail.xlsx") as workbook,
            ):
                frame = pd.read_excel(
                    workbook,
                    usecols=[
                        "InvoiceNo",
                        "Quantity",
                        "UnitPrice",
                        "CustomerID",
                        "InvoiceDate",
                    ],
                    engine="openpyxl",
                )
            keep = (
                frame.CustomerID.notna()
                & (frame.Quantity > 0)
                & (frame.UnitPrice > 0)
                & ~frame.InvoiceNo.astype(str).str.startswith("C")
            )
            events = frame.loc[keep, ["CustomerID", "InvoiceDate"]].set_axis(
                ["owner", "time"], axis=1
            )
        else:
            frame = pd.read_csv(
                path, sep=r"\s+", header=None, names=["owner", "recipient", "timestamp"]
            )
            events = frame[["owner"]].assign(
                time=pd.to_datetime(frame.timestamp, unit="s", utc=True).dt.tz_localize(
                    None
                )
            )
        events = (
            events.astype({"owner": "int64", "time": "datetime64[ns]"})
            .dropna()
            .drop_duplicates()
            .sort_values(["time", "owner"], ignore_index=True)
        )
        events.to_parquet(args.cache / f"cadence-{case}.parquet", index=False)


if __name__ == "__main__":
    main()
