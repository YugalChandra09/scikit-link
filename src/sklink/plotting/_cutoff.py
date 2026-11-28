"""Draw which cutoff dates train and which test in each split of a temporal CV."""

import datetime as dt
import math
import numbers
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from sklink.plotting._display import Display, Figure
from sklink.plotting._svg import count, esc, tag, text_width
from sklink.utils._dates import to_nanoseconds

__all__ = ["CutoffSplitDisplay"]

_WIDTH = 880.0
_MARGIN = 20.0
_LABEL_W = 70.0
_RIGHT_W = 150.0
_ROW = 40.0
_TOP = 34.0
_MAX_MARKERS = 60

_SVG_CSS = (
    "{s} .split{{font-size:12.5px;font-weight:600;fill:var(--ink);"
    "font-family:var(--mono)}}"
    "{s} .grid{{stroke:var(--line)}}"
    "{s} .base{{stroke:var(--line);stroke-width:1}}"
    "{s} .run{{stroke:var(--pattern-soft);stroke-width:3;stroke-linecap:round}}"
    "{s} .tr{{fill:var(--pattern)}}"
    "{s} .ts{{fill:var(--paper);stroke:var(--ink);stroke-width:2}}"
    "{s} .lk{{fill:var(--sample)}}"
    "{s} .ts.lk{{fill:var(--sample)}}"
    "{s} .dr{{fill:var(--paper);stroke:var(--muted);stroke-width:1.25;"
    "stroke-dasharray:2 2}}"
    "{s} .nu{{fill:var(--line)}}"
    "{s} .hz{{stroke:var(--muted);stroke-opacity:.45;stroke-width:5;"
    "stroke-linecap:round}}"
    "{s} .gp{{stroke:var(--muted);stroke-width:2;stroke-dasharray:2 3}}"
    "{s} .sum{{font-size:12px;fill:var(--muted);font-family:var(--mono)}}"
    "{s} .sum .bad{{fill:var(--sample);font-weight:600}}"
)

_MEANING = {
    "train": "trains",
    "test": "is tested",
    "leak": "trains, but sees the test period",
    "leak-test": "trains and is tested",
    "dropped": "is left out",
    "unused": "is not used",
}
_CLASSES = {
    "train": "tr",
    "test": "ts",
    "leak": "lk",
    "leak-test": "ts lk",
    "dropped": "dr",
    "unused": "nu",
}


def _iso(values: np.ndarray) -> list[str]:
    """Write cutoffs as ISO text: dates alone when every one is at midnight."""
    if np.all(values.astype("datetime64[D]") == values):
        text = np.datetime_as_string(values, unit="D")
    elif np.all(values.astype("datetime64[s]") == values):
        text = np.datetime_as_string(values, unit="s")
    elif np.all(values.astype("datetime64[us]") == values):
        text = np.datetime_as_string(values, unit="us")
    else:
        text = np.datetime_as_string(values, unit="ns")
    return [str(v) for v in text]


def _parse(value: str) -> Any:
    """Read an ISO date or datetime; one with a timezone is read in UTC."""
    try:
        moment = dt.datetime.fromisoformat(value)
    except ValueError:  # a month or a year alone, which numpy reads
        moment = None
    if moment is not None and moment.tzinfo is not None:
        moment = moment.astimezone(dt.UTC).replace(tzinfo=None)
        return _in_range(np.datetime64(moment))
    # numpy keeps the nanoseconds that datetime drops.
    return _in_range(np.datetime64(value))


#: The years that nanosecond times hold, with a margin at both ends.
_FIRST, _LAST = np.datetime64("1678-01-01"), np.datetime64("2262-01-01")


def _in_range(value: Any) -> Any:
    """Return a time in nanoseconds; one numpy cannot hold so is an error."""
    if np.any(value < _FIRST) or np.any(value >= _LAST):
        raise ValueError(
            "Cutoffs must fall between 1678 and 2261, the years that "
            "nanosecond times can hold."
        )
    return value.astype("datetime64[ns]")


_DURATIONS = (str, dt.timedelta, np.timedelta64)
#: The longest duration that nanosecond times hold.
_MAX_NS = 2**63 - 1


def _nanoseconds_of(name: str, value: Any) -> int:
    """Whole nanoseconds of a duration in seconds or as text; 0 for None."""
    from sklink.model_selection._split import _check_duration

    if value is None:
        return 0
    if isinstance(value, _DURATIONS):
        # An integer, not a float ratio, which rounds past 2**53 ns.
        try:
            given = to_nanoseconds(_check_duration(name, value))
            ns = int(given.astype(np.int64))
        except OverflowError:  # past what nanoseconds hold
            ns = _MAX_NS + 1  # refused below
    elif isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(
            f"{name} must be a number of seconds, a duration or None, got "
            f"{type(value).__name__}."
        )
    elif not math.isfinite(seconds := float(value)) or seconds < 0:
        raise ValueError(f"{name} must be >= 0, got {value!r}.")
    elif seconds * 1e9 > _MAX_NS:
        ns = _MAX_NS + 1  # refused below
    else:
        ns = round(seconds * 1e9)
    if ns > _MAX_NS:
        raise ValueError(f"{name} must be under 292 years, got {value!r}.")
    return ns


def _duration_of(splitter: Any, name: str) -> Any:
    """Return a duration parameter of a splitter; ``None`` if absent or not one.

    ``TimeSeriesSplit`` has a ``gap`` too, but it counts samples: it is not
    a duration, and the samples it leaves out show as unused cutoffs.
    """
    value = getattr(splitter, name, None)
    return value if isinstance(value, _DURATIONS) else None


def _exact(ns: int) -> float | str | None:
    """Write a duration for JSON: seconds when exact, else nanoseconds as text."""
    if not ns:
        return None
    seconds = ns / 1e9
    return seconds if round(seconds * 1e9) == ns else f"{ns}ns"


#: Steps of the date ticks, finest first: (unit, amount, label format).
#: Steps in microseconds; "ms" and "us" label the fraction of a second.
_SECOND = 1_000_000
_STEPS: tuple[tuple[str, int, str], ...] = (
    *(("us", n, "us") for n in (1, 2, 5, 10, 20, 50, 100, 200, 500)),
    *(("us", 1000 * n, "ms") for n in (1, 2, 5, 10, 20, 50, 100, 200, 500)),
    *(("us", _SECOND * n, "%H:%M:%S") for n in (1, 2, 5, 10, 15, 30)),
    *(("us", 60 * _SECOND * n, "%H:%M") for n in (1, 2, 5, 10, 15, 30)),
    *(("us", 3600 * _SECOND * n, "%b %d %H:%M") for n in (1, 2, 3, 6, 12)),
    *(("us", 86_400 * _SECOND * n, "%b %d") for n in (1, 2, 7, 14)),
    *(("M", n, "%b %Y") for n in (1, 2, 3, 6)),
    *(("Y", n, "%Y") for n in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000)),
)
_MAX_TICKS = 8
_LEGEND_LINE = 18


def _date_ticks(
    start: dt.datetime, end: dt.datetime, width: float
) -> list[tuple[dt.datetime, str]]:
    """Round dates between two datetimes, labeled for their scale.

    At most eight, and few enough that their labels fit side by side in
    ``width`` pixels.
    """
    for unit, n, form in _STEPS:
        moments = _moments(start, end, unit, n)
        if moments is None or len(moments) > _MAX_TICKS:
            continue
        labels = [_label(m, form) for m in moments]
        widest = max((text_width(t, 11) for t in labels), default=0.0)
        if len(labels) * (widest + 12) <= width:
            return list(zip(moments, labels, strict=True))
    return []


def _label(moment: dt.datetime, form: str) -> str:
    """Write a tick; under a second, as the seconds with their fraction."""
    if form in ("ms", "us"):
        text = moment.strftime("%H:%M:%S")
        if moment.microsecond:
            text += "." + f"{moment.microsecond:06d}".rstrip("0")
        return text
    return moment.strftime(form)


def _moments(
    start: dt.datetime, end: dt.datetime, unit: str, n: int
) -> list[dt.datetime] | None:
    """Multiples of a step between two datetimes; ``None`` if too many."""
    out: list[dt.datetime] = []
    if unit == "us":
        epoch = dt.datetime(1970, 1, 1)
        low = (start - epoch) // dt.timedelta(microseconds=1)
        high = (end - epoch) // dt.timedelta(microseconds=1)
        if (high - low) / n > _MAX_TICKS:
            return None
        step = -(-low // n) * n
        while step <= high:
            out.append(epoch + dt.timedelta(microseconds=step))
            step += n
        return out
    months = n if unit == "M" else 12 * n
    index = start.year * 12 + start.month - 1
    if dt.datetime(start.year, start.month, 1) < start:
        index += 1
    index = -(-index // months) * months
    last = end.year * 12 + end.month - 1
    if (last - index) / months > _MAX_TICKS:
        return None
    while index <= last:
        out.append(dt.datetime(index // 12, index % 12 + 1, 1))
        index += months
    return out


class _Axis:
    """Positions of moments on the time axis of the figure."""

    def __init__(
        self, start: np.datetime64, end: np.datetime64, left: float, right: float
    ) -> None:
        self.start = start
        self.span = float((end - start) / np.timedelta64(1, "us")) or 1.0
        self.left, self.right = left, right
        self.width = right - left
        self._pad = 10.0
        self._end = end

    def x(self, moment: np.datetime64) -> float:
        share = float((moment - self.start) / np.timedelta64(1, "us")) / self.span
        return round(self.left + self._pad + share * (self.width - 2 * self._pad), 1)

    def grid(self, top: float, height: float) -> str:
        """Draw the date ticks and their vertical lines."""
        # Whole microseconds inside the span: datetime holds no finer time.
        us = np.timedelta64(1, "us")
        low = self.start.astype("datetime64[us]")
        low = low if low >= self.start else low + us
        high = self._end.astype("datetime64[us]")
        high = high if high <= self._end else high - us
        if self.start == self._end:
            moment = self.start.astype("datetime64[us]").astype(dt.datetime)
            form = "%b %d %Y" if moment.time() == dt.time() else "%b %d %Y %H:%M:%S"
            found = [(moment, moment.strftime(form))]
        elif low > high:
            found = []  # under a microsecond, between two ticks
        else:
            found = _date_ticks(
                low.astype(dt.datetime), high.astype(dt.datetime), self.width
            )
        parts = []
        for moment, text in found:
            single = self.start == self._end
            x = self.x(self.start if single else np.datetime64(moment, "us"))
            parts.append(
                tag(
                    "line",
                    {
                        "class_": "grid",
                        "x1": x,
                        "x2": x,
                        "y1": top - 10,
                        "y2": top + height,
                    },
                )
            )
            parts.append(
                tag(
                    "text",
                    {"class_": "lbl", "x": x, "y": top - 16, "text_anchor": "middle"},
                    esc(text),
                )
            )
        return tag("g", {"class_": "axis"}, *parts)


class CutoffSplitDisplay(Display):
    """Which cutoffs train and which test in each split of a cross-validation.

    Each split is a row on one time axis: the training cutoffs as filled
    squares, the test cutoffs as open ones and, after the last training
    cutoff, how far its label looks ahead (the label horizon, then the gap).
    Cutoffs left out of a split because their label would reach the test
    period are dashed. A training cutoff at or after the first test cutoff,
    or whose label reaches it, trains on the future: it is drawn in coral and
    counted, which is what happens with :class:`~sklearn.model_selection.KFold`
    on temporal data.

    Parameters
    ----------
    cutoffs : list of str
        The distinct cutoffs, in increasing order, as ISO dates or datetimes.
    counts : list of int
        Number of rows of ``X`` at each cutoff.
    splits : list of dict
        One dictionary per split with ``"train"`` and ``"test"``: lists of
        ``[i, n]`` pairs, ``n`` rows at ``cutoffs[i]``.
    label_horizon, gap : float, str, timedelta or None, default=None
        How far the label of a sample looks after its cutoff, and the extra
        separation required before the test period: in seconds, or a
        duration as in :class:`~sklink.model_selection.TemporalCutoffSplit`.
    splitter : str or None, default=None
        How the splitter is written, for the subtitle.

    Raises
    ------
    ValueError
        If the cutoffs are not increasing, a split refers to a cutoff that
        does not exist or ``counts`` does not match ``cutoffs``.

    See Also
    --------
    sklink.model_selection.TemporalCutoffSplit : The splitter it is made for.

    Examples
    --------
    >>> import numpy as np
    >>> from sklink.model_selection import TemporalCutoffSplit
    >>> from sklink.plotting import CutoffSplitDisplay
    >>> X = np.empty((8, 1), dtype=object)
    >>> X[:, 0] = np.repeat(
    ...     np.array(["2024-01-01", "2024-02-01", "2024-03-01", "2024-04-01"],
    ...              dtype="datetime64[D]"), 2)
    >>> cv = TemporalCutoffSplit(time=0, n_splits=2, label_horizon="40D")
    >>> text = CutoffSplitDisplay.from_splitter(cv, X).to_text()
    >>> for line in text.splitlines()[1:]:
    ...     print(line)
      split 1: train 2024-01-01 (2 rows) · test 2024-03-01 (2 rows)
      split 2: train 2024-01-01 to 2024-02-01 (4 rows) · test 2024-04-01 (2 rows)
    """

    _kind = "cutoff_split"

    def __init__(
        self,
        cutoffs: Sequence[str],
        counts: Sequence[int],
        splits: Sequence[Mapping[str, Any]],
        *,
        label_horizon: float | None = None,
        gap: float | None = None,
        splitter: str | None = None,
    ) -> None:
        cutoffs = [str(c) for c in cutoffs]
        if not cutoffs:
            raise ValueError("cutoffs must not be empty.")
        times = np.array([_parse(c) for c in cutoffs], dtype="datetime64[ns]")
        if np.any(np.diff(times) <= np.timedelta64(0, "us")):
            raise ValueError("cutoffs must be distinct and in increasing order.")
        if len(counts) != len(cutoffs):
            raise ValueError(
                f"counts has {len(counts)} values and there are {len(cutoffs)} cutoffs."
            )
        m = len(cutoffs)
        checked = []
        for s in splits:
            entry = {}
            for side in ("train", "test"):
                pairs = sorted([int(i), int(n)] for i, n in s.get(side) or [])
                if any(not 0 <= i < m for i, _ in pairs):
                    raise ValueError(f"A split refers to a cutoff outside [0, {m}).")
                entry[side] = pairs
            checked.append(entry)
        self.cutoffs = cutoffs
        self.counts = [int(c) for c in counts]
        self.splits = checked
        self._horizon_ns = _nanoseconds_of("label_horizon", label_horizon)
        self._gap_ns = _nanoseconds_of("gap", gap)
        end = int(times[-1].astype(np.int64)) + self._horizon_ns + self._gap_ns
        if end > _MAX_NS:
            raise ValueError(
                "The last cutoff with the label horizon and gap must come before "
                "2262, the last year that nanosecond times hold."
            )
        #: In seconds, for reading; the figure counts whole nanoseconds.
        self.label_horizon = self._horizon_ns / 1e9 or None
        self.gap = self._gap_ns / 1e9 or None
        self.splitter = splitter
        self._times = times

    @classmethod
    def from_splitter(
        cls,
        splitter: Any,
        X: Any,
        y: Any = None,
        groups: Any = None,
        *,
        time: str | int | None = None,
        label_horizon: Any = None,
    ) -> "CutoffSplitDisplay":
        """Run a splitter on ``X`` and draw its splits on the cutoff axis.

        Parameters
        ----------
        splitter : cross-validation splitter
            A :class:`~sklink.model_selection.TemporalCutoffSplit`, or any
            scikit-learn splitter, such as
            :class:`~sklearn.model_selection.KFold`, to see what it does with
            temporal data.
        X : DataFrame or array-like of shape (n_samples, n_columns)
            Population table with the cutoff column.
        y, groups : array-like, default=None
            Passed to ``splitter.split``.
        time : str or int or None, default=None
            Cutoff column of ``X``. ``None`` uses ``splitter.time``.
        label_horizon : str, timedelta or None, default=None
            How far the label looks after the cutoff, as in
            :class:`~sklink.model_selection.TemporalCutoffSplit`. ``None``
            uses ``splitter.label_horizon`` when it has one.

        Returns
        -------
        display : CutoffSplitDisplay

        Raises
        ------
        ValueError
            If there is no cutoff column, or the splitter cannot split ``X``.
        """
        from sklink.model_selection._split import _check_duration, _read_cutoffs

        column = getattr(splitter, "time", None) if time is None else time
        if column is None:
            raise ValueError(
                f"{type(splitter).__name__} has no time column: pass time=, the "
                "cutoff column of X."
            )
        if label_horizon is None:
            label_horizon = _duration_of(splitter, "label_horizon")
        elif not isinstance(label_horizon, _DURATIONS):
            _check_duration("label_horizon", label_horizon)  # its own error
        values = _read_cutoffs(X, column)
        unique, inverse = np.unique(values, return_inverse=True)
        inverse = inverse.reshape(-1)
        m = unique.size
        splits = []
        for train, test in splitter.split(X, y, groups):
            entry = {}
            for side, rows in (("train", train), ("test", test)):
                per = np.bincount(inverse[np.asarray(rows, dtype=np.intp)], minlength=m)
                entry[side] = [[int(i), int(per[i])] for i in np.flatnonzero(per)]
            splits.append(entry)
        return cls(
            _iso(_in_range(unique)),
            np.bincount(inverse, minlength=m).tolist(),
            splits,
            label_horizon=label_horizon,
            gap=_duration_of(splitter, "gap"),
            splitter=_describe(splitter),
        )

    def _view(self) -> dict[str, Any]:
        return {
            "cutoffs": self.cutoffs,
            "counts": self.counts,
            "splits": self.splits,
            "label_horizon": _exact(self._horizon_ns),
            "gap": _exact(self._gap_ns),
            "splitter": self.splitter,
        }

    def _summary(self) -> str:
        return (
            f"{_plural(len(self.splits), 'split')} over "
            f"{_plural(len(self.cutoffs), 'cutoff')}"
        )

    # -- reading ----------------------------------------------------------------
    def _offset(self) -> np.timedelta64:
        return np.timedelta64(self._horizon_ns + self._gap_ns, "ns")

    def _states(self, split: Mapping[str, Any]) -> list[str]:
        """State of every cutoff in one split."""
        m = len(self.cutoffs)
        train = {i for i, _ in split["train"]}
        test = {i for i, _ in split["test"]}
        states = ["unused"] * m
        first_test = min(test) if test else None
        limit = None if first_test is None else self._times[first_test]
        offset = self._offset()
        for i in range(m):
            leaks = (
                i in train
                and limit is not None
                and (i >= first_test or self._times[i] + offset > limit)  # type: ignore[operator]
            )
            if i in test:
                states[i] = "leak-test" if i in train else "test"
            elif i in train:
                states[i] = "leak" if leaks else "train"
        if train and first_test is not None:
            last_train = max((i for i in train if i < first_test), default=None)
            if last_train is not None:
                for i in range(last_train + 1, first_test):
                    # Left out because its label (and the gap) would reach
                    # the test period; other holes are only unused.
                    if states[i] == "unused" and self._times[i] + offset > limit:
                        states[i] = "dropped"
        return states

    def _reason(self) -> str:
        """Why a cutoff before the test period is left out or leaks."""
        parts = []
        if self.label_horizon:
            parts.append(f"label horizon ({_duration_text(self._horizon_ns)})")
        if self.gap:
            parts.append(f"gap ({_duration_text(self._gap_ns)})")
        return " and ".join(parts)

    def _meaning(self, state: str) -> str:
        reason = self._reason()
        if state == "dropped" and reason:
            return f"is left out: with its {reason} it would reach the test period"
        if state == "leak":
            if reason:
                return (
                    "trains, but is at or after the test period, or reaches it "
                    f"with its {reason}"
                )
            return "trains, but is at or after the first test cutoff"
        return _MEANING[state]

    def _rows(self, split: Mapping[str, Any]) -> tuple[int, int, int]:
        """Training rows, test rows and training rows that see the future."""
        states = self._states(split)
        train = sum(n for _, n in split["train"])
        test = sum(n for _, n in split["test"])
        leaking = sum(
            n for i, n in split["train"] if states[i] in ("leak", "leak-test")
        )
        return train, test, leaking

    def _span(self, pairs: Sequence[Sequence[int]]) -> str:
        if not pairs:
            return "none"
        first, last = self.cutoffs[pairs[0][0]], self.cutoffs[pairs[-1][0]]
        return first if first == last else f"{first} to {last}"

    def _heading(self) -> str:
        n = len(self.splits)
        text = (
            f"{self.splitter or 'Splitter'}: {n} split{'s' * (n != 1)} over "
            f"{len(self.cutoffs)} cutoff{'s' * (len(self.cutoffs) != 1)}"
        )
        if self.label_horizon:
            text += f", label horizon {_duration_text(self._horizon_ns)}"
        if self.gap:
            text += f", gap {_duration_text(self._gap_ns)}"
        return text

    def to_text(self) -> str:
        """Return a plain-text summary of the figure."""
        lines = [self._heading()]
        for k, split in enumerate(self.splits, start=1):
            train, test, leaking = self._rows(split)
            line = (
                f"  split {k}: train {self._span(split['train'])} "
                f"({_rows_text(train)}) · test {self._span(split['test'])} "
                f"({_rows_text(test)})"
            )
            if leaking:
                line += (
                    f" · {_plural(leaking, 'training row')} "
                    f"{'sees' if leaking == 1 else 'see'} the test period"
                )
            lines.append(line)
        return "\n".join(lines)

    # -- drawing ----------------------------------------------------------------
    def _figure(self, uid: str) -> Figure:
        times = self._times
        offset = self._offset()
        # Leave room for the label horizon after the last training cutoff.
        end = times[-1]
        for split in self.splits:
            if split["train"]:
                end = max(end, times[split["train"][-1][0]] + offset)
        # The row summaries set the width of the right column.
        right_w = _RIGHT_W
        for split in self.splits:
            n_train, n_test, leaking = self._rows(split)
            lines = [f"train {count(n_train)} · test {count(n_test)}"]
            if leaking:
                lines.append(f"{_rows_text(leaking)} from the future")
            right_w = max(right_w, *(text_width(t, 12.0) + 12 for t in lines))
        axis = _Axis(times[0], end, _MARGIN + _LABEL_W, _WIDTH - _MARGIN - right_w)
        markers = len(self.cutoffs) <= _MAX_MARKERS
        side = 0.0
        if markers:
            xs = [axis.x(t) for t in times]
            closest = min(np.diff(xs)) if len(xs) > 1 else axis.width
            side = float(np.clip(closest * 0.62, 5.0, 12.0))
        rows_h = len(self.splits) * _ROW
        parts = [axis.grid(_TOP, rows_h)]
        states = [self._states(split) for split in self.splits]
        for k, split in enumerate(self.splits):
            cy = _TOP + k * _ROW + _ROW / 2
            parts.append(self._row(k, split, states[k], axis, cy, side, markers))
        flat = {state for row in states for state in row}
        legend_y = _TOP + rows_h + 26
        legend, legend_h = self._legend(
            axis.left,
            legend_y,
            bool(flat & {"leak", "leak-test"}),
            "dropped" in flat,
            markers,
        )
        parts.append(legend)
        leaks = sum(self._rows(s)[2] > 0 for s in self.splits)
        label = (
            f"{_plural(len(self.splits), 'cross-validation split')} over "
            f"{_plural(len(self.cutoffs), 'cutoff')}"
        )
        if leaks:
            label += (
                "; it trains on the future"
                if len(self.splits) == 1
                else f"; {leaks} of them {'trains' if leaks == 1 else 'train'} on "
                "the future"
            )
        return Figure(
            width=_WIDTH,
            height=legend_y + legend_h + 18,
            body="".join(parts),
            label=label,
            kicker="Temporal cross-validation",
            title="Does validation look into the future?"
            if leaks
            else "Training always comes before the test",
            subtitle=self._heading(),
            svg_css=_SVG_CSS,
        )

    def _row(
        self,
        k: int,
        split: Mapping[str, Any],
        states: list[str],
        axis: "_Axis",
        cy: float,
        side: float,
        markers: bool,
    ) -> str:
        """Draw one split: its cutoffs, the label horizon and its row counts."""
        times = self._times
        y = round(cy, 1)
        row = [
            tag(
                "text", {"class_": "split", "x": _MARGIN, "y": y + 4}, f"split {k + 1}"
            ),
            tag(
                "line",
                {"class_": "base", "x1": axis.left, "x2": axis.right, "y1": y, "y2": y},
            ),
        ]
        train = [i for i, _ in split["train"]]
        if train:
            x1, x2 = axis.x(times[train[0]]), axis.x(times[train[-1]])
            row.append(
                tag("line", {"class_": "run", "x1": x1, "x2": x2, "y1": y, "y2": y})
            )
            last_ok = max((i for i in train if states[i] == "train"), default=None)
            if markers and last_ok is not None:
                row.extend(self._tail(last_ok, axis, y, side))
        if markers:
            row.extend(self._markers(split, states, axis, y, side))
        else:
            row.extend(self._runs(states, axis.x, y))
        n_train, n_test, leaking = self._rows(split)
        right = round(_WIDTH - _MARGIN, 1)
        text = tag(
            "tspan", {"x": right}, esc(f"train {count(n_train)} · test {count(n_test)}")
        )
        if leaking:
            text += tag(
                "tspan",
                {"class_": "bad", "x": right, "dy": 14},
                esc(f"{_rows_text(leaking)} from the future"),
            )
        row.append(
            tag(
                "text",
                {
                    "class_": "sum",
                    "y": y + (-3 if leaking else 4),
                    "text_anchor": "end",
                },
                text,
            )
        )
        return tag("g", {"class_": "row"}, *row)

    def _tail(self, last: int, axis: "_Axis", y: float, side: float) -> list[str]:
        """Draw how far the label of the last training cutoff looks ahead."""
        out: list[str] = []
        if not self.label_horizon and not self.gap:
            return out
        start = self._times[last]
        horizon = np.timedelta64(self._horizon_ns, "ns")
        tx = axis.x(start) + side / 2 + 3
        hx = axis.x(start + horizon)
        gx = axis.x(start + self._offset())
        if self.label_horizon:
            note = (
                f"label horizon of {self.cutoffs[last]}: "
                f"{_duration_text(self._horizon_ns)}"
            )
            out.append(
                tag(
                    "line",
                    {"class_": "hz", "x1": tx, "x2": max(hx, tx + 1), "y1": y, "y2": y},
                    tag("title", None, esc(note)),
                )
            )
        if self.gap and gx > max(hx, tx) + 3:
            out.append(
                tag(
                    "line",
                    {"class_": "gp", "x1": max(hx, tx) + 3, "x2": gx, "y1": y, "y2": y},
                )
            )
        return out

    def _markers(
        self,
        split: Mapping[str, Any],
        states: list[str],
        axis: "_Axis",
        y: float,
        side: float,
    ) -> list[str]:
        """Draw one square per cutoff of a split."""
        train: dict[int, int] = {i: n for i, n in split["train"]}
        test: dict[int, int] = {i: n for i, n in split["test"]}
        out = []
        for i, state in enumerate(states):
            x = axis.x(self._times[i])
            if state == "unused":
                out.append(tag("circle", {"class_": "nu", "cx": x, "cy": y, "r": 1.6}))
                continue
            s = side if state in ("train", "leak", "leak-test") else side - 1
            if state == "leak-test":
                rows = (
                    f"{_plural(train[i], 'training row')} and "
                    f"{_plural(test[i], 'test row')}"
                )
            else:
                rows = _rows_text(train.get(i, test.get(i, self.counts[i])))
            note = f"{self.cutoffs[i]}: {rows}, {self._meaning(state)}"
            out.append(
                tag(
                    "rect",
                    {
                        "class_": _CLASSES[state],
                        "x": round(x - s / 2, 1),
                        "y": round(y - s / 2, 1),
                        "width": round(s, 1),
                        "height": round(s, 1),
                        "rx": 2,
                    },
                    tag("title", None, esc(note)),
                )
            )
        return out

    def _runs(
        self, states: list[str], sx: Callable[[np.datetime64], float], cy: float
    ) -> list[str]:
        """Draw consecutive cutoffs in the same state as one bar."""
        out = []
        times = self._times
        i = 0
        while i < len(states):
            j = i
            while j + 1 < len(states) and states[j + 1] == states[i]:
                j += 1
            state = states[i]
            if state != "unused":
                span = (
                    self.cutoffs[i]
                    if i == j
                    else f"{self.cutoffs[i]} to {self.cutoffs[j]}"
                )
                x1, x2 = sx(times[i]) - 2, sx(times[j]) + 2
                out.append(
                    tag(
                        "rect",
                        {
                            "class_": _CLASSES[state],
                            "x": round(x1, 1),
                            "y": round(cy - 5, 1),
                            "width": round(max(4.0, x2 - x1), 1),
                            "height": 10,
                            "rx": 3,
                        },
                        tag(
                            "title",
                            None,
                            esc(f"{span}: {self._meaning(state)}"),
                        ),
                    )
                )
            i = j + 1
        return out

    def _legend(
        self, x: float, y: float, leak: bool, dropped: bool, markers: bool
    ) -> tuple[str, float]:
        """Draw the legend, on as many lines as it needs; return its extra height."""
        items = [("tr", "training cutoffs"), ("ts", "test cutoffs")]
        ahead = []
        if self.label_horizon:
            ahead.append(f"label horizon {_duration_text(self._horizon_ns)}")
        if self.gap:
            ahead.append(f"gap {_duration_text(self._gap_ns)}")
        if markers:
            if self.label_horizon:
                items.append(("hz", ahead[0]))
            if self.gap:
                items.append(("gp", ahead[-1]))
        if dropped:
            text = (
                "left out" if markers or not ahead else f"left out: {' + '.join(ahead)}"
            )
            items.append(("dr", text))
        if leak:
            items.append(("lk", "trains on the future"))
        parts = []
        left, extra = x, 0.0
        for cls, text in items:
            item_w = 22 + text_width(text, 11)
            if x > left and x + item_w > _WIDTH - _MARGIN:
                x, y, extra = left, y + _LEGEND_LINE, extra + _LEGEND_LINE
            if cls in ("hz", "gp"):
                parts.append(
                    tag(
                        "line",
                        {
                            "class_": cls,
                            "x1": round(x, 1),
                            "x2": round(x + 16, 1),
                            "y1": y - 4,
                            "y2": y - 4,
                        },
                    )
                )
            else:
                parts.append(
                    tag(
                        "rect",
                        {
                            "class_": cls,
                            "x": round(x + 2, 1),
                            "y": y - 9,
                            "width": 10,
                            "height": 10,
                            "rx": 2,
                        },
                    )
                )
            parts.append(
                tag("text", {"class_": "lbl", "x": round(x + 22, 1), "y": y}, esc(text))
            )
            x += item_w + 18
        return tag("g", {"class_": "legend"}, *parts), extra


_PARTS = (
    (86_400 * 10**9, " day"),
    (3_600 * 10**9, " hour"),
    (60 * 10**9, " minute"),
    (10**9, " s"),
    (10**6, " ms"),
    (10**3, " us"),
    (1, " ns"),
)


def _duration_text(ns: int) -> str:
    """Write a duration exactly, in mixed units: "104 days 1 s", "1 us 500 ns"."""
    words = []
    for size, unit in _PARTS:
        amount, ns = divmod(ns, size)
        if amount:
            plural = "s" if amount != 1 and size >= 60 * 10**9 else ""
            words.append(f"{amount}{unit}{plural}")
    return " ".join(words) or "0 s"


def _plural(n: int, word: str) -> str:
    return f"{count(n)} {word}{'s' * (n != 1)}"


def _rows_text(n: int) -> str:
    return f"{count(n)} row{'s' * (n != 1)}"


def _describe(splitter: Any) -> str:
    """How a splitter is written, with the parameters that shape its splits."""
    name = type(splitter).__name__
    params = []
    for key in (
        "n_splits",
        "label_horizon",
        "gap",
        "test_size",
        "max_train_size",
        "train_size",
        "shuffle",
        "random_state",
    ):
        value = getattr(splitter, key, None)
        if value is not None and value is not False:
            params.append(f"{key}={value!r}")
    return f"{name}({', '.join(params)})" if params else name
