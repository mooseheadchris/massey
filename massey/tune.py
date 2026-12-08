"""Staged walk-forward search over the NHL model's augmentations.

Each stage adds one augmentation on top of the best settings found so far and
re-sweeps the ridge alongside it, because the ridge interacts with all of
them: recency weighting shrinks the effective sample, a goal-scale target
changes how much signal each game carries, and a prior only pulls as hard as
``ridge / (ridge + games played)`` lets it. Reporting each stage separately
shows what each augmentation is worth on its own, which is the point of the
exercise -- an augmentation that does not pay for itself stays off.

Settings are chosen on pooled **log loss** over the tuning seasons, since
winner accuracy over a few thousand games moves by about 0.7 points on noise
alone. The chosen settings are then scored once on held-out seasons that
played no part in choosing them.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, replace
from typing import Callable, Iterable, Sequence

import numpy as np

from massey.backtest import BacktestConfig, fit_ratings, run_backtest
from massey.leagues.base import GameRecord
from massey.models import carry_over_prior

#: Starting logistic scale per margin mode, used only for the first 50 scored
#: games of a run; after that the scale is fitted walk-forward.
STARTING_SCALE = {"outcome": 0.35, "goals": 0.7, "regulation": 0.8}


@dataclass(frozen=True)
class Candidate:
    """One combination of model settings."""

    margin_mode: str = "outcome"
    cap: float | None = None
    ot_credit: float = 0.0
    ridge: float = 1.0
    half_life_days: float | None = None
    rest: bool = False
    retention: float = 0.0

    def label(self) -> str:
        """Short human-readable description."""
        parts = [self.margin_mode]
        if self.margin_mode != "outcome":
            parts.append(f"cap={self.cap:g}" if self.cap is not None else "cap=none")
        if self.margin_mode == "regulation" and self.ot_credit:
            parts.append(f"ot={self.ot_credit:g}")
        parts.append(f"ridge={self.ridge:g}")
        parts.append(f"hl={self.half_life_days:g}d" if self.half_life_days else "hl=none")
        parts.append("rest" if self.rest else "no-rest")
        parts.append(f"prior={self.retention:g}")
        return " ".join(parts)


@dataclass(frozen=True)
class Score:
    """Pooled walk-forward metrics for one candidate."""

    candidate: Candidate
    n: int
    accuracy: float
    log_loss: float
    brier: float
    home_baseline: float
    b2b: float | None = None


class SeasonData:
    """Loads and caches each season's games once, re-margined per mode.

    Args:
        loader: ``season -> games``, normally ``nhl.load_games``.
        remargin: ``(games, mode, cap, ot_credit) -> games``.
    """

    def __init__(
        self,
        loader: Callable[[int], list[GameRecord]],
        remargin: Callable[..., list[GameRecord]],
        aliases: dict[str, str] | None = None,
    ) -> None:
        self.aliases = aliases or {}
        self._loader = loader
        self._remargin = remargin
        self._raw: dict[int, list[GameRecord]] = {}
        self._margined: dict[tuple, list[GameRecord]] = {}

    def games(self, season: int, candidate: Candidate) -> list[GameRecord]:
        """Return a season's games under the candidate's margin target."""
        key = (season, candidate.margin_mode, candidate.cap, candidate.ot_credit)
        if key not in self._margined:
            if season not in self._raw:
                self._raw[season] = self._loader(season)
            self._margined[key] = self._remargin(
                self._raw[season],
                candidate.margin_mode,
                cap=candidate.cap,
                ot_credit=candidate.ot_credit,
            )
        return self._margined[key]


def season_prior(
    data: SeasonData, season: int, candidate: Candidate
) -> dict[str, float] | None:
    """Fit the previous season under the candidate's settings and regress it."""
    if not candidate.retention:
        return None
    previous = data.games(season - 1, candidate)
    if not previous:
        return None
    fitted = fit_ratings(
        previous,
        ridge=candidate.ridge,
        half_life_days=candidate.half_life_days,
        rest=candidate.rest,
    )
    prior = carry_over_prior(fitted, candidate.retention)
    for old, new in data.aliases.items():
        if old in prior and new not in prior:
            prior[new] = prior.pop(old)
    return prior


def evaluate(
    data: SeasonData,
    candidate: Candidate,
    seasons: Iterable[int],
    *,
    skip_games: int = 100,
) -> Score:
    """Walk-forward backtest one candidate over several seasons, pooled."""
    probabilities: list[float] = []
    outcomes: list[float] = []
    correct: list[float] = []
    b2b: list[float] = []

    for season in seasons:
        config = BacktestConfig(
            ridge=candidate.ridge,
            skip_games=skip_games,
            logistic_scale=STARTING_SCALE[candidate.margin_mode],
            prior=season_prior(data, season, candidate),
            half_life_days=candidate.half_life_days,
            rest_features=candidate.rest,
        )
        _, rows = run_backtest(
            data.games(season, candidate), league="nhl", season=str(season), config=config
        )
        for row in rows:
            if row.home_won is None:
                continue
            probabilities.append(row.home_win_prob)
            outcomes.append(float(row.home_won))
            correct.append(float(row.correct))
        if candidate.rest:
            full = data.games(season, candidate)
            fit = fit_ratings(
                full,
                ridge=candidate.ridge,
                half_life_days=candidate.half_life_days,
                rest=True,
            )
            b2b.append(fit.coefficients.get("b2b", 0.0))

    p = np.clip(np.array(probabilities), 1e-12, 1 - 1e-12)
    y = np.array(outcomes)
    return Score(
        candidate=candidate,
        n=len(y),
        accuracy=float(np.mean(correct)),
        log_loss=float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
        brier=float(np.mean((p - y) ** 2)),
        home_baseline=float(np.mean(y)),
        b2b=float(np.mean(b2b)) if b2b else None,
    )


RIDGES = (1.0, 3.0, 10.0, 30.0, 100.0)


def run_search(
    data: SeasonData,
    tune_seasons: Sequence[int],
    holdout_seasons: Sequence[int],
    *,
    skip_games: int = 100,
    aliases: dict[str, str] | None = None,
    progress: Callable[[str], None] = lambda _: None,
) -> dict:
    """Run every stage and return a report.

    Returns:
        ``{"baseline": Score, "stages": [(name, [Score...], best Score)],
        "holdout": {"baseline": Score, "best": Score}}``
    """

    def score_all(candidates: Iterable[Candidate]) -> list[Score]:
        scores = []
        for candidate in candidates:
            scores.append(evaluate(data, candidate, tune_seasons, skip_games=skip_games))
            progress(f"  {scores[-1].log_loss:.4f}  {scores[-1].accuracy:.3%}  {candidate.label()}")
        return sorted(scores, key=lambda s: s.log_loss)

    if aliases:
        data.aliases = dict(aliases)
    baseline = Candidate()
    report: dict = {"baseline": evaluate(data, baseline, tune_seasons, skip_games=skip_games)}
    best = baseline
    stage_reports = []

    def stage(name: str, candidates: Iterable[Candidate]) -> None:
        nonlocal best
        progress(name)
        scores = score_all(set(candidates) | {best})
        best = scores[0].candidate
        stage_reports.append((name, scores, scores[0]))

    stage(
        "1. margin target x ridge",
        [
            replace(best, margin_mode=mode, cap=cap, ot_credit=ot, ridge=ridge)
            for mode, cap, ot in [
                ("outcome", None, 0.0),
                ("goals", 2.0, 0.0),
                ("goals", 3.0, 0.0),
                ("goals", None, 0.0),
                ("regulation", 2.0, 0.0),
                ("regulation", 3.0, 0.0),
                ("regulation", 3.0, 0.5),
            ]
            for ridge in RIDGES
        ],
    )
    stage(
        "2. recency half-life x ridge",
        [
            replace(best, half_life_days=hl, ridge=ridge)
            for hl, ridge in itertools.product((None, 30.0, 60.0, 90.0, 150.0), RIDGES)
        ],
    )
    stage("3. back-to-back term", [replace(best, rest=flag) for flag in (False, True)])
    stage(
        "4. last-season prior x ridge",
        [
            replace(best, retention=retention, ridge=ridge)
            for retention, ridge in itertools.product((0.0, 0.25, 0.5, 0.75), RIDGES)
        ],
    )

    report["stages"] = stage_reports
    report["best"] = best
    if holdout_seasons:
        report["holdout"] = {
            "baseline": evaluate(data, baseline, holdout_seasons, skip_games=skip_games),
            "best": evaluate(data, best, holdout_seasons, skip_games=skip_games),
        }
    return report


def format_report(report: dict, tune_seasons: Sequence[int], holdout: Sequence[int]) -> str:
    """Render a search report as markdown."""

    def row(label: str, score: Score) -> str:
        b2b = f"{score.b2b:+.3f}" if score.b2b is not None else ""
        return (
            f"| {label} | {score.accuracy:.1%} | {score.log_loss:.4f} | "
            f"{score.brier:.4f} | {score.n} | {b2b} |"
        )

    head = "| settings | accuracy | log loss | Brier | games | b2b coef |\n|---|---:|---:|---:|---:|---:|"
    lines = [
        "# NHL augmentation search",
        "",
        f"Tuned on {', '.join(map(str, tune_seasons))}; "
        f"held out {', '.join(map(str, holdout)) or 'nothing'}. Ranked by log loss.",
        "",
        "## Baseline",
        "",
        head,
        row(report["baseline"].candidate.label(), report["baseline"]),
    ]
    for name, scores, best in report["stages"]:
        lines += ["", f"## {name}", "", head]
        lines += [row(s.candidate.label(), s) for s in scores[:8]]
    if "holdout" in report:
        lines += [
            "",
            "## Holdout",
            "",
            head,
            row("baseline: " + report["holdout"]["baseline"].candidate.label(), report["holdout"]["baseline"]),
            row("best: " + report["holdout"]["best"].candidate.label(), report["holdout"]["best"]),
        ]
    return "\n".join(lines) + "\n"
