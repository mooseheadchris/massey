"""Command-line interface.

Commands::

    python -m massey.cli rate     --league nfl --season 2026
    python -m massey.cli backtest --league nhl --season 2025
    python -m massey.cli export   --league nhl --season 2025 2024
    python -m massey.cli tune     --league nhl --season 2021 2022 2023 2024 --holdout 2025
    python -m massey.cli inspect  --league nhl --season 2025

``rate`` prints a ranked table and writes it to ``output/``. ``backtest`` walks
forward through a season and reports accuracy against the home-team baseline.
``inspect`` dumps the raw field names a league's source returned, which is how
you confirm the NHL payload shape after an API change.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict, replace
from datetime import date
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from massey.backtest import (
    REFIT_CADENCES,
    BacktestConfig,
    BacktestSummary,
    GamePrediction,
    fit_ratings,
    run_backtest,
)
from massey.leagues import LEAGUES, get_league
from massey.leagues.base import GameRecord
from massey.models import MasseyResult, carry_over_prior
from massey.web import build_season_payload, render_page

#: Where CSV and JSON outputs are written.
DEFAULT_OUTPUT_DIR = Path("output")


# --------------------------------------------------------------------------- #
# Argument parsing
# --------------------------------------------------------------------------- #

def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for all commands."""
    parser = argparse.ArgumentParser(
        prog="python -m massey.cli",
        description="Massey-style power ratings for the NFL and NHL.",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="log data fetching to stderr"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    rate = subparsers.add_parser("rate", help="fit and print ratings for a season")
    _add_common_arguments(rate)
    _add_model_arguments(rate)
    rate.add_argument(
        "--no-save", action="store_true", help="print only, do not write to output/"
    )

    backtest = subparsers.add_parser(
        "backtest", help="walk-forward evaluation against the home-team baseline"
    )
    _add_common_arguments(backtest)
    _add_model_arguments(backtest)
    backtest.add_argument(
        "--skip-weeks",
        type=int,
        default=None,
        help="use games in these opening weeks for training only (default: the league's own)",
    )
    backtest.add_argument(
        "--skip-games",
        type=int,
        default=None,
        help="use this many opening games for training only (default: the league's own)",
    )
    backtest.add_argument(
        "--refit",
        choices=REFIT_CADENCES,
        default="per-day",
        help="how often to refit ratings (default: per-day)",
    )
    backtest.add_argument(
        "--no-save", action="store_true", help="print only, do not write to output/"
    )

    export = subparsers.add_parser(
        "export", help="write a self-contained HTML page for viewing in a browser"
    )
    _add_common_arguments(export, cutoffs=False, multi_season=True)
    _add_model_arguments(export)
    export.add_argument(
        "--no-backtest",
        action="store_true",
        help="skip the walk-forward backtest, leaving the page without predictions",
    )
    export.add_argument(
        "--refit",
        choices=REFIT_CADENCES,
        default="per-day",
        help="how often the backtest refits ratings (default: per-day)",
    )

    tune = subparsers.add_parser(
        "tune",
        help="staged walk-forward search over the model's augmentations (NHL)",
    )
    _add_common_arguments(tune, cutoffs=False, multi_season=True)
    tune.add_argument(
        "--holdout",
        nargs="*",
        default=[],
        metavar="SEASON",
        help="seasons scored once with the chosen settings, never used to choose them",
    )
    tune.add_argument(
        "--skip-games",
        type=int,
        default=None,
        help="use this many opening games for training only (default: the league's own)",
    )

    inspect = subparsers.add_parser(
        "inspect", help="dump the raw field names the league's data source returned"
    )
    _add_common_arguments(inspect, cutoffs=False)

    return parser


def _add_model_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the model settings shared by rate, backtest and export."""
    parser.add_argument(
        "--ridge",
        type=float,
        default=None,
        help="ridge penalty on team ratings (default: the league's own)",
    )
    parser.add_argument(
        "--max-margin",
        type=float,
        default=None,
        help="cap the absolute margin at this value (NFL only; default: no cap)",
    )
    parser.add_argument(
        "--prior-retention",
        type=float,
        default=None,
        metavar="FRACTION",
        help=(
            "shrink toward the previous season's ratings instead of toward "
            "zero, keeping this fraction of them (0 switches it off; default: "
            "the league's own). Steadies early-season ratings, and costs one "
            "extra season of data to load."
        ),
    )
    parser.add_argument(
        "--margin-mode",
        choices=("outcome", "goals", "regulation"),
        default=None,
        help=(
            "NHL rating target: outcome points (+/-3/2/1), goal differential, or "
            "goal differential after regulation (default: the league's own)"
        ),
    )
    parser.add_argument(
        "--margin-cap",
        type=float,
        default=None,
        help="NHL only: cap the goal margin at this value; 0 means no cap "
        "(default: the league's own)",
    )
    parser.add_argument(
        "--half-life",
        type=float,
        default=None,
        metavar="DAYS",
        help="recency weighting: a game this many days old counts half; 0 "
        "switches it off (default: the league's own)",
    )
    parser.add_argument(
        "--rest",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="fit a back-to-back term from the schedule (default: the league's own)",
    )


def _add_common_arguments(
    parser: argparse.ArgumentParser,
    *,
    cutoffs: bool = True,
    multi_season: bool = False,
) -> None:
    """Add the arguments every command shares.

    Args:
        parser: The subcommand parser to add to.
        cutoffs: Whether to offer ``--as-of`` and ``--week``.
        multi_season: Whether ``--season`` accepts several values, as ``export``
            does so one page can hold a season dropdown.
    """
    parser.add_argument(
        "--league",
        required=True,
        choices=sorted(LEAGUES),
        help="which league to rate",
    )
    season_help = (
        "season, named for the year it starts in (e.g. 2026 means the NFL "
        "2026 season or the NHL 2026-27 season; an NHL id like 20262027 "
        "also works). Defaults to the current season."
    )
    if multi_season:
        parser.add_argument(
            "--season",
            nargs="+",
            default=None,
            metavar="SEASON",
            help=season_help + " Several may be given; the page gets a dropdown.",
        )
    else:
        parser.add_argument("--season", default=None, help=season_help)
    parser.add_argument(
        "--include-playoffs",
        action="store_true",
        help="include postseason games (default: regular season only)",
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="root of the raw-data cache (default: data/raw)",
    )
    parser.add_argument(
        "--refresh", action="store_true", help="re-fetch raw data, ignoring the cache"
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help=f"where to write CSV output (default: {DEFAULT_OUTPUT_DIR})",
    )
    if cutoffs:
        parser.add_argument(
            "--as-of",
            type=_parse_date_argument,
            default=None,
            metavar="YYYY-MM-DD",
            help="use only games played strictly before this date",
        )
        parser.add_argument(
            "--week",
            type=int,
            default=None,
            help="use only games before this week, i.e. ratings going into it (NFL only)",
        )


def _parse_date_argument(text: str) -> date:
    """Parse a ``YYYY-MM-DD`` command-line date."""
    try:
        return date.fromisoformat(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected YYYY-MM-DD, got {text!r}") from None


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #

def _apply_league_defaults(args: argparse.Namespace, league: Any) -> None:
    """Fill in model settings the command line left unset.

    The right ridge depends on how many games a league plays, so it is the
    league's call rather than one global constant.

    Args:
        args: Parsed arguments, modified in place.
        league: The league adapter supplying the defaults.
    """
    for name, default in (
        ("ridge", league.default_ridge),
        ("prior_retention", league.default_prior_retention),
        ("half_life", getattr(league, "default_half_life_days", None)),
        ("rest", getattr(league, "default_rest_features", False)),
        ("margin_mode", getattr(league, "default_margin_mode", None)),
    ):
        if getattr(args, name, None) is None and hasattr(args, name):
            setattr(args, name, default)

    if getattr(args, "half_life", None) == 0:
        args.half_life = None

    # Units and the starting probability scale follow the margin target.
    mode = getattr(args, "margin_mode", None)
    units = getattr(league, "MARGIN_UNITS", {})
    scales = getattr(league, "LOGISTIC_SCALES", {})
    args.margin_units = units.get(mode, league.margin_units)
    args.logistic_scale = scales.get(mode, league.default_logistic_scale)


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point.

    Args:
        argv: Command-line arguments, defaulting to ``sys.argv[1:]``.

    Returns:
        A process exit status.
    """
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )

    league = get_league(args.league)
    season = args.season if args.season is not None else league.current_season()
    _apply_league_defaults(args, league)

    try:
        if args.command == "rate":
            return _command_rate(args, league, season)
        if args.command == "backtest":
            return _command_backtest(args, league, season)
        if args.command == "export":
            return _command_export(args, league, season)
        if args.command == "inspect":
            return _command_inspect(args, league, season)
        if args.command == "tune":
            return _command_tune(args, league, season)
    except Exception as error:  # noqa: BLE001 - a CLI should not show a traceback
        print(f"error: {error}", file=sys.stderr)
        return 1

    raise AssertionError(f"unhandled command {args.command!r}")  # pragma: no cover


def _command_rate(args: argparse.Namespace, league: Any, season: Any) -> int:
    """Fit ratings for a season, print them, and optionally save them."""
    games = _load_games(args, league, season, as_of=args.as_of, week=args.week)
    if not games:
        print(f"no completed {league.name.upper()} games found for {season}")
        return 1

    prior, prior_meta = _build_prior(args, league, season)
    result = fit_ratings(
        games,
        ridge=args.ridge,
        prior=prior,
        half_life_days=args.half_life,
        rest=args.rest,
        reference=args.as_of,
    )
    table = ratings_table(result)

    print(_rate_header(league, season, games, result, args, prior_meta))
    print()
    print(format_ratings_table(table, units=args.margin_units))

    if not args.no_save:
        paths = _save_ratings(table, result, league, season, args)
        print()
        for path in paths:
            print(f"wrote {path}")
    return 0


def _command_backtest(args: argparse.Namespace, league: Any, season: Any) -> int:
    """Walk forward through a season and report prediction metrics."""
    games = _load_games(args, league, season, as_of=args.as_of, week=args.week)
    if not games:
        print(f"no completed {league.name.upper()} games found for {season}")
        return 1

    prior, prior_meta = _build_prior(args, league, season)
    config = BacktestConfig(
        ridge=args.ridge,
        skip_weeks=args.skip_weeks if args.skip_weeks is not None else league.default_skip_weeks,
        skip_games=args.skip_games if args.skip_games is not None else league.default_skip_games,
        refit=args.refit,
        logistic_scale=args.logistic_scale,
        prior=prior,
        half_life_days=args.half_life,
        rest_features=args.rest,
    )
    summary, predictions = run_backtest(
        games, league=league.name, season=str(season), config=config
    )

    print(format_backtest_summary(summary, units=args.margin_units))
    print(_augmentation_line(args))
    if prior_meta:
        print(
            f"  prior               : {prior_meta['season']} ratings x "
            f"{prior_meta['retention']:g}"
        )

    if not args.no_save:
        paths = _save_backtest(summary, predictions, league, season, args)
        print()
        for path in paths:
            print(f"wrote {path}")
    return 0


def _command_export(args: argparse.Namespace, league: Any, seasons: Any) -> int:
    """Write a self-contained HTML page, plus one JSON file per season."""
    wanted = seasons if isinstance(seasons, list) else [seasons]
    output_dir = Path(args.output_dir)

    config = None
    if not args.no_backtest:
        config = BacktestConfig(
            ridge=args.ridge,
            skip_weeks=league.default_skip_weeks,
            skip_games=league.default_skip_games,
            refit=args.refit,
            logistic_scale=args.logistic_scale,
            half_life_days=args.half_life,
            rest_features=args.rest,
        )

    payloads: list[dict[str, Any]] = []
    written: list[Path] = []
    for season in wanted:
        games = _load_games(args, league, season, as_of=None, week=None)
        if not games:
            print(
                f"no completed {league.name.upper()} games found for {season}, skipping",
                file=sys.stderr,
            )
            continue

        prior, prior_meta = _build_prior(args, league, season)
        if config is not None:
            config = replace(config, prior=prior)
        payload = build_season_payload(
            league,
            season,
            games,
            ridge=args.ridge,
            backtest_config=config,
            prior=prior,
            prior_meta=prior_meta,
            half_life_days=args.half_life,
            rest=args.rest,
            margin_units=args.margin_units,
            logistic_scale=args.logistic_scale,
        )
        payloads.append(payload)

        output_dir.mkdir(parents=True, exist_ok=True)
        season_path = output_dir / f"{league.name}_{season}_page.json"
        season_path.write_text(json.dumps(payload, indent=1))
        written.append(season_path)
        print(f"  {league.name.upper()} {season}: {payload['meta']['games_fitted']} games")

    if not payloads:
        print(f"nothing to export for {league.name.upper()}")
        return 1

    # Newest season first, so the page opens on the most recent one.
    payloads.sort(key=lambda item: item["season"], reverse=True)
    page = render_page(payloads, output_dir / f"{league.name}.html")

    print()
    print(f"wrote {page}")
    for path in written:
        print(f"wrote {path}")
    print()
    print(f"Open it by double-clicking {page.name}, or:  open {page}")
    return 0


def _command_tune(args: argparse.Namespace, league: Any, seasons: Any) -> int:
    """Run the staged augmentation search and print a markdown report."""
    if not hasattr(league, "remargin"):
        print(f"tune supports leagues with selectable margin targets; {league.name} has none",
              file=sys.stderr)
        return 1
    from massey.tune import SeasonData, format_report, run_search

    tune_seasons = [int(s) for s in (seasons if isinstance(seasons, list) else [seasons])]
    holdout = [int(s) for s in args.holdout]

    def load(season: int) -> list[GameRecord]:
        return league.load_games(
            season,
            include_playoffs=args.include_playoffs,
            cache_dir=args.cache_dir,
            refresh=args.refresh,
            margin_mode="outcome",
        )

    data = SeasonData(load, league.remargin)
    skip = args.skip_games if args.skip_games is not None else league.default_skip_games
    report = run_search(
        data,
        tune_seasons,
        holdout,
        skip_games=skip or 0,
        aliases=getattr(league, "FRANCHISE_ALIASES", None),
        progress=lambda line: print(line, file=sys.stderr, flush=True),
    )
    text = format_report(report, tune_seasons, holdout)
    print(text)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{league.name}_tune.md"
    path.write_text(text)
    print(f"wrote {path}")
    return 0


def _augmentation_line(args: argparse.Namespace) -> str:
    """Describe the optional model augmentations in force."""
    parts = []
    if getattr(args, "margin_mode", None):
        parts.append(f"target {args.margin_mode}")
    parts.append(f"half-life {args.half_life:g}d" if args.half_life else "no recency weighting")
    parts.append("back-to-back term" if args.rest else "no rest term")
    return f"  augmentations       : {', '.join(parts)}"


def _command_inspect(args: argparse.Namespace, league: Any, season: Any) -> int:
    """Dump the raw field names a league's data source returned."""
    if not hasattr(league, "inspect_season"):
        print(f"{league.name} has no inspect support", file=sys.stderr)
        return 1

    report = league.inspect_season(
        season, cache_dir=args.cache_dir, refresh=args.refresh
    )
    print(json.dumps(report, indent=2, default=str))
    return 0


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #

def _build_prior(
    args: argparse.Namespace,
    league: Any,
    season: Any,
) -> tuple[dict[str, float] | None, dict[str, Any]]:
    """Fit the previous season and regress it, for use as this season's prior.

    Nothing here leaks: the preceding season finished before this one started,
    so its ratings are legitimate prior information for every game of it.

    A missing or unreadable previous season is reported and then ignored --
    being unable to improve the fit is no reason to refuse to produce one.

    Args:
        args: Parsed command-line arguments.
        league: The league adapter.
        season: The season being rated.

    Returns:
        ``(prior, metadata)``. Both are empty when the feature is switched off
        or the previous season could not be loaded.
    """
    retention = getattr(args, "prior_retention", 0.0)
    if not retention:
        return None, {}

    previous = league.previous_season(season)
    try:
        options = _margin_options(args, league)
        if getattr(args, "max_margin", None) is not None and league.name == "nfl":
            options["max_margin"] = args.max_margin
        games = league.load_games(
            previous,
            include_playoffs=args.include_playoffs,
            cache_dir=args.cache_dir,
            # A finished season never changes, so --refresh has nothing to gain
            # here and would cost another full pull.
            refresh=False,
            **options,
        )
    except Exception as error:  # noqa: BLE001 - any failure here is non-fatal
        print(
            f"warning: could not load {league.name.upper()} {previous} for the prior "
            f"({error}); fitting without one",
            file=sys.stderr,
        )
        return None, {}

    if not games:
        print(
            f"warning: no completed {league.name.upper()} {previous} games for the "
            "prior; fitting without one",
            file=sys.stderr,
        )
        return None, {}

    fitted = fit_ratings(
        games,
        ridge=args.ridge,
        half_life_days=getattr(args, "half_life", None),
        rest=getattr(args, "rest", False),
    )
    prior = carry_over_prior(fitted, retention)
    # A relocated club keeps its ratings under its new code.
    for old, new in getattr(league, "FRANCHISE_ALIASES", {}).items():
        if old in prior and new not in prior:
            prior[new] = prior.pop(old)
    return (
        prior,
        {"season": str(previous), "retention": retention, "games": fitted.n_games},
    )


def _load_games(
    args: argparse.Namespace,
    league: Any,
    season: Any,
    *,
    as_of: date | None,
    week: int | None,
) -> list[GameRecord]:
    """Load a season's games, passing only the options the league accepts."""
    options: dict[str, Any] = {
        "as_of": as_of,
        "week": week,
        "include_playoffs": args.include_playoffs,
        "cache_dir": args.cache_dir,
        "refresh": args.refresh,
    }
    # --max-margin is the NFL's cap; the NHL has its own margin options.
    if getattr(args, "max_margin", None) is not None and league.name == "nfl":
        options["max_margin"] = args.max_margin
    options.update(_margin_options(args, league))

    return league.load_games(season, **options)


def _margin_options(args: argparse.Namespace, league: Any) -> dict[str, Any]:
    """The NHL's margin-target options, for leagues that take them."""
    if not hasattr(league, "remargin"):
        return {}
    options: dict[str, Any] = {}
    if getattr(args, "margin_mode", None):
        options["margin_mode"] = args.margin_mode
    if getattr(args, "margin_cap", None) is not None:
        options["margin_cap"] = args.margin_cap or None
    return options


# --------------------------------------------------------------------------- #
# Tables and formatting
# --------------------------------------------------------------------------- #

def ratings_table(result: MasseyResult) -> pd.DataFrame:
    """Build the ranked ratings table.

    Args:
        result: A fitted :class:`~massey.models.MasseyResult`.

    Returns:
        A DataFrame of ``rank``, ``team``, ``rating`` and ``games_played``,
        strongest team first.
    """
    frame = pd.DataFrame(
        {
            "team": list(result.ratings),
            "rating": list(result.ratings.values()),
            "games_played": [result.games_played[team] for team in result.ratings],
        }
    )
    frame = frame.sort_values("rating", ascending=False).reset_index(drop=True)
    frame.insert(0, "rank", range(1, len(frame) + 1))
    return frame


def format_ratings_table(table: pd.DataFrame, *, units: str = "points") -> str:
    """Render the ratings table as fixed-width console text."""
    lines = [f"{'rank':>4}  {'team':<6} {'rating':>9}  {'gp':>3}"]
    lines.append("-" * len(lines[0]))
    for row in table.itertuples(index=False):
        lines.append(f"{row.rank:>4}  {row.team:<6} {row.rating:>+9.3f}  {row.games_played:>3}")
    lines.append("-" * len(lines[0]))
    lines.append(f"ratings are in {units}, relative to an average team")
    return "\n".join(lines)


def _rate_header(
    league: Any,
    season: Any,
    games: Sequence[GameRecord],
    result: MasseyResult,
    args: argparse.Namespace,
    prior_meta: dict[str, Any] | None = None,
) -> str:
    """Build the metadata block printed above the ratings table."""
    neutral = sum(1 for game in games if game.neutral)
    cutoff = []
    if args.as_of is not None:
        cutoff.append(f"games before {args.as_of.isoformat()}")
    if args.week is not None:
        cutoff.append(f"weeks before {args.week}")

    lines = [
        f"{league.name.upper()} {season} Massey ratings",
        f"  games fitted       : {result.n_games} "
        f"({neutral} at neutral sites, {games[0].date} to {games[-1].date})",
        f"  home-field advantage: {result.hfa:+.3f} {args.margin_units} (fitted)",
        f"  ridge penalty       : {result.ridge:g}",
        f"  in-sample margin MAE: {result.residual_mae:.3f} {args.margin_units}",
    ]
    for name, value in result.coefficients.items():
        lines.append(f"  {name + ' coefficient':<20}: {value:+.3f} {args.margin_units} (fitted)")
    if league.name == "nhl":
        lines.append(_augmentation_line(args))
    if prior_meta:
        lines.append(
            f"  prior               : {prior_meta['season']} ratings x "
            f"{prior_meta['retention']:g} ({prior_meta['games']} games), "
            f"{result.prior_teams} teams matched"
        )
    if cutoff:
        lines.append(f"  cutoff              : {', and '.join(cutoff)}")
    if league.name == "nfl":
        from massey.leagues.nfl import NFL_CONFIG

        cap = args.max_margin if args.max_margin is not None else NFL_CONFIG["MAX_MARGIN"]
        lines.append(f"  margin cap          : {cap if cap is not None else 'none'}")
    return "\n".join(lines)


def format_backtest_summary(summary: BacktestSummary, *, units: str = "points") -> str:
    """Render a backtest summary as console text."""
    lines = [
        f"{summary.league.upper()} {summary.season} walk-forward backtest",
        f"  ridge / refit       : {summary.ridge:g} / {summary.refit}",
        f"  games in season     : {summary.n_games}",
        f"  evaluated           : {summary.n_evaluated}",
        f"  skipped (warm-up)   : {summary.n_warmup_skipped}",
        f"  skipped (unrated)   : {summary.n_unrated_skipped}",
        f"  ties excluded       : {summary.n_ties_excluded}",
        f"  mean fitted HFA     : {_fmt(summary.mean_hfa)} {units}",
        "",
        "  winner prediction",
        f"    model accuracy    : {_fmt_pct(summary.accuracy)}",
        f"    home-team baseline: {_fmt_pct(summary.home_baseline_accuracy)}",
        f"    edge over baseline: {_fmt_edge(summary.accuracy, summary.home_baseline_accuracy)}",
        "",
        f"  margin ({units})",
        f"    MAE               : {_fmt(summary.mae)}",
        f"    RMSE              : {_fmt(summary.rmse)}",
        "",
        "  probability calibration",
        f"    log loss          : {_fmt(summary.log_loss)}",
        f"    baseline log loss : {_fmt(summary.baseline_log_loss)} (constant home-win rate)",
        f"    Brier score       : {_fmt(summary.brier)}",
    ]
    return "\n".join(lines)


def _fmt(value: float | None, places: int = 3) -> str:
    """Format an optional float."""
    return "n/a" if value is None else f"{value:.{places}f}"


def _fmt_pct(value: float | None) -> str:
    """Format an optional proportion as a percentage."""
    return "n/a" if value is None else f"{value * 100:.1f}%"


def _fmt_edge(model: float | None, baseline: float | None) -> str:
    """Format the model's percentage-point edge over the baseline."""
    if model is None or baseline is None:
        return "n/a"
    return f"{(model - baseline) * 100:+.1f} pts"


# --------------------------------------------------------------------------- #
# Saving
# --------------------------------------------------------------------------- #

def _save_ratings(
    table: pd.DataFrame,
    result: MasseyResult,
    league: Any,
    season: Any,
    args: argparse.Namespace,
) -> list[Path]:
    """Write the ratings CSV and a metadata JSON file."""
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{league.name}_{season}_ratings"

    csv_path = output_dir / f"{stem}.csv"
    table.to_csv(csv_path, index=False)

    meta_path = output_dir / f"{stem}_meta.json"
    meta_path.write_text(
        json.dumps(
            {
                "league": league.name,
                "season": str(season),
                "margin_units": args.margin_units,
                "margin_mode": getattr(args, "margin_mode", None),
                "half_life_days": getattr(args, "half_life", None),
                "rest_features": getattr(args, "rest", False),
                "coefficients": result.coefficients,
                "home_field_advantage": result.hfa,
                "ridge": result.ridge,
                "games_fitted": result.n_games,
                "in_sample_margin_mae": result.residual_mae,
                "include_playoffs": args.include_playoffs,
                "as_of": args.as_of.isoformat() if args.as_of else None,
                "week": args.week,
                "generated_at": date.today().isoformat(),
            },
            indent=2,
        )
    )
    return [csv_path, meta_path]


def _save_backtest(
    summary: BacktestSummary,
    predictions: Sequence[GamePrediction],
    league: Any,
    season: Any,
    args: argparse.Namespace,
) -> list[Path]:
    """Write per-game predictions and the summary."""
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{league.name}_{season}_backtest"

    games_path = output_dir / f"{stem}_games.csv"
    pd.DataFrame([asdict(row) for row in predictions]).to_csv(games_path, index=False)

    summary_path = output_dir / f"{stem}_summary.json"
    summary_path.write_text(json.dumps(asdict(summary), indent=2))
    return [games_path, summary_path]


if __name__ == "__main__":
    raise SystemExit(main())
