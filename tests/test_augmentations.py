"""Tests for recency weighting and rest covariates in the backtest."""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from massey.backtest import BacktestConfig, run_backtest, training_games
from massey.leagues.base import GameRecord
from massey.leagues.schedule_features import B2B, rest_features

from tests.test_backtest import build_season

D0 = date(2025, 10, 1)


def rec(gid, day, home, away, margin=1.0):
    return GameRecord(gid, D0 + timedelta(days=day), home, away, margin, False, 2, 1)


def test_rest_features_flag_second_night():
    games = [
        rec("1", 0, "TOR", "MTL"),
        rec("2", 1, "TOR", "BOS"),  # TOR on a back-to-back, BOS rested
        rec("3", 1, "MTL", "OTT"),  # MTL played day 0 too -> home b2b
        rec("4", 2, "BUF", "BOS"),  # BOS played day 1 -> away b2b
        rec("5", 2, "OTT", "MTL"),  # both played day 1 -> cancel out
    ]
    f = rest_features(games)
    assert dict(f["1"])[B2B] == 0.0
    assert dict(f["2"])[B2B] == 1.0
    assert dict(f["3"])[B2B] == 1.0
    assert dict(f["4"])[B2B] == -1.0
    assert dict(f["5"])[B2B] == 0.0


def test_training_weights_decay_with_age():
    records = [rec("1", 0, "A", "B"), rec("2", 10, "A", "B"), rec("3", 20, "A", "B")]
    config = BacktestConfig(half_life_days=10)
    rows = training_games(records, D0 + timedelta(days=20), config)
    assert [r.weight for r in rows] == pytest.approx([0.25, 0.5, 1.0])


def test_no_half_life_means_equal_weights():
    records = [rec("1", 0, "A", "B"), rec("2", 30, "A", "B")]
    rows = training_games(records, D0 + timedelta(days=40), BacktestConfig())
    assert [r.weight for r in rows] == [1.0, 1.0]


def test_huge_half_life_matches_plain_backtest():
    season = build_season(rounds=6, noise=1.5)
    plain, plain_rows = run_backtest(season, league="x", season="s")
    decayed, decayed_rows = run_backtest(
        season, league="x", season="s", config=BacktestConfig(half_life_days=1e12)
    )
    assert [r.predicted_margin for r in decayed_rows] == pytest.approx(
        [r.predicted_margin for r in plain_rows]
    )


def test_invalid_half_life_rejected():
    with pytest.raises(ValueError, match="half_life"):
        BacktestConfig(half_life_days=0)


def test_rest_backtest_runs_and_never_sees_its_own_game():
    season = build_season(rounds=6, noise=1.0)
    summary, rows = run_backtest(
        season, league="x", season="s",
        config=BacktestConfig(rest_features=True, half_life_days=20),
    )
    assert summary.n_evaluated > 0
    by_id = {g.game_id: g for g in season}
    for row in rows:
        # Training set is strictly the games before this one's date.
        earlier = sum(1 for g in season if g.date < by_id[row.game_id].date)
        assert row.n_training_games == earlier


# --------------------------------------------------------------------------- #
# CLI and tuning plumbing
# --------------------------------------------------------------------------- #

import json

from massey.cli import build_parser, main
from massey.leagues import nfl, nhl
from massey.tune import Candidate, SeasonData, evaluate, season_prior


def test_nhl_defaults_switch_on_the_tuned_augmentations():
    assert nhl.default_margin_mode in nhl.MARGIN_MODES
    assert nhl.default_rest_features is True
    assert nfl.default_rest_features is False
    assert nfl.default_half_life_days is None


def test_new_flags_default_to_the_league():
    args = build_parser().parse_args(["rate", "--league", "nhl"])
    assert args.margin_mode is None and args.rest is None and args.half_life is None


def test_rate_reports_units_for_the_chosen_target(nhl_full_cache, tmp_path, capsys):
    for mode, units in nhl.MARGIN_UNITS.items():
        code = main([
            "rate", "--league", "nhl", "--season", "2025", "--margin-mode", mode,
            "--prior-retention", "0", "--cache-dir", str(nhl_full_cache),
            "--output-dir", str(tmp_path / mode),
        ])
        assert code == 0
        assert f"ratings are in {units}" in capsys.readouterr().out
        meta = json.loads((tmp_path / mode / "nhl_2025_ratings_meta.json").read_text())
        assert meta["margin_mode"] == mode and meta["margin_units"] == units


def test_backtest_accepts_half_life_and_rest_flags(nhl_full_cache, tmp_path, capsys):
    code = main([
        "backtest", "--league", "nhl", "--season", "2025", "--half-life", "45",
        "--no-rest", "--prior-retention", "0", "--cache-dir", str(nhl_full_cache),
        "--output-dir", str(tmp_path), "--no-save",
    ])
    assert code == 0
    assert "half-life 45d, no rest term" in capsys.readouterr().out


def test_tune_refuses_a_league_without_margin_targets(capsys):
    assert main(["tune", "--league", "nfl", "--season", "2024"]) == 1
    assert "margin targets" in capsys.readouterr().err


def _two_seasons():
    a = build_season(rounds=4, noise=1.0)
    shift = timedelta(days=365)
    b = [GameRecord(g.game_id + "b", g.date + shift, g.home, g.away, g.margin, False,
                    3 if g.margin > 0 else 1, 1 if g.margin > 0 else 3, None, "REG")
         for g in build_season(rounds=4, noise=1.0)]
    a = [GameRecord(g.game_id, g.date, g.home, g.away, g.margin, False,
                    3 if g.margin > 0 else 1, 1 if g.margin > 0 else 3, None, "REG") for g in a]
    return {2024: a, 2025: b}


def test_tune_evaluate_and_prior_use_previous_season():
    seasons = _two_seasons()
    data = SeasonData(lambda s: seasons[s], nhl.remargin)
    candidate = Candidate(margin_mode="goals", ridge=3.0, retention=0.5)
    prior = season_prior(data, 2025, candidate)
    assert prior and max(prior, key=prior.get) == "AAA"

    score = evaluate(data, candidate, [2025], skip_games=10)
    assert score.n > 0 and 0 < score.log_loss < 0.7
    assert "goals" in candidate.label() and "prior=0.5" in candidate.label()


def test_prior_follows_a_relocated_franchise():
    seasons = _two_seasons()
    renamed = [GameRecord(g.game_id, g.date, "NEW" if g.home == "AAA" else g.home,
                          "NEW" if g.away == "AAA" else g.away, g.margin, False,
                          g.home_score, g.away_score, None, "REG") for g in seasons[2025]]
    seasons[2025] = renamed
    data = SeasonData(lambda s: seasons[s], nhl.remargin, aliases={"AAA": "NEW"})
    prior = season_prior(data, 2025, Candidate(ridge=3.0, retention=0.5))
    assert "NEW" in prior and "AAA" not in prior
