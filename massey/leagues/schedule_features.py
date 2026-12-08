"""Schedule-derived covariates: rest and back-to-backs.

These depend only on *when* games are played, which is published before the
season starts, so attaching them to a game never leaks its result. They are
league-agnostic, though they only matter for leagues that play on consecutive
days.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import date
from typing import Sequence

from massey.leagues.base import GameRecord

#: Name of the back-to-back covariate. Its value is ``home_b2b - away_b2b``:
#: ``+1`` when only the home team played yesterday, ``-1`` when only the away
#: team did, ``0`` when both or neither did. A negative fitted coefficient
#: means playing the second night of a back-to-back costs a team.
B2B = "b2b"


def rest_features(
    games: Sequence[GameRecord],
) -> dict[str, tuple[tuple[str, float], ...]]:
    """Compute the back-to-back covariate for every game.

    Args:
        games: A season's games, in any order. Only dates and teams are read.

    Returns:
        Game id -> features tuple, ready for :class:`massey.models.Game`.
    """
    played: dict[str, set[date]] = defaultdict(set)
    for game in games:
        played[game.home].add(game.date)
        played[game.away].add(game.date)

    features: dict[str, tuple[tuple[str, float], ...]] = {}
    for game in games:
        home_b2b = _played_day_before(played[game.home], game.date)
        away_b2b = _played_day_before(played[game.away], game.date)
        features[game.game_id] = ((B2B, float(home_b2b - away_b2b)),)
    return features


def _played_day_before(dates: set[date], day: date) -> int:
    """Return 1 if ``day``'s eve is among ``dates``, else 0."""
    return int(date.fromordinal(day.toordinal() - 1) in dates)
