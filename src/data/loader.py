"""
Load and cache StatsBomb open data, converting to SPADL format.
"""
import pandas as pd
from socceraction.data.statsbomb import StatsBombLoader
import socceraction.spadl as spadl
import socceraction.spadl.statsbomb as statsbomb_spadl


def get_loader() -> StatsBombLoader:
    """Return a StatsBombLoader configured for open (free) data."""
    return StatsBombLoader(getter="remote", creds={"user": "", "passwd": ""})


def get_competition_matches(competition_id: int, season_id: int, loader: StatsBombLoader = None) -> pd.DataFrame:
    """Return all matches for a given competition and season."""
    if loader is None:
        loader = get_loader()
    games = loader.games(competition_id=competition_id, season_id=season_id)
    return games.rename(columns={"game_id": "match_id"})


def load_spadl_actions(game_ids: list[int], loader: StatsBombLoader, games: pd.DataFrame) -> pd.DataFrame:
    """
    Load SPADL actions for each game via the StatsBombLoader.
    Returns a single concatenated DataFrame with a 'match_id' column
    and a 'player_name' column joined from the StatsBomb players data.

    games must contain 'match_id' and 'home_team_id' columns
    (returned by get_competition_matches).
    """
    all_actions = []
    for game_id in game_ids:
        events = loader.events(game_id=game_id)
        home_team_id = games.loc[games["match_id"] == game_id, "home_team_id"].values[0]
        actions = statsbomb_spadl.convert_to_actions(events, home_team_id)
        actions = spadl.add_names(actions)
        actions["match_id"] = game_id

        try:
            players = loader.players(game_id=game_id)[["player_id", "player_name"]].drop_duplicates("player_id")
            actions = actions.merge(players, on="player_id", how="left")
        except Exception:
            pass

        try:
            teams = loader.teams(game_id=game_id)[["team_id", "team_name"]].drop_duplicates("team_id")
            actions = actions.merge(teams, on="team_id", how="left")
        except Exception:
            pass

        all_actions.append(actions)
    return pd.concat(all_actions, ignore_index=True)


def load_labels(actions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute binary scoring/conceding labels for each action.
    scores=1 if the team scores within the next 10 actions.
    concedes=1 if the team concedes within the next 10 actions.
    """
    import socceraction.vaep.labels as lab
    scores = lab.scores(actions, nr_actions=10)
    concedes = lab.concedes(actions, nr_actions=10)
    return scores, concedes
