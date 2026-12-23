"""Download the 90 trained teams and write the field file that the other scripts read.

Each of the nine methods has ten training runs on Hugging Face, and each run has
one chosen save, picked on the validation maps. This script downloads those 90 saves
(about 0.6 GB) and lists them in FOLDER/field.json:

    python scripts/paper_experiments/tdm_baselines/make_field.py FOLDER

FOLDER/tournament.json names the same teams for the tournament command, which plays
them all and keeps their Elo table:

    XLA_FLAGS=--xla_gpu_deterministic_ops=true \\
        python -m marl_battlegrounds tournament --config FOLDER/tournament.json

To play your own teams with the scripts here, write the same kind of field file by
hand: a JSON list of objects with a unique ``name``, a ``method`` and a ``reference``
that ``load_method`` accepts. The order matters: the team listed first plays as Team A.
"""

import argparse
import csv
import json
from pathlib import Path

import huggingface_hub

# The methods in the paper's order, each with the end of its Hugging Face page's name.
PAGES = {
    "mappo": "recurrent-mappo",
    "ippo": "recurrent-ippo",
    "ff_mappo": "feedforward-mappo",
    "ff_ippo": "feedforward-ippo",
    "happo": "happo",
    "tarmac": "tarmac",
    "qmix": "qmix",
    "pqn_vdn": "pqn-vdn",
    "pqn_iql": "pqn-iql",
}


def chosen_saves(table: Path) -> dict[str, str]:
    """Read which save of each run was chosen on the validation maps.

    Parameters
    ----------
    table : Path
        A page's saves.csv, with the columns ``seed``, ``chosen`` and ``folder``.

    Returns
    -------
    dict of str to str
        Each training seed's chosen folder on the page, in seed order.

    Raises
    ------
    ValueError
        The table is empty, or a seed has no chosen save or more than one.
    """
    with table.open(newline="") as file:
        rows = list(csv.DictReader(file))
    chosen = [row for row in rows if row["chosen"] == "True"]
    folders = {row["seed"]: row["folder"] for row in chosen}
    if (
        not rows
        or len(folders) != len(chosen)
        or set(folders) != {row["seed"] for row in rows}
    ):
        raise ValueError(f"{table} does not choose exactly one save for each seed")
    return dict(sorted(folders.items()))


def tournament_settings(field: list[dict[str, str]], folder: Path) -> dict[str, object]:
    """Return the tournament settings that play the whole field on the test maps.

    Parameters
    ----------
    field : list of dict
        The teams, each with a ``name`` and a ``reference``, a folder in ``folder``.
    folder : Path
        Where the settings file will be kept; its paths are relative to it.

    Returns
    -------
    dict
        Each team's folder by its name, the five test maps, 100 games for every two
        teams, and a seed.
    """
    return {
        "entrants": {
            team["name"]: str(Path(team["reference"]).relative_to(folder))
            for team in field
        },
        "maps": [47, 48, 49, 50, 51],
        "games_per_opponent": 100,
        "seed": 7,
    }


def main() -> None:
    """Download every method's chosen saves, then write the two files last."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("folder", type=Path, help="where to keep the teams")
    folder = parser.parse_args().folder.resolve()
    field: list[dict[str, str]] = []
    for method, page in PAGES.items():
        repository = f"MARL-BattleGrounds/tdm-baselines-{page}"
        saves = chosen_saves(
            Path(huggingface_hub.hf_hub_download(repository, "saves.csv"))
        )
        local = folder / page
        huggingface_hub.snapshot_download(
            repository,
            allow_patterns=[f"{save}/*" for save in saves.values()],
            local_dir=local,
        )
        field += [
            {
                "name": f"{method}-{seed}",
                "method": method,
                "reference": str(local / save),
            }
            for seed, save in saves.items()
        ]
        print(f"{method}: {len(saves)} teams", flush=True)
    files = {"tournament": tournament_settings(field, folder), "field": field}
    for name, content in files.items():
        (folder / f"{name}.json").write_text(json.dumps(content, indent=1) + "\n")
        print(f"Wrote {folder / name}.json")


if __name__ == "__main__":
    main()
