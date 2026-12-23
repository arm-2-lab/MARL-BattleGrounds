"""Scripted Team Deathmatch bots, newer obstacle-navigating and deprecated versions.

Recommended for new Team Deathmatch work: ``tdm-alpha-v2``, ``tdm-beta-v2``,
``tdm-gamma-v2`` and ``tdm-delta`` in ``fast_bots.py``, which find their way
around obstacles better using precomputed corner-graph navigation.

Deprecated for new work: ``tdm-alpha``, ``tdm-beta`` and ``tdm-gamma`` (in
``alpha.py``, ``beta.py`` and ``gamma.py``). Do not choose them for new
experiments; they remain unchanged only to reproduce earlier experiments and
the eight packaged scenarios (whose verified winning lines play against
``tdm-alpha`` and ``tdm-beta``). Kept free of eager imports so importing one
bot does not pull in others.
"""
