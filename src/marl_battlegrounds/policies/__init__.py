"""Provide actor actions, permitted policy inputs and built-in controllers.

The actor module assembles submitted actions. The no_shared_obs and shared_obs
modules route each actor's allowed inputs to a policy. The random and scripted
controllers use those inputs; they do not change simulator rules.

For new Team Deathmatch work, use ``"tdm-alpha-v2"``, ``"tdm-beta-v2"``,
``"tdm-gamma-v2"`` and ``"tdm-delta"`` (or ``"random"``): the four newer
scripted controllers find their way around obstacles better. Do not choose
``"tdm-alpha"``, ``"tdm-beta"`` or ``"tdm-gamma"`` for new work; they are
deprecated and kept only to reproduce earlier experiments and the eight
packaged scenarios (whose verified winning lines play against ``"tdm-alpha"``
and ``"tdm-beta"``).

Policy adapters used by evaluation live in evaluation.policy_execution.
Importing this package alone does not load the numerical controller modules.
"""

BUILTIN_POLICY_NAMES = (
    "random",
    "tdm-alpha",
    "tdm-beta",
    "tdm-gamma",
    "tdm-alpha-v2",
    "tdm-beta-v2",
    "tdm-gamma-v2",
    "tdm-delta",
)
"""Registered built-in names accepted by policy() and load_method().

Recommended for new work: ``"random"``, ``"tdm-alpha-v2"``, ``"tdm-beta-v2"``,
``"tdm-gamma-v2"`` and ``"tdm-delta"`` (the four newer scripted controllers
find their way around obstacles better). Deprecated for new work:
``"tdm-alpha"``, ``"tdm-beta"`` and ``"tdm-gamma"``, kept only to reproduce
earlier experiments and the packaged scenarios.
"""
