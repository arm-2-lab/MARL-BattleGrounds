"""Run package commands with ``python -m marl_battlegrounds --help``.

The command parser loads only the selected operation. Importing this module does
not run a command; module execution returns the command's documented exit code.
Before the command runs, module execution turns on the shared per-user JAX
compile cache unless the caller already chose a cache setting, so a later
command reuses the programs an earlier one compiled
(``marl_battlegrounds.training._launch.default_compilation_cache``; set
``JAX_ENABLE_COMPILATION_CACHE=false`` to turn it off for in-process commands;
detached study workers ignore inherited JAX settings and use the cache the
study declares).
"""

from marl_battlegrounds._cli import main

if __name__ == "__main__":
    import os

    from marl_battlegrounds.training._launch import default_compilation_cache

    os.environ.update(default_compilation_cache(os.environ))
    raise SystemExit(main())
