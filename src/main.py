"""Entry point — launch GUI by default, or CLI if subcommand given."""
from __future__ import annotations

import sys


def main():
    # If first arg is a known CLI subcommand, use CLI mode
    cli_commands = {"run", "models"}
    if len(sys.argv) > 1 and sys.argv[1] in cli_commands:
        from .cli import cli_main
        cli_main(sys.argv[1:])
    else:
        from .gui import gui_main
        gui_main()


if __name__ == "__main__":
    main()
