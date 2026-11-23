"""My Assistant: asistente que propone enviar correos, crear eventos y mandar WhatsApps."""


def main() -> None:
    """Entrada del script ``my-assistant`` (definido en ``pyproject.toml``); delega en la CLI."""
    import sys

    from my_assistant.cli import main as cli_main

    sys.exit(cli_main())
