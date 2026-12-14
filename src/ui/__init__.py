"""Streamlit entry point, imported lazily so serving adapters work without the UI extra."""


def main() -> None:
    from src.ui.app import main as run_app
    run_app()


__all__ = ["main"]
