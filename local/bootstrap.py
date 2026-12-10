"""Load local environment settings for the command-line runner."""

from dotenv import load_dotenv

from .warehouse import LOCAL_DIR


def install() -> None:
    load_dotenv(LOCAL_DIR / ".env")
