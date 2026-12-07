from __future__ import annotations

import logging

import typer
from rich.console import Console
from rich.logging import RichHandler
from rich.table import Table

from .config import Settings
from .pipeline import run_pipeline

app = typer.Typer(add_completion=False, help="Long-form video in, vertical short-form clips out.")
console = Console()


@app.command()
def make(
    url: str = typer.Argument(..., help="YouTube URL"),
    clips: int = typer.Option(5, "--clips", "-n", help="How many clips to cut"),
    min_len: float = typer.Option(20, help="Shortest clip, seconds"),
    max_len: float = typer.Option(59, help="Longest clip, seconds"),
    no_captions: bool = typer.Option(False, help="Skip burned-in captions"),
    verbose: bool = typer.Option(False, "-v"),
) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        handlers=[RichHandler()],
        format="%(message)s",
    )
    s = Settings(num_clips=clips, min_clip_seconds=min_len, max_clip_seconds=max_len)
    outputs = run_pipeline(url, s, captions=not no_captions)
    table = Table("#", "file")
    for i, p in enumerate(outputs, 1):
        table.add_row(str(i), str(p))
    console.print(table)


if __name__ == "__main__":
    app()
