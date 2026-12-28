"""``paravit share`` and ``paravit receive``: the same web on another machine (docs/portatil.md)."""
from __future__ import annotations

from pathlib import Path
from typing import Optional
from zipfile import BadZipFile

import typer
from rich.progress import BarColumn, DownloadColumn, Progress, TimeRemainingColumn, TransferSpeedColumn

from src.cli_common import console

ROOT = Path(__file__).resolve().parents[1]


def _fail(err: Exception) -> typer.Exit:
    console.print(f"[red]{err}[/red]")
    return typer.Exit(1)


def share(
    zip_: Optional[Path] = typer.Option(None, "--zip", help="Write a .zip for a USB stick instead of waiting for the other machine."),
    photos: bool = typer.Option(True, "--photos/--no-photos", help="Take the few photos of the datasets that the web shows."),
    port: int = typer.Option(8601, help="Port of this machine that the other one asks."),
) -> None:
    """Offer another clone what the web shows and GitHub does not have (run `paravit receive` there)."""
    from src.log_storage import human
    from src.portable import bundle
    from src.portable import share as s
    console.print("Looking for what is not in GitHub...")
    try:
        files = bundle.collect(ROOT, photos)
        entries = s.listing(files)
    except (bundle.CannotShare, OSError) as err:
        raise _fail(err)
    total = f"{len(entries)} files, {human(sum(e.size for e in entries))}"
    if zip_ is not None:
        console.print(f"Writing {total}...")
        try:
            s.write_zip(files, entries, zip_)
        except OSError as err:
            raise _fail(err)
        console.print(f"[green]{zip_}[/green]. On the other machine: ./paravit receive {zip_.name}")
        return
    code = s.new_code()
    try:
        server = s.Server(files, entries, code, port=port)
    except OSError as err:
        raise _fail(err)
    address = s.local_address() + ("" if port == s.PORT else f":{port}")
    console.print(f"Ready: {total}. On the other machine, on the same network:\n\n"
                  f"  [bold]./paravit receive {address} {code}[/bold]\n\nCtrl+C to close.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        console.print(f"Closed. Files sent: {server.sent}")
    finally:
        server.server_close()


def receive(
    source: str = typer.Argument(help="Address that `paravit share` shows, or the .zip it wrote."),
    code: Optional[str] = typer.Argument(None, help="Code that `paravit share` shows (not for a .zip)."),
) -> None:
    """Bring to this clone what `paravit share` offers on another machine: only what is missing."""
    from src.portable import receive as r
    if source.lower().endswith(".zip"):
        origin: r.Source = r.Zip(Path(source))
    elif code is None:
        raise typer.BadParameter("the code that `paravit share` shows is missing")
    else:
        try:
            origin = r.Network(source, code)
        except r.CannotReceive as err:
            raise _fail(err)
    try:
        with Progress("{task.description}", BarColumn(), DownloadColumn(), TransferSpeedColumn(), TimeRemainingColumn(),
                      console=console) as bar:
            task = bar.add_task("Comparing", total=None)
            result = r.receive(origin, ROOT, lambda n, size: bar.update(task, description=f"{n} files", total=size),
                               lambda n: bar.advance(task, n))
    except (r.CannotReceive, OSError, BadZipFile) as err:
        raise _fail(err)
    console.print(f"[green]Done:[/green] {result.new} new, {result.same} already here.")
    if result.kept:
        console.print(f"{len(result.kept)} files of runs were already here with another content and stay as they were, "
                      f"for example {result.kept[0]}")
    if result.changed:
        console.print(f"[yellow]{len(result.changed)} files changed there while they were being copied, for example "
                      f"{result.changed[0]}. To bring them: open `paravit share` again there, and repeat this.[/yellow]")
    if result.refused:
        console.print(f"[yellow]{len(result.refused)} files were left out: they are not of a kind that is shared.[/yellow]")
    console.print("Now: [bold]./paravit web[/bold]")
