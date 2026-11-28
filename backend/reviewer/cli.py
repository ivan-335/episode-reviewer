import json
from pathlib import Path

import typer
from rich import print
from rich.table import Table

app = typer.Typer(no_args_is_help=True, add_completion=False)
eval_app = typer.Typer(no_args_is_help=True, help="Evaluation: inject defects, run & score against GT.")
app.add_typer(eval_app, name="eval")


def fmt_tc(t: float) -> str:
    return f"{int(t // 60):02d}:{t % 60:05.2f}"


def show(result: dict) -> None:
    tb = Table("time", "category", "sev", "conf", "description", "detector")
    for i in result["issues"]:
        tb.add_row(fmt_tc(i["timecode"]), i["category"], i["severity"], f"{i['confidence']:.2f}", i["description"],
                   i["detector"])  # fmt: skip
    print(tb)
    print({k: v for k, v in result.items() if k in ("timing", "candidates", "model", "vlm")})


@app.command()
def review(video: Path, out: Path = typer.Option(None, "-o"), vlm: str = typer.Option(None),
           model: str = typer.Option(None)):  # fmt: skip
    """Review one episode end-to-end and print the issues."""
    from reviewer import pipeline
    from reviewer.config import settings
    from reviewer.vlm import client

    if vlm:
        settings.vlm_backend = vlm
    if model:
        settings.vlm_model = model
    result = pipeline.review(video, progress=lambda s, p: print(f"[dim]{p:4.0%} {s}[/dim]"))
    result["vlm"] = dict(client.stats)
    show(result)
    if out:
        out.write_text(json.dumps(result, indent=2))


@app.command()
def stages(video: Path, until: str = typer.Option(None), no_cache: list[str] = typer.Option([])):
    """Run (or load from cache) the stages only; print a summary per stage."""
    from reviewer import pipeline

    ctx = pipeline.run_stages(video, until=until, no_cache=set(no_cache))
    for name, res in ctx.results.items():
        summary = {k: (len(v) if isinstance(v, (list, dict)) else v) for k, v in res.items()}
        print(f"[bold]{name}[/bold] {summary}")


@app.command()
def candidates(video: Path):
    """Run stages + detectors (no verifier) and print every candidate."""
    from reviewer import detectors, pipeline

    ctx = pipeline.run_stages(video)
    for c in sorted(detectors.run_all(ctx), key=lambda c: c.t):
        print(f"{fmt_tc(c.t)} {c.score:.2f} [cyan]{c.category}/{c.subtype}[/cyan] {c.detector}: {c.claim} {c.numbers}")


@app.command()
def baseline(video: Path, out: Path = typer.Option(None, "-o")):
    """B0: the 'whole video → VLM + prompt' approach, for comparison."""
    from reviewer import baseline as b0

    result = b0.review(video)
    show(result)
    if out:
        out.write_text(json.dumps(result, indent=2))


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8000):
    import uvicorn

    uvicorn.run("reviewer.api.app:app", host=host, port=port)


@eval_app.command("inject")
def inject(video: Path, seed: int = 0, out_dir: Path = typer.Option(None, "-o"), n: int = 3):
    """Make a defective copy of a clean clip + exact ground truth."""
    from reviewer.eval import inject as inj
    from reviewer.config import settings

    out_dir = out_dir or settings.data_dir / "injected"
    v, gt = inj.inject(video, seed, out_dir, n)
    print(f"wrote {v} and {gt}")


@eval_app.command("run")
def eval_run(gt_dir: Path = typer.Option(None, "--gt"), tag: str = typer.Option("run"),
             only: str = typer.Option(None, help="substring filter on episode name"),
             baseline_mode: bool = typer.Option(False, "--baseline")):  # fmt: skip
    """Review every GT episode, match against notes, write report + leaderboard row."""
    from reviewer.eval import run as er

    er.run(gt_dir, tag, only, baseline_mode)


if __name__ == "__main__":
    app()
