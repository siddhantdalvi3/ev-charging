from __future__ import annotations

from rich.console import Console
import typer

from ev_demand.config import get_settings
from ev_demand.data_sources.demand_ingest import DemandIngestionError
from ev_demand.data_sources.demand_ingest import ingest_public_demand
from ev_demand.data_sources.weather_ingest import ingest_weather_history
from ev_demand.pipeline import persist_training_frame, predict_horizon, train_and_evaluate

app = typer.Typer(help="EV charging demand forecasting workflow.")
console = Console()


@app.command("pull-data")
def pull_data() -> None:
    """Ingest public demand labels + weather history and persist processed training frame."""

    settings = get_settings()

    console.print("[bold cyan]Pulling public demand labels...[/bold cyan]")
    try:
        demand = ingest_public_demand(settings)
    except DemandIngestionError as exc:
        console.print(f"[bold red]Data ingestion failed:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    start_date = demand["ds"].min().date()
    end_date = demand["ds"].max().date()

    console.print(
        "[bold cyan]Fetching historical weather for"
        f" {len(settings.region_coordinates)} regions ({start_date} to {end_date})...[/bold cyan]"
    )
    try:
        weather = ingest_weather_history(
            settings=settings,
            start_date=start_date,
            end_date=end_date,
        )
    except Exception as exc:
        console.print(f"[bold red]Weather ingestion failed:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    training = persist_training_frame(settings=settings,
                                      demand_frame=demand,
                                      weather_frame=weather)

    console.print(
        "[bold green]Data pull complete.[/bold green] "
        f"Demand rows={len(demand):,}, weather rows={len(weather):,}, training rows={len(training):,}."
    )


@app.command("train")
def train(holdout_days: int = typer.Option(30, min=7, max=180)) -> None:
    """Train Prophet + residual models and write holdout metrics."""

    settings = get_settings()
    try:
        metrics, holdout = train_and_evaluate(settings=settings,
                                              holdout_days=holdout_days)
    except FileNotFoundError as exc:
        console.print(f"[bold red]Training failed:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    if metrics.empty:
        console.print(
            "[bold yellow]No models trained.[/bold yellow] "
            "Check whether each region has enough history and non-null regressors. "
            "For yearly or coarse-grain data, try a smaller holdout like --holdout-days 7."
        )
        return

    console.print("[bold green]Training complete.[/bold green]")
    console.print(metrics.to_string(index=False))
    console.print(f"Saved holdout predictions: {len(holdout):,} rows")


@app.command("predict")
def predict(horizon_days: int = typer.Option(30, min=1, max=180)) -> None:
    """Generate forecast for the next horizon days using trained artifacts."""

    settings = get_settings()
    try:
        forecast = predict_horizon(settings=settings,
                                   horizon_days=horizon_days)
    except FileNotFoundError as exc:
        console.print(f"[bold red]Forecast failed:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc
    except Exception as exc:
        console.print(f"[bold red]Forecast failed:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    console.print(
        "[bold green]Forecast complete.[/bold green] "
        f"Generated {len(forecast):,} rows across {forecast['region'].nunique()} regions."
    )


def main() -> None:
    app()


if __name__ == "__main__":
    main()
