"""Rapport du test de charge : results/load-sweep/ → report.md + trois figures.

Le summary.csv donne ce que voit le client (débit, TTFT, ITL). Ce module y ajoute
ce que voit le serveur pendant chaque run, pour expliquer les courbes :
  - requêtes en cours et en attente, remplissage du KV cache : lignes périodiques
    du log serveur (<config>.startup.log), filtrées sur la fenêtre du run ;
  - préemptions : compteur /metrics sauvegardé après chaque run, cumulé depuis
    le démarrage du serveur, d'où la différence avec le run précédent.

    PYTHONPATH=src python -m lab.load_report
"""

from __future__ import annotations

import csv
import json
import os
import re
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (backend à fixer avant l'import)

RESULTS = Path(os.environ.get("RESULTS_DIR", "results/load-sweep"))
RAW = RESULTS / "raw"
SUMMARY = RESULTS / "summary.csv"
REPORT = RESULTS / "report.md"
FIGURES = Path("figures")

CONFIG_ORDER = ["base", "awq", "tuned"]

# Exemple : "INFO 12-19 15:38:03 [loggers.py:310] Engine 000: ... Running: 9 reqs,
# Waiting: 0 reqs, GPU KV cache usage: 1.5%"
LOG_LINE = re.compile(
    r"INFO (\d\d-\d\d \d\d:\d\d:\d\d) .*Running: (\d+) reqs, Waiting: (\d+) reqs, "
    r"GPU KV cache usage: ([\d.]+)%"
)
PREEMPTIONS = re.compile(r"^vllm:num_preemptions_total\{.*\} ([\d.e+]+)$", re.MULTILINE)


def load_rows() -> list[dict[str, str]]:
    if not SUMMARY.exists():
        raise SystemExit(f"{SUMMARY} absent : lancer d'abord RESULTS_DIR={RESULTS} make collect.")
    with SUMMARY.open() as handle:
        rows = list(csv.DictReader(handle))
    return sorted(
        rows,
        key=lambda r: (
            CONFIG_ORDER.index(r["config"]) if r["config"] in CONFIG_ORDER else 99,
            int(r["max_concurrency"]),
        ),
    )


def server_samples(config: str, year: int) -> list[tuple[datetime, int, int, float]]:
    log = RAW / f"{config}.startup.log"
    if not log.exists():
        return []
    samples = []
    for match in LOG_LINE.finditer(log.read_text(errors="replace")):
        stamp = datetime.strptime(f"{year}-{match[1]}", "%Y-%m-%d %H:%M:%S")
        samples.append((stamp, int(match[2]), int(match[3]), float(match[4])))
    return samples


def preemptions_total(run_id: str) -> float | None:
    path = RAW / f"{run_id}.metrics.txt"
    if not path.exists():
        return None
    match = PREEMPTIONS.search(path.read_text())
    return float(match[1]) if match else None


def enrich(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    enriched: list[dict[str, object]] = []
    cache: dict[str, list[tuple[datetime, int, int, float]]] = {}
    previous_total: dict[str, float] = {}

    for row in rows:
        config = row["config"]
        bench = RAW / f"{row['run_id']}.json"
        # Le champ "date" du JSON est écrit à la fin du run : la fenêtre du run
        # est donc [date - duration, date].
        end = None
        if bench.exists():
            raw_date = json.loads(bench.read_text()).get("date")
            if raw_date:
                end = datetime.strptime(raw_date, "%Y%m%d-%H%M%S")
        if config not in cache:
            cache[config] = server_samples(config, end.year if end else datetime.now().year)

        window = []
        if end is not None:
            start = end - timedelta(seconds=float(row["duration"]))
            window = [s for s in cache[config] if start <= s[0] <= end]

        total = preemptions_total(row["run_id"])
        preempted = None
        if total is not None:
            preempted = total - previous_total.get(config, 0.0)
            previous_total[config] = total

        enriched.append(
            {
                **row,
                "max_running": max((s[1] for s in window), default=None),
                "max_waiting": max((s[2] for s in window), default=None),
                "max_kv_pct": max((s[3] for s in window), default=None),
                "preemptions": preempted,
            }
        )
    return enriched


def fmt(value: object, digits: int = 0) -> str:
    if value is None or value == "":
        return "n/a"
    return f"{float(value):,.{digits}f}".replace(",", " ")


def table(rows: list[dict[str, object]]) -> str:
    lines = [
        "| Config | Concurrence | Débit total (tok/s) | Débit sortie (tok/s) | TTFT moy. (ms) "
        "| TTFT p99 (ms) | ITL moy. (ms) | En cours (max) | En attente (max) "
        "| KV cache (max) | Préemptions |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        kv = "n/a" if r["max_kv_pct"] is None else f"{r['max_kv_pct']:.0f} %"
        lines.append(
            f"| `{r['config']}` | {r['max_concurrency']} | {fmt(r['total_token_throughput'])} "
            f"| {fmt(r['output_throughput'])} | {fmt(r['mean_ttft_ms'])} "
            f"| {fmt(r['p99_ttft_ms'])} | {fmt(r['mean_itl_ms'], 1)} "
            f"| {fmt(r['max_running'])} | {fmt(r['max_waiting'])} | {kv} "
            f"| {fmt(r['preemptions'])} |"
        )
    return "\n".join(lines)


def figure(
    rows: list[dict[str, object]],
    key: str,
    ylabel: str,
    title: str,
    name: str,
    log_scale: bool = False,
) -> Path:
    fig, axes = plt.subplots(figsize=(7.5, 4.5))
    for config in CONFIG_ORDER:
        points = [
            (int(r["max_concurrency"]), float(r[key]))
            for r in rows
            if r["config"] == config and r[key] not in ("", None)
        ]
        if points:
            xs, ys = zip(*points, strict=True)
            axes.plot(xs, ys, marker="o", label=config)
    axes.set_xlabel("Requêtes simultanées (--max-concurrency)")
    axes.set_ylabel(ylabel)
    axes.set_title(title)
    if log_scale:
        axes.set_yscale("log")
    axes.grid(alpha=0.3)
    axes.legend()
    fig.tight_layout()
    path = FIGURES / name
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def main() -> int:
    rows = enrich(load_rows())
    FIGURES.mkdir(exist_ok=True)
    figures = [
        figure(
            rows,
            "total_token_throughput",
            "Débit total (tok/s)",
            "Débit selon la charge",
            "load-throughput.png",
        ),
        figure(
            rows,
            "mean_ttft_ms",
            "TTFT moyen (ms, échelle log)",
            "Attente avant le premier token",
            "load-ttft.png",
            log_scale=True,
        ),
        figure(rows, "mean_itl_ms", "ITL moyen (ms)", "Temps entre deux tokens", "load-itl.png"),
    ]

    sections = [
        "# Test de charge",
        "",
        f"Généré par `python -m lab.load_report` depuis `{SUMMARY}` et les logs serveur.",
        "ShareGPT, débit de requêtes illimité, 4 × N prompts (500 au minimum).",
        "Les colonnes « en cours », « en attente » et « KV cache » sont les maxima des",
        "lignes périodiques du log serveur pendant le run (un échantillon toutes les 10 s).",
        "",
        table(rows),
        "",
    ]
    for path in figures:
        sections += [f"![{path.stem}](../../{path})", ""]

    REPORT.write_text("\n".join(sections))
    print(f"{REPORT} écrit ({len(rows)} run(s)), figures dans {FIGURES}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
