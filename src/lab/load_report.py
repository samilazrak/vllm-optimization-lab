"""Rapport d'un test de charge : results/<campagne>/ → report.md + trois figures.

Le summary.csv donne ce que voit le client (débit, TTFT, ITL). Ce module y ajoute
ce que voit le serveur pendant chaque run, pour expliquer les courbes :
  - requêtes en cours et en attente, remplissage du KV cache : lignes périodiques
    du log serveur (<config>.startup.log), filtrées sur la fenêtre du run ;
  - préemptions : compteur /metrics sauvegardé après chaque run, cumulé depuis
    le démarrage du serveur, d'où la différence avec le run précédent.

Les répétitions (suffixe -r2, -r3 posé par RUN_TAG) sont moyennées : tableau des
moyennes avec l'écart min-max, barres d'erreur sur les figures.

    PYTHONPATH=src python -m lab.load_report
    RESULTS_DIR=results/long-context FIG_PREFIX=long PYTHONPATH=src python -m lab.load_report
"""

from __future__ import annotations

import csv
import json
import os
import re
from collections import defaultdict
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
FIG_PREFIX = os.environ.get("FIG_PREFIX", "load")

CONFIG_ORDER = ["base", "awq", "tuned", "awq512"]
TAG = re.compile(r"-(r\d+)$")

# Exemple : "INFO 12-19 15:38:03 [loggers.py:310] Engine 000: ... Running: 9 reqs,
# Waiting: 0 reqs, GPU KV cache usage: 1.5%"
LOG_LINE = re.compile(
    r"INFO (\d\d-\d\d \d\d:\d\d:\d\d) .*Running: (\d+) reqs, Waiting: (\d+) reqs, "
    r"GPU KV cache usage: ([\d.]+)%"
)
PREEMPTIONS = re.compile(r"^vllm:num_preemptions_total\{.*\} ([\d.e+]+)$", re.MULTILINE)


def run_tag(run_id: str) -> str:
    """Le run d'origine n'a pas de suffixe : c'est la répétition r1."""
    match = TAG.search(run_id)
    return match[1] if match else "r1"


def load_rows() -> list[dict[str, str]]:
    if not SUMMARY.exists():
        raise SystemExit(f"{SUMMARY} absent : lancer d'abord RESULTS_DIR={RESULTS} make collect.")
    with SUMMARY.open() as handle:
        rows = list(csv.DictReader(handle))
    return sorted(
        rows,
        key=lambda r: (
            CONFIG_ORDER.index(r["config"]) if r["config"] in CONFIG_ORDER else 99,
            run_tag(r["run_id"]),
            int(r["max_concurrency"]),
        ),
    )


def server_samples(config: str, tag: str, year: int) -> list[tuple[datetime, int, int, float]]:
    log = RAW / (f"{config}.startup.log" if tag == "r1" else f"{config}-{tag}.startup.log")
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
    cache: dict[tuple[str, str], list[tuple[datetime, int, int, float]]] = {}
    previous_total: dict[tuple[str, str], float] = {}

    for row in rows:
        # Un serveur par (config, répétition) : c'est la clé du log et du compteur.
        key = (row["config"], run_tag(row["run_id"]))
        bench = RAW / f"{row['run_id']}.json"
        # Le champ "date" du JSON est écrit à la fin du run : la fenêtre du run
        # est donc [date - duration, date].
        end = None
        if bench.exists():
            raw_date = json.loads(bench.read_text()).get("date")
            if raw_date:
                end = datetime.strptime(raw_date, "%Y%m%d-%H%M%S")
        if key not in cache:
            cache[key] = server_samples(*key, end.year if end else datetime.now().year)

        window = []
        if end is not None:
            start = end - timedelta(seconds=float(row["duration"]))
            window = [s for s in cache[key] if start <= s[0] <= end]

        total = preemptions_total(row["run_id"])
        preempted = None
        if total is not None:
            preempted = total - previous_total.get(key, 0.0)
            previous_total[key] = total

        enriched.append(
            {
                **row,
                "tag": key[1],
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
        "| Config | Concurrence | Run | Débit total (tok/s) | Débit sortie (tok/s) "
        "| TTFT moy. (ms) | TTFT p99 (ms) | ITL moy. (ms) | En cours (max) "
        "| En attente (max) | KV cache (max) | Préemptions |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        kv = "n/a" if r["max_kv_pct"] is None else f"{r['max_kv_pct']:.0f} %"
        lines.append(
            f"| `{r['config']}` | {r['max_concurrency']} | {r['tag']} "
            f"| {fmt(r['total_token_throughput'])} "
            f"| {fmt(r['output_throughput'])} | {fmt(r['mean_ttft_ms'])} "
            f"| {fmt(r['p99_ttft_ms'])} | {fmt(r['mean_itl_ms'], 1)} "
            f"| {fmt(r['max_running'])} | {fmt(r['max_waiting'])} | {kv} "
            f"| {fmt(r['preemptions'])} |"
        )
    return "\n".join(lines)


def groups(rows: list[dict[str, object]], key: str) -> dict[tuple[str, int], list[float]]:
    """Valeurs de `key` par (config, concurrence), toutes répétitions confondues."""
    grouped: dict[tuple[str, int], list[float]] = defaultdict(list)
    for r in rows:
        if r[key] not in ("", None):
            grouped[(str(r["config"]), int(r["max_concurrency"]))].append(float(r[key]))
    return grouped


def spread(values: list[float], digits: int = 0) -> str:
    mean = sum(values) / len(values)
    if len(values) == 1:
        return fmt(mean, digits)
    return f"{fmt(mean, digits)} ({fmt(min(values), digits)} à {fmt(max(values), digits)})"


def table_means(rows: list[dict[str, object]]) -> str | None:
    """Moyennes sur les répétitions, avec l'écart min-max. None s'il n'y en a pas."""
    tps = groups(rows, "total_token_throughput")
    if all(len(v) == 1 for v in tps.values()):
        return None
    ttft, itl = groups(rows, "mean_ttft_ms"), groups(rows, "mean_itl_ms")
    lines = [
        "| Config | Concurrence | Runs | Débit total (tok/s) | TTFT moy. (ms) | ITL moy. (ms) |",
        "|---|---|---|---|---|---|",
    ]
    order = sorted(
        tps, key=lambda k: (CONFIG_ORDER.index(k[0]) if k[0] in CONFIG_ORDER else 99, k[1])
    )
    for k in order:
        lines.append(
            f"| `{k[0]}` | {k[1]} | {len(tps[k])} | {spread(tps[k])} "
            f"| {spread(ttft.get(k, []) or [0])} | {spread(itl.get(k, []) or [0], 1)} |"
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
    grouped = groups(rows, key)
    for config in CONFIG_ORDER:
        xs = sorted(c for (cfg, c) in grouped if cfg == config)
        if not xs:
            continue
        values = [grouped[(config, x)] for x in xs]
        means = [sum(v) / len(v) for v in values]
        # Barres d'erreur min-max, visibles seulement là où il y a des répétitions.
        low = [m - min(v) for m, v in zip(means, values, strict=True)]
        high = [max(v) - m for m, v in zip(means, values, strict=True)]
        axes.errorbar(xs, means, yerr=[low, high], marker="o", capsize=3, label=config)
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
    datasets = sorted({str(r["dataset"]).split("-c")[0] for r in rows})
    figures = [
        figure(
            rows,
            "total_token_throughput",
            "Débit total (tok/s)",
            "Débit selon la charge",
            f"{FIG_PREFIX}-throughput.png",
        ),
        figure(
            rows,
            "mean_ttft_ms",
            "TTFT moyen (ms, échelle log)",
            "Attente avant le premier token",
            f"{FIG_PREFIX}-ttft.png",
            log_scale=True,
        ),
        figure(
            rows,
            "mean_itl_ms",
            "ITL moyen (ms)",
            "Temps entre deux tokens",
            f"{FIG_PREFIX}-itl.png",
        ),
    ]

    sections = [
        f"# Test de charge ({', '.join(datasets)})",
        "",
        f"Généré par `python -m lab.load_report` depuis `{SUMMARY}` et les logs serveur.",
        "Débit de requêtes illimité ; nombre de prompts et longueurs : voir `scripts/02-bench.sh`.",
        "Les colonnes « en cours », « en attente » et « KV cache » sont les maxima des",
        "lignes périodiques du log serveur pendant le run (un échantillon toutes les 10 s).",
        "",
    ]
    means = table_means(rows)
    if means:
        sections += ["## Moyennes sur les répétitions", "", means, "", "## Tous les runs", ""]
    sections += [table(rows), ""]
    for path in figures:
        sections += [f"![{path.stem}](../../{path})", ""]

    REPORT.write_text("\n".join(sections))
    print(f"{REPORT} écrit ({len(rows)} run(s)), figures dans {FIGURES}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
