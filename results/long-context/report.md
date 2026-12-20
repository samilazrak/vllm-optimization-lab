# Test de charge (long)

Généré par `python -m lab.load_report` depuis `results/long-context/summary.csv` et les logs serveur.
Débit de requêtes illimité ; nombre de prompts et longueurs : voir `scripts/02-bench.sh`.
Les colonnes « en cours », « en attente » et « KV cache » sont les maxima des
lignes périodiques du log serveur pendant le run (un échantillon toutes les 10 s).

| Config | Concurrence | Run | Débit total (tok/s) | Débit sortie (tok/s) | TTFT moy. (ms) | TTFT p99 (ms) | ITL moy. (ms) | En cours (max) | En attente (max) | KV cache (max) | Préemptions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `base` | 8 | r1 | 789 | 158 | 1 113 | 2 446 | 46.9 | 8 | 0 | 25 % | 0 |
| `base` | 16 | r1 | 1 280 | 256 | 1 426 | 4 891 | 54.7 | 16 | 8 | 49 % | 0 |
| `base` | 32 | r1 | 1 990 | 398 | 2 310 | 9 923 | 73.1 | 32 | 13 | 100 % | 4 |
| `base` | 64 | r1 | 1 989 | 398 | 33 158 | 52 043 | 82.0 | 38 | 54 | 100 % | 55 |
| `base` | 128 | r1 | 2 053 | 411 | 102 812 | 134 773 | 82.9 | 38 | 97 | 100 % | 107 |
| `awq` | 8 | r1 | 1 773 | 355 | 1 417 | 2 636 | 19.2 | 8 | 1 | 10 % | 0 |
| `awq` | 16 | r1 | 2 417 | 483 | 1 704 | 5 357 | 28.0 | 16 | 11 | 20 % | 0 |
| `awq` | 32 | r1 | 3 095 | 619 | 2 616 | 10 887 | 46.5 | 32 | 6 | 39 % | 0 |
| `awq` | 64 | r1 | 3 372 | 674 | 4 151 | 22 220 | 86.6 | 64 | 53 | 81 % | 0 |
| `awq` | 128 | r1 | 3 031 | 606 | 36 823 | 86 447 | 131.6 | 93 | 109 | 100 % | 84 |
| `tuned` | 8 | r1 | 1 767 | 353 | 2 027 | 2 667 | 18.0 | 8 | 3 | 10 % | 0 |
| `tuned` | 16 | r1 | 2 410 | 482 | 3 021 | 5 195 | 25.3 | 16 | 0 | 20 % | 0 |
| `tuned` | 32 | r1 | 3 134 | 627 | 4 585 | 10 470 | 42.1 | 32 | 12 | 40 % | 0 |
| `tuned` | 64 | r1 | 3 492 | 698 | 6 102 | 21 249 | 79.8 | 64 | 54 | 81 % | 0 |
| `tuned` | 128 | r1 | 3 183 | 637 | 34 617 | 83 341 | 125.6 | 97 | 97 | 100 % | 92 |

![long-throughput](../../figures/long-throughput.png)

![long-ttft](../../figures/long-ttft.png)

![long-itl](../../figures/long-itl.png)
