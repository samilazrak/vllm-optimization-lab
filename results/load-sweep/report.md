# Test de charge (sharegpt)

Généré par `python -m lab.load_report` depuis `results/load-sweep/summary.csv` et les logs serveur.
Débit de requêtes illimité ; nombre de prompts et longueurs : voir `scripts/02-bench.sh`.
Les colonnes « en cours », « en attente » et « KV cache » sont les maxima des
lignes périodiques du log serveur pendant le run (un échantillon toutes les 10 s).

| Config | Concurrence | Run | Débit total (tok/s) | Débit sortie (tok/s) | TTFT moy. (ms) | TTFT p99 (ms) | ITL moy. (ms) | En cours (max) | En attente (max) | KV cache (max) | Préemptions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `base` | 10 | r1 | 440 | 227 | 145 | 253 | 42.2 | 10 | 0 | 7 % | 0 |
| `base` | 64 | r1 | 1 847 | 950 | 334 | 2 230 | 54.5 | 64 | 0 | 39 % | 0 |
| `base` | 170 | r1 | 2 902 | 1 480 | 1 025 | 5 457 | 80.9 | 170 | 0 | 89 % | 0 |
| `base` | 256 | r1 | 3 294 | 1 570 | 4 755 | 10 913 | 103.1 | 255 | 85 | 100 % | 241 |
| `base` | 350 | r1 | 2 950 | 1 411 | 13 069 | 22 166 | 105.5 | 255 | 320 | 100 % | 416 |
| `base` | 512 | r1 | 3 205 | 1 544 | 29 093 | 41 242 | 105.5 | 256 | 395 | 100 % | 597 |
| `awq` | 10 | r1 | 1 243 | 641 | 74 | 262 | 14.9 | 10 | 0 | 3 % | 0 |
| `awq` | 64 | r1 | 3 628 | 1 869 | 280 | 2 155 | 29.1 | 64 | 0 | 14 % | 0 |
| `awq` | 170 | r1 | 4 278 | 2 181 | 847 | 4 572 | 62.4 | 170 | 0 | 33 % | 0 |
| `awq` | 256 | r1 | 4 318 | 2 059 | 1 460 | 8 083 | 102.2 | 256 | 59 | 48 % | 0 |
| `awq` | 350 | r1 | 4 007 | 1 921 | 8 700 | 13 059 | 107.9 | 256 | 287 | 49 % | 0 |
| `awq` | 512 | r1 | 4 154 | 2 000 | 22 313 | 30 207 | 113.0 | 256 | 292 | 51 % | 0 |
| `tuned` | 10 | r1 | 1 245 | 641 | 75 | 262 | 14.9 | 10 | 0 | 3 % | 0 |
| `tuned` | 64 | r1 | 3 826 | 1 971 | 281 | 1 837 | 27.3 | 64 | 0 | 14 % | 0 |
| `tuned` | 170 | r1 | 4 504 | 2 294 | 852 | 3 960 | 58.5 | 169 | 0 | 32 % | 0 |
| `tuned` | 256 | r1 | 4 310 | 2 059 | 1 514 | 7 661 | 102.2 | 255 | 126 | 46 % | 0 |
| `tuned` | 350 | r1 | 3 980 | 1 905 | 2 141 | 10 958 | 143.3 | 349 | 45 | 64 % | 0 |
| `tuned` | 512 | r1 | 3 780 | 1 821 | 3 112 | 16 380 | 229.4 | 509 | 384 | 95 % | 0 |

![load-throughput](../../figures/load-throughput.png)

![load-ttft](../../figures/load-ttft.png)

![load-itl](../../figures/load-itl.png)
