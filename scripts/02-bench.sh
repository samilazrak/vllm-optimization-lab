#!/usr/bin/env bash
# Étapes 5 et 6 : envoyer le trafic sur un serveur déjà démarré et sauvegarder
# les métriques en JSON.
#
#   ./scripts/02-bench.sh <config> <sharegpt|prefix|long> [concurrence]
#
# <config> ne sert qu'à nommer le fichier de résultat : c'est la clé de jointure
# avec le log de démarrage correspondant, dans collect.py.
#
# Sans [concurrence] : le protocole du livre (10 requêtes en vol, débit plafonné).
# Avec [concurrence] : test de charge. Débit illimité, N requêtes en vol, et
# 4 × N prompts (500 au minimum, 100 pour long ; NUM_PROMPTS pour forcer une
# autre valeur). Le fichier de résultat prend le suffixe -c<N> :
# <config>__sharegpt-c256.json.
#
# RUN_TAG (ex. r2) ajoute un suffixe pour répéter un run sans l'écraser :
# <config>__sharegpt-c256-r2.json.
set -euo pipefail

cd "$(dirname "$0")/.."
CONFIG="${1:?usage: 02-bench.sh <config> <sharegpt|prefix|long>}"
DATASET="${2:?usage: 02-bench.sh <config> <sharegpt|prefix|long>}"
CONCURRENCY="${3:-}"
PORT="${PORT:-8000}"

# Le modèle passé au bench doit correspondre à celui que sert le serveur : c'est
# lui qui détermine le tokenizer utilisé pour compter les tokens.
case "$CONFIG" in
  base) MODEL="${BASE_MODEL:-Qwen/Qwen3-14B}" ;;
  *)    MODEL="${AWQ_MODEL:-Qwen/Qwen3-14B-AWQ}" ;;
esac

if [ -n "$CONCURRENCY" ]; then
  RATE=inf
  MAX_CONC="$CONCURRENCY"
  # Les requêtes longues coûtent ~6× plus cher : un plancher plus bas garde
  # des runs courts aux faibles concurrences.
  MIN_PROMPTS=500
  [ "$DATASET" = "long" ] && MIN_PROMPTS=100
  DEFAULT_PROMPTS=$(( CONCURRENCY * 4 > MIN_PROMPTS ? CONCURRENCY * 4 : MIN_PROMPTS ))
  NUM="${NUM_PROMPTS:-$DEFAULT_PROMPTS}"
  RUN="${CONFIG}__${DATASET}-c${CONCURRENCY}"
else
  MAX_CONC=10
  RUN="${CONFIG}__${DATASET}"
fi
RUN="${RUN}${RUN_TAG:+-$RUN_TAG}"

OUT="results/raw/${RUN}.json"

COMMON=(--backend vllm --base-url "http://localhost:${PORT}"
        --model "$MODEL" --burstiness 1.0
        --percentile-metrics ttft,tpot,itl
        --save-result --result-filename "$OUT")

# Deux charges volontairement différentes, reprises du livre :
#   sharegpt = trafic réaliste, longueurs très dispersées (écart-type > moyenne)
#   prefix   = sonde de cache ; moins de préfixes uniques = signal plus fort
# Et une troisième pour le test des contextes longs :
#   long     = 2 048 tokens d'entrée, 512 de sortie forcés (~2 560 tokens de KV
#              cache par requête, contre ~429 sur ShareGPT) : le cache sature tôt
case "$DATASET" in
  sharegpt)
    ARGS=(--dataset-name sharegpt
          --dataset-path data/ShareGPT_V3_unfiltered_cleaned_split.json
          --num-prompts "${NUM:-2000}" --request-rate "${RATE:-10}"
          --max-concurrency "$MAX_CONC") ;;
  prefix)
    ARGS=(--dataset-name prefix_repetition
          --num-prompts "${NUM:-1000}" --request-rate "${RATE:-5}"
          --max-concurrency "$MAX_CONC"
          --prefix-repetition-num-prefixes 10) ;;
  long)
    ARGS=(--dataset-name random
          --random-input-len 2048 --random-output-len 512 --ignore-eos
          --num-prompts "${NUM:-100}" --request-rate "${RATE:-inf}"
          --max-concurrency "$MAX_CONC") ;;
  *) echo "Dataset inconnu : $DATASET" >&2; exit 1 ;;
esac

echo "Bench $CONFIG / $DATASET${CONCURRENCY:+ / concurrence $CONCURRENCY} → $OUT"
vllm bench serve "${COMMON[@]}" "${ARGS[@]}" | tee "results/raw/${RUN}.console.log"

# Compteurs du serveur après le run (préemptions, requêtes en attente…). Ils sont
# cumulés depuis le démarrage : faire la différence entre deux runs successifs.
curl -sf "http://localhost:${PORT}/metrics" > "results/raw/${RUN}.metrics.txt" || \
  echo "(/metrics indisponible, compteurs non sauvegardés)"

echo
echo "Utilisation GPU pendant ce run (à relancer en parallèle du bench pour être utile) :"
echo "  nvidia-smi --query-gpu=utilization.gpu,memory.used,pstate --format=csv -l 5"
