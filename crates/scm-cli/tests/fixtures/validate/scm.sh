#!/bin/sh
set -eu
[ "$1 $2" = '--json sweep' ] && [ -d "$3" ] || exit 1
shift 3
[ "$1 $2 $3 $4 $5 $6" = '--preset app_baseline --folds 5 --seed 0' ] || exit 1
shift 6
[ "$1 $2 $3 $4 $5" = '--max-threads 1 --time-budget 1h --out' ]
out=$6/sweep
shift 6
case "$FAKE_MODE" in
  g6) metric=accuracy; [ "$*" = '--split cv' ]; set -- "$SCM_CACHE_DIR"/*/spec.json
      [ -f "$1" ]; if grep -q '"onnx"' "$1"; then exit 1; fi ;;
  rmse) metric=rmse; [ "$*" = '--task regression' ] ;;
  accuracy) metric=accuracy; [ "$*" = '--task classification' ] ;;
esac
mkdir -p "$out"
printf '{"task":{"primary_metric":"%s"},"best_trial_id":"%s"}\n' "$metric" "$FAKE_WINNER" > "$out/sweep.json"
trial() {
    printf '{"trial_id":"%s","config":{"family":"%s"},"status":"ok","cv_metrics":{"%s":%s},"cv_metrics_n_folds":{"%s":5}}\n' \
        "$1" "$1" "$metric" "$2" "$metric"
}
{
    family=$FAKE_WINNER
    if [ "$FAKE_MODE" = g6 ]; then trial svc 0.9; family=rf; fi
    trial "$family" "$FAKE_SCORE"
    if [ -n "${FAKE_SECOND:-}" ]; then trial second "$FAKE_SECOND"; fi
    if [ -n "${FAKE_IGNORED:-}" ]; then
        # Better scores that the gate must not count: a failed trial and a 4-fold trial.
        printf '{"trial_id":"failed","config":{"family":"failed"},"status":"failed","cv_metrics":{"%s":%s},"cv_metrics_n_folds":{"%s":5}}\n' "$metric" "$FAKE_IGNORED" "$metric"
        printf '{"trial_id":"four","config":{"family":"four"},"status":"ok","cv_metrics":{"%s":%s},"cv_metrics_n_folds":{"%s":4}}\n' "$metric" "$FAKE_IGNORED" "$metric"
    fi
} > "$out/trials.jsonl"
