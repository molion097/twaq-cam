#!/usr/bin/env bash
# Run measurement jobs of the AirQuality app on a phone over adb (wireless or USB), one lane per phone (flock), pull
# results back and report what is installed. MUTE_MEDIA=1 mutes the media volume during the run and restores it after.
# Every job starts a fresh app process (am start -S) and is judged ONLY by its line in results/gate.log on the phone.
# usage: app/phone_run.sh <adb serial> <model run_id> <set> [jobs...]   (results under $AQ_RESULTS or <repo>/results)
#   jobs: cpu-<input> with input tensor | jpeg (native decoder) | jpegdart | latency; the model runs on LiteRT's CPU
#   default: cpu-tensor cpu-jpeg cpu-jpegdart cpu-latency
set -uo pipefail
export PATH=$HOME/Android/Sdk/platform-tools:$PATH
S="$1"; MODEL="$2"; SET="$3"; shift 3
JOBS=("$@"); [ ${#JOBS[@]} -eq 0 ] && JOBS=(cpu-tensor cpu-jpeg cpu-jpegdart cpu-latency)
PKG=tw.edu.ntust.airquality_app
FILES=/sdcard/Android/data/$PKG/files
HERE="$(cd "$(dirname "$0")" && pwd)"; LOCAL="${AQ_RESULTS:-$HERE/../results}/phone"
LOCK="$HOME/airquality-phone.lock"
a() { flock "$LOCK" adb -s "$S" "$@"; }

if [ "${MUTE_MEDIA:-0}" = 1 ]; then
  VOL=$(a shell cmd media_session volume --stream 3 --get | tr -d '\r' | grep -oE 'volume is [0-9]+' | grep -oE '[0-9]+$')
  a shell cmd media_session volume --stream 3 --set 0 > /dev/null && echo "media volume muted (was ${VOL:-unknown})"
  [ -n "$VOL" ] && trap 'a shell cmd media_session volume --stream 3 --set "$VOL" > /dev/null; echo "media volume restored to $VOL"' EXIT
fi
a shell "mkdir -p $FILES/models $FILES/batch"  # results/ is made by the app itself: Android 17 denies app writes into a folder adb created
a push "$LOCAL/models/$MODEL.tflite" "$LOCAL/models/$MODEL.json" "$FILES/models/" > /dev/null
a shell "[ -d $FILES/batch/$SET ]" || a push "$LOCAL/batch/$SET" "$FILES/batch/" > /dev/null
a shell "chmod -R 777 $FILES/models $FILES/batch"  # Android 17: the app may not list or read adb-created folders otherwise
echo "pushed model $MODEL and set $SET"

for job in "${JOBS[@]}"; do
  acc=${job%%-*}; kind=${job#*-}
  [ "$acc" = cpu ] || { echo "$job: only cpu-* jobs are supported"; continue; }
  n0=$(a shell "cat $FILES/results/gate.log 2>/dev/null | wc -l" | tr -d '\r ')
  case "$kind" in
    latency) extras=(--es mode latency --es model "$MODEL" --es n 100 --es warm 10) ;;
    tensor) extras=(--es mode batch --es model "$MODEL" --es set "$SET" --es input tensor) ;;
    jpeg) extras=(--es mode batch --es model "$MODEL" --es set "$SET" --es input jpeg --es decoder native) ;;
    jpegdart) extras=(--es mode batch --es model "$MODEL" --es set "$SET" --es input jpeg --es decoder dart) ;;
    *) echo "$job: unknown input"; continue ;;
  esac
  a shell am start -S -n "$PKG/.MainActivity" "${extras[@]}" > /dev/null
  t0=$(date +%s); line=""
  while [ $(( $(date +%s) - t0 )) -lt 900 ]; do
    line=$(a shell "tail -n +$((n0 + 1)) $FILES/results/gate.log 2>/dev/null" | tr -d '\r' | grep -E $'\t(done|error)\t' | tail -1)
    [ -n "$line" ] && break
    sleep 3
  done
  echo "$job: ${line:-TIMEOUT (no done/error line in 900 s)}"
done
mkdir -p "$LOCAL/out/$S"
a pull "$FILES/results/." "$LOCAL/out/$S/" > /dev/null && echo "pulled results to $LOCAL/out/$S"
echo "installed on phone: $(a shell pm list packages "$PKG" | tr -d '\r')"
