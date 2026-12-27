#!/bin/bash
# Records, renders and cuts all videos for one policy. Stops at the first error.
#
#   scripts/make_media.sh logs/final/final.pt                              # full set into media/
#   MEDIA=/tmp/m scripts/make_media.sh POLICY --res 640 360 --stride 8     # quick check, extra options go to the renderer
#
# WORK is the scratch folder for the recording and single clips, EVAL the JSON of evaluate.py --set-pieces for the closing card,
# RUNUP the reference motion for a policy trained with a run-up.
set -eo pipefail
cd "$(dirname "$0")/.."
source env.sh
[ $# -ge 1 ] && [ -f "$1" ] || { echo "usage: $0 POLICY [render options]" >&2; exit 2; }
policy=$1; shift
work=${WORK:-renders/final} media=${MEDIA:-media}
mkdir -p "$work"
rm -rf "$work/clips"  # never mix clips from two policies

step() { echo; echo "== $1 ($(date +%T))"; }
step "record"
python scripts/record_kicks.py "$policy" ${RUNUP:+--runup "$RUNUP"} ${LOFT:+--loft "$LOFT"} --out "$work/kicks.npz"
step "render"
python scripts/render_videos.py --kicks "$work/kicks.npz" --out "$work/clips" "$@"
step "reel"
python scripts/make_reel.py --clips "$work/clips" --out "$media" ${EVAL:+--eval "$EVAL"}
step "corners of the penalty area"
rm -rf "$work/corners"
python scripts/record_kicks.py "$policy" ${RUNUP:+--runup "$RUNUP"} ${LOFT:+--loft "$LOFT"} --corners --out "$work/corners.npz"
python scripts/render_videos.py --kicks "$work/corners.npz" --out "$work/corners" --misses 0 "$@"
python scripts/make_gifs.py --clips "$work/clips" "$work/corners" --out "$media"
step "done"
