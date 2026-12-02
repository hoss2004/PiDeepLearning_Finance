#!/usr/bin/env bash
# From the data owner's machine: copy the collector's working folder (~13 GB), the pages' data folder, the RNE company
# list and .env to the server, folder by folder (tar over ssh, no rsync needed; a folder copied completely is skipped
# when the script is run again). Keys travel over ssh only, never through GitHub. Usage, in the web project:
#   SERVER=ubuntu@<address> [DEST=bourse_web] [FROM=../ownership_starter/test4] bash deploy/copy_collector_data.sh
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
: "${SERVER:?set SERVER=user@address}"
DEST=${DEST:-bourse_web}
FROM=${FROM:-../ownership_starter/test4}
RNE_CSV=${RNE_CSV:-$HOME/Downloads/New Folder/rne_companies_api.csv}
SKIP=" ocr_bench "                       # OCR benchmark pages: development only
SSH=(ssh -o ClearAllForwardings=yes "$SERVER")
"${SSH[@]}" "mkdir -p $DEST/data/collector/rne $DEST/data/ownership"
for d in "$FROM"/*/; do
    name=$(basename "$d")
    case "$SKIP" in *" $name "*) echo "skip $name (development only)"; continue;; esac
    if "${SSH[@]}" "test -f $DEST/data/collector/.copied_$name"; then echo "skip $name (done)"; continue; fi
    echo "$(date +%H:%M) $name ($(du -sh "$d" | cut -f1))"
    tar -cf - -C "$FROM" "$name" | "${SSH[@]}" "tar -xf - -C $DEST/data/collector && touch $DEST/data/collector/.copied_$name"
done
for f in "$FROM"/*; do [ -f "$f" ] && scp -q "$f" "$SERVER:$DEST/data/collector/"; done
[ -f "$RNE_CSV" ] && scp -q "$RNE_CSV" "$SERVER:$DEST/data/collector/rne/rne_companies_api.csv"
tar -cf - -C data ownership | "${SSH[@]}" "tar -xf - -C $DEST/data"
# the keys (assistant model, Kaggle) from this project's .env and the development folder's .env
cat .env "$FROM/../.env" 2>/dev/null | grep -E '^(GROQ_API_KEY|KAGGLE_USERNAME|KAGGLE_API_TOKEN)=.+' | sort -u -t= -k1,1 \
    | "${SSH[@]}" "cat > $DEST/.env.from_owner && chmod 600 $DEST/.env.from_owner"
echo "keys copied to $DEST/.env.from_owner: add them to the server's .env"
echo "done: on the server, python manage.py ownership_update --status (after the first Saturday) / the Data updates page"
