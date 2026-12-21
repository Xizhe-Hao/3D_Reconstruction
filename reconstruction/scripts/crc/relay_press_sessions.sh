#!/bin/bash
# Run on the Mac (Drive mounted, VPN up, ssh alias "crc"): feed the press sessions to CRC one after another.
# For each session: copy it from the Drive mount, unpack it, submit the height-map job and the job that
# deletes the raw images afterwards. Waits while the CRC home has less than MIN_FREE_GB free.
#   scripts/crc/relay_press_sessions.sh "<...>/3D_Reconstruction/Data/1215" [session ...]     (default: all in sessions.csv)
# Safe to restart: sessions already submitted are skipped and a half-sent zip continues where it stopped.
set -uo pipefail
SRC=$1; shift
ZIPS="$SRC/press_20261214_four_d405_zips/sessions"
LOOSE="$SRC/share_press_20261215/sessions"
R=3D_Reconstruction/reconstruction
D=data/press_20261214
MIN_FREE_GB=${MIN_FREE_GB:-16}
remote() { ssh -o BatchMode=yes -o ServerAliveInterval=30 crc "cd $R && $1" 2>&1 | grep -v '^Loading CRC'; }
[ $# -gt 0 ] || set -- $(tail -n +2 "$SRC/press_20261214_four_d405_zips/sessions.csv" | cut -d, -f2)
for NAME in "$@"; do
  if [ "$(remote "ls outputs/press_20261214/$NAME/SUBMITTED 2>/dev/null | wc -l")" = 1 ]; then
    echo "$(date +%H:%M) $NAME: already submitted"; continue
  fi
  until FREE=$(remote "quota | awk '\$1 ~ /users/ {print int(\$5)}'") && [ "${FREE:-0}" -ge "$MIN_FREE_GB" ]; do
    echo "$(date +%H:%M) $NAME: ${FREE:-?} GB free on CRC, waiting"; sleep 300
  done
  echo "$(date +%H:%M) $NAME: sending"
  if [ -f "$ZIPS/$NAME.zip" ]; then
    until rsync --partial --inplace -t -e "ssh -o ServerAliveInterval=30" "$ZIPS/$NAME.zip" "crc:$R/$D/"; do
      echo "$(date +%H:%M) $NAME: transfer interrupted, retrying"; sleep 60
    done
    remote "unzip -q -o $D/$NAME.zip -d $D && rm $D/$NAME.zip" || { echo "$NAME: unzip failed"; continue; }
  elif [ -d "$LOOSE/$NAME" ]; then
    tar cf - -C "$LOOSE" "$NAME" | ssh -o BatchMode=yes crc "tar xf - -C $R/$D" || { echo "$NAME: copy failed"; continue; }
  else
    echo "$NAME: not found on the drive"; continue
  fi
  remote "mkdir -p outputs/press_20261214/$NAME logs && J=\$(qsub -terse -t 1-8 -v SESSION=$D/$NAME,CHUNKS=8 scripts/crc/heights_d405.job | cut -d. -f1) && qsub -terse -hold_jid \$J -v SESSION=$D/$NAME scripts/crc/finish_d405.job && echo \$J > outputs/press_20261214/$NAME/SUBMITTED && echo submitted \$J"
done
echo "$(date +%H:%M) all sessions handed over"
