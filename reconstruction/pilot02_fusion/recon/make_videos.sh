#!/bin/bash
# Small, seek-friendly H.264 copies of every view for the viewer (frame k of each = aligned frame k).
set -e
D=/mnt/afs_engine/linrui/sensor_recon/data/drive_20261201/pilot02_20261123_share
OUT=/mnt/afs_engine/linrui/sensor_recon/recon/viewer_data/video; mkdir -p $OUT
ENC="-c:v libx264 -preset veryfast -crf 30 -g 6 -keyint_min 6 -sc_threshold 0 -pix_fmt yuv420p -movflags +faststart -an"
for c in 0 1 2 3; do
  ffmpeg -loglevel error -y -i $D/video/camera_${c}_*_6fps.mp4 -frames:v 2140 -vf scale=480:-2 -r 6 $ENC $OUT/cam$c.mp4 &
done
for s in 262122272754 427622272845; do
  col=$(head -1 $D/frames_aligned.csv | tr , '\n' | grep -n "^d405_${s}_file$" | cut -d: -f1)
  tail -n +2 $D/frames_aligned.csv | cut -d, -f$col | while read f; do cat $D/d405_$s/color/$(printf %09d $((10#$f))).jpg; done \
   | ffmpeg -loglevel error -y -f image2pipe -framerate 6 -i - -vf scale=480:-2 $ENC $OUT/d405_${s: -3}.mp4 &
done
wait; ls -la $OUT
for f in $OUT/*.mp4; do echo $f $(ffprobe -v error -count_frames -select_streams v:0 -show_entries stream=nb_read_frames -of csv=p=0 $f); done
