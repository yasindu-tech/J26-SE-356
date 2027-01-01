#!/usr/bin/env bash
# Stop this cloud machine once a processing batch has finished, so it stops billing.
#
#   bash models/mri/cloud/stop_when_done.sh cloud04          # stop 10 min after cloud04 ends
#   bash models/mri/cloud/stop_when_done.sh cloud04 30       # wait 30 min instead
#
# Run it in its own tmux window and detach. To cancel: tmux attach, then Ctrl+c.
#
# "Done" means BOTH: the batch's log has its "batch <name> finished" line, and no
# run_batch / preprocess_dti process is still running. Then it waits the grace minutes (time
# to `sync.sh pull` from the Mac if you are awake), and shuts the machine down.
#
# IMPORTANT: shutting down from inside STOPS the machine only if its shutdown behaviour is
# "Stop" (the AWS default). If it were "Terminate", the machine and its disk would be deleted.
# Check once in the console: EC2 -> Instances -> select -> Actions -> Instance settings ->
# Change shutdown behavior -> must say Stop.
#
# Results stay on the disk. Start the machine again from the console, then `sync.sh pull`.
set -euo pipefail

name="${1:?usage: stop_when_done.sh <batch name> [grace minutes]}"
grace="${2:-10}"
cd "$HOME/J26-SE-356"
log="data/interim/cloud/${name}_run.log"

echo "$(date -u +%H:%M) UTC: watching batch $name; will stop the machine ${grace} min after it ends."
while true; do
  finished=no
  [ -f "$log" ] && grep -q "batch $name finished" "$log" && finished=yes
  if [ "$finished" = yes ] \
     && ! pgrep -f "run_batch.sh $name" >/dev/null \
     && ! pgrep -f preprocess_dti >/dev/null; then
    break
  fi
  sleep 300  # check every 5 minutes
done

echo "$(date -u +%H:%M) UTC: batch $name finished:"
tail -2 "$log"
echo "Stopping the machine in $grace min (Ctrl+c to cancel)."
sleep $((grace * 60))
echo "$(date -u +%H:%M) UTC: stopping now."
sudo shutdown -h now
