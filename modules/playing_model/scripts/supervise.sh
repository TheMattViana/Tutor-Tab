#!/bin/bash
# usage: supervise.sh <name> <logfile> <cmd...>
# Reruns the command until it exits 0 (max 8 attempts), under caffeinate so sleep cannot stall it.
name=$1; logf=$2; shift 2
for i in 1 2 3 4 5 6 7 8; do
  echo "[$(date +%H:%M:%S)] supervisor $name attempt $i start" >> "$logf"
  caffeinate -i "$@" >> "$logf" 2>&1
  rc=$?
  echo "[$(date +%H:%M:%S)] supervisor $name attempt $i rc=$rc" >> "$logf"
  [ $rc -eq 0 ] && exit 0
  sleep 10
done
echo "[$(date +%H:%M:%S)] supervisor $name gave up" >> "$logf"; exit 1
