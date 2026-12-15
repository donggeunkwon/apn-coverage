#!/bin/sh
set -eu
host=$1
{
    hostname
    uname -sr
    g++ --version | head -n 1
    awk -F': ' '/model name/ {print $2; exit}' /proc/cpuinfo
    sha256sum *.bin *.hpp runner.cpp host.sh
    echo "start $(date -u +%Y-%m-%dT%H:%M:%SZ) loadavg $(cat /proc/loadavg)"
} > metadata.txt
g++ -std=c++20 -O3 -DNDEBUG -march=native -DNBITS=7 -I. runner.cpp -o gold
export host
printf '%s\n' 0 1 2 3 4 5 6 7 | xargs -P 4 -I @ sh -c 'nice -n 10 ./gold "$host" @ S,M,T - L2 L16 L256'
echo "end $(date -u +%Y-%m-%dT%H:%M:%SZ) loadavg $(cat /proc/loadavg)" >> metadata.txt
for f in trace-*.csv; do gzip -n -1 "$f"; done
tar -cf - metadata.txt trace-*.csv.gz end-*.csv
