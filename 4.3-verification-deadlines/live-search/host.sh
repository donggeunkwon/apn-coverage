#!/bin/sh
set -eu
{
    hostname
    uname -sr
    g++ --version | head -n 1
    awk -F': ' '/model name/ {print $2; exit}' /proc/cpuinfo
    sha256sum candidates.bin references.bin odds.hpp polar_search.hpp live.cpp host.sh streams.bin
} > metadata.txt
g++ -std=c++20 -O3 -DNDEBUG -march=native live.cpp -o live
./live "$1"
gzip -n -1 draws.csv
sha256sum endpoints.csv draws.csv.gz >> metadata.txt
tar -cf - metadata.txt endpoints.csv draws.csv.gz
