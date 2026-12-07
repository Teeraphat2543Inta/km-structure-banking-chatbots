#!/bin/sh
# Downloads the statute text used for Part E (not redistributed here; source: vistec-ai/nitibench, file dump/lc_law.txt)
mkdir -p chunk && curl -L -o chunk/lc_law.txt https://raw.githubusercontent.com/vistec-ai/nitibench/main/dump/lc_law.txt
