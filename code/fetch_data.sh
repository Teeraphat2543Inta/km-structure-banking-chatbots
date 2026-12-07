#!/usr/bin/env bash
# Downloads the public datasets next to the code. Run from code/.
set -e
curl -sL -o b77_train.csv https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/train.csv   # Banking77, CC BY 4.0
curl -sL -o b77_test.csv  https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/test.csv
curl -sL -o clinc.json    https://raw.githubusercontent.com/clinc/oos-eval/master/data/data_full.json                          # CLINC150, CC BY 3.0
curl -sL -o hwu.csv       https://raw.githubusercontent.com/xliuhw/NLU-Evaluation-Data/master/AnnotatedData/NLU-Data-Home-Domain-Annotated-All.csv  # HWU64, CC BY 4.0
# Thai statutes (Part E): compiled by the NitiBench authors; no licence on the compiled file, so it is fetched, not redistributed
mkdir -p chunk && curl -sL -o chunk/lc_law.txt https://raw.githubusercontent.com/vistec-ai/nitibench/main/dump/lc_law.txt
echo done
