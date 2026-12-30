#!/bin/sh
# Banking77 as distributed by PolyAI (PolyAI-LDN/task-specific-datasets)
mkdir -p data
curl -sL -o data/train.csv https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/train.csv
curl -sL -o data/test.csv  https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/test.csv
wc -l data/train.csv data/test.csv
