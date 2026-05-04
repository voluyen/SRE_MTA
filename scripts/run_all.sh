#!/bin/bash

echo 'Start run training scripts, logs are being saved to ${OUTPUT_DIR}/train.log'


bash ./scripts/qwen1.5_gpt2_0.4B.sh 42 & bash ./scripts/qwen1.5_gpt2_0.1B.sh 42 & wait
bash ./scripts/mistral_tinyllama.sh 42 

echo "=== All done ==="
