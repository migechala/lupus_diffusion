#!/bin/bash

set -Eeuo pipefail

echo "Job started on $(hostname)"
echo "Current directory: $(pwd)"
echo "Start time: $(date)"

mkdir -p output jobhome

finish() {
  status=$?
  echo "Training exit status: $status"
  echo "Output files:"
  find output -maxdepth 3 -type f -print || true
  echo "End time: $(date)"
  exit "$status"
}
trap finish EXIT

# Prevent Python from mixing in ~/.local packages
export PYTHONNOUSERSITE=1
unset PYTHONHOME PYTHONPATH VIRTUAL_ENV CONDA_PREFIX
export HOME="$PWD/jobhome"
export PATH="/usr/local/bin:/usr/bin:/bin"
export PIP_NO_CACHE_DIR=1

# Create clean environment inside Condor scratch directory
/usr/bin/python3 -m venv --copies jobenv
source jobenv/bin/activate

python -m pip install --upgrade pip setuptools wheel

python -m pip install \
  numpy \
  scipy \
  torch \
  torchvision \
  pandas \
  scikit-learn \
  pillow \
  tqdm

echo "Package diagnostics:"
python - <<'PY'
import sys
import numpy, scipy, sklearn, torch, torchvision, pandas, PIL
print("python:", sys.executable)
print("numpy:", numpy.__version__, numpy.__file__)
print("scipy:", scipy.__version__, scipy.__file__)
print("sklearn:", sklearn.__version__, sklearn.__file__)
print("torch:", torch.__version__, torch.__file__)
print("torchvision:", torchvision.__version__, torchvision.__file__)
print("pandas:", pandas.__version__, pandas.__file__)
print("pillow:", PIL.__version__, PIL.__file__)
print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("cuda device:", torch.cuda.get_device_name(0))
PY

python src/models/train_resnet_classifier.py \
  --data_dir mendeley_b_grouped \
  --image_root DATASET_B_DIR \
  --out_dir output \
  --model resnet18 \
  --image_size 224 \
  --batch_size 32 \
  --epochs 20 \
  --lr 1e-4
