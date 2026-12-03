#!/bin/bash
set -e

CUDA_VERSION="cu121"
TORCH_VERSION="2.4.1"
VENV_DIR=".venv"

echo "============================================"
echo " 環境セットアップを開始します"
echo " CUDA: ${CUDA_VERSION} / PyTorch: ${TORCH_VERSION}"
echo "============================================"

if [ -d "${VENV_DIR}" ]; then
    echo ""
    echo "[0/4] 既存の仮想環境 '${VENV_DIR}' が見つかりました。そのまま使用します。"
else
    echo ""
    echo "[0/4] 仮想環境 '${VENV_DIR}' を作成中..."
    python3 -m venv "${VENV_DIR}"
fi

# venvをactivate
source "${VENV_DIR}/bin/activate"
echo "  Python: $(python --version) ($(which python))"

echo ""
echo "[1/4] pip を更新中..."
pip install --upgrade pip

echo ""
echo "[2/4] PyTorch (CUDA ${CUDA_VERSION}) をインストール中..."
pip install \
    torch==${TORCH_VERSION}+${CUDA_VERSION} \
    torchaudio==${TORCH_VERSION}+${CUDA_VERSION} \
    --index-url https://download.pytorch.org/whl/${CUDA_VERSION}

echo ""
echo "[3/4] 依存パッケージをインストール中..."
# torch を固定して指定し、依存関係の解決で CPU 版に差し替わらないようにする
pip install -r requirements.txt torch==${TORCH_VERSION} torchaudio==${TORCH_VERSION}

echo ""
echo "[4/4] インストール確認..."
python -c "
import torch
print(f'  PyTorch: {torch.__version__}')
print(f'  CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'  CUDA device: {torch.cuda.get_device_name(0)}')

import transformers, peft, datasets, evaluate, librosa, yaml
print(f'  transformers: {transformers.__version__}')
print(f'  peft: {peft.__version__}')
print(f'  datasets: {datasets.__version__}')
print('  All packages OK')

import sys, pyannote.audio, silero_vad, bitsandbytes
if not torch.cuda.is_available():
    sys.exit('エラー: PyTorch が GPU を使えません。')
"

echo ""
echo "============================================"
echo " セットアップ完了"
echo " 仮想環境の有効化: source ${VENV_DIR}/bin/activate"
echo "============================================"
