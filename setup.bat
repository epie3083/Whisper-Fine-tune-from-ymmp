@echo off
chcp 65001 >nul
setlocal

set CUDA_VERSION=cu121
set TORCH_VERSION=2.4.1
set VENV_DIR=.venv

echo ============================================
echo  環境セットアップを開始します
echo  CUDA: %CUDA_VERSION% / PyTorch: %TORCH_VERSION%
echo ============================================

REM venv作成
if exist "%VENV_DIR%\Scripts\activate.bat" (
    echo.
    echo [0/4] 既存の仮想環境 '%VENV_DIR%' が見つかりました。そのまま使用します。
) else (
    echo.
    echo [0/4] 仮想環境 '%VENV_DIR%' を作成中...
    python -m venv %VENV_DIR%
    if errorlevel 1 (
        echo エラー: 仮想環境の作成に失敗しました。Python 3.10以上がインストールされているか確認してください。
        pause
        exit /b 1
    )
)

REM venvをactivate
call %VENV_DIR%\Scripts\activate.bat

echo.
echo [1/4] pip を更新中...
python -m pip install --upgrade pip

echo.
echo [2/4] PyTorch (CUDA %CUDA_VERSION%) をインストール中...
pip install torch==%TORCH_VERSION%+%CUDA_VERSION% torchaudio==%TORCH_VERSION%+%CUDA_VERSION% --index-url https://download.pytorch.org/whl/%CUDA_VERSION%
if errorlevel 1 (
    echo エラー: PyTorch のインストールに失敗しました。
    pause
    exit /b 1
)

echo.
echo [3/4] 依存パッケージをインストール中...
REM torch を固定して指定し、依存関係の解決で CPU 版に差し替わらないようにする
pip install -r requirements.txt torch==%TORCH_VERSION% torchaudio==%TORCH_VERSION%
if errorlevel 1 (
    echo エラー: 依存パッケージのインストールに失敗しました。
    pause
    exit /b 1
)

echo.
echo [4/4] インストール確認...
python -c "import torch; print(f'  PyTorch: {torch.__version__}'); print(f'  CUDA available: {torch.cuda.is_available()}'); print(f'  CUDA device: {torch.cuda.get_device_name(0)}' if torch.cuda.is_available() else '  CUDA: not available')"
python -c "import transformers, peft, datasets, evaluate, librosa, yaml, pyannote.audio, silero_vad, bitsandbytes; print('  All packages OK')"
if errorlevel 1 (
    echo エラー: パッケージの読み込みに失敗しました。
    pause
    exit /b 1
)
python -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)"
if errorlevel 1 (
    echo エラー: PyTorch が GPU を使えません。CPU版が入っているか、NVIDIAドライバに問題があります。
    pause
    exit /b 1
)

echo.
echo ============================================
echo  セットアップ完了
echo  仮想環境の有効化: %VENV_DIR%\Scripts\activate.bat
echo ============================================
pause
