import os
import sys
import yaml

CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.yaml")

def require_cuda():
    """重い処理が黙って CPU で動かないよう、GPU が使えなければ終了する。"""
    import torch

    if not torch.cuda.is_available():
        sys.exit(f"エラー: GPU が使えません（PyTorch {torch.__version__}）。setup.bat を実行し直してください。")


def load_config() -> dict:
    if not os.path.isfile(CONFIG_PATH):
        print(f"エラー: 設定ファイル '{CONFIG_PATH}' が見つかりません。", file=sys.stderr)
        sys.exit(1)
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config
