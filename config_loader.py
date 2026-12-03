import os
import sys
import yaml

CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.yaml")

def require_cuda():
    """重い処理が黙って CPU で動かないよう、GPU が使えなければ終了する。"""
    import torch

    if not torch.cuda.is_available():
        sys.exit(f"エラー: GPU が使えません（PyTorch {torch.__version__}）。setup.bat を実行し直してください。")


def resolve_adapter_path(config: dict, section: str) -> str:
    """指定がなければ、学習の出力先(output_dir)の best_adapter を使う。"""
    return config[section].get("adapter_path") or os.path.join(
        config["train_whisper"]["training"]["output_dir"], "best_adapter")


def resolve_noise_dir(config: dict, kind: str) -> str:
    """指定がなければ、雑音収集(collect_noise)の出力先を使う。kind は 'train' か 'eval'。"""
    if kind == "train":
        return config["train_whisper"]["augmentation"].get("noise_dir") or config["collect_noise"]["train_output_dir"]
    return config["evaluate"].get("noise_dir") or config["collect_noise"]["eval_output_dir"]


def load_config() -> dict:
    if not os.path.isfile(CONFIG_PATH):
        print(f"エラー: 設定ファイル '{CONFIG_PATH}' が見つかりません。", file=sys.stderr)
        sys.exit(1)
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config
