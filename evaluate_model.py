"""元モデルと学習後モデルのCERを、そのままの音声と雑音を追加した音声で比較する。"""
import os
import sys

import numpy as np

from config_loader import load_config
from augment import SAMPLE_RATE, list_noise_files, load_random_segment, mix_noise
from filter_dataset import read_jsonl
from projects import held_out_jsonl
from text_utils import corpus_cer


def load_eval_audio(index, path, noise_files, snr_db, seed):
    """snr_db を指定すると雑音を重ねる。乱数はサンプルごとに固定し、モデル間で同じ音声になる。"""
    import librosa

    audio, _ = librosa.load(path, sr=SAMPLE_RATE)
    if snr_db is not None:
        rng = np.random.default_rng([seed, index])
        noise_path = noise_files[int(rng.integers(len(noise_files)))]
        noise = load_random_segment(noise_path, len(audio) / SAMPLE_RATE, rng)
        audio = mix_noise(audio, noise, snr_db, rng)
    return audio


def main():
    config = load_config()
    cfg = config["evaluate"]

    paths = [held_out_jsonl(config, role) for role in ("validation", "test")]
    datasets = [path for path in paths if path and os.path.isfile(path)]
    if not datasets:
        print("エラー: 評価用データがありません。projects.validation か test を指定して "
              "merge_metadata.py を実行してください。", file=sys.stderr)
        sys.exit(1)

    import torch
    import tqdm
    from peft import PeftModel
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    noise_files = list_noise_files(cfg.get("noise_dir"))
    conditions = [("そのまま", None)]
    if noise_files:
        conditions.append((f"雑音追加 SNR {cfg['snr_db']}dB", cfg["snr_db"]))
    else:
        print("警告: 評価用の雑音がないため、雑音追加の評価は行いません。", file=sys.stderr)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    processor = WhisperProcessor.from_pretrained(cfg["base_model"])

    adapter = cfg.get("adapter_path")
    models = [("元モデル", None)]
    if adapter and os.path.isdir(adapter):
        models.append(("学習後", adapter))
    else:
        print("アダプタがないため、元モデルだけを評価します。")

    results = []
    for model_name, adapter_path in models:
        model = WhisperForConditionalGeneration.from_pretrained(cfg["base_model"], torch_dtype=dtype)
        if adapter_path:
            model = PeftModel.from_pretrained(model, adapter_path).merge_and_unload()
        model.to(device).eval()

        for dataset_path in datasets:
            items = read_jsonl(dataset_path)
            for condition_name, snr_db in conditions:
                predictions = []
                batch_size = cfg["batch_size"]
                for start in tqdm.tqdm(range(0, len(items), batch_size), desc=f"{model_name} {condition_name}"):
                    audios = [
                        load_eval_audio(i, items[i]["audio"], noise_files, snr_db, cfg["seed"])
                        for i in range(start, min(start + batch_size, len(items)))
                    ]
                    features = processor(audios, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_features
                    with torch.no_grad():
                        ids = model.generate(
                            input_features=features.to(device, dtype),
                            language=cfg["language"], task="transcribe", num_beams=cfg["num_beams"],
                        )
                    predictions += processor.batch_decode(ids, skip_special_tokens=True)
                cer = corpus_cer([item["text"] for item in items], predictions)
                results.append((dataset_path, model_name, condition_name, cer, len(items)))

        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    print("\n--- 評価結果（CERは低いほど良い） ---")
    for dataset_path, model_name, condition_name, cer, count in sorted(results, key=lambda r: r[0]):
        print(f"{dataset_path} ({count}件) | {model_name} | {condition_name} | CER {cer:.2f}%")


if __name__ == "__main__":
    main()
