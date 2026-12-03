"""元モデルと学習後モデルのCERを、そのままの音声と雑音を追加した音声で比較する。"""
import os
import sys
from datetime import datetime

import numpy as np

from config_loader import load_config, require_cuda, resolve_adapter_path, resolve_noise_dir
from augment import SAMPLE_RATE, list_noise_files, load_random_segment, mix_noise
from filter_dataset import read_jsonl
from projects import held_out_jsonls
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

    datasets = [path for path in held_out_jsonls(config) if path and os.path.isfile(path)]
    if not datasets:
        print("エラー: 評価用データがありません。次のどちらかを確認してください。\n"
              "  ・merge_metadata.py（または prepare.py）を実行したか\n"
              "  ・data 内のフォルダが3つ以上あるか（3つ未満だと評価用を自動で選びません）。"
              "少ないときは config.yaml の projects.validation / test にフォルダ名を書いてください。", file=sys.stderr)
        sys.exit(1)

    import torch
    import tqdm
    from peft import PeftModel
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    noise_files = list_noise_files(resolve_noise_dir(config, "eval"))
    conditions = [("そのまま", None)]
    if noise_files:
        conditions.append((f"雑音追加 SNR {cfg['snr_db']}dB", cfg["snr_db"]))
    else:
        print("警告: 評価用の雑音がないため、雑音追加の評価は行いません。", file=sys.stderr)

    require_cuda()
    device = "cuda"
    dtype = torch.float16
    processor = WhisperProcessor.from_pretrained(cfg["base_model"])

    adapter = resolve_adapter_path(config, "evaluate")
    models = [("元モデル", None)]
    if os.path.isdir(adapter):
        weights = [p for p in (os.path.join(adapter, n) for n in ("adapter_model.safetensors", "adapter_model.bin"))
                   if os.path.isfile(p)]
        if not weights:
            print(f"エラー: アダプタのフォルダ '{adapter}' に adapter_model.safetensors がありません。"
                  "学習の途中で止まったか、別のフォルダを指しています。", file=sys.stderr)
            sys.exit(1)
        saved = datetime.fromtimestamp(os.path.getmtime(weights[0]))
        print(f"学習後モデルのアダプタ: {os.path.abspath(adapter)}（保存 {saved:%Y-%m-%d %H:%M}）")
        models.append(("学習後", adapter))
    else:
        print(f"アダプタ '{adapter}' がないため、元モデルだけを評価します。")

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
                            no_repeat_ngram_size=cfg["no_repeat_ngram_size"],
                        )
                    predictions += processor.batch_decode(ids, skip_special_tokens=True)
                cer = corpus_cer([item["text"] for item in items], predictions)
                results.append((dataset_path, model_name, condition_name, cer, len(items)))

        del model
        torch.cuda.empty_cache()

    print("\n--- 評価結果（CERは低いほど良い） ---")
    if len(models) > 1:
        print(f"学習後 = {os.path.abspath(models[1][1])}")
    for dataset_path, model_name, condition_name, cer, count in sorted(results, key=lambda r: r[0]):
        print(f"{dataset_path} ({count}件) | {model_name} | {condition_name} | CER {cer:.2f}%")


if __name__ == "__main__":
    main()
