"""学習データの掃除。明らかに使えないサンプルを除き、CERは確認用に記録する。"""
import csv
import hashlib
import json
import os
import sys

from config_loader import load_config, require_cuda
from augment import SAMPLE_RATE, rms
from text_utils import normalize_for_cer


def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def basic_reject_reason(item, cfg):
    """推論なしで判定できる除外理由。問題なければ None。"""
    import librosa
    import numpy as np

    # 統合時に欠損値が混ざると 1.0 になるため、== で比較する
    if cfg["exclude_overlap"] and item.get("overlap") == True:  # noqa: E712
        return "字幕の重なり"
    if not normalize_for_cer(item["text"]):
        return "テキストが空"
    if not os.path.isfile(item["audio"]):
        return "ファイルなし"
    audio, _ = librosa.load(item["audio"], sr=SAMPLE_RATE)
    duration = len(audio) / SAMPLE_RATE
    if duration < cfg["min_duration_sec"]:
        return "短すぎる"
    if duration > cfg["max_duration_sec"]:
        return "長すぎる"
    if 20 * np.log10(rms(audio) + 1e-10) < cfg["min_rms_db"]:
        return "無音"
    return None


def cache_key(item, cfg):
    # クリップを作り直しても中身が同じなら再利用できるよう、更新日時ではなく内容で判定する
    with open(item["audio"], "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    return json.dumps([digest, cfg["whisper_model"], cfg["language"]])


def transcribe_missing(items, cfg):
    """ベースモデルで文字起こしする。結果はキャッシュし、再実行時は推論しない。"""
    cache_path = cfg["cache_file"]
    cache = {}
    if os.path.isfile(cache_path):
        cache = {row["key"]: row["hypothesis"] for row in read_jsonl(cache_path)}

    missing = [item for item in items if cache_key(item, cfg) not in cache]
    if missing:
        import librosa
        import torch
        import tqdm
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        require_cuda()
        device = "cuda"
        dtype = torch.float16
        processor = WhisperProcessor.from_pretrained(cfg["whisper_model"])
        model = WhisperForConditionalGeneration.from_pretrained(cfg["whisper_model"], torch_dtype=dtype)
        model.to(device).eval()

        batch_size = cfg["batch_size"]
        with open(cache_path, "a", encoding="utf-8") as f:
            for start in tqdm.tqdm(range(0, len(missing), batch_size), desc="文字起こし"):
                batch = missing[start:start + batch_size]
                audios = [librosa.load(item["audio"], sr=SAMPLE_RATE)[0] for item in batch]
                features = processor(audios, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_features
                with torch.no_grad():
                    ids = model.generate(features.to(device, dtype), language=cfg["language"], task="transcribe")
                for item, hypothesis in zip(batch, processor.batch_decode(ids, skip_special_tokens=True)):
                    key = cache_key(item, cfg)
                    cache[key] = hypothesis
                    f.write(json.dumps({"key": key, "hypothesis": hypothesis}, ensure_ascii=False) + "\n")
                f.flush()

    return [cache[cache_key(item, cfg)] for item in items]


def read_exclude_list(path):
    if not path or not os.path.isfile(path):
        return set()
    with open(path, "r", encoding="utf-8-sig") as f:
        return {line.strip().replace("\\", "/") for line in f if line.strip()}


def input_fingerprint(cfg, items, excluded):
    """入力データ・音声・除外リスト・設定のどれかが変われば値が変わる。"""
    audio_states = []
    for item in items:
        if os.path.isfile(item["audio"]):
            stat = os.stat(item["audio"])
            audio_states.append([stat.st_size, stat.st_mtime_ns])
        else:
            audio_states.append(None)
    payload = json.dumps([cfg, items, audio_states, sorted(excluded)], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def main():
    cfg = load_config()["filter_dataset"]

    if not os.path.isfile(cfg["input_file"]):
        print(f"エラー: 入力ファイル '{cfg['input_file']}' が見つかりません。", file=sys.stderr)
        sys.exit(1)

    items = read_jsonl(cfg["input_file"])
    excluded = read_exclude_list(cfg.get("exclude_list_file"))

    stamp_path = cfg["output_file"] + ".done"
    fingerprint = input_fingerprint(cfg, items, excluded)
    if os.path.isfile(cfg["output_file"]) and os.path.isfile(stamp_path):
        with open(stamp_path, "r", encoding="utf-8") as f:
            if f.read() == fingerprint:
                print("入力に変更がないため、データの掃除をスキップします。")
                return

    # 文字起こしでGPUが要るので、全クリップを読む前に確認する
    require_cuda()

    import jiwer
    import numpy as np
    import tqdm

    reasons = {}
    candidates = []

    for item in tqdm.tqdm(items, desc="基本チェック"):
        reason = "手動除外" if item["audio"] in excluded else basic_reject_reason(item, cfg)
        if reason:
            reasons[reason] = reasons.get(reason, 0) + 1
        else:
            candidates.append(item)

    hypotheses = transcribe_missing(candidates, cfg)
    scored = [
        (jiwer.cer(normalize_for_cer(item["text"]), normalize_for_cer(hyp)), item, hyp)
        for item, hyp in zip(candidates, hypotheses)
    ]

    with open(cfg["report_file"], "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["cer", "audio", "subtitle", "whisper"])
        for cer, item, hyp in sorted(scored, key=lambda x: x[0], reverse=True):
            writer.writerow([f"{cer:.3f}", item["audio"], item["text"], hyp])

    max_cer = cfg.get("max_cer")
    kept = []
    for cer, item, _ in scored:
        if max_cer is not None and cer > max_cer:
            reasons["CER超過"] = reasons.get("CER超過", 0) + 1
        else:
            kept.append(item)

    with open(cfg["output_file"], "w", encoding="utf-8") as f:
        for item in kept:
            f.write(json.dumps({"audio": item["audio"], "text": item["text"]}, ensure_ascii=False) + "\n")
    with open(stamp_path, "w", encoding="utf-8") as f:
        f.write(fingerprint)

    print("-" * 30)
    print(f"入力 {len(items)} 件 -> 出力 {len(kept)} 件 ({100 * len(kept) / max(len(items), 1):.1f}%)")
    for reason, count in reasons.items():
        print(f"  除外（{reason}）: {count} 件")
    if scored:
        values = [cer for cer, _, _ in scored]
        print(f"CER 平均 {np.mean(values):.3f} / p90 {np.percentile(values, 90):.3f} / p95 {np.percentile(values, 95):.3f}")
    print(f"CERの高い順の一覧: {cfg['report_file']}")
    print(f"出力: {cfg['output_file']}")


if __name__ == "__main__":
    main()
