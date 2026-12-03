"""字幕のない区間から、声の入っていないBGM・効果音・ゲーム音を切り出す。"""
import csv
import glob
import os
import subprocess
import sys

import numpy as np

from config_loader import load_config
from augment import SAMPLE_RATE, rms
from projects import find_projects, is_up_to_date


def find_gaps(intervals, total, margin):
    """字幕区間の隙間 [(start, end)] を返す。字幕の前後は margin 秒空ける。"""
    gaps = []
    cursor = 0.0
    for start, end in sorted(intervals):
        if start - margin > cursor:
            gaps.append((cursor, start - margin))
        cursor = max(cursor, end + margin)
    if total > cursor:
        gaps.append((cursor, total))
    return gaps


def load_media(path):
    command = ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", path,
               "-f", "f32le", "-ac", "1", "-ar", str(SAMPLE_RATE), "-vn", "-"]
    result = subprocess.run(command, capture_output=True, check=True)
    return np.frombuffer(result.stdout, np.float32)


def done_path(output_dir, name):
    return os.path.join(output_dir, f"{name}.done")


def remove_noise(output_dir, name):
    """このスクリプトが作った name の雑音と完了の印を消す。"""
    pattern = os.path.join(glob.escape(output_dir), f"{glob.escape(name)}_gap_*.wav")
    for path in glob.glob(pattern) + [done_path(output_dir, name)]:
        if os.path.isfile(path):
            os.remove(path)


def main():
    config = load_config()
    cfg = config["collect_noise"]
    projects = find_projects(config)
    # 学習用と評価用で雑音の元の動画を分ける
    groups = [
        (cfg["train_output_dir"], projects["train"]),
        (cfg["eval_output_dir"], projects["validation"] + projects["test"]),
    ]

    pending = []
    for output_dir, group in groups:
        os.makedirs(output_dir, exist_ok=True)

        # 学習用と評価用が入れ替わった動画の雑音は、混ざらないように消す
        members = {p.name for p in group}
        for project in projects["train"] + projects["validation"] + projects["test"]:
            if project.name not in members:
                remove_noise(output_dir, project.name)

        for project in group:
            if not os.path.isfile(project.csv):
                print(f"警告: '{project.csv}' がありません。スキップします。", file=sys.stderr)
            elif is_up_to_date(done_path(output_dir, project.name), project.csv, project.media):
                print(f"[{project.name}] 雑音は収集済みのためスキップします")
            else:
                pending.append((output_dir, project))

    if not pending:
        return

    import soundfile
    import torch
    from silero_vad import get_speech_timestamps, load_silero_vad

    vad = load_silero_vad()
    min_len = int(cfg["min_segment_sec"] * SAMPLE_RATE)
    max_len = int(cfg["max_segment_sec"] * SAMPLE_RATE)
    pad = int(0.2 * SAMPLE_RATE)

    for output_dir, project in pending:
        # 動画の名前は重複しうるため、フォルダ名で保存する
        stem, media_path, csv_path = project.name, project.media, project.csv

        with open(csv_path, "r", encoding="utf-8") as f:
            intervals = [(float(r["start_sec"]), float(r["end_sec"])) for r in csv.DictReader(f)]

        audio = load_media(media_path)
        remove_noise(output_dir, stem)

        count = 0
        total_samples = 0
        for start, end in find_gaps(intervals, len(audio) / SAMPLE_RATE, cfg["margin_sec"]):
            gap = np.array(audio[int(start * SAMPLE_RATE):int(end * SAMPLE_RATE)])
            if len(gap) < min_len:
                continue

            # 字幕のない発話が混ざらないよう、声がある区間を除く
            speech = get_speech_timestamps(torch.from_numpy(gap), vad, sampling_rate=SAMPLE_RATE)
            cursor = 0
            pieces = []
            for s in speech:
                pieces.append(gap[cursor:max(cursor, s["start"] - pad)])
                cursor = s["end"] + pad
            pieces.append(gap[cursor:])

            for piece in pieces:
                for offset in range(0, len(piece), max_len):
                    segment = piece[offset:offset + max_len]
                    if len(segment) < min_len or 20 * np.log10(rms(segment) + 1e-10) < cfg["min_rms_db"]:
                        continue
                    count += 1
                    total_samples += len(segment)
                    soundfile.write(os.path.join(output_dir, f"{stem}_gap_{count:04d}.wav"), segment, SAMPLE_RATE)

        # 最後まで終わった印。次回はスキップする
        open(done_path(output_dir, stem), "w").close()
        print(f"{media_path}: {count} 件 / {total_samples / SAMPLE_RATE:.0f} 秒を '{output_dir}' に保存しました。")


if __name__ == "__main__":
    main()
