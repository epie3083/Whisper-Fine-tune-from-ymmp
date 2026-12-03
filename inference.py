import os
import sys

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
print("PYTORCH_CUDA_ALLOC_CONF を 'expandable_segments:True' に設定しました。")

import torch
from transformers import (
    pipeline,
    WhisperForConditionalGeneration,
    WhisperProcessor
)
from peft import PeftModel
import numpy as np
import subprocess
import math
import bisect
import getpass
import tqdm

import warnings

warnings.filterwarnings("ignore", category=UserWarning)

from config_loader import load_config, resolve_adapter_path

TARGET_SAMPLE_RATE = 16000
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


def format_time_hmsms(seconds: float) -> str:
    """秒を [h:m:s.ms] 形式の文字列に変換する"""
    if seconds < 0:
        seconds = 0
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = math.floor((seconds - math.floor(seconds)) * 1000)
    return f"[{h}:{m}:{s}.{ms:03}]"


def load_audio_with_ffmpeg(audio_path: str, sr: int = TARGET_SAMPLE_RATE) -> np.ndarray:
    print(f"\n[ステップ1/6] FFmpeg を使用して '{audio_path}' から音声を抽出します...")

    command = [
        "ffmpeg",
        "-nostdin", "-threads", "0", "-i", audio_path,
        "-f", "f32le", "-ac", "1", "-ar", str(sr), "-vn", "-"
    ]

    try:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        out_bytes, err_bytes = process.communicate()

        if process.returncode != 0:
            print("--- FFmpeg エラー ---", file=sys.stderr)
            print(err_bytes.decode('utf-8', errors='ignore'), file=sys.stderr)
            print("---------------------", file=sys.stderr)
            raise RuntimeError(f"FFmpegの実行に失敗しました。")

        print("音声の抽出が完了しました。")
        audio_np = np.frombuffer(out_bytes, np.float32)
        return audio_np

    except FileNotFoundError:
        print("エラー: 'ffmpeg' コマンドが見つかりません。", file=sys.stderr)
        return None
    except Exception as e:
        print(f"FFmpeg実行中に予期せぬエラーが発生しました: {e}", file=sys.stderr)
        return None


# 指定された時間範囲で最も長く話した話者を見つける
def find_dominant_speaker(chunk_start: float, chunk_end: float, speaker_segments: list, seg_starts: list) -> str:
    if not speaker_segments:
        return "[話者不明]" # デフォルト

    # seg_startsはspeaker_segmentsの各seg_startのリスト
    idx = bisect.bisect_right(seg_starts, chunk_end)
    start_idx = max(0, bisect.bisect_left(seg_starts, chunk_start) - 1)

    overlap_duration = {}

    for i in range(start_idx, min(idx + 1, len(speaker_segments))):
        seg_start, seg_end, speaker = speaker_segments[i]
        if seg_end <= chunk_start:
            continue
        if seg_start >= chunk_end:
            break
        overlap_start = max(chunk_start, seg_start)
        overlap_end = min(chunk_end, seg_end)
        overlap = overlap_end - overlap_start

        if overlap > 0:
            overlap_duration[speaker] = overlap_duration.get(speaker, 0) + overlap

    if not overlap_duration:
        return "[話者不明]"

    dominant_speaker = max(overlap_duration, key=overlap_duration.get)
    return dominant_speaker


def run_diarization(audio_data: np.ndarray, model_name: str, token) -> list:
    """話者分離を実行して (開始, 終了, 話者) のリストを返す。モデルを読み込めなければ None。"""
    try:
        from pyannote.audio import Pipeline
    except ImportError:
        print("エラー: pyannote.audio がインストールされていません。", file=sys.stderr)
        return None

    print(f"\n[ステップ3/6] 話者ダイアライゼーションモデル '{model_name}' をロードしています...")
    try:
        diarization_pipeline = Pipeline.from_pretrained(model_name, use_auth_token=token)
        diarization_pipeline.to(torch.device(DEVICE))
        print("Pyannoteモデルのロードが完了しました。")
    except Exception as e:
        print(f"エラー: Pyannoteモデル '{model_name}' のロードに失敗しました。: {e}", file=sys.stderr)
        print("Hugging Faceのトークン (HF_TOKEN) が必要か、ライセンス同意が必要かもしれません。", file=sys.stderr)
        return None

    print(f"\n[ステップ4/6] 話者ダイアライゼーションを実行しています...")
    audio_input_dict = {
        "waveform": torch.tensor(audio_data[np.newaxis, :], device=DEVICE, dtype=torch.float32),
        "sample_rate": TARGET_SAMPLE_RATE
    }

    speaker_segments = []
    try:
        diarization_result = diarization_pipeline(audio_input_dict)
        print("話者ダイアライゼーションが完了しました。")

        for segment, track, label in diarization_result.itertracks(yield_label=True):
            speaker_segments.append((segment.start, segment.end, label))

        if not speaker_segments:
            print("警告: Pyannote が話者を検出できませんでした。")

    except Exception as e:
        print(f"エラー: 話者ダイアライゼーション実行中にエラーが発生しました。: {e}", file=sys.stderr)
        print("話者情報なしで文字起こしを続行します。", file=sys.stderr)
        speaker_segments = []

    # 話者の判定を終えたモデルは不要なので、GPUメモリを空ける
    del diarization_pipeline
    torch.cuda.empty_cache()
    return speaker_segments


def main():
    config = load_config()
    cfg = config['inference']

    BASE_MODEL = cfg['base_model']
    ADAPTER_PATH = resolve_adapter_path(config, 'inference')
    AUDIO_FILE_PATH = cfg['audio_file_path']
    OUTPUT_SUBTITLE_FILE = cfg['output_subtitle_file']
    GPU_BATCH_SIZE = cfg['gpu_batch_size']
    PYANNOTE_MODEL = cfg['pyannote_model']
    DIARIZATION = cfg.get('diarization', True)
    FFMPEG_BIN_PATH = cfg.get('ffmpeg_bin_path')

    if FFMPEG_BIN_PATH:
        print(f"Adding FFmpeg path: {FFMPEG_BIN_PATH}")
        os.environ["PATH"] = FFMPEG_BIN_PATH + os.pathsep + os.environ.get("PATH", "")

    print(f"GPUバッチサイズを {GPU_BATCH_SIZE} に設定しました。")

    HF_TOKEN = None
    if DIARIZATION:
        HF_TOKEN = os.environ.get("HF_TOKEN")
        if HF_TOKEN is None:
            print("環境変数 'HF_TOKEN' が設定されていません。")
            HF_TOKEN = getpass.getpass("Hugging Face トークンを入力してください: ")
            if not HF_TOKEN.strip():
                print("警告: トークンが空です。pyannote.audio のモデルロードに失敗する可能性があります。")
                HF_TOKEN = None
            else:
                print("トークンが入力されました")
    else:
        print("話者分離は無効です（inference.diarization: false）。トークンは不要です。")

    print(f"[ステップ2/6] ベースモデル '{BASE_MODEL}' とアダプタ '{ADAPTER_PATH}' をロードしています...")

    try:
        base_model = WhisperForConditionalGeneration.from_pretrained(
            BASE_MODEL,
            torch_dtype=torch.float16 if DEVICE.startswith("cuda") else torch.float32
        )
        model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
        model.to(DEVICE)
        processor = WhisperProcessor.from_pretrained(BASE_MODEL)
        pipe = pipeline(
            "automatic-speech-recognition",
            model=model,
            tokenizer=processor.tokenizer,
            feature_extractor=processor.feature_extractor,
            device=DEVICE
        )

        print("モデルのロードが完了しました。")
    except Exception as e:
        print(f"エラー: モデルのロードに失敗しました。パスを確認してください。: {e}")
        return

    audio_data = load_audio_with_ffmpeg(AUDIO_FILE_PATH, sr=TARGET_SAMPLE_RATE)
    if audio_data is None:
        print("音声の抽出に失敗したため、処理を中断します。")
        return

    speaker_segments = []
    if DIARIZATION:
        speaker_segments = run_diarization(audio_data, PYANNOTE_MODEL, HF_TOKEN)
        if speaker_segments is None:
            return
    else:
        print("\n[ステップ3,4/6] 話者分離は無効のため、スキップします。")

    print(f"\n[ステップ5/6] Whisperによる文字起こしを開始します...")
    print("（オーディオの長さに応じて、これには数分かかる場合があります）")
    try:
        outputs = pipe(
            audio_data,
            batch_size=GPU_BATCH_SIZE,
            return_timestamps=True,
            generate_kwargs={
                "language": cfg.get('language', 'ja'),
                "task": "transcribe",
                "no_repeat_ngram_size": 3,
                "temperature": 0.0
            }
        )
        chunks = outputs.get("chunks", [])
        print("文字起こしが完了しました。")

    except Exception as e:
        print(f"エラー: 文字起こし処理中にエラーが発生しました。: {e}")
        return

    if not chunks:
        print("警告: 文字起こし結果が空です。")
        return

    print(f"\n[ステップ6/6] 文字起こし結果と話者情報から '{OUTPUT_SUBTITLE_FILE}' を作成します...")

    seg_starts = [s[0] for s in speaker_segments]

    final_subtitle_lines = []

    for i, chunk in enumerate(tqdm.tqdm(chunks, desc="マージ・フォーマット変換中", unit="チャンク")):
        start_time_chunk = chunk.get('timestamp')
        if not start_time_chunk or start_time_chunk[0] is None:
            continue

        start_time = start_time_chunk[0]
        if start_time_chunk[1] is not None:
            end_time = start_time_chunk[1]
        else:
            # end, next_start, 2.0秒後の順にあれば採用
            next_start = None
            for j in range(i + 1, len(chunks)):
                next_ts = chunks[j].get('timestamp')
                if next_ts and next_ts[0] is not None:
                    next_start = next_ts[0]
                    break
            end_time = next_start if next_start is not None else (start_time + 2.0)

        text = chunk.get('text', '').strip()

        if text:
            start_time_str = format_time_hmsms(start_time)

            if DIARIZATION:
                speaker_label = find_dominant_speaker(start_time, end_time, speaker_segments, seg_starts)
                line = f"{start_time_str}[{speaker_label}]{text}"
            else:
                line = f"{start_time_str}{text}"
            final_subtitle_lines.append(line)

    try:
        with open(OUTPUT_SUBTITLE_FILE, 'w', encoding='utf-8') as f:
            f.write('\n'.join(final_subtitle_lines))
        print("-" * 30)
        print(f"✅ 完了: 字幕ファイル '{OUTPUT_SUBTITLE_FILE}' を作成しました。")
        print("--- 生成された字幕 (先頭5行) ---")
        for line in final_subtitle_lines[:5]:
            print(line)
        print("-------------------------------")
    except Exception as e:
        print(f"エラー: ファイルの書き込みに失敗しました。: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
