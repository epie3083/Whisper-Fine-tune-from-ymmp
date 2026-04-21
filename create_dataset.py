import csv
import json
import os
import sys
import subprocess
import tqdm  # 進捗表示

from config_loader import load_config

def create_dataset_jsonl(timestamps_csv, source_media_path, output_dir, output_jsonl_path):
    audio_output_dir = os.path.join(output_dir, 'audios')
    if not os.path.exists(audio_output_dir):
        os.makedirs(audio_output_dir)

    total_lines = 0
    try:
        with open(timestamps_csv, 'r', encoding='utf-8') as f:
            total_lines = sum(1 for _ in csv.reader(f)) - 1
        if total_lines <= 0:
            print(f"エラー: CSVファイル '{timestamps_csv}' が空か、データ行がありません。", file=sys.stderr)
            return
    except FileNotFoundError:
        print(f"エラー: CSVファイル '{timestamps_csv}' が見つかりません。", file=sys.stderr)
        return
    except Exception as e:
        print(f"エラー: CSVファイル読み込み中に予期せぬエラー: {e}", file=sys.stderr)
        return

    print(f"CSVファイル '{timestamps_csv}' の処理を開始します... (全 {total_lines} 件)")

    success_count = 0
    failed_lines = []

    # JSONLファイルを書き込みモードで開く (逐次書き込みのため)
    try:
        with open(output_jsonl_path, 'w', encoding='utf-8') as f_jsonl, \
                open(timestamps_csv, 'r', encoding='utf-8') as f_csv:

            reader = csv.reader(f_csv)
            try:
                next(reader)  # ヘッダー行をスキップ
            except StopIteration:
                print(f"エラー: CSVファイル '{timestamps_csv}' が空です。", file=sys.stderr)
                return

            progress_bar = tqdm.tqdm(enumerate(reader), total=total_lines, desc="データセット作成中", unit="件")

            for i, row in progress_bar:
                line_num = i + 2  # (ヘッダー行 + 0-based index)

                if len(row) < 3:
                    print(f"警告: CSV {line_num}行目 の形式が不正です（列が不足）。スキップします。", file=sys.stderr)
                    failed_lines.append((line_num, "列が不足"))
                    continue

                start_sec, end_sec, transcription = row

                # 入力値のバリデーション
                try:
                    start_f = float(start_sec)
                    end_f = float(end_sec)
                    duration = end_f - start_f
                    if duration <= 0:
                        print(
                            f"警告: CSV {line_num}行目 のデュレーションが0以下 ({duration:.2f}s) です。スキップします。",
                            file=sys.stderr)
                        failed_lines.append((line_num, f"デュレーションが0以下 ({duration:.2f}s)"))
                        continue
                except ValueError:
                    print(f"警告: CSV {line_num}行目 の時刻が数値ではありません。スキップします。", file=sys.stderr)
                    failed_lines.append((line_num, "時刻が数値ではない"))
                    continue

                output_filename = os.path.join(audio_output_dir, f'clip_{i + 1:04d}.wav')

                command = [
                    'ffmpeg',
                    '-ss', str(start_f),
                    '-i', source_media_path,
                    '-t', str(duration),
                    '-vn', '-acodec', 'pcm_s16le', '-ar', '16000', '-ac', '1',
                    '-y',  # 上書き許可
                    '-hide_banner',  # ロゴ等を非表示
                    '-loglevel', 'error',  # エラーのみ表示
                    output_filename
                ]

                try:
                    # ffmpegコマンドを実行
                    subprocess.run(command, check=True)
                    item = {
                        "audio": output_filename.replace('\\', '/'),
                        "text": transcription.strip()
                    }

                    f_jsonl.write(json.dumps(item, ensure_ascii=False) + '\n')
                    success_count += 1

                except subprocess.CalledProcessError:
                    print(
                        f"エラー: {output_filename} の作成に失敗しました。ffmpegコマンドを確認してください。",
                        file=sys.stderr)
                    failed_lines.append((line_num, "ffmpeg実行失敗"))
                except Exception as e:
                    print(f"予期せぬエラー (行 {line_num}): {e}", file=sys.stderr)
                    failed_lines.append((line_num, str(e)))

    except Exception as e:
        print(f"エラー: ファイル処理中にエラーが発生しました: {e}", file=sys.stderr)
        return

    print("-" * 30)
    print(f"✅ データセットの準備が完了しました。")
    print(f"音声クリップ (計 {success_count} / {total_lines} 件) を '{audio_output_dir}' に保存しました。")
    print(f"学習用JSONLファイルを '{output_jsonl_path}' に保存しました。")
    if failed_lines:
        print(f"\n⚠️ 失敗した行 ({len(failed_lines)} 件):")
        for line_num, reason in failed_lines:
            print(f"  行 {line_num}: {reason}")
    print("-" * 30)

if __name__ == '__main__':
    config = load_config()
    cfg = config['create_dataset']

    source_media_path = cfg['source_media_path']

    media_dir = os.path.dirname(os.path.abspath(source_media_path))
    stem = os.path.splitext(os.path.basename(source_media_path))[0]
    timestamps_csv = os.path.join(media_dir, f"{stem}.csv")
    output_dir = media_dir
    output_jsonl = os.path.join(media_dir, f"{stem}.jsonl")

    if not os.path.exists(source_media_path):
        print(f"エラー: 元のメディアファイル '{source_media_path}' が見つかりません", file=sys.stderr)
    elif not os.path.exists(timestamps_csv):
        print(f"エラー: タイムスタンプCSV '{timestamps_csv}' が見つかりません。", file=sys.stderr)
    else:
        create_dataset_jsonl(timestamps_csv, source_media_path, output_dir, output_jsonl)