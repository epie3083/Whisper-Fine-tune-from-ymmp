import json
import csv
import os
import sys

from config_loader import load_config
from projects import all_projects, is_up_to_date
from text_utils import clean_subtitle

# この秒数以下の重なりはフレーム丸めの誤差とみなす
OVERLAP_TOLERANCE_SEC = 0.05


def find_overlaps(subtitles):
    """開始時刻順の [start, end, ...] から、他の字幕と時間が重なる行の番号を返す。"""
    overlapped = set()
    latest_index = None
    for i, (start, end, *_) in enumerate(subtitles):
        if latest_index is not None:
            if subtitles[latest_index][1] - start > OVERLAP_TOLERANCE_SEC:
                overlapped.update((latest_index, i))
        if latest_index is None or end > subtitles[latest_index][1]:
            latest_index = i
    return overlapped


def parse_ymmp(ymmp_path, output_csv_path):
    try:
        with open(ymmp_path, "r", encoding="utf-8-sig") as f:
            data = json.load(f)
    except Exception as e:
        print(f"エラー: {ymmp_path} の読み込み中に問題が発生しました")
        print(e)
        return False

    if not data.get('Timelines') or len(data.get('Timelines')) == 0:
        print("エラー: タイムライン情報が見つかりませんでした")
        return False
    timeline = data['Timelines'][0]

    fps = timeline.get('VideoInfo', {}).get('FPS') or 60.0

    subtitles = []

    for item in timeline.get('Items', []):
        if 'Serif' in item and item['Serif']:
            try:
                start_frame = item['Frame']
                length_frames = item['Length']

                text = clean_subtitle(item['Serif'])
                if not text:
                    continue

                start_sec = start_frame / fps
                end_sec = (start_frame + length_frames) / fps

                subtitles.append([start_sec, end_sec, text])
            except KeyError as e:
                print(f"警告: 必要なキー {e} が見つからないため一部のアイテムをスキップしました")
                continue


    subtitles.sort(key=lambda x: x[0])

    overlapped = find_overlaps(subtitles)

    # 途中で止まった書きかけを完成品とみなさないよう、書き終えてから名前を変える
    temp_path = output_csv_path + '.tmp'
    with open(temp_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['start_sec', 'end_sec', 'transcription', 'overlap'])
        writer.writerows(row + [int(i in overlapped)] for i, row in enumerate(subtitles))
    os.replace(temp_path, output_csv_path)

    print(f"'{output_csv_path}'の作成が完了しました。 {len(subtitles)} 件の字幕を抽出しました")
    print(f"時間が重なる字幕: {len(overlapped)} 件")
    return True

if __name__ == '__main__':
    failed = []
    for project in all_projects(load_config()):
        if is_up_to_date(project.csv, project.ymmp):
            print(f"[{project.name}] 作成済みのためスキップします")
            continue
        print(f"\n[{project.name}]")
        if not parse_ymmp(project.ymmp, project.csv):
            failed.append(project.name)
    if failed:
        sys.exit(f"エラー: 失敗したフォルダがあります: {', '.join(failed)}")