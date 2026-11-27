import json
import csv

from config_loader import load_config
from projects import all_projects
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
        return

    if not data.get('Timelines') or len(data.get('Timelines')) == 0:
        print("エラー: タイムライン情報が見つかりませんでした")
        return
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

    with open(output_csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['start_sec', 'end_sec', 'transcription', 'overlap'])
        writer.writerows(row + [int(i in overlapped)] for i, row in enumerate(subtitles))

    print(f"'{output_csv_path}'の作成が完了しました。 {len(subtitles)} 件の字幕を抽出しました")
    print(f"時間が重なる字幕: {len(overlapped)} 件")

if __name__ == '__main__':
    for project in all_projects(load_config()):
        print(f"\n[{project.name}]")
        parse_ymmp(project.ymmp, project.csv)