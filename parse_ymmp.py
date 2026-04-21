import json
import csv
import os

from config_loader import load_config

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

                text = item['Serif'].strip()
                if not text:
                    continue

                start_sec = start_frame / fps
                end_sec = (start_frame + length_frames) / fps

                subtitles.append([start_sec, end_sec, text])
            except KeyError as e:
                print(f"警告: 必要なキー {e} が見つからないため一部のアイテムをスキップしました")
                continue


    subtitles.sort(key=lambda x: x[0])

    with open(output_csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['start_sec', 'end_sec', 'transcription'])
        writer.writerows(subtitles)

    print(f"'{output_csv_path}'の作成が完了しました。 {len(subtitles)} 件の字幕を抽出しました")

if __name__ == '__main__':
    config = load_config()
    cfg = config['parse_ymmp']

    ymmp_file = cfg['ymmp_file']

    ymmp_dir = os.path.dirname(os.path.abspath(ymmp_file))
    stem = os.path.splitext(os.path.basename(ymmp_file))[0]
    output_csv = os.path.join(ymmp_dir, f"{stem}.csv")

    if os.path.exists(ymmp_file):
        parse_ymmp(ymmp_file, output_csv)
    else:
        print(f"エラー: '{ymmp_file}' が見つかりません")