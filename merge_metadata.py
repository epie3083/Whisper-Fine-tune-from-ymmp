import pandas as pd
import os
import sys

from config_loader import load_config

config = load_config()
cfg = config['merge_metadata']

input_files = cfg['input_files']
output_file = cfg['output_file']

all_data = []

for jsonl_file in input_files:
    if not os.path.isfile(jsonl_file):
        print(f"警告: '{jsonl_file}' が見つかりません。スキップします。", file=sys.stderr)
        continue

    try:
        df = pd.read_json(jsonl_file, lines=True)

        if 'audio' not in df.columns or 'text' not in df.columns:
            print(f"'{jsonl_file}' は必要な 'audio' または 'text' カラムを含んでいません。スキップします。")
            continue

        all_data.append(df)
        print(f"'{jsonl_file}' を読み込みました。({len(df)}件)")

    except Exception as e:
        print(f"'{jsonl_file}' の読み込み中にエラーが発生しました: {e}")

if all_data:
    # 全てのデータフレームを結合
    combined_df = pd.concat(all_data, ignore_index=True)

    # orient='records' と lines=True で JSONL 形式に
    # force_ascii=False で日本語がそのまま保存されるように
    combined_df.to_json(
        output_file,
        orient='records',
        lines=True,
        force_ascii=False
    )

    print(f"\nメタデータの統合が完了しました。保存先: '{output_file}' (合計: {len(combined_df)}件)")
else:
    print("データフォルダ内に有効な .jsonl ファイルが見つかりませんでした。")