import pandas as pd
import os
import sys

from config_loader import load_config
from projects import ROLES, find_projects


def merge(input_files, output_file):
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

    if not all_data:
        # 古い統合結果が残ったまま使われないように止める
        sys.exit(f"エラー: '{output_file}' にまとめる有効な .jsonl ファイルがありません。")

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

    print(f"保存先: '{output_file}' (合計: {len(combined_df)}件)")


def main():
    config = load_config()
    cfg = config['merge_metadata']
    projects = find_projects(config)
    outputs = {
        "train": cfg['output_file'],
        "validation": cfg['validation_output_file'],
        "test": cfg['test_output_file'],
    }

    for role in ROLES:
        # 学習用は必須。validation / test は指定がある場合だけ
        if role != "train" and not projects[role]:
            continue
        print(f"\n[{role}] {', '.join(p.name for p in projects[role])}")
        merge([p.jsonl for p in projects[role]], outputs[role])


if __name__ == "__main__":
    main()
