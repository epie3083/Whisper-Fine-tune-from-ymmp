"""学習前の準備をまとめて実行する。作成済みのものは各スクリプトがスキップする。"""
import os
import subprocess
import sys

STEPS = [
    "parse_ymmp.py",
    "create_dataset.py",
    "merge_metadata.py",   # 数秒で終わるため毎回実行する
    "filter_dataset.py",
    "collect_noise.py",
]


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    for number, script in enumerate(STEPS, 1):
        print(f"\n===== [{number}/{len(STEPS)}] {script} =====", flush=True)
        if subprocess.run([sys.executable, os.path.join(script_dir, script)]).returncode != 0:
            sys.exit(f"\n{script} でエラーが発生したため中断しました。直して再実行すると、続きから進みます。")
    print("\n準備が完了しました。次は evaluate_model.py（学習前の評価）と train_whisper.py です。")


if __name__ == "__main__":
    main()
