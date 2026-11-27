"""data フォルダから、動画(音声)と ymmp が1つずつあるフォルダを集める。"""
import os
import sys
from dataclasses import dataclass

MEDIA_EXTENSIONS = (".mp4", ".mkv", ".mov", ".avi", ".webm", ".wav", ".mp3", ".m4a", ".flac")
ROLES = ("train", "validation", "test")


@dataclass
class Project:
    name: str
    media: str
    ymmp: str

    # csv と jsonl は動画と同じ名前にする（ymmp の名前が違ってもよい）
    @property
    def csv(self):
        return os.path.splitext(self.media)[0] + ".csv"

    @property
    def jsonl(self):
        return os.path.splitext(self.media)[0] + ".jsonl"


def find_projects(config) -> dict:
    """{"train": [...], "validation": [...], "test": [...]} を返す。"""
    cfg = config["projects"]
    data_dir = cfg["data_dir"]
    held_out = {role: cfg.get(role) or [] for role in ("validation", "test")}

    if not os.path.isdir(data_dir):
        sys.exit(f"エラー: データフォルダ '{data_dir}' がありません。")

    found = {}
    for name in sorted(os.listdir(data_dir)):
        folder = os.path.join(data_dir, name)
        if not os.path.isdir(folder):
            continue
        files = sorted(f for f in os.listdir(folder) if os.path.isfile(os.path.join(folder, f)))
        ymmps = [f for f in files if f.lower().endswith(".ymmp")]
        media = [f for f in files if f.lower().endswith(MEDIA_EXTENSIONS)]
        if not ymmps:
            continue
        if len(ymmps) != 1 or len(media) != 1:
            print(f"警告: '{folder}' は ymmp {len(ymmps)} 個、動画(音声) {len(media)} 個のためスキップします。",
                  file=sys.stderr)
            continue
        found[name] = Project(name, os.path.join(folder, media[0]), os.path.join(folder, ymmps[0]))

    # 名前の打ち間違いで評価用の動画が学習に混ざらないように止める
    missing = [n for names in held_out.values() for n in names if n not in found]
    if missing:
        sys.exit(f"エラー: projects で指定したフォルダが見つからないか使えません: {', '.join(missing)}")
    if set(held_out["validation"]) & set(held_out["test"]):
        sys.exit("エラー: 同じフォルダが validation と test の両方に指定されています。")

    result = {role: [found[n] for n in names] for role, names in held_out.items()}
    used = set(held_out["validation"]) | set(held_out["test"])
    result["train"] = [p for n, p in found.items() if n not in used]
    return result


def all_projects(config) -> list:
    projects = find_projects(config)
    result = [p for role in ROLES for p in projects[role]]
    if not result:
        sys.exit("エラー: 動画(音声)と ymmp が1つずつあるフォルダが見つかりません。")
    return result


def held_out_jsonl(config, role) -> str:
    """validation / test の統合先。フォルダが指定されていなければ None。"""
    if not config["projects"].get(role):
        return None
    return config["merge_metadata"][f"{role}_output_file"]
