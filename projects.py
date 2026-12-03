"""data フォルダから、動画(音声)と ymmp が1つずつあるフォルダを集める。"""
import hashlib
import json
import os
import sys
from dataclasses import dataclass

MEDIA_EXTENSIONS = (".mp4", ".mkv", ".mov", ".avi", ".webm", ".wav", ".mp3", ".m4a", ".flac")
ROLES = ("train", "validation", "test")
MIN_FOLDERS_FOR_AUTO_SPLIT = 3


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


def is_up_to_date(output, *inputs) -> bool:
    """output があり、どの input よりも新しければ True（作り直し不要）。"""
    if not os.path.isfile(output):
        return False
    return all(os.path.getmtime(output) >= os.path.getmtime(path) for path in inputs)


def apply_auto_split(held_out, names, split_file):
    """指定のない validation / test を1フォルダずつ選び、split_file に記録して固定する。"""
    roles = [role for role in ("validation", "test") if not held_out[role]]
    if not roles:
        return

    record = {}
    if os.path.isfile(split_file):
        with open(split_file, "r", encoding="utf-8") as f:
            record = json.load(f)

    used = {n for values in held_out.values() for n in values}
    new_roles = []
    for role in roles:
        recorded = [n for n in record.get(role, []) if n not in used]
        # 勝手に選び直すと、過去に学習した動画が評価用になりうるので止める
        missing = [n for n in recorded if n not in names]
        if missing:
            sys.exit(f"エラー: 評価用に記録したフォルダ {', '.join(missing)} が使えません。"
                     f"フォルダを直すか、選び直す場合は '{split_file}' を削除してください。")
        if recorded:
            held_out[role] = recorded
            used.update(recorded)
        else:
            new_roles.append(role)

    if not new_roles:
        return
    if len(names) < MIN_FOLDERS_FOR_AUTO_SPLIT:
        print(f"警告: フォルダが{MIN_FOLDERS_FOR_AUTO_SPLIT}個未満のため、評価用を自動選択しません。",
              file=sys.stderr)
        return

    # 名前のハッシュ順にして、どのPCで実行しても同じ結果にする
    candidates = sorted((n for n in names if n not in used),
                        key=lambda n: hashlib.sha256(n.encode("utf-8")).hexdigest())
    if len(candidates) <= len(new_roles):
        sys.exit("エラー: 学習に使うフォルダが残りません。projects の指定を見直してください。")
    for role, name in zip(new_roles, candidates):
        held_out[role] = [name]
        record[role] = [name]
        print(f"{role} 用のフォルダを自動で選びました: {name}（'{split_file}' に記録。"
              f"対象は今あるフォルダ{len(names)}個の中から。データを足しても変わらないので、"
              "全データを置いてからの実行をおすすめします）")

    os.makedirs(os.path.dirname(split_file) or ".", exist_ok=True)
    with open(split_file, "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)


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
    if cfg.get("auto_split"):
        apply_auto_split(held_out, list(found), cfg["split_file"])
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


def held_out_jsonls(config) -> list:
    """[validation, test] の統合先。対象フォルダがない側は None。"""
    projects = find_projects(config)
    return [
        config["merge_metadata"][f"{role}_output_file"] if projects[role] else None
        for role in ("validation", "test")
    ]
