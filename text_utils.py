import re
import unicodedata


def clean_subtitle(text: str) -> str:
    """字幕内の改行を除去する。英数字同士の間だけは空白を残す。"""
    lines = [line.strip() for line in re.split(r"[\r\n]+", text) if line.strip()]
    result = ""
    for line in lines:
        if result and result[-1].isascii() and line[0].isascii():
            result += " "
        result += line
    return result


def normalize_for_cer(text: str) -> str:
    """CER比較用の正規化（NFKC、小文字化、空白・句読点・制御文字の除去）。"""
    text = unicodedata.normalize("NFKC", text).lower()
    return "".join(
        ch for ch in text
        if unicodedata.category(ch)[0] not in ("P", "Z", "C") and ch not in "~〜"
    )


def corpus_cer(references: list, predictions: list) -> float:
    """正規化後の全体CER（%）。正規化で空になる正解は除く。"""
    import jiwer

    pairs = [(normalize_for_cer(r), normalize_for_cer(p)) for r, p in zip(references, predictions)]
    pairs = [(r, p) for r, p in pairs if r]
    if not pairs:
        raise ValueError("CERを計算できる正解テキストがありません。")
    return 100 * jiwer.cer([r for r, _ in pairs], [p for _, p in pairs])
