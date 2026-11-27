import os

import numpy as np

SAMPLE_RATE = 16000
AUDIO_EXTENSIONS = (".wav", ".flac", ".ogg", ".mp3")


def list_noise_files(noise_dir: str) -> list:
    if not noise_dir or not os.path.isdir(noise_dir):
        return []
    return sorted(
        os.path.join(root, name)
        for root, _, names in os.walk(noise_dir)
        for name in names
        if name.lower().endswith(AUDIO_EXTENSIONS)
    )


def rms(audio: np.ndarray) -> float:
    if len(audio) == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))


def mix_noise(speech: np.ndarray, noise: np.ndarray, snr_db: float, rng) -> np.ndarray:
    """指定のSNRで雑音を重ねる。雑音が短ければ繰り返し、長ければランダムな位置を使う。"""
    if len(noise) == 0 or len(speech) == 0:
        return speech
    if len(noise) < len(speech):
        noise = np.tile(noise, len(speech) // len(noise) + 1)
    start = int(rng.integers(0, len(noise) - len(speech) + 1))
    noise = noise[start:start + len(speech)]

    speech_rms, noise_rms = rms(speech), rms(noise)
    if speech_rms == 0 or noise_rms == 0:
        return speech
    scale = speech_rms / (noise_rms * 10 ** (snr_db / 20))
    mixed = speech + noise * scale
    peak = float(np.max(np.abs(mixed)))
    if peak > 1.0:
        mixed = mixed / peak
    return mixed.astype(np.float32)


def load_random_segment(path: str, seconds: float, rng) -> np.ndarray:
    import librosa

    total = librosa.get_duration(path=path)
    offset = float(rng.uniform(0, total - seconds)) if total > seconds else 0.0
    audio, _ = librosa.load(path, sr=SAMPLE_RATE, offset=offset, duration=seconds)
    return audio


class WhisperTransform:
    """datasets.with_transform 用。読み込みのたびに特徴量を作る（Windowsのワーカーに渡せるようモジュール直下に定義）。"""

    def __init__(self, feature_extractor, tokenizer, augment_cfg=None, noise_files=None):
        self.feature_extractor = feature_extractor
        self.tokenizer = tokenizer
        self.augment_cfg = augment_cfg or {}
        self.noise_files = noise_files or []

    def augment(self, audio: np.ndarray, rng) -> np.ndarray:
        import librosa

        cfg = self.augment_cfg

        speed = cfg.get("speed_range", 0.0)
        if speed and rng.random() < cfg.get("speed_prob", 0.0):
            rate = float(rng.uniform(1.0 - speed, 1.0 + speed))
            audio = librosa.resample(audio, orig_sr=SAMPLE_RATE, target_sr=int(SAMPLE_RATE / rate))

        if self.noise_files and rng.random() < cfg.get("noise_prob", 0.0):
            path = self.noise_files[int(rng.integers(len(self.noise_files)))]
            noise = load_random_segment(path, len(audio) / SAMPLE_RATE, rng)
            snr_low, snr_high = cfg["snr_db_range"]
            audio = mix_noise(audio, noise, float(rng.uniform(snr_low, snr_high)), rng)

        gain_db = cfg.get("gain_db_range", 0.0)
        if gain_db:
            audio = audio * 10 ** (float(rng.uniform(-gain_db, gain_db)) / 20)
            audio = np.clip(audio, -1.0, 1.0)

        return audio.astype(np.float32)

    def __call__(self, batch: dict) -> dict:
        import librosa

        # 呼び出しごとに生成し、ワーカー間やエポック間で乱数が重ならないようにする
        rng = np.random.default_rng()
        features, labels = [], []
        for path, text in zip(batch["audio"], batch["text"]):
            audio, _ = librosa.load(path, sr=SAMPLE_RATE)
            if self.augment_cfg.get("enabled", False):
                audio = self.augment(audio, rng)
            features.append(self.feature_extractor(audio, sampling_rate=SAMPLE_RATE).input_features[0])
            labels.append(self.tokenizer(text_target=text).input_ids)
        return {"input_features": features, "labels": labels}
