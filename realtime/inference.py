import os
import re
import numpy as np
import torch
import torch.nn as nn
import librosa

# =========================================================
# 1) BiLSTM endpoint model
# =========================================================
class BiLSTMClassifier(nn.Module):
    def __init__(self, d_in=4, hidden=32, layers=1, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=d_in,
            hidden_size=hidden,
            num_layers=layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if layers > 1 else 0.0
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden * 2),
            nn.Dropout(dropout),
            nn.Linear(hidden * 2, 1)
        )

    def forward(self, x, mask):
        lengths = mask.sum(dim=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths, batch_first=True, enforce_sorted=False
        )
        _, (h, _) = self.lstm(packed)
        h_f = h[-2]
        h_b = h[-1]
        h_cat = torch.cat([h_f, h_b], dim=1)
        return self.head(h_cat).squeeze(1)


CKPT_PATH = os.environ.get("BILSTM_CKPT", "bilstm_endpoint_ckpt.pt")


def load_ckpt():
    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    cfg = ckpt["model_config"]

    model = BiLSTMClassifier(
        d_in=cfg["d_in"],
        hidden=32,
        layers=3,
        dropout=0.1
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    mu = np.array(ckpt["norm"]["mu"], dtype=np.float32)
    sigma = np.array(ckpt["norm"]["sigma"], dtype=np.float32)
    thr = float(ckpt["threshold"])
    return model, mu, sigma, thr


BILSTM, MU, SIGMA, THR = load_ckpt()

# =========================================================
# 2) Silero VAD
# =========================================================
silero_model, silero_utils = torch.hub.load(
    repo_or_dir="snakers4/silero-vad",
    model="silero_vad",
    force_reload=False
)
silero_model.eval()

# =========================================================
# 3) Text heuristics: connector / unfinished sentence veto
# =========================================================
END_PUNCT = set(list("!.?。！？"))
WEAK_PUNCT = set(list(",，、;；:：…"))
TRAILING_INCOMPLETE = ("-", "—", "…", "...", ":", "：", ",", "，", "、")

CONNECTORS_EN = {
    "and", "but", "because", "so", "or", "if", "then", "when", "while",
    "though", "although", "also", "still", "unless", "since", "yet",
    "however", "therefore", "meanwhile"
}

CONNECTORS_ZH = {
    "然后", "但是", "因为", "所以", "如果", "或者", "而且", "并且",
    "不过", "然后呢", "就是说", "就是", "然后我", "因为我"
}


def normalize_text(t: str) -> str:
    t = (t or "").strip()
    t = re.sub(r"\s+", " ", t)
    return t


def last_token(text: str) -> str:
    toks = text.strip().split()
    return toks[-1].lower() if toks else ""


def text_suggests_not_finished(text: str) -> bool:
    text = normalize_text(text)
    if len(text) == 0:
        return True

    if text[-1] in END_PUNCT:
        return False

    if any(text.endswith(s) for s in TRAILING_INCOMPLETE):
        return True

    if text[-1] in WEAK_PUNCT:
        return True

    lt = last_token(text)
    if lt in CONNECTORS_EN:
        return True

    for w in CONNECTORS_ZH:
        if text.endswith(w):
            return True

    return False

# =========================================================
# 4) Audio helpers
# =========================================================
def to_mono(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x)
    if x.ndim == 1:
        return x
    return x.mean(axis=1) if x.shape[0] >= x.shape[1] else x.mean(axis=0)


def resample_audio(x: np.ndarray, sr: int, target_sr: int = 16000):
    x = to_mono(x).astype(np.float32)
    if sr != target_sr:
        x = librosa.resample(x, orig_sr=sr, target_sr=target_sr).astype(np.float32)
        sr = target_sr
    return x, sr


def slice_last_ms(x: np.ndarray, sr: int, ms: int) -> np.ndarray:
    n = int(sr * ms / 1000)
    return x[-n:] if len(x) > n else x


def moving_average(x: np.ndarray, k: int = 5) -> np.ndarray:
    if len(x) == 0:
        return x.astype(np.float32)
    k = max(1, int(k))
    pad = k // 2
    xp = np.pad(x, (pad, pad), mode="edge")
    kernel = np.ones(k, dtype=np.float32) / k
    return np.convolve(xp, kernel, mode="valid").astype(np.float32)


def count_trailing_run(mask: np.ndarray, value: bool) -> int:
    c = 0
    for v in mask[::-1]:
        if bool(v) == value:
            c += 1
        else:
            break
    return c


def has_recent_speech(mask: np.ndarray, min_speech_frames: int = 8) -> bool:
    return int(mask.sum()) >= min_speech_frames

# =========================================================
# 5) Frame features
# =========================================================
def frame_features_basic(y: np.ndarray, sr: int, hop_ms: int = 20, frame_ms: int = 25) -> np.ndarray:
    hop = max(1, int(sr * hop_ms / 1000))
    frame = max(hop + 1, int(sr * frame_ms / 1000))

    rms = librosa.feature.rms(y=y, frame_length=frame, hop_length=hop)[0]
    log_rms = np.log(rms + 1e-8)

    centroid = librosa.feature.spectral_centroid(y=y, sr=sr, hop_length=hop)[0]
    zcr = librosa.feature.zero_crossing_rate(y, hop_length=hop)[0]

    L = min(len(log_rms), len(centroid), len(zcr))
    return np.stack([log_rms[:L], centroid[:L], zcr[:L]], axis=1).astype(np.float32)


@torch.no_grad()
def silero_prob_sequence(
    y_16k: np.ndarray,
    sr: int = 16000,
    window_samples: int = 512,   # 必须是 512 for 16k
    hop_samples: int = 320       # 可以自己调，20ms=320
) -> np.ndarray:
    assert sr == 16000, "Resample to 16k before calling"

    y = torch.from_numpy(y_16k).float()

    if y.numel() < window_samples:
        pad = window_samples - y.numel()
        y = torch.nn.functional.pad(y, (0, pad))

    probs = []
    for start in range(0, y.numel() - window_samples + 1, hop_samples):
        chunk = y[start:start + window_samples].unsqueeze(0)
        p = silero_model(chunk, sr).item()
        probs.append(p)

    if len(probs) == 0:
        return np.zeros(1, dtype=np.float32)

    return np.asarray(probs, dtype=np.float32)


def estimate_noise_floor(log_rms: np.ndarray, q: float = 0.2) -> float:
    if len(log_rms) == 0:
        return -10.0
    return float(np.quantile(log_rms, q))


def compute_noise_robust_features(y_16k: np.ndarray, sr: int = 16000, hop_ms: int = 20):
    y = np.asarray(y_16k, dtype=np.float32)
    F = frame_features_basic(y, sr=sr, hop_ms=hop_ms)

    log_rms = F[:, 0]
    centroid = F[:, 1]
    zcr = F[:, 2]

    hop_samples = int(sr * hop_ms / 1000)
    probs = silero_prob_sequence(
        y,
        sr=sr,
        window_samples=512,
        hop_samples=hop_samples
    )

    L = min(len(log_rms), len(centroid), len(zcr), len(probs))
    if L == 0:
        return {
            "log_rms": np.zeros(1, dtype=np.float32),
            "centroid": np.zeros(1, dtype=np.float32),
            "zcr": np.zeros(1, dtype=np.float32),
            "silero": np.zeros(1, dtype=np.float32),
        }

    log_rms = moving_average(log_rms[:L], k=5)
    centroid = moving_average(centroid[:L], k=5)
    zcr = moving_average(zcr[:L], k=5)
    probs = moving_average(probs[:L], k=5)

    return {
        "log_rms": log_rms.astype(np.float32),
        "centroid": centroid.astype(np.float32),
        "zcr": zcr.astype(np.float32),
        "silero": probs.astype(np.float32),
    }

# =========================================================
# 6) Build BiLSTM sequence
# =========================================================
def build_sequence_tensor(y_16k: np.ndarray, sr: int = 16000, hop_ms: int = 20, seq_ms: int = 1000) -> np.ndarray:
    y_seq = slice_last_ms(y_16k, sr, seq_ms)
    F = frame_features_basic(y_seq, sr, hop_ms=hop_ms)

    hop_samples = int(sr * hop_ms / 1000)
    probs = silero_prob_sequence(
        y_seq,
        sr=sr,
        window_samples=512,
        hop_samples=hop_samples
    )

    L = min(len(F), len(probs))
    if L == 0:
        return np.zeros((1, 4), dtype=np.float32)

    seq = np.concatenate([F[:L], probs[:L].reshape(-1, 1)], axis=1).astype(np.float32)
    return seq


@torch.no_grad()
def bilstm_predict_p_end(audio_array, sr, hop_ms=20, seq_ms=1000, device=None) -> float:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    BILSTM.to(device).eval()

    x, sr = resample_audio(audio_array, sr, 16000)
    seq = build_sequence_tensor(x, sr, hop_ms=hop_ms, seq_ms=seq_ms).astype(np.float32)
    seq = (seq - MU) / (SIGMA + 1e-8)

    X = torch.from_numpy(seq).unsqueeze(0).float().to(device)
    mask = torch.ones((1, seq.shape[0]), dtype=torch.bool).to(device)

    logit = BILSTM(X, mask)
    return float(torch.sigmoid(logit).item())

# =========================================================
# 7) Speaking gate
# =========================================================
def speech_mask_from_features(
    feats: dict,
    enter_silero: float = 0.45,
    exit_silero: float = 0.25,
    min_rel_energy: float = 0.45,
    max_noise_zcr: float = 0.28,
    max_noise_centroid: float = 4200.0,
):
    sil = feats["silero"]
    log_rms = feats["log_rms"]
    zcr = feats["zcr"]
    centroid = feats["centroid"]

    noise_floor = estimate_noise_floor(log_rms, q=0.2)
    rel_energy = log_rms - noise_floor

    noisy_like = (zcr > max_noise_zcr) & (centroid > max_noise_centroid) & (sil < 0.75)

    mask = np.zeros_like(sil, dtype=np.bool_)
    speaking = False

    for i in range(len(sil)):
        if not speaking:
            if (sil[i] >= enter_silero) and (rel_energy[i] >= min_rel_energy) and (not noisy_like[i]):
                speaking = True
        else:
            if (sil[i] < exit_silero) or (rel_energy[i] < 0.3):
                speaking = False
        mask[i] = speaking

    return mask, rel_energy, noise_floor

# =========================================================
# 8) Main API
# =========================================================
@torch.no_grad()
def detect_endpoint(
    audio_array,
    sr,
    asr_text: str = "",
    hop_ms: int = 20,
    seq_ms: int = 1000,
):
    x, sr = resample_audio(audio_array, sr, 16000)
    y = slice_last_ms(x, sr, seq_ms)

    feats = compute_noise_robust_features(y, sr=sr, hop_ms=hop_ms)
    speech_mask, rel_energy, noise_floor = speech_mask_from_features(feats)

    sil = feats["silero"]
    log_rms = feats["log_rms"]

    recent_speech_frames = int(speech_mask.sum())
    trailing_silence_frames = count_trailing_run(speech_mask, False)

    is_speaking = has_recent_speech(speech_mask, min_speech_frames=4) and (trailing_silence_frames < 12)
    enough_prior_speech = has_recent_speech(speech_mask, min_speech_frames=4)
    enough_tail_silence = trailing_silence_frames >= 10  # 200ms

    if enough_prior_speech and enough_tail_silence:
        p_end = bilstm_predict_p_end(y, sr, hop_ms=hop_ms, seq_ms=seq_ms)
    else:
        p_end = 0.0

    veto_not_finished = text_suggests_not_finished(asr_text)

    is_endpoint = (
        enough_prior_speech
        and enough_tail_silence
        and (p_end >= THR)
        and (not veto_not_finished)
    )

    return {
        "is_speaking": bool(is_speaking),
        "is_endpoint": bool(is_endpoint),
        "p_end": float(p_end),
        "debug": {
            "threshold": float(THR),
            "tail_silence_frames": int(trailing_silence_frames),
            "recent_speech_frames": int(recent_speech_frames),
            "silero_mean": float(np.mean(sil)) if len(sil) else 0.0,
            "silero_std": float(np.std(sil)) if len(sil) else 0.0,
            "log_rms_mean": float(np.mean(log_rms)) if len(log_rms) else 0.0,
            "rel_energy_mean": float(np.mean(rel_energy)) if len(rel_energy) else 0.0,
            "noise_floor": float(noise_floor),
            "veto_not_finished": bool(veto_not_finished),
            "text": asr_text,
        }
    }


@torch.no_grad()
def detect_speaking(
    audio_array,
    sr,
    hop_ms: int = 20,
    seq_ms: int = 1000,
):
    x, sr = resample_audio(audio_array, sr, 16000)
    y = slice_last_ms(x, sr, seq_ms)

    feats = compute_noise_robust_features(y, sr=sr, hop_ms=hop_ms)
    speech_mask, rel_energy, noise_floor = speech_mask_from_features(feats)

    trailing_silence_frames = count_trailing_run(speech_mask, False)
    recent_speech_frames = int(speech_mask.sum())

    is_speaking = has_recent_speech(speech_mask, min_speech_frames=8) and (trailing_silence_frames < 10)

    return {
        "is_speaking": bool(is_speaking),
        "debug": {
            "tail_silence_frames": int(trailing_silence_frames),
            "recent_speech_frames": int(recent_speech_frames),
            "noise_floor": float(noise_floor),
            "rel_energy_mean": float(np.mean(rel_energy)) if len(rel_energy) else 0.0,
        }
    }