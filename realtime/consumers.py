import json
import time
import numpy as np
import webrtcvad
from channels.generic.websocket import AsyncWebsocketConsumer

from .inference import detect_endpoint

TARGET_SR = 16000
FRAME_MS = 20
STOP_HOLD_MS = 500


class AudioConsumer(AsyncWebsocketConsumer):
    async def connect(self):
        await self.accept()

        self.vad = webrtcvad.Vad(1)

        self.buf = np.zeros((0,), dtype=np.float32)

        # 前端真实采样率，默认先按 16k
        self.input_sr = 16000

        # 最多缓存 3 秒“原始输入采样率”的音频
        self.max_seconds = 3.0
        self.max_len = int(self.max_seconds * self.input_sr)

        self.latest_text = ""
        self.last_status = "Idle"
        self.stop_until_ms = 0

        self.webrtc_recent_speech = False
        self.webrtc_silence_run = 0

    def _refresh_max_len(self):
        self.max_len = int(self.max_seconds * self.input_sr)

    def _push(self, x: np.ndarray):
        self.buf = np.concatenate([self.buf, x])
        if len(self.buf) > self.max_len:
            self.buf = self.buf[-self.max_len:]

    def _update_webrtc_hint(self, x: np.ndarray):
        """
        WebRTC VAD 只支持 8k/16k/32k/48k 的 10/20/30ms PCM16 帧。
        如果输入采样率不在支持列表里，就跳过这个 hint。
        """
        if self.input_sr not in (8000, 16000, 32000, 48000):
            return

        frame_samples = int(self.input_sr * FRAME_MS / 1000)
        if frame_samples <= 0:
            return

        pcm16 = (np.clip(x, -1, 1) * 32767).astype(np.int16)

        any_speech = False
        silence_run = self.webrtc_silence_run

        for start in range(0, len(pcm16) - frame_samples + 1, frame_samples):
            fb = pcm16[start:start + frame_samples].tobytes()
            try:
                is_speech = self.vad.is_speech(fb, self.input_sr)
            except Exception:
                break

            if is_speech:
                any_speech = True
                silence_run = 0
            else:
                silence_run += 1

        self.webrtc_recent_speech = any_speech
        self.webrtc_silence_run = silence_run

    async def receive(self, text_data=None, bytes_data=None):
        now_ms = int(time.time() * 1000)

        # 1) 文本消息
        if text_data is not None:
            try:
                payload = json.loads(text_data)

                msg_type = payload.get("type", "")

                if msg_type == "audio_config":
                    sr = int(payload.get("sample_rate", 16000))
                    if sr > 0:
                        self.input_sr = sr
                        self._refresh_max_len()

                    await self.send(text_data=json.dumps({
                        "type": "audio_config_ack",
                        "sample_rate": self.input_sr,
                        "status": self.last_status,
                    }))
                    return

                self.latest_text = (
                    payload.get("text")
                    or payload.get("partial_text")
                    or payload.get("transcript")
                    or ""
                )
            except Exception:
                self.latest_text = text_data or ""

            await self.send(text_data=json.dumps({
                "type": "text_ack",
                "text": self.latest_text
            }))
            return

        # 2) 音频消息
        if bytes_data is None:
            return

        if now_ms < self.stop_until_ms:
            await self.send(text_data=json.dumps({
                "status": "Stop",
                "p_end": None,
                "text": self.latest_text,
                "debug": {
                    "hold": True
                }
            }))
            return

        x = np.frombuffer(bytes_data, dtype=np.float32)

        if x.size == 0:
            await self.send(text_data=json.dumps({
                "status": self.last_status,
                "p_end": None,
                "text": self.latest_text,
                "debug": {
                    "empty_chunk": True
                }
            }))
            return

        self._push(x)
        self._update_webrtc_hint(x)

        result = detect_endpoint(
            self.buf,
            self.input_sr,   # 这里必须用真实输入采样率
            asr_text=self.latest_text,
            hop_ms=20,
            seq_ms=1000
        )

        is_speaking = result["is_speaking"]
        is_endpoint = result["is_endpoint"]
        p_end = result["p_end"]
        debug = result.get("debug", {})

        if is_endpoint:
            status_out = "Stop"
            self.stop_until_ms = now_ms + STOP_HOLD_MS
        elif is_speaking:
            status_out = "Speaking"
        else:
            status_out = "Idle"

        self.last_status = status_out

        await self.send(text_data=json.dumps({
            "status": status_out,
            "p_end": p_end,
            "text": self.latest_text,
            "debug": {
                **debug,
                "input_sr": self.input_sr,
                "webrtc_recent_speech": self.webrtc_recent_speech,
                "webrtc_silence_run": self.webrtc_silence_run,
            }
        }))