# Realtime Endpoint Detection Demo

A real-time speech endpoint detection demo built with **Django Channels + WebSocket** on the backend and **browser microphone + Web Speech API** on the frontend.

The system continuously streams microphone audio to the backend, combines:

- acoustic features
- Silero VAD speech probability
- a BiLSTM endpoint classifier
- partial ASR text veto

and returns one of three real-time states:

- `Idle`
- `Speaking`
- `Stop`

This helps reduce two common problems in endpoint detection:

1. **Do not cut too early on connectors** like `and`, `but`, `because`
2. **Do not treat noise as speech**

---

## 1. Project Overview

This project is a real-time endpoint detection system for spoken input.

### Frontend
The frontend:
- captures microphone audio in the browser
- sends audio chunks to the backend through WebSocket
- optionally uses browser ASR (`SpeechRecognition`) to generate partial text
- sends partial text to the backend for connector-based veto
- displays the backend status in real time

### Backend
The backend:
- receives audio chunks via Django Channels WebSocket
- keeps a rolling buffer of recent audio
- extracts acoustic features
- computes Silero VAD probability sequence
- runs a BiLSTM endpoint model
- uses text heuristics to avoid stopping on incomplete phrases
- returns `Idle`, `Speaking`, or `Stop`

---

## 2. System Architecture

```text
Microphone
   ↓
Frontend (HTML + JS)
   ├─ send audio chunks over WebSocket
   └─ send partial ASR text over WebSocket
   ↓
Django Channels WebSocket Consumer
   ↓
Audio buffer + resampling + feature extraction
   ↓
Silero VAD + speaking gate + BiLSTM endpoint classifier + text veto
   ↓
Return status: Idle / Speaking / Stop
   ↓
Frontend UI update
```

---

## 3. Project Structure

Example structure:

```text
project_root/
│
├─ manage.py
├─ requirements.txt
├─ bilstm_endpoint_ckpt.pt
│
├─ project_name/
│  ├─ settings.py
│  ├─ asgi.py
│  ├─ urls.py
│  └─ routing.py
│
├─ realtime/
│  ├─ __init__.py
│  ├─ consumers.py
│  ├─ inference.py
│  ├─ routing.py
│  └─ ...
│
└─ frontend/
   └─ index.html
```

Adjust the names if your Django project/app names are different.

---

## 4. Requirements

* Python 3.10+ recommended
* pip or conda
* A modern browser (Chrome recommended)
* Microphone permission enabled
* A trained checkpoint file:

  * `bilstm_endpoint_ckpt.pt`

### Recommended browser

Chrome is recommended because browser-side ASR support is best with:

* `SpeechRecognition`
* `webkitSpeechRecognition`

If browser ASR is not supported, the system can still run in audio-only mode, but connector veto will be weaker.

---

## 5. Python Dependencies

Create a `requirements.txt` like this:

```txt
Django>=4.2
channels>=4.0
daphne>=4.0
numpy>=1.24
torch>=2.0
librosa>=0.10
webrtcvad-wheels>=2.0.14
soundfile>=0.12
```

If you prefer `webrtcvad` instead of `webrtcvad-wheels`, you can try:

```txt
webrtcvad>=2.0.10
```

but `webrtcvad-wheels` is usually easier to install.

---

## 6. Installation

### Option A: using `venv`

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

### Option B: using conda

Create environment:

```bash
conda create -n endpoint-demo python=3.10 -y
conda activate endpoint-demo
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## 7. Important Files

### 7.1 Model checkpoint

Place your trained checkpoint in the project root:

```text
bilstm_endpoint_ckpt.pt
```

Or set it with an environment variable:

```bash
export BILSTM_CKPT=/absolute/path/to/bilstm_endpoint_ckpt.pt
```

On Windows PowerShell:

```powershell
$env:BILSTM_CKPT="C:\path\to\bilstm_endpoint_ckpt.pt"
```

---

## 8. Django Channels Setup

Make sure `channels` is in `INSTALLED_APPS` in `settings.py`:

```python
INSTALLED_APPS = [
    ...
    "channels",
    "realtime",
]
```

Set ASGI application:

```python
ASGI_APPLICATION = "project_name.asgi.application"
```

For simple local development, use an in-memory channel layer:

```python
CHANNEL_LAYERS = {
    "default": {
        "BACKEND": "channels.layers.InMemoryChannelLayer",
    },
}
```

---

## 9. Routing Setup

### `realtime/routing.py`

```python
from django.urls import re_path
from .consumers import AudioConsumer

websocket_urlpatterns = [
    re_path(r"ws/audio/$", AudioConsumer.as_asgi()),
]
```

### `project_name/routing.py`

```python
from channels.routing import ProtocolTypeRouter, URLRouter
from channels.auth import AuthMiddlewareStack
import realtime.routing

application = ProtocolTypeRouter({
    "websocket": AuthMiddlewareStack(
        URLRouter(
            realtime.routing.websocket_urlpatterns
        )
    ),
})
```

### `project_name/asgi.py`

Example:

```python
import os
from django.core.asgi import get_asgi_application
from channels.routing import ProtocolTypeRouter, URLRouter
from channels.auth import AuthMiddlewareStack
import realtime.routing

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "project_name.settings")

django_asgi_app = get_asgi_application()

application = ProtocolTypeRouter({
    "http": django_asgi_app,
    "websocket": AuthMiddlewareStack(
        URLRouter(realtime.routing.websocket_urlpatterns)
    ),
})
```

Replace `project_name` with your actual Django project name.

---

## 10. How to Run

### Step 1: start the Django server

Run:

```bash
python manage.py runserver
```

Default server address:

```text
http://127.0.0.1:8000/
```

WebSocket endpoint:

```text
ws://127.0.0.1:8000/ws/audio/
```

---

### Step 2: open the frontend page

Open your frontend HTML file in a browser.

If your frontend input box asks for WebSocket URL, use:

```text
ws://localhost:8000/ws/audio/
```

or

```text
ws://127.0.0.1:8000/ws/audio/
```

---

### Step 3: allow microphone access

When the browser asks for permission:

* allow microphone
* start speaking

You should then see real-time status updates:

* `Idle`
* `Speaking`
* `Stop`

---

## 11. Frontend Behavior

The frontend sends two types of messages.

### 11.1 Audio config message

After startup, frontend sends:

```json
{
  "type": "audio_config",
  "sample_rate": 16000,
  "chunk_size": 4096
}
```

This tells the backend the actual browser audio sample rate.

### 11.2 Audio binary chunks

Frontend continuously sends raw `Float32Array` audio bytes over WebSocket.

### 11.3 Partial transcript text

If browser ASR is supported, frontend also sends text messages like:

```json
{
  "text": "because I think",
  "final_text": ""
}
```

The backend uses this text to avoid stopping too early on incomplete phrases.

---

## 12. Backend Logic Summary

The backend receives audio and text, then performs:

1. **resample audio to 16k**
2. **extract frame-level features**

   * log RMS
   * spectral centroid
   * zero crossing rate
3. **compute Silero VAD probability sequence**
4. **build a robust speaking gate**

   * smoothing
   * relative energy threshold
   * hysteresis
   * simple noise suppression
5. **run BiLSTM endpoint classifier**
6. **apply text veto**

   * connectors such as `and`, `but`, `because`
   * unfinished punctuation such as `,`, `...`, `:`
7. **return final status**

   * `Idle`
   * `Speaking`
   * `Stop`

---

## 13. Output Format

Backend messages look like this:

```json
{
  "status": "Speaking",
  "p_end": 0.21,
  "text": "because I think",
  "debug": {
    "threshold": 0.57,
    "tail_silence_frames": 4,
    "recent_speech_frames": 18,
    "veto_not_finished": true
  }
}
```

Where:

* `status` = current UI state
* `p_end` = endpoint probability from BiLSTM
* `text` = latest partial transcript
* `debug` = internal debugging info

---

## 14. Common Issues

### 14.1 WebSocket connects, then immediately closes

Possible causes:

* backend exception
* unsupported Silero input window size
* wrong consumer/routing configuration
* frontend audio callback not running

Check backend traceback carefully.

---

### 14.2 Silero VAD error: supported values 512 / 256

Silero requires fixed input size:

* `512` samples for `16000 Hz`
* `256` samples for `8000 Hz`

Do **not** feed unsupported window sizes like `768`.

---

### 14.3 Always showing `Idle`

Common reasons:

* frontend audio not actually being sent
* browser sample rate mismatch not handled
* speaking gate thresholds too strict
* microphone permission denied

Check:

* frontend logs
* backend debug values
* `input_sr`
* `recent_speech_frames`

---

### 14.4 Browser ASR not supported

If `SpeechRecognition` is unavailable, the demo can still run with audio-only endpoint detection, but connector-based veto will be limited.

Use Chrome if possible.

---

### 14.5 `torch.hub.load(...)` download issues

The first time Silero loads, it may need internet access and cache setup.

If loading from `torch.hub` fails, make sure:

* internet access is available once for initial download
* PyTorch can write to cache directory

---

## 15. Suggested Test Sentences

### Complete sentence

* `I want to go home.`
* `That is all.`

Expected:

* `Speaking` while talking
* `Stop` after the sentence ends

### Incomplete phrase / connector

* `because I think`
* `and`
* `but I...`

Expected:

* system should avoid stopping too early

### Noise only

* keyboard noise
* fan noise
* breathing

Expected:

* should mostly remain `Idle`

---

## 16. Notes on Local Development

This project is intended as a local demo / research prototype.

It currently uses:

* browser audio capture
* browser-side ASR
* Django Channels WebSocket
* local model inference

For production use, you may want to improve:

* audio pipeline stability
* ASR synchronization
* logging control
* model packaging
* deployment architecture

---

## 17. Example Commands

Install dependencies:

```bash
pip install -r requirements.txt
```

Run server:

```bash
python manage.py runserver
```

Optional: specify checkpoint path:

```bash
export BILSTM_CKPT=./bilstm_endpoint_ckpt.pt
python manage.py runserver
```

---

## 18. Acknowledgements

This project combines:

* Django Channels for real-time communication
* Silero VAD for speech probability estimation
* a BiLSTM endpoint classifier for sequence-level endpoint prediction
* browser Web Speech API for partial transcript guidance

---

## 19. License

For research / demo use only unless otherwise specified.