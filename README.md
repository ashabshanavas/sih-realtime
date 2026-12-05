# SIH 2026 — Real-Time Adaptive Noise Cancellation

AI/ML-based adaptive noise cancellation for defence communication. Suppresses stationary, non-stationary, and impulsive noise while preserving speech intelligibility in real time.

> **Status:** Real-time laptop simulation with DeepFilterNet is working. Jetson deployment, transient limiter, NLMS, and the custom model are next.

## Demo
https://github.com/user-attachments/assets/5645327d-5ec4-4ac4-b444-9a96c4a4bda8

## Architecture

```text
Primary Mic → Transient Limiter → Neural Denoiser → NLMS Filter → Headset
                                                        ▲
                                                  Reference Mic
```

The current simulation runs: `Mic → 10 ms blocks (16 kHz) → DeepFilterNet → Output`

## Quick Start

Requires Python 3.11–3.13, a microphone, and speakers/headphones.

```bash
git clone <REPOSITORY_URL>
cd sih

python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

python -m pip install --upgrade pip
python -m pip install numpy sounddevice dfnstream-py
```

Check your audio devices (update device numbers in the scripts if needed):

```bash
python -c "import sounddevice as sd; print(sd.query_devices())"
```

Test basic audio (no denoising), then run the neural denoiser:

```bash
python realtime/pass_through.py
python realtime/live_deepfilter.py
```

Speak into the mic. Press `q` + Enter to stop and see processing stats.

## Notes

- **Latency:** Reported numbers are processing time and Real-Time Factor (RTF = processing time / 10 ms block), not true end-to-end latency, which needs a hardware loopback to measure.
- **Sample rate:** DeepFilterNet streams at 48 kHz while the app uses 16 kHz, so this integration is experimental. The final system needs proper streaming resampling or a custom model at the target rate.
- **Model interface:** `output, state = enhance_frame(frame_160, state)` lets DeepFilterNet be swapped for our own model without changing the audio pipeline.
- **Audio callback:** Keep it lightweight (no `print`, file I/O, or model loading).

## Key Files

| File | Purpose |
| --- | --- |
| `realtime/pass_through.py` | Mic → output test |
| `realtime/live_deepfilter.py` | Main live DeepFilterNet demo |
| `realtime/deepfilter_adapter.py` | App interface ↔ DeepFilterNet |
| `realtime/enhancer.py` | Model-independent interface |
| `realtime/realtime_pipeline.py` | Generic streaming pipeline |

## Roadmap

1. ✅ Real-time audio I/O
2. 🟡 Neural denoiser (experimental; sample-rate handling pending)
3. ⬜ Transient limiter + two-mic NLMS filter
4. ⬜ Full pipeline with switchable modes (RAW / LIMITER / NEURAL / NLMS / FULL)
5. ⬜ Jetson deployment (PyTorch → ONNX → TensorRT)

## Evaluation (planned)

SNR improvement, STOI, PESQ, SI-SDR, RTF, and end-to-end latency, tested per noise type (gunshot, helicopter, engine, drone, wind, siren) across multiple input SNRs. Metrics must come directly from evaluation scripts, and the test set stays frozen and is never trained on.

## Troubleshooting

- **No mic/sound:** Check `sd.query_devices()` and OS microphone permissions (macOS: Privacy & Security → Microphone).
- **DeepFilterNet fails to load:** Activate the venv, run `pip install dfnstream-py`, then `python realtime/test_deepfilter.py`.
