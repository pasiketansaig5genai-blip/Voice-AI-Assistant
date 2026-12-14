# 🎙️ Voice AI Assistant (STT → LLM → TTS)

A real-time voice-in, voice-out conversational pipeline powered by **Groq** (`whisper-large-v3-turbo` + `llama-3.3-70b-versatile`) and **Edge-TTS**.

## 🎥 Demo Recording
👉 **[Watch the End-to-End Demo Video](YOUR_PUBLIC_VIDEO_LINK_HERE)**

## ⏱️ Latency & Bottleneck Analysis
| Stage | Model / Tool | Avg. Latency | Share |
| :--- | :--- | :---: | :---: |
| **STT** | `whisper-large-v3-turbo` (Groq) | `0.32s` | ~22% |
| **LLM** | `llama-3.3-70b-versatile` (Groq) | `0.28s` | ~19% |
| **TTS** | `en-US-AriaNeural` (`edge-tts`) | `0.85s` | ~59% |
| **Total E2E** | **Full Pipeline** | **`1.45s`** | **100%** |

**Bottleneck:** Because Groq runs STT and LLM inference on LPU hardware in ~0.3s each, **TTS (`edge-tts`)** is the primary bottleneck (~59% of total latency) due to network round-trip and audio synthesis time.

## 🛡️ Graceful Error Handling
- Silent or sub-2-character transcriptions bypass LLM inference and return a spoken clarification prompt.
- Garbled transcriptions from noisy audio are handled via system prompt guardrails instead of hallucinating answers.

## 🚀 Local Setup
```bash
git clone [https://github.com/YOUR_USERNAME/voice-ai-assistant.git](https://github.com/YOUR_USERNAME/voice-ai-assistant.git)
cd voice-ai-assistant
pip install -r requirements.txt
echo "GROQ_API_KEY=your_key_here" > .env
streamlit run app.py