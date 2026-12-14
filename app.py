import tempfile
import streamlit as st
from pipeline import run_voice_pipeline

st.set_page_config(page_title="Voice AI Assistant", page_icon="🎙️", layout="centered")

st.title("🎙️ Voice-In, Voice-Out AI Assistant")
st.caption("Pipeline: Groq Whisper (STT) → Groq Llama 3.3 (LLM) → Edge-TTS (TTS)")

input_mode = st.radio(
    "Select Audio Input:",
    ["🎤 Live Microphone", "📁 Upload Audio File"],
    horizontal=True
)

audio_bytes = None
file_suffix = ".wav"

if input_mode == "🎤 Live Microphone":
    mic_audio = st.audio_input("Click the microphone to record")
    if mic_audio is not None:
        audio_bytes = mic_audio.read()
        file_suffix = ".wav"
else:
    uploaded_file = st.file_uploader("Upload audio", type=["wav", "mp3", "m4a", "ogg", "webm"])
    if uploaded_file is not None:
        audio_bytes = uploaded_file.read()
        file_suffix = f".{uploaded_file.name.split('.')[-1]}"

if audio_bytes is not None:
    st.audio(audio_bytes)

    if st.button("🚀 Run Voice Assistant", type="primary"):
        with st.spinner("Running STT → LLM → TTS..."):
            try:
                with tempfile.NamedTemporaryFile(delete=False, suffix=file_suffix) as tmp_in:
                    tmp_in.write(audio_bytes)
                    tmp_in_path = tmp_in.name

                result = run_voice_pipeline(tmp_in_path, "assistant_reply.mp3")

                st.success("Pipeline completed!")

                col1, col2 = st.columns(2)
                with col1:
                    st.subheader("📝 Transcribed Text")
                    st.info(result["transcript"] or "*[No speech detected]*")
                with col2:
                    st.subheader("🤖 Assistant Reply")
                    st.write(result["response_text"])

                st.subheader("🔊 Spoken Audio Response")
                st.audio(result["output_audio"], format="audio/mp3", autoplay=True)

                st.divider()
                st.subheader("⏱️ Latency & Bottleneck Breakdown")
                lat = result["latency"]
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("STT", f"{lat['stt_sec']}s")
                c2.metric("LLM", f"{lat['llm_sec']}s")
                c3.metric("TTS", f"{lat['tts_sec']}s")
                c4.metric("Total E2E", f"{lat['total_sec']}s")
                st.warning(f"**Bottleneck:** {lat['bottleneck']}")

            except Exception as e:
                st.error(f"Handled audio processing error gracefully: {e}")