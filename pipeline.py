import os
import time
import asyncio
import edge_tts
from groq import Groq
from dotenv import load_dotenv

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))


def transcribe_audio(audio_file_path: str) -> tuple[str, float]:
    """Stage 1: Speech-to-Text (STT) using Groq Whisper."""
    start_time = time.perf_counter()
    try:
        with open(audio_file_path, "rb") as audio_file:
            transcription = client.audio.transcriptions.create(
                file=(os.path.basename(audio_file_path), audio_file.read()),
                model="whisper-large-v3-turbo",
                response_format="text"
            )
        elapsed = time.perf_counter() - start_time
        return transcription.strip(), round(elapsed, 3)
    except Exception as e:
        raise RuntimeError(f"STT failed: {str(e)}") from e


def generate_response(user_text: str) -> tuple[str, float]:
    """Stage 2: LLM response with graceful fallback for unclear/noisy input."""
    start_time = time.perf_counter()

    # Guardrail for empty or near-empty transcripts
    if not user_text or len(user_text.strip()) < 2:
        elapsed = time.perf_counter() - start_time
        fallback = (
            "I couldn't catch any clear speech—there may have been background noise. "
            "Could you please repeat your question?"
        )
        return fallback, round(elapsed, 3)

    system_prompt = (
        "You are a helpful, concise voice assistant. Keep answers natural, "
        "conversational, and under 3 sentences so they sound good spoken aloud. "
        "If the transcribed text seems garbled or nonsensical due to background noise, "
        "politely ask the user to repeat themselves rather than guessing."
    )

    chat_completion = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text}
        ],
        temperature=0.7,
        max_tokens=150
    )
    reply = chat_completion.choices[0].message.content.strip()
    elapsed = time.perf_counter() - start_time
    return reply, round(elapsed, 3)


async def _tts_async(text: str, output_path: str, voice: str = "en-US-AriaNeural"):
    communicate = edge_tts.Communicate(text, voice)
    await communicate.save(output_path)


def synthesize_speech(text: str, output_path: str = "response.mp3") -> tuple[str, float]:
    """Stage 3: Text-to-Speech (TTS) converting text into playable MP3."""
    start_time = time.perf_counter()
    asyncio.run(_tts_async(text, output_path))
    elapsed = time.perf_counter() - start_time
    return output_path, round(elapsed, 3)


def run_voice_pipeline(audio_input_path: str, output_audio_path: str = "response.mp3") -> dict:
    """Runs STT -> LLM -> TTS end-to-end and reports latency metrics."""
    total_start = time.perf_counter()

    transcript, stt_time = transcribe_audio(audio_input_path)
    llm_reply, llm_time = generate_response(transcript)
    audio_out, tts_time = synthesize_speech(llm_reply, output_audio_path)

    total_time = round(time.perf_counter() - total_start, 3)

    timings = {
        "STT (Groq Whisper)": stt_time,
        "LLM (Groq GPT-OSS-20B)": llm_time,
        "TTS (Edge-TTS)": tts_time,
    }
    bottleneck = max(timings, key=timings.get)

    return {
        "transcript": transcript,
        "response_text": llm_reply,
        "output_audio": audio_out,
        "latency": {
            "stt_sec": stt_time,
            "llm_sec": llm_time,
            "tts_sec": tts_time,
            "total_sec": total_time,
            "bottleneck": bottleneck,
        },
    }