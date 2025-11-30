from google import genai
from google.cloud import texttospeech
import simpleaudio as sa
import os
from dotenv import load_dotenv


# ------------------- LOAD ENV -------------------
load_dotenv()

GEMINI_KEY = os.getenv("GEMINI_API_KEY")
GOOGLE_KEY_PATH = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")

# Configure Google TTS credentials
os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = GOOGLE_KEY_PATH

# Gemini Client
client = genai.Client(api_key=GEMINI_KEY)


# ------------------- LLM FUNCTION -------------------
def ask_gemini(prompt):
    response = client.models.generate_content(
        model="gemini-2.0-flash",
        contents=prompt
    )
    return response.text


# ------------------- TTS + PLAY (No Saving) -------------------
def play_tts(text):
    tts_client = texttospeech.TextToSpeechClient()

    synthesis_input = texttospeech.SynthesisInput(text=text)

    voice = texttospeech.VoiceSelectionParams(
        language_code="en-US",
        name="en-US-Neural2-C",            # Female natural voice
        ssml_gender=texttospeech.SsmlVoiceGender.FEMALE
    )

    audio_config = texttospeech.AudioConfig(
        audio_encoding=texttospeech.AudioEncoding.LINEAR16,   # WAV format (raw)
        speaking_rate=1.0
    )

    response = tts_client.synthesize_speech(
        input=synthesis_input,
        voice=voice,
        audio_config=audio_config
    )

    # audio_content = RAW PCM bytes
    audio_bytes = response.audio_content

    # Play directly from memory using simpleaudio
    play_obj = sa.play_buffer(
        audio_bytes,
        num_channels=1,
        bytes_per_sample=2,
        sample_rate=24000   # Google TTS default sample rate for LINEAR16
    )

    play_obj.wait_done()   # wait until playback finishes


# ------------------- MAIN PROGRAM -------------------
if __name__ == "__main__":
    while True:
        prompt = input("\nAsk something (or type 'exit'): ")

        if prompt.lower() == "exit":
            break

        print("\n🤖 Gemini thinking...")
        response_text = ask_gemini(prompt)
        print("\n💬 TEXT RESPONSE:\n", response_text)

        print("\n🔊 SPEAKING without saving file...")
        play_tts(response_text)
