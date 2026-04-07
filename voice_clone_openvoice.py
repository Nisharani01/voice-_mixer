# ============================================================
# REAL VOICE CLONING — OpenVoice V2
# Clones YOUR actual voice from uploaded sample
# Python 3.12 compatible | Google Colab
# ============================================================

# ── CELL 1: Install ───────────────────────────────────────
!pip install gradio pydub soundfile numpy scipy --quiet
!pip install torch torchaudio --quiet
!pip install librosa --quiet

# Clone OpenVoice repo
!git clone https://github.com/myshell-ai/OpenVoice.git --quiet
%cd OpenVoice
!pip install -r requirements.txt --quiet
%cd ..

# Download pretrained checkpoints
!mkdir -p checkpoints_v2
!wget -q "https://myshell-public-repo-host.s3.amazonaws.com/openvoice/checkpoints_v2_0417.zip" -O ckpt.zip
!unzip -q ckpt.zip -d checkpoints_v2
!rm ckpt.zip
print("✅ Setup complete!")

# ── CELL 2: Imports ───────────────────────────────────────
import os
import sys
import uuid
import random
import torch
import numpy as np
import soundfile as sf
import gradio as gr
from pydub import AudioSegment

sys.path.insert(0, "/content/OpenVoice")

from openvoice import se_extractor
from openvoice.api import ToneColorConverter

print("✅ Imports done")
print(f"🖥  Device: {'CUDA (GPU)' if torch.cuda.is_available() else 'CPU'}")

# ── CELL 3: Load OpenVoice Model ──────────────────────────
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CKPT_DIR = "/content/checkpoints_v2/checkpoints_v2"

print("⏳ Loading OpenVoice tone color converter...")
tone_converter = ToneColorConverter(
    f"{CKPT_DIR}/converter/config.json",
    device=DEVICE
)
tone_converter.load_ckpt(f"{CKPT_DIR}/converter/checkpoint.pth")
print("✅ OpenVoice model ready!")

# ── CELL 4: Load MeloTTS as base TTS ──────────────────────
!pip install git+https://github.com/myshell-ai/MeloTTS.git --quiet
!python -m unidic download --quiet 2>/dev/null || true

from melo.api import TTS as MeloTTS

LANG_MODEL_MAP = {
    "English (US)":     ("EN",    "EN-US"),
    "English (UK)":     ("EN",    "EN-BR"),
    "English (Indian)": ("EN",    "EN_INDIA"),
    "English (AU)":     ("EN",    "EN-AU"),
    "Spanish":          ("ES",    "ES"),
    "French":           ("FR",    "FR"),
    "Chinese":          ("ZH",    "ZH"),
    "Japanese":         ("JP",    "JP"),
    "Korean":           ("KR",    "KR"),
}

print("⏳ Loading MeloTTS base model (EN)...")
_tts_cache = {}

def get_tts(lang_code: str):
    if lang_code not in _tts_cache:
        _tts_cache[lang_code] = MeloTTS(language=lang_code, device=DEVICE)
    return _tts_cache[lang_code]

# Pre-load English
get_tts("EN")
print("✅ MeloTTS ready!")

# ── CELL 5: Helper Functions ──────────────────────────────

TMP_DIR = "/content/voxmirror_tmp"
os.makedirs(TMP_DIR, exist_ok=True)


def convert_to_wav(input_path: str, target_sr: int = 22050) -> str:
    """Convert any audio to mono WAV at target sample rate."""
    out = f"{TMP_DIR}/ref_{uuid.uuid4().hex[:6]}.wav"
    audio = AudioSegment.from_file(input_path)
    audio = audio.set_channels(1).set_frame_rate(target_sr)
    audio.export(out, format="wav")
    return out


def get_duration(path: str) -> float:
    audio = AudioSegment.from_file(path)
    return len(audio) / 1000.0


def validate_sample(audio_path: str):
    try:
        dur = get_duration(audio_path)
        if dur < 3:
            return False, f"⚠️ Too short ({dur:.1f}s) — need at least 3 seconds."
        if dur > 120:
            return False, f"⚠️ Too long ({dur:.1f}s) — trim to under 2 minutes."
        return True, f"✅ Sample valid — {dur:.1f} seconds detected"
    except Exception as e:
        return False, f"❌ Error reading sample: {e}"


def clone_voice(
    voice_sample_path: str,
    text: str,
    language: str,
    speed: float,
) -> tuple:
    """
    1. Use MeloTTS to synthesize base speech
    2. Extract tone color (voice fingerprint) from user's sample
    3. Apply tone color to base speech → cloned output
    """

    if voice_sample_path is None:
        return None, "❌ Please upload a voice sample first."
    if not text.strip():
        return None, "❌ Please enter some text."

    # Validate
    ok, msg = validate_sample(voice_sample_path)
    if not ok:
        return None, msg

    lang_code, speaker_key = LANG_MODEL_MAP.get(language, ("EN", "EN-US"))

    uid         = uuid.uuid4().hex[:8]
    base_path   = f"{TMP_DIR}/base_{uid}.wav"
    output_path = f"{TMP_DIR}/cloned_{uid}.wav"

    try:
        # ── Step 1: Base TTS synthesis ─────────────────
        print(f"🗣  Synthesizing base speech [{lang_code} / {speaker_key}]...")
        tts_model  = get_tts(lang_code)
        speaker_id = tts_model.hps.data.spk2id[speaker_key]

        tts_model.tts_to_file(
            text,
            speaker_id,
            base_path,
            speed=speed,
            quiet=True,
        )
        print(f"   Base saved → {base_path}")

        # ── Step 2: Extract voice fingerprint ──────────
        print("🔍 Extracting voice fingerprint from your sample...")
        ref_wav = convert_to_wav(voice_sample_path)
        target_se, _ = se_extractor.get_se(
            ref_wav,
            tone_converter,
            vad=True,           # strip silence automatically
        )
        print("   Voice fingerprint extracted ✅")

        # ── Step 3: Extract base TTS speaker embedding ─
        source_se, _ = se_extractor.get_se(
            base_path,
            tone_converter,
            vad=True,
        )

        # ── Step 4: Tone color conversion ──────────────
        print("🎨 Applying YOUR voice tone to the speech...")
        tone_converter.convert(
            audio_src_path=base_path,
            src_se=source_se,
            tgt_se=target_se,
            output_path=output_path,
            message="@MyShell",
        )
        print(f"✅ Cloned audio saved → {output_path}")

        dur = get_duration(output_path)
        return output_path, f"✅ Done! Generated {dur:.1f}s of speech in YOUR voice."

    except Exception as e:
        import traceback
        traceback.print_exc()
        return None, f"❌ Error during cloning: {str(e)}"


# ── CELL 6: Gradio UI ─────────────────────────────────────

SAMPLE_TEXTS = [
    "Hello! This is my own cloned voice speaking through AI.",
    "The quick brown fox jumps over the lazy dog.",
    "Artificial intelligence is transforming the world around us every single day.",
    "Welcome to the future of voice technology. Your voice, anywhere, anytime.",
    "Good morning! I hope you have a wonderful and productive day ahead.",
]

CSS = """
.gradio-container { max-width: 980px !important; margin: auto; }
#title  { text-align: center; }
#sub    { text-align: center; color: #aaa; font-size: 15px; margin-bottom: 20px; }
"""

with gr.Blocks(css=CSS, title="VoxMirror — Real Voice Cloning") as demo:

    gr.Markdown("# 🎙 VoxMirror — Real Voice Cloning (OpenVoice V2)", elem_id="title")
    gr.Markdown(
        "Upload **your own voice** → Type text → Get speech in **your** cloned voice",
        elem_id="sub"
    )

    with gr.Row():

        # ── LEFT ──────────────────────────────────────
        with gr.Column(scale=1):

            gr.Markdown("### 🎤 Step 1 — Your Voice Sample")
            gr.Markdown(
                "_Record or upload **3–30 seconds** of your own voice. "
                "Speak clearly with minimal background noise._",
            )
            voice_input = gr.Audio(
                label="Your voice sample",
                sources=["upload", "microphone"],
                type="filepath",
            )
            validate_btn   = gr.Button("🔍 Validate sample", size="sm")
            sample_status  = gr.Textbox(
                label="Validation",
                interactive=False,
                placeholder="Upload a sample then click Validate...",
            )

            gr.Markdown("### 📝 Step 2 — Text to Speak")
            text_input = gr.Textbox(
                label="Text",
                placeholder="What should your cloned voice say?",
                lines=5,
            )
            with gr.Row():
                sample_btn = gr.Button("📋 Random text",  size="sm")
                clear_btn  = gr.Button("🗑 Clear text",   size="sm")

            gr.Markdown("### ⚙️ Step 3 — Settings")
            language_dd = gr.Dropdown(
                choices=list(LANG_MODEL_MAP.keys()),
                value="English (US)",
                label="Language",
            )
            speed_slider = gr.Slider(
                0.6, 1.4, value=1.0, step=0.05,
                label="Speaking speed",
            )

            generate_btn = gr.Button(
                "⚡ Clone My Voice & Generate",
                variant="primary",
            )

        # ── RIGHT ─────────────────────────────────────
        with gr.Column(scale=1):

            gr.Markdown("### 🔊 Output — Your Cloned Voice")
            status_box = gr.Textbox(
                label="Status",
                interactive=False,
                placeholder="Generation status will appear here...",
            )
            audio_out = gr.Audio(
                label="Cloned voice output (play / download)",
                type="filepath",
                interactive=False,
            )
            file_out = gr.File(
                label="⬇ Download cloned audio",
                interactive=False,
                visible=False,
            )

            gr.Markdown("---")
            gr.Markdown("""
**🔑 How it actually clones your voice:**
1. **MeloTTS** synthesizes natural-sounding base speech
2. **OpenVoice** extracts your unique voice fingerprint (tone color)
3. The fingerprint is applied to the base speech → output sounds like YOU

**💡 Tips:**
- Speak naturally in your sample — no need to perform
- 10–20 seconds gives the best cloning accuracy
- Noisy recordings reduce quality — use headphones mic if possible
- GPU runtime strongly recommended (Runtime → T4 GPU)
            """)

    # ── Events ────────────────────────────────────────

    def on_validate(audio):
        if audio is None:
            return "⚠️ No audio provided."
        ok, msg = validate_sample(audio)
        return msg

    def on_generate(audio, text, lang, speed):
        path, status = clone_voice(audio, text, lang, speed)
        if path:
            return status, path, gr.update(value=path, visible=True)
        return status, None, gr.update(visible=False)

    validate_btn.click(fn=on_validate,  inputs=[voice_input], outputs=[sample_status])

    generate_btn.click(
        fn=on_generate,
        inputs=[voice_input, text_input, language_dd, speed_slider],
        outputs=[status_box, audio_out, file_out],
    )

    sample_btn.click(fn=lambda: random.choice(SAMPLE_TEXTS), outputs=[text_input])
    clear_btn.click( fn=lambda: "",                           outputs=[text_input])


# ── CELL 7: Launch ────────────────────────────────────────
demo.launch(share=True, debug=True)
