"""Streamlit interface for training and composing MIDI melodies."""
from pathlib import Path
import tempfile
import streamlit as st
from music_data import midi_to_events, events_to_midi
from generate import generate

st.set_page_config(page_title="MelodyForge", page_icon="🎼", layout="wide")
st.markdown("""
<style>
.stApp {background: #10131b; color: #f4f1ea;}
.block-container {max-width: 1050px; padding-top: 3rem;}
.hero {padding: 2.2rem; border: 1px solid #343949; border-radius: 22px;
background: linear-gradient(120deg,#20283a,#171b27);}
.hero h1 {font-size: 3rem; letter-spacing: -.06em; margin: 0;}
.hero p {color: #b7bdcb; font-size: 1.05rem;}
</style>
<div class="hero">
<h1>MelodyForge <span style="color:#a99af7">♪</span></h1>
<p>Shape a phrase. Let the network take it somewhere new.</p>
</div>
""", unsafe_allow_html=True)

st.write("")
left, right = st.columns([1.15, 0.85], gap="large")
with left:
    st.subheader("Compose a melody")
    checkpoint = Path("artifacts/melody_lstm.pt")
    vocab_file = Path("artifacts/vocab.json")
    if not checkpoint.exists() or not vocab_file.exists():
        st.info("The model has not been trained yet. Add MIDI files to data/midi and run the training command in the README.")
    seed_text = st.text_input("Optional opening notes", placeholder="C4,D4,E4,G4")
    amount = st.slider("Length (notes)", 24, 192, 96, 8)
    temperature = st.slider("Creative variation", 0.2, 1.5, 0.85, 0.05)
    bpm = st.slider("Tempo", 60, 180, 110, 5)
    if st.button("Generate MIDI", type="primary", disabled=not (checkpoint.exists() and vocab_file.exists())):
        try:
            with st.spinner("Composing a new phrase..."):
                events = generate(str(checkpoint), str(vocab_file), seed_text, amount, temperature)
                output = Path("generated/melodyforge.mid")
                events_to_midi(events, output, bpm)
            st.success("Your melody is ready.")
            st.download_button("Download MIDI", output.read_bytes(), "melodyforge.mid", "audio/midi")
        except Exception as exc:
            st.error(f"Generation failed: {exc}")

with right:
    st.subheader("Explore a MIDI file")
    uploaded = st.file_uploader("Upload a MIDI file", type=["mid", "midi"])
    if uploaded:
        try:
            with tempfile.NamedTemporaryFile(suffix=".mid") as handle:
                handle.write(uploaded.getvalue())
                handle.flush()
                events = midi_to_events(handle.name)
            st.metric("Note events found", len(events))
            st.write("Preview")
            st.code("  ".join(events[:24]) if events else "No note events found")
        except Exception as exc:
            st.error(f"Could not read this MIDI file: {exc}")

st.divider()
st.caption("MelodyForge · LSTM-based symbolic music experiment · Train on MIDI files you are licensed to use.")
