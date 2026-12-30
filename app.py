"""Streamlit interface for training and composing MIDI melodies."""
from pathlib import Path
import tempfile
import zipfile
from io import BytesIO

import streamlit as st

from music_data import midi_to_events, events_to_midi
from generate import generate
from train import train_model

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
compose, studio = st.tabs(["Compose", "Training studio"])

with compose:
    left, right = st.columns([1.15, 0.85], gap="large")
    with left:
        st.subheader("Compose a melody")
        checkpoint = Path("artifacts/melody_lstm.pt")
        vocab_file = Path("artifacts/vocab.json")
        trained = checkpoint.exists() and vocab_file.exists()
        if not trained:
            st.info("Train a model in the Training studio before generating a melody.")
        else:
            st.success("A trained model is ready.")
        seed_text = st.text_input("Optional opening notes", placeholder="C4,D4,E4,G4")
        amount = st.slider("Length (notes)", 24, 192, 96, 8)
        temperature = st.slider("Creative variation", 0.2, 1.5, 0.85, 0.05)
        bpm = st.slider("Tempo", 60, 180, 110, 5)
        if st.button("Generate MIDI", type="primary", disabled=not trained):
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
        st.subheader("Inspect a MIDI file")
        uploaded = st.file_uploader("Choose a MIDI file to preview", type=["mid", "midi"], key="preview_midi")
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

with studio:
    st.subheader("Train your melody model")
    st.write("Add MIDI examples you own or are licensed to use. MelodyForge learns note and duration patterns from these files.")
    training_files = st.file_uploader(
        "Training MIDI collection",
        type=["mid", "midi", "zip"],
        accept_multiple_files=True,
        key="training_midis",
        help="Select MIDI files or a ZIP containing MIDI files. Uploaded files are processed in this app session and are not committed to GitHub."
    )
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        epochs = st.number_input("Training epochs", min_value=1, max_value=100, value=15, step=1)
    with col_b:
        window = st.number_input("Sequence window", min_value=8, max_value=64, value=32, step=4)
    with col_c:
        batch_size = st.selectbox("Batch size", [16, 32, 64, 128], index=1)

    if training_files:
        total_kb = sum(len(item.getvalue()) for item in training_files) / 1024
        st.caption(f"{len(training_files)} MIDI file(s) selected · {total_kb:.1f} KB")
    if st.button("Train LSTM model", type="primary", disabled=not training_files):
        progress = st.progress(0)
        status = st.empty()
        try:
            with tempfile.TemporaryDirectory(prefix="melodyforge-") as temp_dir:
                data_dir = Path(temp_dir) / "midi"
                data_dir.mkdir()
                midi_count = 0
                for item in training_files:
                    payload = item.getvalue()
                    if Path(item.name).suffix.lower() == ".zip":
                        try:
                            with zipfile.ZipFile(BytesIO(payload)) as archive:
                                for member in archive.infolist():
                                    member_path = Path(member.filename)
                                    if member.is_dir() or member_path.suffix.lower() not in {".mid", ".midi"}:
                                        continue
                                    if member.file_size > 25 * 1024 * 1024:
                                        continue
                                    extracted = archive.read(member)
                                    safe_name = member_path.name
                                    (data_dir / f"{midi_count}_{safe_name}").write_bytes(extracted)
                                    midi_count += 1
                        except zipfile.BadZipFile as exc:
                            raise ValueError(f"{item.name} is not a valid ZIP archive.") from exc
                    elif Path(item.name).suffix.lower() in {".mid", ".midi"}:
                        safe_name = Path(item.name).name
                        (data_dir / f"{midi_count}_{safe_name}").write_bytes(payload)
                        midi_count += 1

                if midi_count == 0:
                    raise ValueError("No MIDI files were found. Upload .mid/.midi files or a ZIP containing them.")

                def report_progress(epoch, total, loss):
                    progress.progress(epoch / total)
                    status.write(f"Epoch {epoch}/{total} · training loss: {loss:.4f}")

                with st.spinner("Training the LSTM. Larger collections and more epochs take longer..."):
                    result = train_model(
                        data_dir=data_dir,
                        epochs=int(epochs),
                        window=int(window),
                        batch_size=int(batch_size),
                        progress_callback=report_progress,
                    )
            st.success("Training completed. Your model is ready to compose.")
            metric_a, metric_b, metric_c = st.columns(3)
            metric_a.metric("MIDI files used", result["files"])
            metric_b.metric("Training windows", result["windows"])
            metric_c.metric("Final loss", f"{result['final_loss']:.4f}")
            st.info("Switch to the Compose tab to generate a MIDI melody.")
        except Exception as exc:
            st.error(f"Training could not complete: {exc}")

st.divider()
st.caption("MelodyForge · LSTM-based symbolic music experiment · Use MIDI files you are licensed to use.")
