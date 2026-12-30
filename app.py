"""MelodyForge — a distinctive, dark editorial studio for AI melody generation."""
from pathlib import Path
import tempfile
import zipfile
from io import BytesIO

import streamlit as st

from music_data import midi_to_events, events_to_midi
from generate import generate
from train import train_model

st.set_page_config(page_title="MelodyForge — Sound Lab", page_icon="🎛️", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&family=Playfair+Display:ital,wght@0,600;1,600&display=swap');

:root {
  --mf-bg: #10110f;
  --mf-panel: #191b17;
  --mf-panel-2: #20231d;
  --mf-line: rgba(232, 225, 202, .13);
  --mf-ink: #f0eddf;
  --mf-muted: #a4a493;
  --mf-lime: #d3f36b;
  --mf-copper: #d69a68;
}
.stApp {
  background:
    radial-gradient(ellipse at 12% 0%, rgba(211,243,107,.09), transparent 30%),
    radial-gradient(ellipse at 92% 12%, rgba(214,154,104,.08), transparent 28%),
    var(--mf-bg);
  color: var(--mf-ink);
  font-family: 'Manrope', sans-serif;
}
.block-container {max-width: 1240px; padding-top: 2.1rem; padding-bottom: 4rem;}
h1,h2,h3,h4,p,span,label {font-family:'Manrope',sans-serif;}
h1,h2,h3 {color:var(--mf-ink)!important; letter-spacing:-.045em;}
p, .stMarkdown, label {color:var(--mf-ink);}
small, .stCaption, [data-testid="stCaptionContainer"] {color:var(--mf-muted)!important;}
#MainMenu, footer, header {visibility:hidden;}
[data-testid="stTabs"] [role="tablist"] {
  gap: 9px; border-bottom: 1px solid var(--mf-line); padding-bottom: 12px;
}
[data-testid="stTabs"] button[role="tab"] {
  border:1px solid var(--mf-line); border-radius:999px; padding:10px 19px;
  background:#171914; color:var(--mf-muted); font-weight:700;
}
[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
  color:#15170f; background:var(--mf-lime); border-color:var(--mf-lime);
}
.stButton>button, .stDownloadButton>button {
  border-radius:999px; border:1px solid var(--mf-lime); background:var(--mf-lime);
  color:#17190f; font-weight:800; min-height:3rem; padding:0 1.35rem;
  transition:transform .18s ease, filter .18s ease;
}
.stButton>button:hover, .stDownloadButton>button:hover {transform:translateY(-2px);filter:brightness(1.06);color:#17190f;}
.stButton>button:disabled {background:#34372d;border-color:#34372d;color:#858878;}
[data-testid="stFileUploader"] section {
  background:#171914; border:1px dashed rgba(211,243,107,.42); border-radius:16px;
}
[data-testid="stFileUploader"] button {border-radius:999px;}
input, textarea, [data-baseweb="select"]>div, [data-baseweb="input"]>div {
  background:#171914!important; border-color:var(--mf-line)!important; border-radius:11px!important;
  color:var(--mf-ink)!important;
}
[data-testid="stMetric"] {
  background:linear-gradient(145deg,#20231d,#171914); border:1px solid var(--mf-line);
  padding:17px 19px; border-radius:16px;
}
[data-testid="stMetricLabel"] {color:var(--mf-muted)!important;font-family:'DM Mono',monospace;font-size:.72rem;text-transform:uppercase;letter-spacing:.08em;}
[data-testid="stMetricValue"] {color:var(--mf-lime)!important;font-weight:800;}
[data-testid="stAlert"] {border-radius:13px;}
hr {border-color:var(--mf-line)!important;}
.stSlider [data-baseweb="slider"] div[role="slider"] {background:var(--mf-lime);}
.mf-topline {display:flex;justify-content:space-between;align-items:center;margin-bottom:22px;}
.mf-brand {font-family:'DM Mono',monospace;color:var(--mf-lime);font-size:.72rem;letter-spacing:.2em;text-transform:uppercase;}
.mf-status {font-family:'DM Mono',monospace;color:var(--mf-muted);font-size:.7rem;letter-spacing:.1em;}
.mf-hero {
  position:relative; overflow:hidden; padding:38px 42px 35px; border-radius:24px;
  border:1px solid var(--mf-line);
  background:linear-gradient(112deg,rgba(35,40,29,.97),rgba(26,28,23,.94) 60%,rgba(50,37,27,.88));
  margin-bottom:26px;
}
.mf-hero:after {
  content:'♫'; position:absolute; right:7%; top:-65px; font-family:'Playfair Display',serif;
  font-size:260px; line-height:1; color:rgba(211,243,107,.07); transform:rotate(-12deg);
}
.mf-kicker {font-family:'DM Mono',monospace;color:var(--mf-copper);font-size:.72rem;letter-spacing:.2em;text-transform:uppercase;margin-bottom:13px;}
.mf-hero h1 {font-size:clamp(2.5rem,6vw,4.6rem);line-height:.98;margin:0 0 14px;font-weight:800;}
.mf-hero h1 em {font-family:'Playfair Display',serif;color:var(--mf-lime);font-weight:600;}
.mf-hero p {max-width:650px;color:#c0c0ae;font-size:1rem;line-height:1.7;margin:0;}
.mf-hero-foot {display:flex;gap:10px;flex-wrap:wrap;margin-top:25px;}
.mf-chip {font-family:'DM Mono',monospace;font-size:.66rem;letter-spacing:.08em;color:#dedccf;border:1px solid var(--mf-line);border-radius:999px;padding:7px 11px;background:rgba(0,0,0,.15);}
.mf-section-kicker {font-family:'DM Mono',monospace;color:var(--mf-copper);font-size:.68rem;letter-spacing:.17em;text-transform:uppercase;margin:4px 0 8px;}
.mf-panel {background:linear-gradient(145deg,#1d201a,#171914);border:1px solid var(--mf-line);border-radius:19px;padding:21px 23px;margin-bottom:16px;}
.mf-panel h3 {margin-top:0;font-size:1.18rem;}
.mf-note {color:var(--mf-muted);font-size:.86rem;line-height:1.65;}
.mf-stamp {font-family:'DM Mono',monospace;color:var(--mf-lime);font-size:.68rem;letter-spacing:.14em;}
.mf-wave {display:flex;align-items:center;gap:4px;height:50px;margin:16px 0 8px;}
.mf-wave i {display:block;width:4px;border-radius:5px;background:linear-gradient(180deg,var(--mf-lime),var(--mf-copper));opacity:.85;}
.mf-footer {display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap;color:#858778;font-family:'DM Mono',monospace;font-size:.65rem;letter-spacing:.1em;text-transform:uppercase;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="mf-topline">
  <div class="mf-brand">MF / Independent Sound Lab</div>
  <div class="mf-status">SYMBOLIC MUSIC SYSTEMS &nbsp; • &nbsp; EXPERIMENT 001</div>
</div>
<div class="mf-hero">
  <div class="mf-kicker">An instrument for the curious</div>
  <h1>Make room for<br><em>the unexpected.</em></h1>
  <p>MelodyForge studies the language of notes, then turns learned patterns into new musical ideas. Shape a seed, tune the feel, and let the model find its next move.</p>
  <div class="mf-hero-foot">
    <span class="mf-chip">PYTORCH / LSTM</span>
    <span class="mf-chip">MIDI IN · MIDI OUT</span>
    <span class="mf-chip">YOUR DATA, YOUR SOUND</span>
  </div>
</div>
""", unsafe_allow_html=True)

compose, studio = st.tabs(["✳  COMPOSE", "⌁  TRAINING LAB"])

with compose:
    left, right = st.columns([1.08, 0.92], gap="large")
    with left:
        st.markdown('<div class="mf-section-kicker">01 / Create</div><h2>Compose a new phrase</h2>', unsafe_allow_html=True)
        checkpoint = Path("artifacts/melody_lstm.pt")
        vocab_file = Path("artifacts/vocab.json")
        trained = checkpoint.exists() and vocab_file.exists()
        if trained:
            st.markdown('<div class="mf-panel"><span class="mf-stamp">● MODEL ONLINE</span><h3>Ready when you are.</h3><div class="mf-note">Your trained model is available. Adjust the controls below to influence the next phrase.</div></div>', unsafe_allow_html=True)
        else:
            st.warning("No trained model found yet. Open the Training Lab to teach MelodyForge from a MIDI collection.")
        seed_text = st.text_input("Opening phrase  /  optional", placeholder="C4,D4,E4,G4", help="Enter comma-separated note names to guide the beginning.")
        amount = st.slider("Phrase length", 24, 192, 96, 8)
        temperature = st.slider("Creative variation", 0.2, 1.5, 0.85, 0.05, help="Lower values stay closer to learned patterns; higher values explore more variation.")
        bpm = st.slider("Tempo · BPM", 60, 180, 110, 5)
        st.caption("A little structure. A little surprise.")
        if st.button("✳  GENERATE A NEW MELODY", type="primary", disabled=not trained, use_container_width=True):
            try:
                with st.spinner("Finding a new musical direction..."):
                    events = generate(str(checkpoint), str(vocab_file), seed_text, amount, temperature)
                    output = Path("generated/melodyforge.mid")
                    output.parent.mkdir(parents=True, exist_ok=True)
                    events_to_midi(events, output, bpm)
                st.success("Your new phrase is ready.")
                st.download_button("↓  Download MIDI", output.read_bytes(), "melodyforge.mid", "audio/midi", use_container_width=True)
            except Exception as exc:
                st.error(f"Generation failed: {exc}")

    with right:
        st.markdown('<div class="mf-section-kicker">02 / Inspect</div><h2>Read the notes</h2>', unsafe_allow_html=True)
        st.markdown('<div class="mf-panel"><span class="mf-stamp">MIDI ANALYSER</span><h3>Look under the sound.</h3><div class="mf-note">Drop in a MIDI file to inspect its note events and see what the model can learn from.</div><div class="mf-wave">' + ''.join(f'<i style="height:{h}px"></i>' for h in [12,24,34,19,42,28,14,38,46,22,31,16,40,25,12,34,19,44,27,14,36,22,31,13]) + '</div></div>', unsafe_allow_html=True)
        uploaded = st.file_uploader("Choose a MIDI file", type=["mid", "midi"], key="preview_midi")
        if uploaded:
            try:
                with tempfile.NamedTemporaryFile(suffix=".mid") as handle:
                    handle.write(uploaded.getvalue())
                    handle.flush()
                    events = midi_to_events(handle.name)
                st.metric("Note events detected", len(events))
                st.markdown("**Event sequence**")
                st.code("  ·  ".join(events[:24]) if events else "No note events found")
            except Exception as exc:
                st.error(f"Could not read this MIDI file: {exc}")

with studio:
    st.markdown('<div class="mf-section-kicker">03 / Teach the model</div><h2>Build its musical memory</h2>', unsafe_allow_html=True)
    st.markdown('<p class="mf-note">Give MelodyForge a collection of MIDI examples. It learns note and duration patterns from your material; the wider and more varied the collection, the more interesting the possibilities.</p>', unsafe_allow_html=True)
    training_files = st.file_uploader(
        "Drop MIDI files or a ZIP collection",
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
        st.caption(f"{len(training_files)} upload(s) selected · {total_kb:.1f} KB")
    if st.button("⌁  TRAIN THE MODEL", type="primary", disabled=not training_files, use_container_width=True):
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

                with st.spinner("Teaching the model..."):
                    result = train_model(
                        data_dir=data_dir,
                        epochs=int(epochs),
                        window=int(window),
                        batch_size=int(batch_size),
                        progress_callback=report_progress,
                    )
            st.success("Training complete. The model has a new musical memory.")
            metric_a, metric_b, metric_c = st.columns(3)
            metric_a.metric("MIDI files learned", result["files"])
            metric_b.metric("Training windows", result["windows"])
            metric_c.metric("Final loss", f"{result['final_loss']:.4f}")
            st.info("Your model is ready. Return to Compose to generate a new MIDI phrase.")
        except Exception as exc:
            st.error(f"Training could not complete: {exc}")

st.divider()
st.markdown("""
<div class="mf-footer">
  <span>MELODYFORGE © SOUND LAB</span>
  <span>Built for exploration · Powered by PyTorch</span>
</div>
""", unsafe_allow_html=True)
