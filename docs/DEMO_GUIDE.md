# MelodyForge — CodeAlpha Task 3 Demo Guide

## Before recording

- Open the deployed MelodyForge app.
- Confirm the Training studio and Compose tabs load.
- Keep the generated MIDI file available for playback.
- Close unrelated tabs and notifications.
- Record the browser and your voice explanation.

## Suggested 2–3 minute walkthrough

1. **Introduction (15–20 seconds)**  
   "This is MelodyForge, an AI music-generation project built for CodeAlpha Task 3. It uses a PyTorch LSTM to learn patterns from symbolic MIDI note sequences and generate new melodies."

2. **Show the training studio (25–35 seconds)**  
   Show the MIDI collection uploader and training controls. Explain that the app accepts MIDI files and ZIP collections containing MIDI files.

3. **Show the completed training run (20–30 seconds)**  
   Show the observed run: 2 MIDI files, 2,136 training windows, and final loss 0.2547. Explain that loss is a training metric, not a direct score of musical quality.

4. **Generate a composition (30–45 seconds)**  
   Switch to Compose, show the generation settings, generate a MIDI melody, and download it.

5. **Play the result (20–30 seconds)**  
   Open the downloaded MIDI in a MIDI player or DAW and play a short section.

6. **Explain the implementation (20–30 seconds)**  
   Briefly describe the roles of Python, PyTorch, the LSTM, music21, MIDI, and Streamlit.

7. **Close (10 seconds)**  
   Show the GitHub repository and invite viewers to inspect the source code.

## Accuracy notes

- Describe the output as symbolic MIDI melody generation; do not claim the app synthesizes audio itself.
- State that the starter experiment used two MIDI files. More varied, properly licensed training data is needed to improve musical diversity.
- Do not claim a CI workflow passed unless the GitHub Actions run is visibly successful.
