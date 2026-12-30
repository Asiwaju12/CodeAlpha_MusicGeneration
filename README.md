# MelodyForge

MelodyForge is an experimental AI music generation project built around a recurrent neural network. It learns patterns from MIDI note sequences and uses an LSTM to compose new musical phrases.

## What it includes

- MIDI parsing and note-sequence preprocessing with `music21`
- An LSTM model implemented with PyTorch
- Training on a folder of MIDI files
- Temperature-controlled melody generation
- MIDI export for playback in a DAW or MIDI player
- A lightweight Streamlit interface for uploading MIDI files and generating compositions

## Getting started

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

On Windows, activate the environment with `.venv\\Scripts\\activate`.

## Train the model

Place legally obtained MIDI files in `data/midi/`, then run:

```bash
python train.py --data-dir data/midi --epochs 30
```

The trained weights and vocabulary are saved in `artifacts/`. Training is optional for exploring the interface; generation becomes model-driven after a checkpoint has been trained.

## Generate from the command line

```bash
python generate.py --checkpoint artifacts/melody_lstm.pt --vocab artifacts/vocab.json --output generated/melody.mid --seed "C4,D4,E4,G4"
```

## Notes

This is a learning project, not a production music service. The quality of generated music depends on the size, consistency, and musical variety of the MIDI training collection. Only use MIDI files you have permission to use.