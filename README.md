# MelodyForge

MelodyForge is an experimental AI music generation application. A PyTorch LSTM learns patterns from symbolic MIDI note sequences and generates new phrases that can be exported as standard MIDI files.

## Features

- MIDI ingestion and symbolic note preprocessing with `music21`
- A multi-layer LSTM implemented in PyTorch
- In-app training studio: upload a collection of MIDI files and train the model
- Training progress and final loss reporting
- Temperature-controlled sequence generation
- MIDI export with adjustable tempo
- MIDI inspection and composition through Streamlit
- Unit tests and a GitHub Actions check

## Run locally

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

On Windows, activate the environment with `.venv\\Scripts\\activate`.

## Train through the app

1. Open the **Training studio** tab.
2. Upload multiple `.mid` or `.midi` files that you own or are licensed to use.
3. Choose the number of epochs, sequence window, and batch size.
4. Select **Train LSTM model** and follow the progress display.
5. Return to **Compose** to generate and download a new MIDI file.

Training creates two local files in `artifacts/`:

- `melody_lstm.pt` — learned LSTM weights
- `vocab.json` — mapping between symbolic note events and model token IDs

The uploaded training files are processed in a temporary directory by the app and are not committed to GitHub. Model artifacts are also excluded from Git because they can be large and are specific to the training run. On hosted instances with ephemeral storage, retraining may be required after the app restarts.

## Train from the command line

You can also place MIDI files in `data/midi/` and run:

```bash
python train.py --data-dir data/midi --epochs 30 --window 32 --batch-size 64
```

## Generate a melody

After training:

```bash
python generate.py --checkpoint artifacts/melody_lstm.pt --vocab artifacts/vocab.json --output generated/melody.mid --seed "C4,D4,E4,G4" --length 96 --temperature 0.9 --bpm 110
```

The seed is optional. Seed notes are used only when they exist in the trained vocabulary. Lower temperature makes sampling more conservative; higher temperature increases variation.

## Run tests

```bash
python -m unittest discover -s tests -v
```

## Project structure

```text
MelodyForge/
├── app.py
├── model.py
├── music_data.py
├── train.py
├── generate.py
├── tests/
├── data/midi/
├── artifacts/       # created locally during training
└── generated/       # exported MIDI files
```

## Limitations

This is a learning project for symbolic, primarily monophonic melody generation. It does not synthesize audio or generate full orchestral arrangements. The generated MIDI can be opened in a DAW or MIDI player and played with an instrument sound library. Output quality depends on the training data and model configuration.
