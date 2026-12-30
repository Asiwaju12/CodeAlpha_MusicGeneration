# MelodyForge

MelodyForge is an experimental AI music generation application. A PyTorch LSTM learns patterns from symbolic MIDI note sequences and generates new phrases that can be exported as standard MIDI files.

## Features

- MIDI ingestion and symbolic note preprocessing with `music21`
- A multi-layer LSTM implemented in PyTorch
- In-app training studio with support for individual MIDI files and ZIP collections
- Training progress, training-window count, and final loss reporting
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

## Deploy with Streamlit Community Cloud

1. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) with GitHub.
2. Create an app using this repository.
3. Select the `main` branch and set the main file path to `app.py`.
4. Deploy the app. Streamlit installs the packages listed in `requirements.txt`.

## Train through the app

1. Open the **Training studio** tab.
2. Upload one or more `.mid` or `.midi` files, or a ZIP archive containing MIDI files.
3. Choose the number of epochs, sequence window, and batch size.
4. Select **Train LSTM model** and follow the progress display.
5. Return to **Compose** to generate and download a new MIDI file.

ZIP archives are scanned for MIDI files. Non-MIDI files and oversized MIDI entries are skipped. Uploaded training files are extracted into a temporary directory and are not committed to GitHub.

A verified starter run using two MIDI files produced 2,136 training windows and a final training loss of 0.2547. This is an example run, not a benchmark of musical quality; output quality depends on the amount and diversity of the training data.

Training creates two local files in `artifacts/`:

- `melody_lstm.pt` — learned LSTM weights
- `vocab.json` — mapping between symbolic note events and model token IDs

Model artifacts are excluded from Git because they can be large and specific to a training run. Hosted instances may use ephemeral storage, so the model may need to be trained again after an app restart or redeployment.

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
