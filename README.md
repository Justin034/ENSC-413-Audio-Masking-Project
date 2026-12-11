# Real-Time Audio Mask

A machine-learning speech denoiser that removes background noise from speech, both offline and in real time from a microphone.

Made in collaboration with Mingyang Cheng for ENSC 413.

---

## How It Works

The system uses **spectrogram masking**:

1. Audio is converted into a spectrogram (STFT: 16 kHz, `n_fft = 512`, `hop = 256`).
2. A small CNN looks at the spectrogram's magnitude and predicts a mask between 0 and 1 for every time-frequency bin (1 = speech, keep; 0 = noise, remove).
3. The mask is multiplied with the noisy magnitude.
4. The result is turned back into audio using the original (noisy) phase.

![System design](<Images/Screenshot 2026-07-21 183520.png>)
![System design](<Images/Screenshot 2026-07-21 183537.png>)

### Model
`UNetArch` (`model.py`) is a lightweight fully-convolutional mask estimator:

- 2 encoder and 2 decoder convolution blocks (3×3 kernels, BatchNorm, ReLU)
- A U-Net-style skip connection from the first encoder block to the output layer
- Sigmoid output so the mask stays in the 0–1 range

Unlike a full U-Net, it does not downsample. This keeps latency low enough for real-time use, at the cost of a smaller context window (about 150 ms × 280 Hz per mask value).

---

## Project Structure

| File / Folder | Purpose |
|---|---|
| `model.py` | Model definition (`UNetArch`) |
| `train.py` | Trains the model and saves `denoiser_model_best.pth` |
| `data_augment.py` | Creates augmented copies of noise files (pitch shift, time stretch, volume) |
| `inference.py` | Denoises every file in `test input/` and writes to `test output/` |
| `realtime.py` | Live denoising from microphone to speaker |
| `metrics.py` | Scores denoised audio against clean audio (SNR, STOI, PESQ) |
| `waveform.py` | Plots clean, noisy, denoised and removed-noise waveforms for one file |
| `denoiser_model_best.pth` | Trained model weights |
| `test clean/` | Clean speech (reference) |
| `test input/` | Speech + noise (model input) |
| `test output/` | Denoised speech (model output, prefixed `denoised_`) |
| `Images/` | Figures used in this README |
| `Old Rendition/` | Earlier approach (Keras keyboard-click detector). Not used by the current system |

---

## Setup

```bash
pip install -r requirements.txt
```

Uses the latest Python and PyTorch versions available at the time (PyTorch 2.11).

**PESQ:** the `pesq` library may fail to install with pip, so it is not in `requirements.txt`. Install it separately if you can; otherwise `metrics.py` still runs and reports PESQ as `N/A`.

---

## Usage

A trained model (`denoiser_model_best.pth`) is included, so training is optional.

### Denoise test files
```bash
python inference.py
```
Reads every `.wav` in `test input/`, resamples to 16 kHz mono, and writes `denoised_<name>.wav` to `test output/`.

### Evaluate
```bash
python metrics.py
```
Compares each file in `test clean/` with its match in `test output/` and writes a per-file and average report to `evaluation tests/metrics_evaluation_report.txt`.

| Metric | Measures | Better |
|---|---|---|
| SNR (dB) | Remaining error relative to clean speech | Higher |
| STOI (0–1) | Speech intelligibility | Higher |
| PESQ (−0.5–4.5) | Perceived speech quality | Higher |

### Plot waveforms
```bash
python waveform.py
```
Shows clean, noisy, denoised and removed-noise waveforms for `clnsp5.wav`.

### Real-time denoising
```bash
python realtime.py
```
Requires a microphone and speaker. Audio is read in 32 ms chunks, denoised using a rolling history of recent frames with overlap-add, and played back immediately. Model, transform and total latency are printed live.

Press **Ctrl+C** to stop. Two files are saved:
- `recording_raw.wav` — microphone input as recorded
- `recording_clean.wav` — denoised output

Settings at the top of the file:

| Setting | Default | Meaning |
|---|---|---|
| `CHUNK` | 512 | Samples read per loop (32 ms) |
| `BOOST_FACTOR` | 20.0 | Input gain applied before denoising (for quiet mics) |
| `CONTEXT_FRAMES` | 8 | Frames of history given to the model each chunk |

---

## Training

### Data
Training data is expected **outside the repo**, one level up:

```
../data/train/clean/   clean speech (.wav, 16 kHz)
../train_noise_2/      noise recordings (.wav, 16 kHz)
```

Most available datasets contain only clean speech or only noise, so noisy examples are created on the fly during training.

### Optional: augment noise
```bash
python data_augment.py
```
Creates 5 variants of each noise file in `../train_noise_2/` using random pitch shift (±3 semitones), time stretch (0.8–1.25×) and volume change (0.5–1.5×), and writes them to `../train_noise_3/`.

> Note: `train.py` currently reads `../train_noise_2/`. Point it at the augmented folder to train on the augmented noise.

### Train
```bash
python train.py
```
- Each sample is a random 3 s clean clip mixed with a random noise clip at −5 to 15 dB SNR
- 90 / 10 train / validation split
- Loss: L1 on compressed magnitudes (`|x|^0.3`), so quiet sounds still count
- Optimizer: AdamW (lr `3e-4`, weight decay `1e-4`), learning rate halves when validation stalls
- Up to 30 epochs, early stopping after 7 epochs without improvement
- The best model is saved to `denoiser_model_best.pth`

---

## Results

![Results](<Images/Screenshot 2026-07-21 183625.png>)
![Results](<Images/Screenshot 2026-07-21 183633.png>)

---

## Known Limitations

- The model's context window is small (~150 ms), which limits how well it separates speech from noise that changes slowly.
- The model's output depends on input loudness; `BOOST_FACTOR` in `realtime.py` compensates for quiet microphones and may need tuning per device.
- Real-time latency is the chunk size plus a half-frame for overlap-add (~48 ms), plus soundcard buffering.
