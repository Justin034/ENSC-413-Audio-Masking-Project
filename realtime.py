import torch
import numpy as np
import soundcard as sc
import time
from scipy.io import wavfile
from model import UNetArch

# design params.
FS = 16000
CHUNK = 512
N_FFT = 512
HOP = 256
BOOST_FACTOR = 20.0
CONTEXT_FRAMES = 8  # frames of history given to the model each chunk

def start_realtime():
    # setting up model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNetArch().to(device)
    try:
        model.load_state_dict(torch.load("denoiser_model_best.pth", map_location=device, weights_only=True))
    except FileNotFoundError:
        print("Error: 'denoiser_model_best.pth' not found.")
        return

    model.eval()


    win = torch.hann_window(N_FFT).to(device)
    mic, speaker = sc.default_microphone(), sc.default_speaker()

    raw_audio_buffer = []
    clean_audio_buffer = []

    # rolling input history and overlap-add carry-over between chunks
    in_buf = np.zeros(N_FFT + (CONTEXT_FRAMES - 1) * HOP, dtype=np.float32)
    ola_tail = np.zeros(N_FFT - HOP, dtype=np.float32)
    n_new = CHUNK // HOP

    try:
        with mic.recorder(samplerate=FS) as recorder, speaker.player(samplerate=FS) as player:
            print(f"Running on {device}. Press Ctrl+C to stop.")

            # Constant physical delay: chunk size plus the half-frame held for overlap-add
            buffer_delay_ms = ((CHUNK + N_FFT - HOP) / FS) * 1000

            while True:
                # timer 1: Total Loop Start (Includes Soundcard overhead)
                t_loop_start = time.perf_counter()

                data = recorder.record(numframes=CHUNK)

                # keep unboosted mic input for the saved raw recording
                raw_np = data[:, 0].astype(np.float32)
                raw_audio_buffer.append(raw_np)

                # scaling raw input audio
                raw_wf_np = np.clip(raw_np * BOOST_FACTOR, -1.0, 1.0)

                # slide new chunk into the rolling history
                in_buf = np.concatenate([in_buf[CHUNK:], raw_wf_np])
                wf = torch.from_numpy(in_buf).to(device)

                # Timer 2: Start of STFT to end of iSTFT
                t_transform_start = time.perf_counter()

                spec = torch.stft(wf, n_fft=N_FFT, hop_length=HOP,
                                  return_complex=True, window=win, center=False)

                mag = torch.abs(spec).unsqueeze(0).unsqueeze(0)

                # Timer 3: Pure Model Forward Pass
                t_model_start = time.perf_counter()
                with torch.inference_mode():
                    mask = model(mag).squeeze()
                model_time = (time.perf_counter() - t_model_start) * 1000

                # apply mask to the newest frames only
                new_spec = spec[:, -n_new:]
                clean_spec = torch.polar(torch.abs(new_spec) * mask[:, -n_new:], torch.angle(new_spec))

                # inverse FFT per frame, then overlap-add with the previous tail
                frames = torch.fft.irfft(clean_spec, n=N_FFT, dim=0).T.cpu().numpy()
                acc = np.zeros(CHUNK + N_FFT - HOP, dtype=np.float32)
                acc[:N_FFT - HOP] = ola_tail
                for i in range(n_new):
                    acc[i * HOP : i * HOP + N_FFT] += frames[i]
                ola_tail = acc[CHUNK:].copy()

                transform_time = (time.perf_counter() - t_transform_start) * 1000

                # output
                out_np = np.clip(acc[:CHUNK], -1.0, 1.0)
                clean_audio_buffer.append(out_np)

                player.play(out_np.reshape(-1, 1))

                # Calculate Total Loop and Combined System Latency
                loop_time = (time.perf_counter() - t_loop_start) * 1000
                total_latency = loop_time + buffer_delay_ms

                # The {:<10} or adding extra spaces ensures the old characters are cleared
                print(f"Model: {model_time:5.2f}ms | Transform/Model: {transform_time:5.2f}ms | Total Loop: {loop_time:5.2f}ms | System Total: {total_latency:5.2f}ms    ", end='\r')

    # when interrupted, saves an audio file with and without audio denoising
    except KeyboardInterrupt:
        print("\nStopping and saving files.")

        if len(raw_audio_buffer) > 0:
            final_raw = np.concatenate(raw_audio_buffer)
            final_clean = np.concatenate(clean_audio_buffer)

            # clip to avoid int16 wrap-around
            wavfile.write("recording_raw.wav", FS, (np.clip(final_raw, -1.0, 1.0) * 32767).astype(np.int16))
            wavfile.write("recording_clean.wav", FS, (np.clip(final_clean, -1.0, 1.0) * 32767).astype(np.int16))

            print(f"Saved 'recording_raw.wav' and 'recording_clean.wav'.")

if __name__ == "__main__":
    start_realtime()
