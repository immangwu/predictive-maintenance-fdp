import io
from pathlib import Path

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# ──────────────────────────────────────────────────────────────────────────────
# Page config
# ──────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Audio Preprocessing Pipeline",
    page_icon="🔊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .step-badge {
        display: inline-block;
        background: #1565C0;
        color: white;
        border-radius: 50%;
        width: 30px; height: 30px;
        text-align: center; line-height: 30px;
        font-weight: bold; font-size: 14px;
        margin-right: 8px;
    }
    .step-title {
        font-size: 1.25rem; font-weight: 700; color: #1a1a2e;
    }
    .explain-box {
        background: #EFF6FF;
        border-left: 4px solid #1D4ED8;
        padding: 12px 16px;
        border-radius: 0 8px 8px 0;
        margin-bottom: 10px;
    }
    .summary-box {
        background: linear-gradient(90deg, #e8f5e9, #f1f8e9);
        border-left: 4px solid #4CAF50;
        padding: 16px 20px;
        border-radius: 0 8px 8px 0;
    }
    .metric-row { margin-bottom: 8px; }
</style>
""", unsafe_allow_html=True)


def step_header(num: int, title: str):
    st.markdown(
        f'<div class="metric-row">'
        f'<span class="step-badge">{num}</span>'
        f'<span class="step-title">{title}</span>'
        f"</div>",
        unsafe_allow_html=True,
    )


def explain(md: str):
    # st.html() renders pure HTML without markdown pre-processing, preventing
    # blank lines inside the string from breaking out of the HTML block context.
    st.html(f'<div class="explain-box">{md}</div>')


# ──────────────────────────────────────────────────────────────────────────────
# Header
# ──────────────────────────────────────────────────────────────────────────────
st.title("🔊 Audio Preprocessing Pipeline Visualizer")
st.markdown(
    "Upload a `.wav` file to walk through every preprocessing step — "
    "from raw audio bytes all the way to model-ready NumPy arrays."
)
st.markdown("---")

# ──────────────────────────────────────────────────────────────────────────────
# Sidebar — Pipeline Settings
# ──────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Pipeline Settings")

    sr_target = st.selectbox("Target Sample Rate (Hz)", [16000, 22050, 44100], index=0)
    n_fft = st.selectbox("FFT Window Size (n_fft)", [512, 1024, 2048], index=1)
    hop_length = st.selectbox("Hop Length", [128, 256, 512], index=1)
    n_mels = st.selectbox("Mel Bands", [64, 128], index=0)
    patch_size = st.selectbox("Patch Size (px)", [32, 64, 128], index=1)
    patch_overlap = st.slider("Patch Overlap (%)", 0, 75, 50, step=25)
    label = st.radio("Label (simulates folder name)", ["normal", "abnormal"], index=0)
    normalize_method = st.selectbox(
        "Normalization Method",
        ["Min-Max [0, 1]", "Z-score (μ=0, σ=1)"],
        index=0,
    )

    st.markdown("---")
    st.markdown("**Steps in this pipeline:**")
    for i, t in enumerate(
        [
            "Load Audio",
            "STFT Spectrogram",
            "Mel-Spectrogram",
            "Normalize",
            "Segment Patches",
            "Build X / y",
            "Save / Download",
            "Visual Comparison",
        ],
        start=1,
    ):
        st.markdown(f"**{i}.** {t}")

# ──────────────────────────────────────────────────────────────────────────────
# File Upload (Step 1 — understanding what we start with)
# ──────────────────────────────────────────────────────────────────────────────
st.markdown("### 📂 Step 1 — Upload Your `.wav` File")
explain(
    """
    <b>What is a .wav file?</b><br>
    A <code>.wav</code> file stores raw audio as a sequence of <em>amplitude samples</em> —
    numbers that represent air pressure at equally spaced points in time.<br><br>

    <b>MIMII dataset structure:</b><br>
    &nbsp;&nbsp;<code>fan/6dB/id_00/<b>normal</b>/00000001.wav</code>  → label = 0<br>
    &nbsp;&nbsp;<code>fan/6dB/id_00/<b>abnormal</b>/00000001.wav</code> → label = 1<br><br>

    The folder name <em>is</em> the label — no manual annotation, no spreadsheet.
    This is one of the reasons this dataset is so well-suited for a teaching demo.
    """
)

uploaded_file = st.file_uploader(
    "Choose a `.wav` file (MIMII fan/pump/slider/valve — or any machine sound)",
    type=["wav"],
)

if uploaded_file is None:
    st.info("👆 Upload a `.wav` file above to start.")
    st.stop()

# ──────────────────────────────────────────────────────────────────────────────
# STEP 2 — Load Audio
# ──────────────────────────────────────────────────────────────────────────────
st.markdown("---")
step_header(2, "Load Audio → Amplitude Array")
explain(
    """
    <b>What does "loading audio" mean mathematically?</b><br>
    The <code>.wav</code> binary is decoded into a 1-D array <code>x[n]</code>
    where each element is a floating-point amplitude value at sample <code>n</code>.<br><br>

    <b>Sample rate (f<sub>s</sub>):</b> How many samples are recorded per second.
    At <code>f<sub>s</sub> = 16 000 Hz</code> a 10-second clip contains
    <code>10 &times; 16 000 = 160 000</code> values.<br><br>

    <b>Multi-channel → Mono:</b> MIMII is recorded with an 8-mic array.
    We average across all channels: <code>x_mono = mean(x_ch1, ..., x_ch8)</code>.
    This preserves the sound while halving the data size.<br><br>

    <b>Why librosa?</b> It auto-resamples to your target rate, normalises amplitude to [−1, 1],
    and returns a clean NumPy float32 array — ready for all subsequent steps.
    """
)

audio_bytes = uploaded_file.read()
y_audio, sr = librosa.load(io.BytesIO(audio_bytes), sr=sr_target, mono=True)

duration = len(y_audio) / sr
time_axis = np.linspace(0, duration, len(y_audio))

c1, c2, c3, c4 = st.columns(4)
c1.metric("Sample Rate", f"{sr:,} Hz")
c2.metric("Duration", f"{duration:.2f} s")
c3.metric("Total Samples", f"{len(y_audio):,}")
c4.metric("dtype", str(y_audio.dtype))

fig, ax = plt.subplots(figsize=(13, 2.8))
ax.plot(time_axis, y_audio, color="#1565C0", linewidth=0.5, alpha=0.85)
ax.set_xlabel("Time (seconds)")
ax.set_ylabel("Amplitude")
ax.set_title(f"Waveform — {uploaded_file.name}  |  label: {label.upper()}", fontweight="bold")
ax.axhline(0, color="black", linewidth=0.4, linestyle="--", alpha=0.4)
ax.set_facecolor("#F8FAFF")
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

st.markdown(
    "**EEE analogy:** This is identical to a time-domain current or vibration waveform "
    "recorded from a sensor — same concept, different physical quantity."
)

# ──────────────────────────────────────────────────────────────────────────────
# STEP 3a — STFT Magnitude Spectrogram
# ──────────────────────────────────────────────────────────────────────────────
st.markdown("---")
step_header(3, "Short-Time Fourier Transform (STFT) Spectrogram")
explain(
    f"""
    <b>Why can't we just use a plain FFT?</b><br>
    A regular FFT gives you the <em>overall</em> frequency content of the whole clip — but faults
    may appear only at certain <em>moments</em> in time. The STFT fixes this by computing many
    short FFTs across time.<br><br>

    <b>How the STFT works — step by step:</b><br>
    1. Take a window of <code>n_fft = {n_fft}</code> samples (a short slice of the signal).<br>
    2. Multiply by a Hann window to reduce edge artefacts.<br>
    3. Compute the FFT of that slice → a vector of <code>n_fft/2 + 1</code> complex numbers.<br>
    4. Slide the window forward by <code>hop_length = {hop_length}</code> samples and repeat.<br>
    5. Stack all the FFT vectors side by side → 2-D array: <b>freq bins &times; time frames</b>.<br><br>

    <b>Magnitude & dB:</b> We discard the phase and take
    <code>|STFT(f, t)|</code>, then convert to decibels:
    <code>S<sub>dB</sub> = 20 log<sub>10</sub>(|STFT| / max)</code>.
    dB scale compresses the large dynamic range so both quiet and loud components are visible.<br><br>

    <b>EEE analogy:</b> This is <em>identical</em> to the frequency spectrum in MCSA —
    you're looking at which frequencies carry energy and how that changes over time.
    """
)

D = librosa.stft(y_audio, n_fft=n_fft, hop_length=hop_length)
S_mag = np.abs(D)
S_db = librosa.amplitude_to_db(S_mag, ref=np.max)

fig, ax = plt.subplots(figsize=(13, 4))
img = librosa.display.specshow(
    S_db, sr=sr, hop_length=hop_length, x_axis="time", y_axis="hz", ax=ax, cmap="magma"
)
ax.set_title(
    f"STFT Magnitude Spectrogram  |  n_fft={n_fft}, hop={hop_length}  |  "
    f"shape: {S_db.shape[0]} freq bins × {S_db.shape[1]} time frames",
    fontweight="bold",
)
fig.colorbar(img, ax=ax, format="%+2.0f dB", label="dB")
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

c1, c2, c3 = st.columns(3)
c1.metric("Freq bins", S_db.shape[0])
c2.metric("Time frames", S_db.shape[1])
c3.metric("Freq resolution", f"{sr / n_fft:.1f} Hz/bin")

# ──────────────────────────────────────────────────────────────────────────────
# STEP 3b — Mel-Spectrogram
# ──────────────────────────────────────────────────────────────────────────────
st.markdown("---")
step_header(3, "Mel-Spectrogram (Perceptually Weighted)")
explain(
    f"""
    <b>Problem with the linear frequency axis:</b><br>
    The STFT gives {S_db.shape[0]} frequency bins spaced evenly from 0 to {sr_target//2} Hz.
    Most machine fault frequencies are in the low-to-mid range — so the top half of the spectrogram
    is mostly noise. This wastes model capacity.<br><br>

    <b>The Mel scale solution:</b><br>
    The Mel scale converts Hz to a perceptually uniform scale where equal distances correspond to
    equal perceived pitch differences. The conversion formula is:<br>
    &nbsp;&nbsp;<code>mel(f) = 2595 &times; log<sub>10</sub>(1 + f / 700)</code><br><br>

    <b>Practical effect:</b><br>
    &bull; Low frequencies (0–1 kHz) are spread across <em>many</em> Mel bands — high resolution where faults appear.<br>
    &bull; High frequencies (1–8 kHz) are compressed into <em>fewer</em> bands — less resolution where there's noise.<br>
    &bull; Result: {S_db.shape[0]} linear bins → <b>{n_mels} Mel bands</b>, much more compact.<br><br>

    <b>Why ML models prefer it:</b> Smaller input = faster training, and the resolution is
    concentrated exactly where the diagnostic signal lives. This is the representation used in all
    MIMII baseline papers and most audio ML work.
    """
)

S_mel = librosa.feature.melspectrogram(
    y=y_audio, sr=sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels
)
S_mel_db = librosa.power_to_db(S_mel, ref=np.max)

fig, axes = plt.subplots(1, 2, figsize=(14, 4))

img1 = librosa.display.specshow(
    S_db, sr=sr, hop_length=hop_length, x_axis="time", y_axis="hz",
    ax=axes[0], cmap="magma"
)
axes[0].set_title(f"STFT  ({S_db.shape[0]} bins × {S_db.shape[1]} frames)", fontweight="bold")
fig.colorbar(img1, ax=axes[0], format="%+2.0f dB")

img2 = librosa.display.specshow(
    S_mel_db, sr=sr, hop_length=hop_length, x_axis="time", y_axis="mel",
    ax=axes[1], cmap="magma"
)
axes[1].set_title(
    f"Mel-Spectrogram  ({n_mels} bands × {S_mel_db.shape[1]} frames)", fontweight="bold"
)
fig.colorbar(img2, ax=axes[1], format="%+2.0f dB")
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

st.markdown(
    "**EEE analogy:** The STFT spectrogram is nearly identical to the frequency spectrum "
    "you'd plot in MCSA (Motor Current Signature Analysis). The Mel version is a compressed, "
    "ML-friendly version of the same information."
)

# ──────────────────────────────────────────────────────────────────────────────
# STEP 4 — Normalize
# ──────────────────────────────────────────────────────────────────────────────
st.markdown("---")
step_header(4, "Normalize the Spectrogram")
explain(
    f"""
    <b>Why normalization is essential:</b><br>
    Two recordings of the <em>same healthy fan</em> might differ in loudness because:
    the microphone was placed at different distances, or the machine was running at different loads.
    Without normalization, the model might learn "loud = abnormal" — completely wrong.<br><br>

    <b>Method 1 — Min-Max Normalization (selected: {normalize_method}):</b><br>
    &nbsp;&nbsp;<code>X<sub>norm</sub> = (X − X<sub>min</sub>) / (X<sub>max</sub> − X<sub>min</sub>)</code><br>
    &bull; Maps every value to the range <b>[0, 1]</b>.<br>
    &bull; Preserves the <em>shape</em> of the spectrogram — relative differences are unchanged.<br>
    &bull; Sensitive to outliers (one very loud spike pulls everything else toward 0).<br><br>

    <b>Method 2 — Z-score Normalization:</b><br>
    &nbsp;&nbsp;<code>X<sub>norm</sub> = (X − &mu;) / &sigma;</code><br>
    &bull; Mean becomes 0, standard deviation becomes 1.<br>
    &bull; More robust when there are outlier frequency spikes.<br>
    &bull; Can produce negative values — requires the model to handle that range.<br><br>

    <b>When to use which?</b><br>
    Min-Max is simpler to explain and visualise (values have clear meaning: 0 = quiet, 1 = loudest).
    Z-score is better when recording conditions vary a lot across your dataset.
    """
)

if normalize_method == "Min-Max [0, 1]":
    denom = S_mel_db.max() - S_mel_db.min() + 1e-8
    S_norm = (S_mel_db - S_mel_db.min()) / denom
    norm_label = "Min-Max [0, 1]"
else:
    S_norm = (S_mel_db - S_mel_db.mean()) / (S_mel_db.std() + 1e-8)
    norm_label = "Z-score"

fig, axes = plt.subplots(1, 2, figsize=(14, 4))

img3 = librosa.display.specshow(
    S_mel_db, sr=sr, hop_length=hop_length, x_axis="time", y_axis="mel",
    ax=axes[0], cmap="viridis"
)
axes[0].set_title("Before Normalization  (dB scale)", fontweight="bold")
fig.colorbar(img3, ax=axes[0], format="%+2.0f dB")

img4 = axes[1].imshow(S_norm, aspect="auto", origin="lower", cmap="viridis")
axes[1].set_title(f"After Normalization  ({norm_label})", fontweight="bold")
axes[1].set_xlabel("Time frames")
axes[1].set_ylabel("Mel band index")
fig.colorbar(img4, ax=axes[1])

fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Before — Min", f"{S_mel_db.min():.1f} dB")
c2.metric("Before — Max", f"{S_mel_db.max():.1f} dB")
c3.metric("After — Min", f"{S_norm.min():.3f}")
c4.metric("After — Max", f"{S_norm.max():.3f}")

# ──────────────────────────────────────────────────────────────────────────────
# STEP 5 — Segment into Patches
# ──────────────────────────────────────────────────────────────────────────────
st.markdown("---")
step_header(5, f"Segment into {patch_size}×{patch_size} Patches")
explain(
    f"""
    <b>The data scarcity problem:</b><br>
    One 10-second audio clip produces <em>one spectrogram</em> — one training example.
    A neural network trained on hundreds of clips still needs thousands of examples to learn well.
    Patching solves this.<br><br>

    <b>How patching works:</b><br>
    1. Treat the normalized Mel-spectrogram as a 2-D image
       (mel bands = height, time frames = width).<br>
    2. Slide a <b>{patch_size}&times;{patch_size}</b> window along the <em>time axis</em>.<br>
    3. At each position, extract the rectangular patch as one training example.<br>
    4. Advance by <code>step = {patch_size} &times; (1 − {patch_overlap}/100)</code> frames
       ({patch_overlap}% overlap means consecutive patches share {patch_overlap}% of their content).<br><br>

    <b>Result:</b> 1 clip &times; ~{n_mel_bins if 'n_mel_bins' in dir() else n_mels} mel bands
    → many patches → many training examples. From 1 000 normal clips you can get tens of
    thousands of patches to train on.<br><br>

    <b>Why overlap?</b> A fault might straddle the boundary of two non-overlapping patches and be
    split across both — making both look partially normal. Overlap ensures every temporal pattern
    appears fully in at least one patch.<br><br>

    <b>Each patch = one image</b> from the model's perspective — this is why CNN-based anomaly
    detectors (autoencoders, convolutional classifiers) work so well on this data.
    """
)

n_mel_bins, n_time_frames = S_norm.shape
freq_size = min(patch_size, n_mel_bins)
step = max(1, int(patch_size * (1 - patch_overlap / 100)))

patches = []
patch_starts = []
t = 0
while t + patch_size <= n_time_frames:
    patch = S_norm[:freq_size, t : t + patch_size]
    patches.append(patch)
    patch_starts.append(t)
    t += step

patches = np.array(patches, dtype=np.float32)

# Visualise: show spectrogram with patch boundaries, then grid of patches
fig, axes = plt.subplots(1, 2, figsize=(14, 4))

# Left: spectrogram with patch boundaries marked
axes[0].imshow(S_norm, aspect="auto", origin="lower", cmap="viridis")
for ps in patch_starts[::max(1, len(patch_starts) // 12)]:
    axes[0].axvline(ps, color="red", linewidth=0.7, alpha=0.6)
    axes[0].axvline(ps + patch_size, color="orange", linewidth=0.4, alpha=0.4)
axes[0].set_title(
    f"Patch boundaries on normalised Mel-spec\n"
    f"({len(patches)} patches, step={step} frames)",
    fontweight="bold",
)
axes[0].set_xlabel("Time frames")
axes[0].set_ylabel("Mel bands")

# Right: mosaic of first N patches
n_cols = 8
n_rows = min(3, -(-len(patches) // n_cols))
n_show = min(len(patches), n_cols * n_rows)
mosaic_rows = []
for r in range(n_rows):
    row_patches = []
    for c in range(n_cols):
        idx = r * n_cols + c
        if idx < n_show:
            row_patches.append(patches[idx])
        else:
            row_patches.append(np.zeros((freq_size, patch_size)))
    mosaic_rows.append(np.hstack(row_patches))
mosaic = np.vstack(mosaic_rows)
axes[1].imshow(mosaic, aspect="auto", origin="lower", cmap="viridis", vmin=0, vmax=S_norm.max())
axes[1].set_title(
    f"First {n_show} patches as mosaic  ({n_rows} rows × {n_cols} cols)",
    fontweight="bold",
)
axes[1].axis("off")

fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Patch shape", f"{freq_size} × {patch_size}")
c2.metric("Step size", f"{step} frames")
c3.metric("Total patches", len(patches))
c4.metric("From 1 clip", "✅ yes")

# ──────────────────────────────────────────────────────────────────────────────
# STEP 6 — Build X / y
# ──────────────────────────────────────────────────────────────────────────────
st.markdown("---")
step_header(6, "Build Dataset Arrays X and y")
explain(
    f"""
    <b>What are X and y?</b><br>
    These are the two arrays every supervised/unsupervised ML model expects as input:<br>
    &bull; <b>X</b> — the <em>features</em>: a 3-D array of shape
      <code>(n_patches, mel_bands, patch_size)</code>.
      Each row is one patch — one "image" for the model.<br>
    &bull; <b>y</b> — the <em>labels</em>: a 1-D integer array of length <code>n_patches</code>.
      <code>0</code> = normal, <code>1</code> = abnormal.<br><br>

    <b>Where does the label come from?</b><br>
    The folder name: <code>normal/</code> → 0, <code>abnormal/</code> → 1.
    Every patch from the same clip gets the same label.
    No human hand-labels anything — the dataset structure is the annotation.<br><br>

    <b>The unsupervised anomaly detection workflow:</b><br>
    1. <b>Train</b> on X where y = 0 (normal only). The model learns the "fingerprint" of healthy operation.<br>
    2. <b>Test</b> on X from <em>both</em> normal and abnormal clips.<br>
    3. Normal clips → low reconstruction error (the model recognises them).<br>
    4. Abnormal clips → high reconstruction error (the model is surprised by new patterns).<br>
    5. Threshold the error → anomaly detected.<br><br>

    <b>Why train only on normal?</b> In real manufacturing, you may have thousands of hours of
    normal operation but only a handful of fault recordings. Unsupervised methods don't require
    any abnormal examples at all during training.
    """
)

label_val = 0 if label == "normal" else 1
X = patches
y = np.full(len(patches), label_val, dtype=np.int8)

c1, c2, c3, c4 = st.columns(4)
c1.metric("X shape", str(X.shape))
c2.metric("y shape", str(y.shape))
c3.metric("Label", f"{label_val} ({label})")
c4.metric("Memory (X)", f"{X.nbytes / 1024:.1f} KB")

tab1, tab2 = st.tabs(["X — First Patch Values", "y — Label Array"])
with tab1:
    st.markdown(
        f"**X[0]  — first {min(5, freq_size)} rows × first 10 columns** (rounded to 4 dp):"
    )
    df_preview = pd.DataFrame(
        np.round(X[0][: min(5, freq_size), :10], 4),
        columns=[f"t{i}" for i in range(10)],
        index=[f"mel{i}" for i in range(min(5, freq_size))],
    )
    st.dataframe(df_preview, use_container_width=True)
with tab2:
    st.code(f"y[:20] = {y[:20].tolist()}\n\nAll labels: {label} → {label_val}")

# ──────────────────────────────────────────────────────────────────────────────
# STEP 7 — Save / Download
# ──────────────────────────────────────────────────────────────────────────────
st.markdown("---")
step_header(7, "Save Preprocessed Data as .npy")
explain(
    """
    <b>Why save as .npy instead of keeping the .wav files?</b><br>
    &bull; <b>Speed:</b> Loading a <code>.npy</code> file = reading raw bytes straight into RAM — milliseconds.
      Loading a <code>.wav</code> + computing STFT + Mel + normalising = seconds per file, minutes for a full dataset.<br>
    &bull; <b>Reproducibility:</b> Everyone in the workshop loads the <em>exact same</em> preprocessed array
      with the same settings — no version differences in librosa, no resampling differences.<br>
    &bull; <b>Portability:</b> The <code>.npy</code> file has no audio player dependency — it's pure NumPy.<br><br>

    <b>Typical pre-workshop workflow:</b><br>
    <code>1. Run this app on every .wav file the night before.</code><br>
    <code>2. Save X_train.npy (normal patches), X_test.npy (mixed), y_test.npy (labels).</code><br>
    <code>3. On the day: np.load() takes &lt;1 second — model training starts immediately.</code><br><br>

    <b>File size comparison (typical 1 000-clip MIMII subset):</b><br>
    &bull; Raw .wav files: ~600 MB<br>
    &bull; X_train.npy (patches): ~50–80 MB depending on patch size<br>
    &bull; Load time .npy vs .wav + STFT: ~0.1 s vs ~4 minutes
    """
)

stem = Path(uploaded_file.name).stem
buf_X = io.BytesIO()
np.save(buf_X, X)
buf_X.seek(0)

buf_y = io.BytesIO()
np.save(buf_y, y)
buf_y.seek(0)

col1, col2 = st.columns(2)
with col1:
    st.download_button(
        label="⬇️ Download X.npy  (patches)",
        data=buf_X,
        file_name=f"X_{label}_{stem}.npy",
        mime="application/octet-stream",
        use_container_width=True,
    )
with col2:
    st.download_button(
        label="⬇️ Download y.npy  (labels)",
        data=buf_y,
        file_name=f"y_{label}_{stem}.npy",
        mime="application/octet-stream",
        use_container_width=True,
    )

st.code(
    "# In your model notebook, loading is this simple:\n"
    "X_train = np.load('X_normal_00000001.npy')   # shape (n, mel, patch)\n"
    "y_train = np.load('y_normal_00000001.npy')   # shape (n,)  all zeros\n"
    "X_test  = np.concatenate([X_normal, X_abnormal])\n"
    "y_test  = np.concatenate([y_normal, y_abnormal])",
    language="python",
)

# ──────────────────────────────────────────────────────────────────────────────
# STEP 8 — Visual Comparison (optional second file)
# ──────────────────────────────────────────────────────────────────────────────
st.markdown("---")
step_header(8, "Visual Comparison — Normal vs Abnormal")
explain(
    """
    <b>This is the "aha moment" for faculty.</b><br>
    Place a normal and an abnormal Mel-spectrogram side by side and ask:
    "Can you spot the difference?" — faculty with signals/EEE backgrounds almost always can.<br><br>

    <b>What to look for in the abnormal clip:</b><br>
    &bull; <b>New frequency bands lit up</b> — a bearing fault introduces new harmonics
      (e.g., at f<sub>outer race</sub> = N/2 &times; RPM &times; (1 − d/D cos&theta;)).<br>
    &bull; <b>Amplitude increase at specific Mel bands</b> — looseness or imbalance shows as
      stronger fundamental and harmonics.<br>
    &bull; <b>Smearing / broadening of peaks</b> — non-stationary faults (intermittent contact)
      appear as blurry horizontal streaks.<br><br>

    <b>The difference map</b> (shown below when two files are uploaded) highlights exactly which
    frequency bands and time windows differ most between the two files.
    High values (red) = where the model will find the most diagnostic information.<br><br>

    <b>EEE connection:</b> This is precisely the same as overlaying two FFT spectra in MCSA —
    the fault signature is visible as the <em>extra peak</em> that appears in the abnormal case.
    The ML model automates the detection of this difference at scale.
    """
)

uploaded_file2 = st.file_uploader(
    "Upload a second `.wav` file to compare (optional — e.g., the abnormal counterpart)",
    type=["wav"],
    key="compare_file",
)

if uploaded_file2 is not None:
    audio_bytes2 = uploaded_file2.read()
    y2, sr2 = librosa.load(io.BytesIO(audio_bytes2), sr=sr_target, mono=True)
    S_mel2 = librosa.feature.melspectrogram(
        y=y2, sr=sr2, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels
    )
    S_mel_db2 = librosa.power_to_db(S_mel2, ref=np.max)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    im1 = librosa.display.specshow(
        S_mel_db, sr=sr, hop_length=hop_length, x_axis="time", y_axis="mel",
        ax=axes[0], cmap="magma"
    )
    axes[0].set_title(
        f"File 1: {uploaded_file.name}\nLabel: {label.upper()}", fontweight="bold"
    )
    fig.colorbar(im1, ax=axes[0], format="%+2.0f dB")

    im2 = librosa.display.specshow(
        S_mel_db2, sr=sr2, hop_length=hop_length, x_axis="time", y_axis="mel",
        ax=axes[1], cmap="magma"
    )
    axes[1].set_title(f"File 2: {uploaded_file2.name}", fontweight="bold")
    fig.colorbar(im2, ax=axes[1], format="%+2.0f dB")

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    # Difference map
    min_frames = min(S_mel_db.shape[1], S_mel_db2.shape[1])
    diff = np.abs(S_mel_db[:, :min_frames] - S_mel_db2[:, :min_frames])
    fig2, ax2 = plt.subplots(figsize=(13, 3.5))
    im3 = ax2.imshow(diff, aspect="auto", origin="lower", cmap="Reds")
    ax2.set_title("Absolute Difference Map  |  Brighter = more divergence between files", fontweight="bold")
    ax2.set_xlabel("Time frames")
    ax2.set_ylabel("Mel bands")
    fig2.colorbar(im3, ax=ax2, label="dB difference")
    fig2.tight_layout()
    st.pyplot(fig2)
    plt.close(fig2)

else:
    st.info(
        "Upload a second `.wav` file above to see the side-by-side comparison and difference map."
    )
    fig, ax = plt.subplots(figsize=(13, 4))
    img = librosa.display.specshow(
        S_mel_db, sr=sr, hop_length=hop_length, x_axis="time", y_axis="mel",
        ax=ax, cmap="magma"
    )
    ax.set_title(
        f"Mel-Spectrogram — {uploaded_file.name}  |  Label: {label.upper()}", fontweight="bold"
    )
    fig.colorbar(img, ax=ax, format="%+2.0f dB")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

# ──────────────────────────────────────────────────────────────────────────────
# Pipeline Summary Table
# ──────────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.subheader("✅ Pipeline Summary")

summary = pd.DataFrame(
    {
        "Step": [
            "1 — Upload",
            "2 — Load Audio",
            "3a — STFT",
            "3b — Mel-Spec",
            "4 — Normalize",
            "5 — Segment",
            "6 — X / y",
            "7 — Save",
        ],
        "Input": [
            ".wav binary",
            "File bytes",
            "Amplitude array",
            "STFT magnitudes",
            "Mel-spec (dB)",
            "Normalised spec",
            "Patch array",
            "X, y arrays",
        ],
        "Output": [
            "File bytes",
            f"Array ({len(y_audio):,} samples)",
            f"Mag-spec {S_db.shape}",
            f"Mel-spec {S_mel_db.shape}",
            f"Norm-spec {S_norm.shape}",
            f"Patches {patches.shape}",
            f"X {X.shape}, y {y.shape}",
            ".npy files",
        ],
        "Key Insight": [
            "Label = folder name",
            "Time-domain signal",
            "Frequency × time view",
            "Compact, ML-friendly",
            "Remove loudness bias",
            "Many samples / clip",
            "Ready for any model",
            "Millisecond load time",
        ],
        "EEE Analogy": [
            "Sensor data file",
            "Current/vibration waveform",
            "FFT / MCSA spectrum",
            "Compressed FFT",
            "Signal conditioning",
            "Windowed analysis",
            "Labelled dataset",
            "Preprocessed DB",
        ],
    }
)

st.dataframe(summary, use_container_width=True, hide_index=True)

st.html(
    '<div class="summary-box">'
    "<b>🎓 Key Takeaway for Faculty</b><br>"
    "Every step has a clear engineering analogy. Loading audio = reading a sensor signal. "
    "STFT/Mel-spec = FFT / MCSA frequency spectrum. Normalisation = signal conditioning. "
    "Patching = windowed analysis. Labels come free from the folder structure — "
    "no manual annotation, no guesswork. "
    "The model simply learns what 'normal' looks like in frequency space, "
    "and flags anything that deviates."
    "</div>"
)
