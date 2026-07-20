"""
Page 2 — Bulk Preprocessing
Scans an entire normal/abnormal folder, processes every .wav file,
and saves X_train / X_test / y_test to session state + download.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import librosa, librosa.display
import time
from pathlib import Path
from preprocess_utils import process_file, mel_db, normalize, load_audio

# ── page config ──────────────────────────────────────────────────────────────
st.set_page_config(page_title="Bulk Preprocessing", page_icon="📦", layout="wide")

st.markdown("""
<style>
.explain-box{background:#EFF6FF;border-left:4px solid #1D4ED8;
  padding:12px 16px;border-radius:0 8px 8px 0;margin-bottom:12px;font-size:0.92rem;}
.step-badge{display:inline-block;background:#1565C0;color:white;border-radius:50%;
  width:28px;height:28px;text-align:center;line-height:28px;font-weight:bold;
  font-size:13px;margin-right:8px;}
.stat-card{background:#F0F4FF;border-radius:8px;padding:14px;text-align:center;}
.warn-box{background:#FFF7ED;border-left:4px solid #F97316;
  padding:12px 16px;border-radius:0 8px 8px 0;margin-bottom:12px;}
</style>
""", unsafe_allow_html=True)


def step(n, title):
    st.markdown(
        f'<span class="step-badge">{n}</span>'
        f'<span style="font-size:1.2rem;font-weight:700">{title}</span>',
        unsafe_allow_html=True,
    )


# ── title ─────────────────────────────────────────────────────────────────────
st.title("📦 Bulk Preprocessing Pipeline")
st.markdown("Process the **entire dataset** folder in one shot — every `.wav` file is "
            "converted to normalised Mel-spectrogram patches and saved as `.npy` arrays "
            "ready for AI training.")
st.markdown("---")

# ── STEP 1 — Dataset folder ───────────────────────────────────────────────────
step(1, "Locate Dataset Folder")
st.html("""<div class="explain-box">
<b>Expected folder structure (MIMII standard):</b><br>
&nbsp;&nbsp;<code>id_00/normal/00000001.wav</code>  … &nbsp;&nbsp;→ label 0 (healthy)<br>
&nbsp;&nbsp;<code>id_00/abnormal/00000001.wav</code> … &nbsp;&nbsp;→ label 1 (faulty)<br><br>
The folder names <em>are</em> the labels — no manual annotation required.
The app auto-detects <code>normal/</code> and <code>abnormal/</code> subfolders.
</div>""")

DEFAULT_PATH = r"C:\Users\Admin\Desktop\FDP\-6_dB_fan\fan\id_00"
default_exists = Path(DEFAULT_PATH).exists()

source = st.radio(
    "Dataset source",
    ["Local folder path", "Upload .wav files"],
    index=0 if default_exists else 1,
    horizontal=True,
    help="Local folder path only works when this app runs on a machine that has "
         "the dataset on disk (e.g. your own computer). A deployed/cloud instance "
         "has no access to your local files — use Upload instead.",
)

normal_files, abnormal_files = [], []

if source == "Local folder path":
    root_path = st.text_input("Dataset root folder path", value=DEFAULT_PATH)

    # scan folders
    normal_dir   = Path(root_path) / "normal"
    abnormal_dir = Path(root_path) / "abnormal"

    n_ok = normal_dir.exists()
    a_ok = abnormal_dir.exists()

    c1, c2 = st.columns(2)
    c1.metric("Normal folder", "✅ Found" if n_ok else "❌ Not found")
    c2.metric("Abnormal folder", "✅ Found" if a_ok else "❌ Not found")

    if not (n_ok and a_ok):
        st.error("Could not find both `normal/` and `abnormal/` subfolders. Check the path.")
        st.stop()

    normal_files   = sorted(normal_dir.glob("*.wav"))
    abnormal_files = sorted(abnormal_dir.glob("*.wav"))
else:
    st.html("""<div class="explain-box">
    Upload the <code>.wav</code> files for each class separately — the uploader you
    drop a file into <em>is</em> the label, same idea as the folder name in the local case.
    </div>""")
    c1, c2 = st.columns(2)
    normal_files = c1.file_uploader(
        "Normal .wav files", type="wav", accept_multiple_files=True, key="upload_normal"
    ) or []
    abnormal_files = c2.file_uploader(
        "Abnormal .wav files", type="wav", accept_multiple_files=True, key="upload_abnormal"
    ) or []

    if not (normal_files and abnormal_files):
        st.warning("Upload at least one file for each class to continue.")
        st.stop()

c1, c2, c3 = st.columns(3)
c1.metric("Normal files", len(normal_files))
c2.metric("Abnormal files", len(abnormal_files))
c3.metric("Total .wav files", len(normal_files) + len(abnormal_files))

st.markdown("---")

# ── STEP 2 — Pipeline settings ────────────────────────────────────────────────
step(2, "Pipeline Settings")
st.html("""<div class="explain-box">
These settings must match what you used in the single-file visualiser (Page 1) so that
the preprocessed arrays are consistent. The defaults match the MIMII baseline paper.
</div>""")

with st.expander("⚙️ Adjust preprocessing parameters", expanded=False):
    c1, c2, c3 = st.columns(3)
    sr       = c1.selectbox("Sample rate (Hz)",   [16000, 22050], index=0)
    n_fft    = c2.selectbox("FFT window (n_fft)",  [512, 1024, 2048], index=1)
    hop      = c3.selectbox("Hop length",          [128, 256, 512], index=1)
    c4, c5, c6 = st.columns(3)
    n_mels   = c4.selectbox("Mel bands",           [64, 128], index=0)
    patch_sz = c5.selectbox("Patch size (px)",     [32, 64, 128], index=1)
    overlap  = c6.slider("Patch overlap (%)",      0, 75, 50, step=25)
    norm_m   = st.selectbox("Normalisation method", ["minmax", "zscore"], index=0)

st.html("""<div class="explain-box">
<b>Why train only on normal data?</b><br>
This is the <em>unsupervised anomaly detection</em> paradigm — the model learns the
"fingerprint" of healthy machine operation. At test time, <em>anything that deviates</em>
from that fingerprint is flagged as a potential fault. This is realistic: in industry you
have thousands of hours of normal data but very few fault recordings.<br><br>
<b>Choose exactly how many files to use in each split below.</b>
Keeping the test set <em>balanced</em> (roughly equal normal and abnormal) gives the most
meaningful evaluation metrics.
</div>""")

st.markdown("**Choose file counts for each split:**")
c1, c2, c3 = st.columns(3)

n_train_use = c1.number_input(
    f"Normal → Training  (max {len(normal_files)})",
    min_value=10,
    max_value=len(normal_files),
    value=min(160, len(normal_files)),
    step=10,
    help="These files train the autoencoder. More = better model, slower processing."
)

n_test_n_use = c2.number_input(
    f"Normal → Test  (max {len(normal_files) - n_train_use})",
    min_value=5,
    max_value=len(normal_files) - n_train_use,
    value=min(100, len(normal_files) - n_train_use),
    step=5,
    help="Normal files held back for evaluation. Should roughly match abnormal count."
)

n_test_a_use = c3.number_input(
    f"Abnormal → Test  (max {len(abnormal_files)})",
    min_value=5,
    max_value=len(abnormal_files),
    value=min(100, len(abnormal_files)),
    step=5,
    help="Abnormal files are ONLY used at test time — never for training."
)

# Live balance preview
total_test  = n_test_n_use + n_test_a_use
pct_normal  = 100 * n_test_n_use  / max(total_test, 1)
pct_abnorm  = 100 * n_test_a_use  / max(total_test, 1)
est_patches = (n_train_use + n_test_n_use + n_test_a_use) * 17

c1m, c2m, c3m, c4m = st.columns(4)
c1m.metric("Training patches (est.)",   f"{n_train_use * 17:,}")
c2m.metric("Test patches (est.)",       f"{total_test * 17:,}")
c3m.metric("Test balance  normal/abn",  f"{pct_normal:.0f}% / {pct_abnorm:.0f}%",
           delta=f"{'✅ Balanced' if abs(pct_normal-50)<20 else '⚠️ Imbalanced'}")
c4m.metric("Total files to process",    n_train_use + n_test_n_use + n_test_a_use)

# Visual balance chart
fig_b, axes_b = plt.subplots(1, 2, figsize=(11, 3))

split_labels = ["Train\n(normal)", "Test\n(normal)", "Test\n(abnormal)"]
split_counts = [n_train_use * 17, n_test_n_use * 17, n_test_a_use * 17]
split_colors = ["#1D4ED8", "#10B981", "#EF4444"]
bars = axes_b[0].bar(split_labels, split_counts, color=split_colors, edgecolor="white", linewidth=1.2)
for bar, cnt in zip(bars, split_counts):
    axes_b[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 20,
                   f"{cnt:,}", ha="center", va="bottom", fontsize=10, fontweight="bold")
axes_b[0].set_title("Estimated Patch Count per Split", fontweight="bold")
axes_b[0].set_ylabel("Patches (estimated)")
axes_b[0].set_facecolor("#F8FAFF")

axes_b[1].pie(
    [n_test_n_use, n_test_a_use],
    labels=[f"Normal ({n_test_n_use} files)", f"Abnormal ({n_test_a_use} files)"],
    colors=["#10B981", "#EF4444"],
    autopct="%1.1f%%",
    startangle=90,
    wedgeprops=dict(edgecolor="white", linewidth=1.5),
)
axes_b[1].set_title("Test Set Class Balance", fontweight="bold")
fig_b.tight_layout()
st.pyplot(fig_b)
plt.close(fig_b)

if abs(pct_normal - 50) > 25:
    st.warning(
        f"⚠️ Test set is {pct_abnorm:.0f}% abnormal. Accuracy metrics will be misleading. "
        f"Increase 'Normal → Test' to ~{n_test_a_use} to balance it."
    )

# resolve file lists from counts
normal_files_use   = normal_files[:n_train_use + n_test_n_use]
abnormal_files_use = abnormal_files[:n_test_a_use]

st.markdown("---")

# ── STEP 3 — Process ─────────────────────────────────────────────────────────
step(3, "Run Bulk Processing")
st.html("""<div class="explain-box">
<b>What happens per file:</b><br>
1. Load .wav → amplitude array &nbsp;
2. Mel-spectrogram (STFT → Mel filter bank → dB) &nbsp;
3. Normalise &nbsp;
4. Slice into patches &nbsp;
5. Append to X array with label<br><br>
Results are stored in <b>session state</b> so the AI Training page can access them
without reprocessing. You can also download the .npy files for offline use.
</div>""")


def run_bulk(files_n_train, files_n_test, files_abn,
             sr, n_fft, hop, n_mels, patch_sz, overlap, norm_m):
    """Process files, return (X_train, X_test, y_test, file_scores_test, sample_specs)."""

    def proc(fileobj):
        # fileobj is either a pathlib.Path (local folder mode) or a
        # Streamlit UploadedFile (upload mode) — both are accepted
        # directly by librosa.load, so no str()/path coercion needed.
        patches, S_db, S_norm, y_a, sr_out = process_file(
            fileobj, sr=sr, n_fft=n_fft, hop=hop, n_mels=n_mels,
            patch_size=patch_sz, overlap=overlap, norm=norm_m
        )
        return patches, S_db

    all_files = (
        [(f, 0, "train") for f in files_n_train] +
        [(f, 0, "test")  for f in files_n_test]  +
        [(f, 1, "test")  for f in files_abn]
    )
    total = len(all_files)

    bar     = st.progress(0.0)
    status  = st.empty()
    t0      = time.time()

    X_train, X_test, y_test = [], [], []
    file_scores_test = []   # per-file mean RE placeholder (filled in training)
    sample_specs     = {"normal": [], "abnormal": []}

    for i, (fpath, label, split) in enumerate(all_files):
        status.markdown(f"⚙️ `{fpath.name}` — {i+1}/{total}")
        patches, S_db = proc(fpath)

        if len(patches) == 0:
            continue

        if split == "train":
            X_train.append(patches)
        else:
            X_test.append(patches)
            y_test.extend([label] * len(patches))
            file_scores_test.append({
                "file": fpath.name,
                "label": label,
                "n_patches": len(patches),
            })

        # collect sample spectrograms (first 3 per class)
        cls = "normal" if label == 0 else "abnormal"
        if len(sample_specs[cls]) < 3:
            sample_specs[cls].append(S_db)

        bar.progress((i + 1) / total)

    elapsed = time.time() - t0
    bar.progress(1.0)
    status.success(f"✅ Done — {total} files processed in {elapsed:.1f} s")

    X_train = np.concatenate(X_train, axis=0) if X_train else np.empty((0, min(patch_sz, n_mels), patch_sz))
    X_test  = np.concatenate(X_test,  axis=0) if X_test  else np.empty((0, min(patch_sz, n_mels), patch_sz))
    y_test  = np.array(y_test, dtype=np.int8)

    return X_train, X_test, y_test, file_scores_test, sample_specs


if st.button("🚀 Process All Files", type="primary", use_container_width=True):
    with st.spinner("Running preprocessing pipeline…"):
        files_n_train = normal_files[:n_train_use]
        files_n_test  = normal_files[n_train_use : n_train_use + n_test_n_use]
        files_abn     = abnormal_files[:n_test_a_use]

        X_train, X_test, y_test, fscores, specs = run_bulk(
            files_n_train, files_n_test, files_abn,
            sr, n_fft, hop, n_mels, patch_sz, overlap, norm_m
        )

        st.session_state.update({
            "X_train": X_train,
            "X_test":  X_test,
            "y_test":  y_test,
            "prep_settings": dict(sr=sr, n_fft=n_fft, hop=hop, n_mels=n_mels,
                                  patch_sz=patch_sz, overlap=overlap, norm=norm_m),
            "file_scores_test": fscores,
            "sample_specs": specs,
            "n_train_files": len(files_n_train),
            "n_test_normal_files": len(files_n_test),
            "n_test_abnormal_files": len(files_abn),
        })


# ── STEP 4 — Results ─────────────────────────────────────────────────────────
if "X_train" not in st.session_state:
    st.info("👆 Click **Process All Files** to run the pipeline.")
    st.stop()

X_train = st.session_state["X_train"]
X_test  = st.session_state["X_test"]
y_test  = st.session_state["y_test"]
specs   = st.session_state["sample_specs"]

st.markdown("---")
step(4, "Results & Statistics")

c1, c2, c3, c4 = st.columns(4)
c1.metric("X_train shape", str(X_train.shape))
c2.metric("X_test shape",  str(X_test.shape))
c3.metric("Test normal patches",   int((y_test == 0).sum()))
c4.metric("Test abnormal patches", int((y_test == 1).sum()))
c5, c6, c7 = st.columns(3)
c5.metric("Memory — X_train", f"{X_train.nbytes/1e6:.1f} MB")
c6.metric("Memory — X_test",  f"{X_test.nbytes/1e6:.1f} MB")
c7.metric("Patch shape", f"{X_train.shape[1]}×{X_train.shape[2]}")

# class distribution bar
fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))

classes = ["Train\n(normal)", "Test\n(normal)", "Test\n(abnormal)"]
counts  = [len(X_train), int((y_test == 0).sum()), int((y_test == 1).sum())]
colors  = ["#1D4ED8", "#10B981", "#EF4444"]
bars = axes[0].bar(classes, counts, color=colors, edgecolor="white", linewidth=1.2)
for bar, cnt in zip(bars, counts):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50,
                 f"{cnt:,}", ha="center", va="bottom", fontsize=10, fontweight="bold")
axes[0].set_title("Patch Count by Split & Class", fontweight="bold")
axes[0].set_ylabel("Number of patches")
axes[0].set_facecolor("#F8FAFF")

# pie — test class balance
axes[1].pie(
    [int((y_test == 0).sum()), int((y_test == 1).sum())],
    labels=["Normal (0)", "Abnormal (1)"],
    colors=["#10B981", "#EF4444"],
    autopct="%1.1f%%",
    startangle=90,
    wedgeprops=dict(edgecolor="white", linewidth=1.5),
)
axes[1].set_title("Test Set Class Balance", fontweight="bold")

fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

# sample spectrograms
st.markdown("---")
step(5, "Sample Spectrograms — Normal vs Abnormal")
st.html("""<div class="explain-box">
<b>What are we looking at?</b><br>
Each image below is a <b>Mel-spectrogram</b> (dB scale, Mel-frequency y-axis, time x-axis).
Brighter pixels = more energy at that frequency and time.<br><br>
Compare normal vs abnormal:
look for <em>extra horizontal bands</em> (new harmonics),
<em>brighter patches at specific frequencies</em> (increased vibration modes),
or <em>different texture patterns</em> overall — these are the fault signatures the AI model will learn to detect.
</div>""")

n_show = min(3, len(specs["normal"]), len(specs["abnormal"]))
if n_show > 0:
    fig, axes = plt.subplots(2, n_show, figsize=(13, 6))
    if n_show == 1:
        axes = np.array(axes).reshape(2, 1)
    for j in range(n_show):
        for row, cls, title_prefix, cmap in [
            (0, "normal",   "Normal",   "Blues"),
            (1, "abnormal", "Abnormal", "Reds"),
        ]:
            S = specs[cls][j]
            im = axes[row, j].imshow(S, aspect="auto", origin="lower",
                                     cmap=cmap, interpolation="nearest")
            axes[row, j].set_title(f"{title_prefix} #{j+1}", fontweight="bold")
            axes[row, j].set_xlabel("Time frames")
            axes[row, j].set_ylabel("Mel band")
            fig.colorbar(im, ax=axes[row, j], format="%+.0f dB")
    fig.suptitle("Mel-Spectrogram Comparison (dB scale)", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

# ── STEP 6 — Save / Download ──────────────────────────────────────────────────
st.markdown("---")
step(6, "Save Preprocessed Arrays")
st.html("""<div class="explain-box">
<b>Session state</b> keeps the arrays in memory for the AI Training page — no file I/O needed.<br>
<b>Download buttons</b> let you save the arrays as <code>.npy</code> files for offline use or
to skip preprocessing next time (just upload the .npy on the AI Training page).
</div>""")

import io
col1, col2, col3 = st.columns(3)

for col, arr, name in [
    (col1, X_train, "X_train"),
    (col2, X_test,  "X_test"),
    (col3, y_test,  "y_test"),
]:
    buf = io.BytesIO()
    np.save(buf, arr)
    buf.seek(0)
    col.download_button(
        label=f"⬇️ {name}.npy  ({arr.nbytes/1e6:.1f} MB)",
        data=buf,
        file_name=f"{name}.npy",
        mime="application/octet-stream",
        use_container_width=True,
    )

st.success("✅ Data ready in session state. Navigate to **3 AI Training** in the sidebar →")
