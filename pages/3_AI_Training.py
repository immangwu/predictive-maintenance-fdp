"""
Page 3 — AI Model Training
Implements two anomaly detection models:
  1. Dense Autoencoder  — non-linear, follows MIMII paper baseline (recommended)
  2. PCA Autoencoder    — linear baseline for comparison
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import io
import pickle
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import roc_curve, auc, confusion_matrix
from preprocess_utils import flatten

# ── page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="AI Training", page_icon="🤖", layout="wide")

st.markdown("""
<style>
.explain-box{background:#EFF6FF;border-left:4px solid #1D4ED8;
  padding:12px 16px;border-radius:0 8px 8px 0;margin-bottom:12px;font-size:0.92rem;}
.warn-box{background:#FFF7ED;border-left:4px solid #F97316;
  padding:12px 16px;border-radius:0 8px 8px 0;margin-bottom:12px;}
.good-box{background:#F0FDF4;border-left:4px solid #16A34A;
  padding:12px 16px;border-radius:0 8px 8px 0;margin-bottom:12px;}
.step-badge{display:inline-block;background:#7C3AED;color:white;border-radius:50%;
  width:28px;height:28px;text-align:center;line-height:28px;font-weight:bold;
  font-size:13px;margin-right:8px;}
</style>
""", unsafe_allow_html=True)


def step(n, title):
    st.markdown(
        f'<span class="step-badge">{n}</span>'
        f'<span style="font-size:1.2rem;font-weight:700;color:#1a1a2e">{title}</span>',
        unsafe_allow_html=True,
    )


# ── title ──────────────────────────────────────────────────────────────────────
st.title("🤖 AI Model Training — Autoencoder for Anomaly Detection")
st.markdown(
    "Train an **autoencoder** on normal-only audio patches. "
    "The model learns what healthy machine sounds look like — "
    "anything it cannot reconstruct well is flagged as an anomaly."
)
st.markdown("---")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 — Load data
# ══════════════════════════════════════════════════════════════════════════════
step(1, "Load Preprocessed Data")

if "X_train" not in st.session_state:
    st.html("""<div class="warn-box">
    ⚠️ No preprocessed data found.
    Run <b>Page 2 — Bulk Preprocess</b> first, or upload .npy files below.
    </div>""")
    c1, c2, c3 = st.columns(3)
    u1 = c1.file_uploader("X_train.npy", type="npy")
    u2 = c2.file_uploader("X_test.npy",  type="npy")
    u3 = c3.file_uploader("y_test.npy",  type="npy")
    if u1 and u2 and u3:
        st.session_state["X_train"] = np.load(io.BytesIO(u1.read()))
        st.session_state["X_test"]  = np.load(io.BytesIO(u2.read()))
        st.session_state["y_test"]  = np.load(io.BytesIO(u3.read()))
        st.rerun()
    st.stop()

X_train = st.session_state["X_train"]
X_test  = st.session_state["X_test"]
y_test  = st.session_state["y_test"]

_, h, w   = X_train.shape
input_dim = h * w

c1, c2, c3, c4 = st.columns(4)
c1.metric("X_train shape",        str(X_train.shape))
c2.metric("X_test shape",         str(X_test.shape))
c3.metric("Test — normal",        int((y_test == 0).sum()))
c4.metric("Test — abnormal",      int((y_test == 1).sum()))
st.markdown("---")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 1b — Load a previously saved model (skip training)
# ══════════════════════════════════════════════════════════════════════════════
step(2, "Load a Previously Saved Model  (skip training)")
st.html("""<div class="explain-box">
If you already trained and downloaded a <code>.pkl</code> model file,
upload it here to restore all results instantly — no retraining needed.<br>
The model weights, threshold, and training losses are all stored inside the file.
Test-set reconstruction errors are recomputed automatically from your loaded X_test.
</div>""")

with st.expander("📂 Upload saved model  (.pkl)", expanded=False):
    uploaded_model = st.file_uploader(
        "Choose a model .pkl file", type=["pkl"], key="model_upload"
    )
    if uploaded_model is not None:
        try:
            bundle = pickle.loads(uploaded_model.read())
            loaded_type = bundle.get("model_type", "Unknown")

            # Recompute test RE from loaded model + current X_test
            Xte_flat_tmp = flatten(X_test)
            if loaded_type == "Dense Autoencoder":
                ae_loaded = bundle["model"]
                test_re_loaded = np.mean(
                    (Xte_flat_tmp - ae_loaded.predict(Xte_flat_tmp))**2, axis=1
                )
                st.session_state.update({
                    "ae_model":      ae_loaded,
                    "train_losses":  bundle.get("train_losses", []),
                    "hidden_layers": bundle.get("hidden_layers", ()),
                    "bottleneck_sz": bundle.get("bottleneck_sz", 0),
                })
            else:
                pca_loaded = bundle["model"]
                test_re_loaded = np.mean(
                    (Xte_flat_tmp - pca_loaded.inverse_transform(
                        pca_loaded.transform(Xte_flat_tmp)))**2, axis=1
                )
                st.session_state["pca_model"] = pca_loaded

            st.session_state.update({
                "model_type":    loaded_type,
                "train_re":      bundle["train_re"],
                "test_re":       test_re_loaded,
                "threshold":     bundle["threshold"],
                "final_threshold": bundle["threshold"],
                "model_trained": True,
            })

            # propagate per-file scores
            fscores = st.session_state.get("file_scores_test", [])
            if fscores:
                ptr = 0
                for entry in fscores:
                    n = entry["n_patches"]
                    entry["mean_re"] = float(test_re_loaded[ptr:ptr + n].mean())
                    ptr += n
                st.session_state["file_scores_test"] = fscores

            st.success(f"✅ Loaded **{loaded_type}** — threshold = {bundle['threshold']:.6f}. "
                       "Scroll down to see results.")
            st.rerun()
        except Exception as e:
            st.error(f"Failed to load model: {e}")

st.markdown("---")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 — Model selection (only reached if not loaded above)
# ══════════════════════════════════════════════════════════════════════════════
step(3, "Choose Model Architecture")

st.html("""<div class="explain-box">
<b>Why does the choice of model matter?</b><br>
An autoencoder reconstructs its input through a compressed bottleneck.
The key difference between the two options is <em>what kind of patterns</em> each can learn:<br><br>
&bull; <b>PCA (Linear Autoencoder)</b>: the bottleneck only captures directions of maximum
  variance — essentially a straight-line projection. It is fast and fully explainable but
  <em>cannot</em> model the non-linear harmonic patterns that distinguish fault audio from healthy audio.<br><br>
&bull; <b>Dense Autoencoder (Non-linear)</b>: uses ReLU-activated fully-connected layers.
  It can model complex, curved decision boundaries in the spectrogram feature space.
  This is the architecture used in the <b>MIMII dataset baseline paper</b>
  (Koizumi et al., DCASE 2019) and consistently gives higher AUC on MIMII fan data.
</div>""")

model_choice = st.radio(
    "Select model",
    ["🧠  Dense Autoencoder — Non-linear  (MIMII paper, recommended)",
     "📐  PCA Autoencoder  — Linear baseline  (fast, for comparison)"],
    index=0,
    horizontal=True,
)
USE_DENSE = model_choice.startswith("🧠")
st.markdown("---")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 — Architecture details
# ══════════════════════════════════════════════════════════════════════════════
step(4, "Architecture Details")

if USE_DENSE:
    st.html(f"""<div class="explain-box">
    <b>Dense Autoencoder — how it works:</b><br>
    The network is split into two halves:<br>
    &bull; <b>Encoder</b>: compresses the {input_dim}-feature input step-by-step into a small
      <em>bottleneck</em> vector. This forces the network to discard noise and keep only
      the most important structure in the data.<br>
    &bull; <b>Decoder</b>: mirrors the encoder and reconstructs the original {input_dim} features
      from the bottleneck. The reconstruction is trained with <b>Mean Squared Error (MSE)</b> loss.<br><br>
    <b>Why ReLU activation?</b><br>
    ReLU (Rectified Linear Unit): <code>f(x) = max(0, x)</code>.
    It introduces non-linearity so the network can learn curved boundaries —
    something PCA simply cannot do. Without non-linearity, stacking more layers adds no power.<br><br>
    <b>Training objective:</b><br>
    <code>min &Sigma; ||x − decoder(encoder(x))||²</code> over all normal training patches.<br>
    Normal patches → low reconstruction error (model has seen them).<br>
    Abnormal patches → high reconstruction error (model has never seen fault patterns).
    </div>""")

    depth_opt = st.radio(
        "Architecture depth",
        ["Shallow  — 2 hidden layers  (fast, good for demo)",
         "Medium   — 4 hidden layers  (MIMII paper default, recommended)",
         "Deep     — 6 hidden layers  (best accuracy, slowest)"],
        index=1, horizontal=True
    )
    depth = 2 if "Shallow" in depth_opt else (4 if "Medium" in depth_opt else 6)

    c1, c2, c3 = st.columns(3)
    bottleneck  = c1.select_slider("Bottleneck size (encoder output)",
                                   options=[4, 8, 16, 32, 64], value=16)
    n_epochs    = c2.slider("Training epochs", 10, 150, 50, step=10)
    batch_size  = c3.select_slider("Mini-batch size",
                                   options=[64, 128, 256, 512], value=256)

    # Build hidden layer sizes (symmetric encoder-decoder)
    if depth == 2:
        mid = max(bottleneck * 4, 64)
        hidden = (mid, bottleneck, mid)
    elif depth == 4:
        mid1 = max(bottleneck * 16, 256)
        mid2 = max(bottleneck * 4,  64)
        hidden = (mid1, mid2, bottleneck, mid2, mid1)
    else:
        mid1 = max(bottleneck * 32, 512)
        mid2 = max(bottleneck * 8,  128)
        mid3 = max(bottleneck * 2,  32)
        hidden = (mid1, mid2, mid3, bottleneck, mid3, mid2, mid1)

    # Architecture diagram
    layer_sizes = [input_dim] + list(hidden) + [input_dim]
    diagram_lines = []
    for i, sz in enumerate(layer_sizes):
        if i == 0:
            tag = "  ← INPUT (flattened patch)"
        elif i == len(layer_sizes) - 1:
            tag = "  ← OUTPUT (reconstruction)"
        elif sz == bottleneck:
            tag = f"  ← 🔴 BOTTLENECK  (compressed representation)"
        elif i < len(layer_sizes) // 2:
            tag = "  ← Encoder layer"
        else:
            tag = "  ← Decoder layer"
        arrow = "↓" if i < len(layer_sizes)-1 else ""
        diagram_lines.append(f"  [{sz:>6}]  {tag}")
        if arrow:
            diagram_lines.append(f"     {arrow}   ReLU activation")

    st.code("\n".join(diagram_lines), language=None)

else:
    st.html(f"""<div class="explain-box">
    <b>PCA Autoencoder — how it works:</b><br>
    PCA finds the <em>n_components</em> directions of maximum variance in the training data
    (the "principal components"). These form an orthogonal basis for the data subspace.<br><br>
    <b>Encoder</b>: project each {input_dim}-feature patch onto the top-n_components axes
    → latent vector of size n_components.<br>
    <b>Decoder</b>: project back from latent space to {input_dim} features using the same axes.<br><br>
    <b>Why this is equivalent to a linear autoencoder:</b><br>
    A fully-connected autoencoder trained with MSE and <em>no non-linearity</em> converges to
    exactly the PCA solution — both find the best linear subspace for reconstruction.
    The difference: PCA is closed-form (instant), a linear neural AE is iterative (slower, same result).<br><br>
    <b>Limitation</b>: if the separation between normal and abnormal lies on a <em>curved</em>
    boundary in feature space (which Mel-spectrogram data often does), PCA will miss it.
    Use the Dense Autoencoder for better anomaly detection.
    </div>""")

    c1, c2 = st.columns(2)
    n_components = c1.slider("PCA components (bottleneck size)", 8, min(256, input_dim//4), 64, step=8)
    k_sigma      = c2.slider("Threshold multiplier k  (mean + k×σ)", 1.0, 5.0, 3.0, step=0.5)
    st.code(f"Architecture: {input_dim} → PCA({n_components}) → {input_dim}\n"
            f"Threshold = mean(train RE) + {k_sigma} × std(train RE)", language=None)

st.markdown("---")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 4 — Train
# ══════════════════════════════════════════════════════════════════════════════
step(5, "Train the Model")

train_sample_max = st.slider(
    "Max training patches (reduce for speed, set to max for best results)",
    min_value=1000,
    max_value=len(X_train),
    value=min(10000, len(X_train)),
    step=1000,
    help="Training on all patches gives better results but takes longer."
)

if st.button("🎯 Train Model", type="primary", use_container_width=True):

    Xtr_flat = flatten(X_train[:train_sample_max])
    Xte_flat = flatten(X_test)

    if USE_DENSE:
        # ── Dense Autoencoder via MLPRegressor ──────────────────────────────
        st.markdown("**Training progress:**")
        progress_bar = st.progress(0.0)
        loss_display = st.empty()

        # Use warm_start + max_iter=1 to get per-epoch loss
        ae = MLPRegressor(
            hidden_layer_sizes=hidden,
            activation="relu",
            solver="adam",
            alpha=1e-5,
            batch_size=min(batch_size, len(Xtr_flat)),
            learning_rate_init=1e-3,
            max_iter=1,
            warm_start=True,
            tol=1e-10,
            n_iter_no_change=n_epochs + 1,
            random_state=42,
            verbose=False,
        )

        losses = []
        for epoch in range(1, n_epochs + 1):
            ae.fit(Xtr_flat, Xtr_flat)
            losses.append(ae.loss_)
            progress_bar.progress(epoch / n_epochs)
            loss_display.markdown(
                f"Epoch **{epoch}/{n_epochs}** &nbsp;|&nbsp; "
                f"MSE Loss = `{ae.loss_:.6f}`"
            )

        progress_bar.progress(1.0)
        loss_display.success(f"✅ Training complete — final loss: {losses[-1]:.6f}")

        # Reconstruction errors
        train_re = np.mean((Xtr_flat - ae.predict(Xtr_flat))**2, axis=1)
        test_re  = np.mean((Xte_flat  - ae.predict(Xte_flat)) **2, axis=1)
        threshold = train_re.mean() + 3.0 * train_re.std()

        st.session_state.update({
            "ae_model":       ae,
            "model_type":     "Dense Autoencoder",
            "train_losses":   losses,
            "hidden_layers":  hidden,
            "bottleneck_sz":  bottleneck,
        })

    else:
        # ── PCA Autoencoder ──────────────────────────────────────────────────
        with st.spinner("Fitting PCA…"):
            pca = PCA(n_components=min(n_components,
                                       Xtr_flat.shape[0] - 1,
                                       Xtr_flat.shape[1]))
            pca.fit(Xtr_flat)
            train_re = np.mean((Xtr_flat - pca.inverse_transform(pca.transform(Xtr_flat)))**2, axis=1)
            test_re  = np.mean((Xte_flat  - pca.inverse_transform(pca.transform(Xte_flat))) **2, axis=1)
            threshold = train_re.mean() + k_sigma * train_re.std()

        st.session_state.update({
            "pca_model":  pca,
            "model_type": "PCA Autoencoder",
        })
        st.success(f"✅ PCA fitted — {pca.n_components_} components, "
                   f"explains {pca.explained_variance_ratio_.sum()*100:.1f}% variance.")

    st.session_state.update({
        "train_re":      train_re,
        "test_re":       test_re,
        "threshold":     float(threshold),
        "final_threshold": float(threshold),
        "model_trained": True,
    })

    # Propagate per-file mean_re into file_scores_test
    fscores = st.session_state.get("file_scores_test", [])
    if fscores:
        ptr = 0
        for entry in fscores:
            n = entry["n_patches"]
            entry["mean_re"] = float(test_re[ptr:ptr + n].mean())
            ptr += n
        st.session_state["file_scores_test"] = fscores

# ══════════════════════════════════════════════════════════════════════════════
# Results (only shown after training)
# ══════════════════════════════════════════════════════════════════════════════
if not st.session_state.get("model_trained"):
    st.info("👆 Click **Train Model** to see results.")
    st.stop()

train_re  = st.session_state["train_re"]
test_re   = st.session_state["test_re"]
threshold = st.session_state["threshold"]
mtype     = st.session_state.get("model_type", "Model")

re_normal   = test_re[y_test == 0]
re_abnormal = test_re[y_test == 1]

st.markdown("---")

# ── Training loss curve (Dense AE only) ───────────────────────────────────────
if st.session_state.get("model_type") == "Dense Autoencoder":
    step(6, "Training Loss Curve")
    st.html("""<div class="explain-box">
    <b>What is the training loss?</b><br>
    At each epoch (one full pass through the training data) the network updates its weights
    to minimise the <b>Mean Squared Error</b> between input and reconstruction:<br>
    <code>Loss = (1/N) &Sigma; ||x − x̂||²</code><br><br>
    A <em>decreasing curve</em> means the model is learning — it is getting better at
    reconstructing normal patches. A curve that flattens out means the model has converged
    (adding more epochs won't help much).<br>
    A curve that stays <em>flat from the start</em> suggests the learning rate is too low
    or the bottleneck is too small.
    </div>""")

    losses = st.session_state.get("train_losses", [])
    if losses:
        fig, ax = plt.subplots(figsize=(11, 3.5))
        ax.plot(range(1, len(losses)+1), losses, color="#7C3AED", linewidth=2)
        ax.fill_between(range(1, len(losses)+1), losses, alpha=0.1, color="#7C3AED")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("MSE Loss")
        ax.set_title("Autoencoder Training Loss (Normal data only)", fontweight="bold")
        ax.set_facecolor("#F8F5FF")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        c1, c2, c3 = st.columns(3)
        c1.metric("Initial loss",  f"{losses[0]:.6f}")
        c2.metric("Final loss",    f"{losses[-1]:.6f}")
        c3.metric("Loss reduction", f"{(1 - losses[-1]/losses[0])*100:.1f}%")

# ── PCA explained variance (PCA only) ─────────────────────────────────────────
elif st.session_state.get("model_type") == "PCA Autoencoder":
    step(6, "Explained Variance (PCA)")
    pca = st.session_state["pca_model"]
    evr = pca.explained_variance_ratio_
    cumvar = np.cumsum(evr)
    n_show = min(len(evr), 40)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    axes[0].bar(range(1, n_show+1), evr[:n_show]*100, color="#7C3AED", alpha=0.85)
    axes[0].set_xlabel("Component #"); axes[0].set_ylabel("Explained Variance (%)")
    axes[0].set_title("Individual Explained Variance", fontweight="bold")
    axes[0].set_facecolor("#F8F5FF")
    axes[1].plot(range(1, len(evr)+1), cumvar*100, color="#7C3AED", linewidth=2)
    axes[1].axhline(95, color="#EF4444", linestyle="--", linewidth=1, label="95%")
    axes[1].axvline(pca.n_components_, color="#1D4ED8", linestyle=":", linewidth=1.5,
                    label=f"n={pca.n_components_}")
    axes[1].set_xlabel("Components"); axes[1].set_ylabel("Cumulative Variance (%)")
    axes[1].set_title("Cumulative Explained Variance", fontweight="bold")
    axes[1].legend(); axes[1].set_facecolor("#F8F5FF")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

st.markdown("---")
step(7, "Reconstruction Error Distribution")

st.html(f"""<div class="explain-box">
<b>The core mechanism of anomaly detection with {mtype}:</b><br>
&bull; <b>Blue</b>: reconstruction error of <em>normal</em> test patches — the model saw similar
  patterns during training so it reconstructs them well → low MSE.<br>
&bull; <b>Red</b>: reconstruction error of <em>abnormal</em> patches — fault harmonics were
  never seen during training → the model fails to reconstruct them → high MSE.<br>
&bull; <b>Orange line</b>: the anomaly threshold. Everything above it is classified as anomalous.<br><br>
<b>What good separation looks like:</b> the two histograms should be well apart with
minimal overlap. The wider the gap, the better the model distinguishes healthy from faulty.
</div>""")

bins = np.linspace(0, np.percentile(test_re, 99.5), 80)
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
axes[0].hist(re_normal,   bins=bins, alpha=0.7, color="#1D4ED8", label="Normal",   density=True)
axes[0].hist(re_abnormal, bins=bins, alpha=0.7, color="#EF4444", label="Abnormal", density=True)
axes[0].axvline(threshold, color="#F97316", linewidth=2, linestyle="--",
                label=f"Threshold = {threshold:.5f}")
axes[0].set_xlabel("Reconstruction Error (MSE / patch)")
axes[0].set_ylabel("Density")
axes[0].set_title(f"RE Distribution — {mtype}", fontweight="bold")
axes[0].legend(); axes[0].set_facecolor("#F8F5FF")

axes[1].boxplot([re_normal, re_abnormal], patch_artist=True,
                medianprops=dict(color="black", linewidth=2),
                labels=["Normal", "Abnormal"])
bxs = [p for p in axes[1].get_children()
       if isinstance(p, plt.matplotlib.patches.PathPatch)]
if len(bxs) >= 2:
    bxs[0].set_facecolor("#BFDBFE")
    bxs[1].set_facecolor("#FCA5A5")
axes[1].axhline(threshold, color="#F97316", linewidth=1.5, linestyle="--")
axes[1].set_ylabel("Reconstruction Error")
axes[1].set_title("RE Box Plot — Spread Comparison", fontweight="bold")
axes[1].set_facecolor("#F8F5FF")
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

ratio = re_abnormal.mean() / max(re_normal.mean(), 1e-10)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Normal RE (mean)",   f"{re_normal.mean():.5f}")
c2.metric("Abnormal RE (mean)", f"{re_abnormal.mean():.5f}")
c3.metric("Threshold",         f"{threshold:.5f}")
c4.metric("Separation ratio",  f"{ratio:.2f}×",
          delta="good" if ratio > 2 else "low — try Dense AE")

st.markdown("---")
step(8, "ROC Curve & AUC")
st.html("""<div class="explain-box">
<b>AUC (Area Under ROC Curve)</b> measures how well the model separates normal from abnormal
across <em>all possible thresholds</em> — 0.5 = random, 1.0 = perfect.<br>
The MIMII paper reports AUC ~0.75–0.95 for fan data at 6dB SNR depending on machine ID.
A Dense Autoencoder typically achieves 0.80–0.95; PCA typically achieves 0.65–0.80.
</div>""")

fpr, tpr, roc_thrs = roc_curve(y_test, test_re)
roc_auc = auc(fpr, tpr)
op_idx  = np.argmin(np.abs(roc_thrs - threshold))

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
axes[0].plot(fpr, tpr, color="#7C3AED", linewidth=2.5,
             label=f"ROC — {mtype}  (AUC = {roc_auc:.3f})")
axes[0].fill_between(fpr, tpr, alpha=0.08, color="#7C3AED")
axes[0].plot([0,1],[0,1], "k--", linewidth=1, alpha=0.4, label="Random (AUC=0.5)")
axes[0].scatter(fpr[op_idx], tpr[op_idx], color="#F97316", s=100, zorder=5,
                label=f"Threshold op. point")
axes[0].set_xlabel("False Positive Rate"); axes[0].set_ylabel("True Positive Rate")
axes[0].set_title(f"ROC Curve  |  AUC = {roc_auc:.3f}", fontweight="bold")
axes[0].legend(); axes[0].set_facecolor("#F8F5FF")

# F1 vs threshold
n_thr = min(200, len(roc_thrs))
idx_t = np.linspace(0, len(roc_thrs)-1, n_thr, dtype=int)
f1s, precs, recs = [], [], []
for t in roc_thrs[idx_t]:
    pred = (test_re >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0,1]).ravel()
    p  = tp/(tp+fp+1e-9);  r = tp/(tp+fn+1e-9)
    precs.append(p); recs.append(r)
    f1s.append(2*p*r/(p+r+1e-9))
best_f1 = np.argmax(f1s)
axes[1].plot(roc_thrs[idx_t], precs, color="#1D4ED8", linewidth=2, label="Precision")
axes[1].plot(roc_thrs[idx_t], recs,  color="#10B981", linewidth=2, label="Recall")
axes[1].plot(roc_thrs[idx_t], f1s,   color="#7C3AED", linewidth=2, label="F1")
axes[1].axvline(threshold, color="#F97316", linewidth=1.5, linestyle="--", label="Our threshold")
axes[1].set_xlim(roc_thrs[idx_t].min(), np.percentile(test_re, 99))
axes[1].set_xlabel("Threshold"); axes[1].set_ylabel("Score")
axes[1].set_title("Precision / Recall / F1 vs Threshold", fontweight="bold")
axes[1].legend(fontsize=8); axes[1].set_facecolor("#F8F5FF")
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

c1, c2, c3, c4 = st.columns(4)
c1.metric("AUC", f"{roc_auc:.4f}",
          delta="good ✅" if roc_auc > 0.80 else "low — try Dense AE")
c2.metric("FPR @ threshold", f"{fpr[op_idx]:.3f}")
c3.metric("TPR @ threshold", f"{tpr[op_idx]:.3f}")
c4.metric("Best F1 threshold", f"{roc_thrs[idx_t][best_f1]:.5f}")

st.markdown("---")
step(9, "Confusion Matrix — Interactive Threshold")
st.html("""<div class="explain-box">
<b>Drag the slider</b> to adjust the anomaly threshold and see the trade-off live:<br>
&bull; Moving threshold <em>lower</em> → more faults caught (high recall) but more false alarms (low precision)<br>
&bull; Moving threshold <em>higher</em> → fewer false alarms but more missed faults<br><br>
In practice the threshold is a <b>business decision</b>:
the cost of missing a fault (catastrophic failure) vs.
the cost of a false alarm (unnecessary inspection).
</div>""")

thr_slide = st.slider(
    "Anomaly threshold",
    float(np.percentile(test_re, 0.5)),
    float(np.percentile(test_re, 99.5)),
    float(threshold),
    step=float((np.percentile(test_re, 99) - np.percentile(test_re, 1)) / 200),
    format="%.5f",
)
st.session_state["final_threshold"] = float(thr_slide)

y_pred = (test_re >= thr_slide).astype(int)
cm     = confusion_matrix(y_test, y_pred, labels=[0, 1])
tn, fp, fn, tp = cm.ravel()

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
im = axes[0].imshow(cm, cmap="Blues")
axes[0].set_xticks([0,1]); axes[0].set_xticklabels(["Pred Normal","Pred Abnormal"])
axes[0].set_yticks([0,1]); axes[0].set_yticklabels(["True Normal","True Abnormal"])
for r in range(2):
    for c in range(2):
        axes[0].text(c, r, str(cm[r,c]), ha="center", va="center",
                     fontsize=16, fontweight="bold",
                     color="white" if cm[r,c] > cm.max()/2 else "black")
axes[0].set_title("Confusion Matrix", fontweight="bold")
fig.colorbar(im, ax=axes[0])

metrics = {
    "Accuracy":    (tp+tn)/(tp+tn+fp+fn+1e-9),
    "Precision":   tp/(tp+fp+1e-9),
    "Recall":      tp/(tp+fn+1e-9),
    "F1 Score":    2*tp/(2*tp+fp+fn+1e-9),
    "Specificity": tn/(tn+fp+1e-9),
}
colors_m = ["#1D4ED8","#7C3AED","#10B981","#F97316","#EF4444"]
axes[1].barh(list(metrics.keys()), list(metrics.values()),
             color=colors_m, alpha=0.85, edgecolor="white")
for i, v in enumerate(metrics.values()):
    axes[1].text(v+0.01, i, f"{v:.3f}", va="center", fontsize=11)
axes[1].set_xlim(0, 1.12)
axes[1].set_title("Classification Metrics", fontweight="bold")
axes[1].set_facecolor("#F8F5FF")
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

c1, c2, c3, c4 = st.columns(4)
c1.metric("True Positives  (faults caught)",      int(tp))
c2.metric("True Negatives  (normal passed)",       int(tn))
c3.metric("False Positives (false alarms)",        int(fp))
c4.metric("False Negatives (missed faults) ⚠️",   int(fn))

if mtype == "PCA Autoencoder" and roc_auc < 0.80:
    st.html("""<div class="warn-box">
    ⚠️ AUC below 0.80 with PCA is expected — linear models struggle with non-linear fault signatures.<br>
    Switch to <b>Dense Autoencoder</b> and retrain for significantly better separation.
    </div>""")
else:
    st.html(f"""<div class="good-box">
    ✅ Model trained and evaluated ({mtype}, AUC = {roc_auc:.3f}).
    Navigate to <b>4 RUL Analysis</b> to convert these scores into a Remaining Useful Life estimate →
    </div>""")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 10 — Download Model
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("---")
step(10, "Download Trained Model")
st.html("""<div class="explain-box">
Save the trained model to a <code>.pkl</code> file so you can reload it next time
without retraining — just upload it in the <b>Load a Previously Saved Model</b>
section above. The file stores:<br>
&bull; All model weights (encoder + decoder layers)<br>
&bull; Anomaly threshold (mean + k×σ on training data)<br>
&bull; Training reconstruction errors (used to recompute threshold if needed)<br>
&bull; Training loss curve (for visualisation on reload)<br><br>
<b>File size guide:</b> Dense AE ≈ 5–30 MB depending on architecture depth.
PCA ≈ 1–5 MB.
</div>""")

# Build the bundle to save
model_obj = st.session_state.get("ae_model") or st.session_state.get("pca_model")
if model_obj is not None:
    bundle_to_save = {
        "model":        model_obj,
        "model_type":   mtype,
        "threshold":    float(st.session_state["threshold"]),
        "train_re":     st.session_state["train_re"],
        "train_losses": st.session_state.get("train_losses", []),
        "hidden_layers": st.session_state.get("hidden_layers", ()),
        "bottleneck_sz": st.session_state.get("bottleneck_sz", 0),
        "auc":          float(roc_auc),
    }
    model_bytes = pickle.dumps(bundle_to_save)
    safe_name   = mtype.replace(" ", "_").replace("(", "").replace(")", "")
    st.download_button(
        label=f"⬇️ Download  {mtype}  model  ({len(model_bytes)/1e6:.1f} MB)",
        data=model_bytes,
        file_name=f"{safe_name}_MIMII_fan.pkl",
        mime="application/octet-stream",
        use_container_width=True,
        type="primary",
    )
