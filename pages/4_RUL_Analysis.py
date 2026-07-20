"""
Page 4 — Remaining Useful Life (RUL) Analysis
Converts anomaly scores into a Health Index, fits degradation models,
and estimates RUL — with full conceptual explanation throughout.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.optimize import curve_fit
from scipy.ndimage import uniform_filter1d

# ── page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="RUL Analysis", page_icon="⏳", layout="wide")

st.markdown("""
<style>
.explain-box{background:#EFF6FF;border-left:4px solid #1D4ED8;
  padding:12px 16px;border-radius:0 8px 8px 0;margin-bottom:12px;font-size:0.92rem;}
.rul-box{background:#F0FDF4;border-left:4px solid #16A34A;
  padding:12px 16px;border-radius:0 8px 8px 0;margin-bottom:12px;font-size:0.92rem;}
.warn-box{background:#FFF7ED;border-left:4px solid #F97316;
  padding:12px 16px;border-radius:0 8px 8px 0;margin-bottom:12px;}
.concept-box{background:#1e1e2e;color:#cdd6f4;
  padding:16px;border-radius:8px;font-size:0.87rem;line-height:1.8;
  font-family:monospace;}
.step-badge{display:inline-block;background:#DC2626;color:white;border-radius:50%;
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


def linear_model(t, a, b):
    return a * t + b


def exponential_model(t, a, b, c):
    return a * np.exp(-b * t) + c


# ── title ─────────────────────────────────────────────────────────────────────
st.title("⏳ Remaining Useful Life (RUL) Analysis")
st.markdown(
    "Learn the full RUL framework — from raw anomaly scores to a **degradation curve**, "
    "a **Health Index**, and a **quantitative prediction of how long until failure**."
)
st.markdown("---")

# ══════════════════════════════════════════════════════════════════════════════
# CONCEPT SECTION (always visible — pure theory, no data needed)
# ══════════════════════════════════════════════════════════════════════════════
step(1, "What is Remaining Useful Life (RUL)?")

st.html("""<div class="explain-box">
<b>Definition:</b><br>
RUL (Remaining Useful Life) is the estimated amount of time (or number of operating cycles)
a machine can continue to function before it needs maintenance or will fail.<br><br>
<b>Where does it fit in the maintenance strategy spectrum?</b><br>
&bull; <b>Reactive maintenance</b>: wait until it breaks → high cost, unplanned downtime.<br>
&bull; <b>Preventive maintenance</b>: fixed schedule (e.g., every 500 hours) → over/under-maintains.<br>
&bull; <b>Predictive maintenance (PdM)</b>: maintain based on <em>actual machine condition</em> → optimal cost &amp; uptime.<br>
&bull; <b>RUL is the core output of PdM</b>: instead of "something is wrong", it says "you have ~48 hours left".<br><br>
<b>Industrial standards:</b><br>
ISO 13381-1 (Condition monitoring — prognostics), IEC 60300-3-11 (Reliability centred maintenance)
both define RUL as the primary output of a prognostic health management (PHM) system.
</div>""")

st.html("""<div class="explain-box">
<b>The three components of RUL estimation:</b><br><br>
<b>1. Health Indicator (HI)</b> — a single scalar value summarising machine condition:<br>
&nbsp;&nbsp;<code>HI ∈ [0, 1]</code> &nbsp; 1 = perfect health &nbsp; 0 = failure<br>
&nbsp;&nbsp;In our system: HI = 1 − normalised reconstruction error from the PCA autoencoder.<br><br>
<b>2. Degradation Model</b> — a function that describes HOW HI decreases over time:<br>
&nbsp;&nbsp;<b>Linear:</b> &nbsp; <code>HI(t) = 1 − α·t</code> &nbsp; (constant wear rate)<br>
&nbsp;&nbsp;<b>Exponential:</b> &nbsp; <code>HI(t) = a·exp(−b·t) + c</code> &nbsp; (accelerating wear)<br>
&nbsp;&nbsp;<b>Polynomial:</b> &nbsp; <code>HI(t) = 1 − (t/T)ⁿ</code> &nbsp; (rolling-element bearing model)<br><br>
<b>3. Failure Threshold (HI_fail)</b> — the HI value at which we declare "failure imminent":<br>
&nbsp;&nbsp;e.g., HI_fail = 0.20 means "flag when 80% of useful life is consumed".<br><br>
<b>RUL formula:</b><br>
&nbsp;&nbsp;Given current HI(t_now) and fitted degradation model:<br>
&nbsp;&nbsp;<code>RUL(t_now) = t_fail − t_now</code> &nbsp;
where <code>t_fail</code> is the time when the model predicts HI reaches HI_fail.
</div>""")

# Synthetic demo plot (always shown)
st.markdown("**Conceptual illustration (synthetic data):**")
t_demo   = np.linspace(0, 100, 200)
hi_demo  = np.clip(1 - 0.008 * t_demo - 0.00005 * t_demo**2 + 0.03*np.random.RandomState(42).randn(200), 0, 1)
hi_fail  = 0.20
t_fail_d = t_demo[np.searchsorted(-hi_demo, -hi_fail)]
rul_demo = np.clip(t_fail_d - t_demo, 0, None)
alarm_t  = t_demo[np.searchsorted(-hi_demo, -(hi_fail + 0.15))]

fig, axes = plt.subplots(1, 2, figsize=(13, 4))

# HI curve
axes[0].fill_between(t_demo, hi_demo, hi_fail, where=hi_demo > hi_fail,
                     alpha=0.15, color="#10B981", label="Healthy zone")
axes[0].fill_between(t_demo, hi_demo, 0, where=hi_demo <= hi_fail,
                     alpha=0.15, color="#EF4444", label="Failure zone")
axes[0].plot(t_demo, hi_demo, color="#1D4ED8", linewidth=2, label="Health Index HI(t)")
axes[0].axhline(hi_fail, color="#EF4444", linestyle="--", linewidth=1.5, label=f"Failure threshold = {hi_fail}")
axes[0].axvline(alarm_t, color="#F97316", linestyle=":", linewidth=1.5, label="Alarm point")
axes[0].axvline(t_fail_d, color="#DC2626", linestyle="-.", linewidth=1.5, label="Predicted failure")
axes[0].set_xlabel("Time (operating hours)")
axes[0].set_ylabel("Health Index (HI)")
axes[0].set_title("Health Index Degradation Curve", fontweight="bold")
axes[0].legend(fontsize=8)
axes[0].set_ylim(0, 1.05)
axes[0].set_facecolor("#F8FAFF")

# RUL curve
axes[1].fill_between(t_demo, rul_demo, alpha=0.2, color="#7C3AED")
axes[1].plot(t_demo, rul_demo, color="#7C3AED", linewidth=2)
axes[1].axvline(alarm_t, color="#F97316", linestyle=":", linewidth=1.5, label="Alarm: RUL = maintenance lead time")
axes[1].set_xlabel("Time (operating hours)")
axes[1].set_ylabel("Estimated RUL (hours remaining)")
axes[1].set_title("Remaining Useful Life Curve", fontweight="bold")
axes[1].legend(fontsize=8)
axes[1].set_facecolor("#F8FAFF")

fig.tight_layout()
st.pyplot(fig)
plt.close(fig)
st.markdown("---")

# ── STEP 2 — Data Check ───────────────────────────────────────────────────────
step(2, "Load Anomaly Scores")

has_data = ("test_re" in st.session_state and
            "y_test"  in st.session_state and
            "train_re" in st.session_state)

if not has_data:
    st.html("""<div class="warn-box">
    ⚠️ No model results found in session state.<br>
    Please complete <b>Page 3 — AI Training</b> first so this page can access
    the reconstruction errors needed to compute the Health Index.
    </div>""")
    st.stop()

test_re  = st.session_state["test_re"]
y_test   = st.session_state["y_test"]
train_re = st.session_state["train_re"]
threshold = st.session_state.get("final_threshold", st.session_state.get("threshold", 0))

fscores  = st.session_state.get("file_scores_test", [])

re_normal   = test_re[y_test == 0]
re_abnormal = test_re[y_test == 1]

st.html("""<div class="explain-box">
<b>From patches to file-level anomaly scores:</b><br>
Each 10-second audio clip was split into multiple patches. We now <em>aggregate</em>
patch-level reconstruction errors back up to the <b>file level</b> (one score per recording)
by taking the mean RE across all patches in that file.<br><br>
This gives us one anomaly score per timestep — which we can then order chronologically
to simulate a machine's degradation trajectory over time.
</div>""")

# Compute file-level scores
if fscores and all("mean_re" in e for e in fscores):
    file_re     = np.array([e["mean_re"]  for e in fscores], dtype=np.float32)
    file_labels = np.array([e["label"]    for e in fscores], dtype=np.int8)
    file_names  = [e["file"] for e in fscores]
else:
    # Fallback: use patch-level scores aggregated naively
    n_norm_files = st.session_state.get("n_test_normal_files", int((y_test==0).sum())//17)
    n_abn_files  = st.session_state.get("n_test_abnormal_files", int((y_test==1).sum())//17)
    # chunk into approximate file-level blocks
    patches_per_file = max(1, len(re_normal) // max(1, n_norm_files))
    file_re_n  = [re_normal[i:i+patches_per_file].mean()
                  for i in range(0, len(re_normal), patches_per_file)]
    patches_per_abn = max(1, len(re_abnormal) // max(1, n_abn_files))
    file_re_a  = [re_abnormal[i:i+patches_per_abn].mean()
                  for i in range(0, len(re_abnormal), patches_per_abn)]
    file_re     = np.array(file_re_n + file_re_a, dtype=np.float32)
    file_labels = np.array([0]*len(file_re_n) + [1]*len(file_re_a), dtype=np.int8)
    file_names  = [f"file_{i:04d}" for i in range(len(file_re))]

n_norm_f = int((file_labels == 0).sum())
n_abn_f  = int((file_labels == 1).sum())

c1, c2, c3, c4 = st.columns(4)
c1.metric("Normal files",   n_norm_f)
c2.metric("Abnormal files", n_abn_f)
c3.metric("RE baseline (train mean)", f"{train_re.mean():.5f}")
c4.metric("RE threshold",             f"{threshold:.5f}")

st.markdown("---")

# ── STEP 3 — Health Index ─────────────────────────────────────────────────────
step(3, "Compute Health Index (HI)")

st.html("""<div class="explain-box">
<b>Health Index formula:</b><br>
<code>HI(file) = 1 − (RE(file) − RE_baseline) / (RE_max − RE_baseline)</code><br><br>
&bull; <b>RE_baseline</b> = mean reconstruction error on normal training data
  (the model's "expected" error for a healthy machine).<br>
&bull; <b>RE_max</b> = 99th percentile of test reconstruction errors
  (the "worst observed" error, used as the failure reference point).<br>
&bull; Values are clipped to [0, 1] so HI is always interpretable as a percentage.<br><br>
<b>Key property</b>: a normal file has RE ≈ RE_baseline → HI ≈ 1 (healthy).
An abnormal file has RE >> RE_baseline → HI ≈ 0 (failed).
</div>""")

re_baseline = train_re.mean()
re_max      = np.percentile(test_re, 99)
HI_all      = np.clip(1 - (file_re - re_baseline) / (re_max - re_baseline + 1e-10), 0, 1)

HI_normal   = HI_all[file_labels == 0]
HI_abnormal = HI_all[file_labels == 1]

fig, axes = plt.subplots(1, 2, figsize=(13, 4))

bins_hi = np.linspace(0, 1, 40)
axes[0].hist(HI_normal,   bins=bins_hi, alpha=0.7, color="#1D4ED8", label="Normal",   density=True)
axes[0].hist(HI_abnormal, bins=bins_hi, alpha=0.7, color="#EF4444", label="Abnormal", density=True)
axes[0].set_xlabel("Health Index (HI)")
axes[0].set_ylabel("Density")
axes[0].set_title("HI Distribution — Normal vs Abnormal", fontweight="bold")
axes[0].legend()
axes[0].set_facecolor("#F8FAFF")

axes[1].boxplot([HI_normal, HI_abnormal], labels=["Normal", "Abnormal"],
                patch_artist=True,
                medianprops=dict(color="black", linewidth=2))
boxes = axes[1].findobj(plt.matplotlib.patches.PathPatch)
if len(boxes) >= 2:
    boxes[0].set_facecolor("#BFDBFE")
    boxes[1].set_facecolor("#FCA5A5")
axes[1].axhline(0.5, color="#F97316", linestyle="--", linewidth=1, label="HI = 0.5 reference")
axes[1].set_ylabel("Health Index (HI)")
axes[1].set_title("HI Box Plot — Spread by Class", fontweight="bold")
axes[1].legend()
axes[1].set_facecolor("#F8FAFF")

fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

c1, c2, c3, c4 = st.columns(4)
c1.metric("HI (normal mean)",   f"{HI_normal.mean():.3f}")
c2.metric("HI (abnormal mean)", f"{HI_abnormal.mean():.3f}")
c3.metric("HI separability",    f"{HI_normal.mean() - HI_abnormal.mean():.3f}")
c4.metric("% abnormal below HI=0.5",
          f"{100*(HI_abnormal < 0.5).mean():.1f}%")

st.markdown("---")

# ── STEP 4 — Degradation Simulation ──────────────────────────────────────────
step(4, "Simulate Machine Degradation Over Time")

st.html("""<div class="explain-box">
<b>Why simulate a degradation trajectory?</b><br>
The MIMII dataset is a <em>snapshot</em> — it records healthy machines and faulty machines separately.
In reality, a machine starts healthy and <em>gradually degrades</em> over months or years until failure.<br><br>
To demonstrate RUL on this data, we <b>construct a synthetic timeline</b>:<br>
&bull; <b>Phase 1 — Normal operation</b>: the machine runs at full health (HI ≈ 1).
  We use the normal test files, ordered by increasing anomaly score (early drift).<br>
&bull; <b>Phase 2 — Degradation onset</b>: faults begin to appear. We blend in abnormal files
  with increasing frequency — simulating a bearing that starts to wear.<br>
&bull; <b>Phase 3 — Advanced fault</b>: purely abnormal operation. HI drops sharply.<br><br>
This matches how real bearing faults evolve: gradual increase in vibration/noise harmonics
before eventual failure.
</div>""")

# Build the timeline
n_normal_use  = min(n_norm_f, 80)
n_abnormal_use = min(n_abn_f, 60)

# Sort normal by HI descending (healthiest first), abnormal by HI ascending (most degraded last)
norm_idx = np.argsort(HI_all[file_labels == 0])[::-1][:n_normal_use]
abn_idx  = np.argsort(HI_all[file_labels == 1])[:n_abnormal_use]

hi_norm_sorted = HI_all[file_labels == 0][norm_idx]
hi_abn_sorted  = HI_all[file_labels == 1][abn_idx]

c1, c2, c3 = st.columns(3)
normal_pct  = c1.slider("Normal operation phase (% of timeline)", 30, 80, 60, step=5)
smooth_win  = c2.slider("Smoothing window (steps)", 1, 20, 5)
hi_fail_thr = c3.slider("Failure threshold (HI_fail)", 0.05, 0.50, 0.20, step=0.05)

# Construct timeline
n_total = n_normal_use + n_abnormal_use
# clamp so we never request more normal entries than hi_norm_sorted contains
n_normal_phase = min(int(n_total * normal_pct / 100), len(hi_norm_sorted))
n_degrad_phase = n_total - n_normal_phase

hi_timeline = np.concatenate([
    hi_norm_sorted[:n_normal_phase],
    np.interp(
        np.linspace(0, 1, n_degrad_phase),
        [0, 0.4, 1.0],
        [hi_norm_sorted[min(n_normal_phase, len(hi_norm_sorted)-1)],
         np.median(hi_abn_sorted),
         hi_abn_sorted[-1]]
    ) + 0.02 * np.random.RandomState(7).randn(n_degrad_phase)
])
hi_timeline = np.clip(hi_timeline, 0, 1)

# Phase labels
phase_labels = np.array(
    [0] * n_normal_phase + [1] * n_degrad_phase
)

# Smooth
if smooth_win > 1:
    hi_smooth = uniform_filter1d(hi_timeline, size=smooth_win)
else:
    hi_smooth = hi_timeline.copy()

t_steps = np.arange(len(hi_smooth))

# Failure point
fail_idx = np.where(hi_smooth <= hi_fail_thr)[0]
t_fail   = fail_idx[0] if len(fail_idx) > 0 else len(hi_smooth)

fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)

# ─ HI plot ─
normal_mask = (phase_labels == 0)
degrad_mask = (phase_labels == 1)

axes[0].fill_between(t_steps, 0, 1, where=normal_mask,
                     alpha=0.08, color="#10B981", label="Normal phase")
axes[0].fill_between(t_steps, 0, 1, where=degrad_mask,
                     alpha=0.08, color="#EF4444", label="Degradation phase")
axes[0].scatter(t_steps, hi_timeline, s=12, alpha=0.4,
                c=["#1D4ED8" if p==0 else "#EF4444" for p in phase_labels], zorder=3)
axes[0].plot(t_steps, hi_smooth, color="#1a1a2e", linewidth=2.5, label="Health Index (smoothed)", zorder=4)
axes[0].axhline(hi_fail_thr, color="#DC2626", linestyle="--", linewidth=1.8,
                label=f"Failure threshold = {hi_fail_thr}")
axes[0].axvline(n_normal_phase, color="#F97316", linestyle=":", linewidth=1.5,
                label="Degradation onset")
if t_fail < len(hi_smooth):
    axes[0].axvline(t_fail, color="#DC2626", linestyle="-.", linewidth=1.5,
                    label=f"Predicted failure (step {t_fail})")
axes[0].set_ylabel("Health Index (HI)", fontsize=11)
axes[0].set_title("Machine Degradation Trajectory — Health Index Over Time", fontweight="bold")
axes[0].legend(loc="lower left", fontsize=8)
axes[0].set_ylim(0, 1.05)
axes[0].set_facecolor("#F9FAFB")

# ─ Anomaly score (RE) overlay ─
axes[1].scatter(t_steps, 1 - hi_timeline, s=12, alpha=0.3,
                c=["#1D4ED8" if p==0 else "#EF4444" for p in phase_labels], zorder=3)
axes[1].plot(t_steps, 1 - hi_smooth, color="#7C3AED", linewidth=2.5, label="Normalised Anomaly Score")
axes[1].axhline(1 - hi_fail_thr, color="#DC2626", linestyle="--", linewidth=1.5,
                label="Alarm level")
axes[1].set_xlabel("File (time step)", fontsize=11)
axes[1].set_ylabel("Normalised Anomaly Score", fontsize=11)
axes[1].set_title("Anomaly Score Over Time (= 1 − HI)", fontweight="bold")
axes[1].legend(fontsize=8)
axes[1].set_facecolor("#F9FAFB")

fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Timeline length",      len(hi_smooth))
c2.metric("Degradation onset",    f"Step {n_normal_phase}")
c3.metric("Predicted failure",    f"Step {t_fail}" if t_fail < len(hi_smooth) else "Beyond data")
c4.metric("Steps until failure",  max(0, t_fail - n_normal_phase))

st.markdown("---")

# ── STEP 5 — Fit Degradation Models ──────────────────────────────────────────
step(5, "Fit Degradation Models & Estimate RUL")

st.html("""<div class="explain-box">
<b>How do we predict failure time from the degradation curve?</b><br>
We fit a mathematical model to the <em>observed HI values in the degradation zone</em>
(after degradation onset). Two common models:<br><br>
<b>Linear model:</b> <code>HI(t) = a·t + b</code><br>
&nbsp;Assumes constant rate of wear. Good for steady-state degradation.<br><br>
<b>Exponential model:</b> <code>HI(t) = a·exp(−b·t) + c</code><br>
&nbsp;Assumes accelerating degradation — common in bearing faults where wear accelerates
as damage propagates (pitting → spalling → full failure).<br><br>
<b>RUL estimation:</b><br>
1. Fit the model to the observed HI in the degradation window.<br>
2. Extrapolate forward until the model predicts HI = HI_fail.<br>
3. RUL(t_now) = extrapolated failure time − current time t_now.<br><br>
<b>Prognostic horizon:</b> we only use the most recent <em>W steps</em> to fit the model
(a sliding window) — older data may reflect a different stage of degradation.
</div>""")

degrad_hi = hi_smooth[n_normal_phase:]
degrad_t  = np.arange(len(degrad_hi))

prog_horizon = st.slider(
    "Prognostic horizon — steps used to fit model (looking back from current)",
    5, max(10, len(degrad_hi)), min(30, len(degrad_hi)), step=5
)

t_fit = degrad_t[-prog_horizon:]
hi_fit = degrad_hi[-prog_horizon:]

# Linear fit
lin_coef = np.polyfit(t_fit, hi_fit, 1)
a_lin, b_lin = lin_coef
t_extrap = np.linspace(degrad_t[0], degrad_t[-1] + len(degrad_hi), 300)
hi_lin   = a_lin * t_extrap + b_lin

t_fail_lin = None
if a_lin < 0:
    t_fail_lin = (hi_fail_thr - b_lin) / a_lin
    rul_lin = max(0, t_fail_lin - degrad_t[-1])
else:
    rul_lin = None

# Exponential fit
hi_exp_pred, rul_exp, t_fail_exp = None, None, None
try:
    if len(t_fit) >= 4 and hi_fit.std() > 0.005:
        p0 = [max(hi_fit) - min(hi_fit), 0.05, min(hi_fit)]
        bounds = ([0, 0, 0], [2, 5, 1])
        popt, _ = curve_fit(exponential_model, t_fit, hi_fit, p0=p0,
                            bounds=bounds, maxfev=5000)
        hi_exp_pred = exponential_model(t_extrap, *popt)
        # find failure time
        fail_candidates = np.where(hi_exp_pred <= hi_fail_thr)[0]
        if len(fail_candidates):
            t_fail_exp = t_extrap[fail_candidates[0]]
            rul_exp = max(0, t_fail_exp - degrad_t[-1])
except Exception:
    pass

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Degradation + fits
axes[0].plot(degrad_t, degrad_hi, "o", ms=4, alpha=0.4, color="#6B7280", label="Observed HI")
axes[0].plot(degrad_t[-prog_horizon:], hi_fit, "o", ms=5, color="#1D4ED8",
             label=f"Fit window (last {prog_horizon})", zorder=4)

mask_lin = t_extrap >= degrad_t[0]
axes[0].plot(t_extrap[mask_lin], hi_lin[mask_lin], "--", color="#10B981", linewidth=2,
             label=f"Linear fit  (slope={a_lin:.4f})")
if hi_exp_pred is not None:
    axes[0].plot(t_extrap[mask_lin], hi_exp_pred[mask_lin], "--", color="#F97316",
                 linewidth=2, label="Exponential fit")
axes[0].axhline(hi_fail_thr, color="#DC2626", linestyle=":", linewidth=1.5,
                label=f"HI_fail = {hi_fail_thr}")
axes[0].axvline(degrad_t[-1], color="#7C3AED", linestyle="-.", linewidth=1, alpha=0.7,
                label="Current time")
if t_fail_lin and t_fail_lin > 0:
    axes[0].axvline(t_fail_lin, color="#10B981", linestyle="--", linewidth=1, alpha=0.6)
if t_fail_exp:
    axes[0].axvline(t_fail_exp, color="#F97316", linestyle="--", linewidth=1, alpha=0.6)
axes[0].set_xlabel("Steps since degradation onset")
axes[0].set_ylabel("Health Index")
axes[0].set_title("Degradation Model Fitting", fontweight="bold")
axes[0].legend(fontsize=7.5)
axes[0].set_ylim(max(0, min(degrad_hi) - 0.1), 1.05)
axes[0].set_facecolor("#F9FAFB")

# RUL curve
rul_curve = []
window = max(5, prog_horizon // 2)
for i in range(window, len(degrad_hi)):
    t_w  = degrad_t[i-window:i]
    hi_w = degrad_hi[i-window:i]
    coef = np.polyfit(t_w, hi_w, 1)
    a_w, b_w = coef
    if a_w < 0:
        t_f = (hi_fail_thr - b_w) / a_w
        rul_curve.append(max(0, t_f - degrad_t[i]))
    else:
        rul_curve.append(np.nan)

rul_t = degrad_t[window:]
rul_arr = np.array(rul_curve)

axes[1].fill_between(rul_t, rul_arr, alpha=0.15, color="#7C3AED",
                     where=~np.isnan(rul_arr))
axes[1].plot(rul_t, rul_arr, color="#7C3AED", linewidth=2.5, label="Estimated RUL (linear model)")
maintenance_lead = 5
axes[1].axhline(maintenance_lead, color="#F97316", linestyle="--", linewidth=1.5,
                label=f"Maintenance lead time = {maintenance_lead} steps")
axes[1].set_xlabel("Steps since degradation onset")
axes[1].set_ylabel("RUL (steps remaining)")
axes[1].set_title("Remaining Useful Life Curve", fontweight="bold")
axes[1].legend(fontsize=8)
axes[1].set_facecolor("#F9FAFB")

fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

# Summary metrics
c1, c2, c3, c4 = st.columns(4)
valid_rul = rul_arr[~np.isnan(rul_arr)]
c1.metric("Current RUL (linear)",
          f"{rul_lin:.1f} steps" if rul_lin is not None else "No decay detected")
c2.metric("Current RUL (exponential)",
          f"{rul_exp:.1f} steps" if rul_exp is not None else "Fit failed / no decay")
c3.metric("HI at last step",
          f"{degrad_hi[-1]:.3f}")
c4.metric("Alarm triggered?",
          "🔴 YES" if degrad_hi[-1] <= hi_fail_thr else "🟢 No")

st.markdown("---")

# ── STEP 6 — Prognostic Accuracy ─────────────────────────────────────────────
step(6, "Prognostic Accuracy — How Good Is Our RUL?")

st.html("""<div class="explain-box">
<b>How do we evaluate RUL prediction accuracy?</b><br>
Unlike classification (binary right/wrong), RUL is a continuous quantity.
Common prognostic performance metrics (from PHM Society / NASA prognostics benchmarks):<br><br>
<b>RMSE</b>: Root Mean Squared Error between predicted and true RUL.
Penalises large errors.<br>
<b>s-score</b>: asymmetric score that penalises <em>late predictions</em> (predicting too much life remaining)
more than early predictions — because missing a fault is worse than a false alarm.<br>
&nbsp;&nbsp;<code>s = exp(−d/13) − 1  if d &lt; 0  (early prediction)</code><br>
&nbsp;&nbsp;<code>s = exp( d/10) − 1  if d ≥ 0  (late prediction — heavier penalty)</code><br>
&nbsp;&nbsp;where d = predicted RUL − true RUL.<br><br>
<b>PHm (Prognostic Horizon metric)</b>: fraction of time steps at which |RUL error| &lt; α% of true RUL.
Captures consistency, not just accuracy at a single point.
</div>""")

if t_fail < len(hi_smooth):
    true_rul = np.maximum(0, t_fail - (n_normal_phase + rul_t))
    rul_errors = rul_arr - true_rul

    alpha_pct = st.slider("PHm α threshold (%)", 5, 30, 10, step=5)

    valid = ~np.isnan(rul_arr) & (true_rul > 0)
    if valid.sum() > 3:
        rmse = float(np.sqrt(np.mean(rul_errors[valid]**2)))
        d = rul_errors[valid]
        s_score = np.where(d < 0,
                           np.exp(-d/13) - 1,
                           np.exp( d/10) - 1).mean()
        phm = float((np.abs(rul_errors[valid]) < alpha_pct/100 * true_rul[valid]).mean())

        c1, c2, c3 = st.columns(3)
        c1.metric("RMSE",                f"{rmse:.2f} steps")
        c2.metric("s-score (lower better)", f"{s_score:.3f}")
        c3.metric(f"PHm (α={alpha_pct}%)", f"{phm*100:.1f}%")

        fig, ax = plt.subplots(figsize=(11, 3.5))
        ax.bar(rul_t[valid], rul_errors[valid],
               color=["#DC2626" if e > 0 else "#1D4ED8" for e in rul_errors[valid]],
               alpha=0.75, width=0.8)
        ax.axhline(0, color="black", linewidth=1)
        ax.fill_between(rul_t[valid],
                        -alpha_pct/100 * true_rul[valid],
                         alpha_pct/100 * true_rul[valid],
                         alpha=0.15, color="#10B981", label=f"±{alpha_pct}% tolerance band")
        ax.set_xlabel("Steps since degradation onset")
        ax.set_ylabel("RUL Error (predicted − true)")
        ax.set_title("RUL Prediction Error  |  Red = late (dangerous), Blue = early (conservative)",
                     fontweight="bold")
        ax.legend()
        ax.set_facecolor("#F9FAFB")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.info("Not enough valid RUL estimates to compute metrics.")
else:
    st.info("Failure threshold not reached in the simulated timeline — "
            "lower the failure threshold or increase the abnormal phase proportion.")

st.markdown("---")

# ── STEP 7 — In Production ────────────────────────────────────────────────────
step(7, "Deploying RUL in a Real Predictive Maintenance System")

st.html("""<div class="rul-box">
<b>Production architecture (microphone → RUL dashboard):</b><br><br>
<b>1. Data acquisition</b>: industrial microphone or accelerometer records audio/vibration every N minutes.
   Data is streamed or batch-uploaded to a processing server.<br><br>
<b>2. Feature extraction</b>: the preprocessing pipeline (Pages 1–2) runs automatically on each new recording.
   Output: a vector of Mel-spectrogram patches.<br><br>
<b>3. Anomaly scoring</b>: the trained PCA autoencoder (Page 3) computes reconstruction error for each patch.
   Per-recording anomaly score = mean patch RE.<br><br>
<b>4. Health Index update</b>: the anomaly score is normalised using the stored RE_baseline and RE_max
   to produce HI(t_now).<br><br>
<b>5. RUL estimation</b>: the sliding-window linear/exponential model is re-fitted on the last W observations
   and extrapolated to HI_fail. RUL is updated and logged.<br><br>
<b>6. Alarm &amp; dashboard</b>: if RUL falls below the maintenance lead time (e.g., 48 hours),
   a maintenance work order is automatically raised in the CMMS (Computerised Maintenance Management System).<br><br>
<b>Business value</b>: instead of scheduling maintenance every 1 000 hours regardless of condition,
   the system schedules it exactly when needed — typically reducing unplanned downtime by 30–50%
   and maintenance costs by 10–25% (McKinsey PdM report, 2023).
</div>""")

st.html("""<div class="explain-box">
<b>Limitations and extensions for production:</b><br>
&bull; <b>Model drift</b>: if a new machine variant is installed, re-train the baseline model.<br>
&bull; <b>Multiple failure modes</b>: different faults produce different anomaly patterns —
  consider training separate models or using a multi-class approach.<br>
&bull; <b>Uncertainty quantification</b>: RUL estimates should come with confidence intervals
  (e.g., from ensemble models or Bayesian approaches) — a point estimate alone is insufficient for safety-critical decisions.<br>
&bull; <b>Data scarcity</b>: more sophisticated RUL models (LSTM, Transformer, Wiener process)
  require longer run-to-failure histories. The PCA approach here is ideal when failure data is scarce.<br>
&bull; <b>Multi-sensor fusion</b>: combine audio RE with temperature, current, and vibration
  for a more robust Health Index.
</div>""")

st.success("🎓 End of Pipeline — you have now completed all four stages: "
           "Single-file Preprocess → Bulk Preprocess → AI Training → RUL Analysis.")
