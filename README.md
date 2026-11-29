# 🧠 Motor Imagery Decoding for Stroke Rehabilitation

**g.tec Spring School 2026 · BCI Global Hackathon**

Decoding left- vs. right-hand motor imagery from the EEG of stroke patients undergoing BCI-driven rehabilitation, and testing whether Riemannian-geometry classifiers can beat the standard clinical pipeline.

![Motor Imagery EEG Decoding Overview](assets/overview.png)

## 📌 Highlights

- 🏆 **Best method:** Filter-bank Tangent Space + LDA (**FB-TS-LDA**), achieving **93.7%** mean test accuracy across 6 sessions—outperforming the reference **CSP+LDA** clinical pipeline (**81.6%**) and the reference **PCA+TVLDA** pipeline (**92.2%**).
- 📈 **Largest gain on the hardest session:** **P2 PRE** rises from **68.4%** (CSP+LDA) and **72.4%** (PCA+TVLDA) to **82.5%**.
- 🧪 **Eight pipelines benchmarked under one protocol:** CSP+LDA, PCA+LDA, TVLDA, PCA+TVLDA, MDRM, FgMDRM, TS-LDA, and FB-TS-LDA.

## 🩺 The Problem

The dataset comes from stroke patients enrolled in a BCI rehabilitation program. In each trial, the BCI asks the patient to imagine moving the left or right hand. When decoded accurately, the patient receives functional electrical stimulation (FES) and visual feedback, closing the sensorimotor loop.

Each patient completes 25 sessions. This dataset provides the first (**PRE**) and last (**POST**) sessions, each split into two runs:

| Run | Purpose | Feedback Condition |
| :--- | :--- | :--- |
| 🎯 **Training** | Calibrate the classifier for that patient and session | Always given |
| 📊 **Test** | Evaluate held-out generalization | Given only when classification is correct |

The evaluation protocol trains strictly on the training run and reports accuracy on the unseen test run separately for each of the **6 patient × session pairs**.

### 📂 Data

- 👤 **Patients:** 3 (`P1`, `P2`, `P3`), across `PRE` and `POST` sessions
- 📁 **Files:** 12 `.mat` files (`P{1,2,3}_{pre,post}_{training,test}.mat`)
- ⚡ **Channels:** 16 EEG channels (`data/montage.png`)
- 🔢 **Variables:**
  - `fs`: sampling rate (Hz)
  - `y`: EEG signal (`samples × channels`)
  - `trig`: trigger channel (`+1` = left hand, `-1` = right hand)
- 🔁 **Trials:** ~80 per run (balanced left and right hand)
- ⏱️ **Cue:** Motor-imagery instruction begins **2 s** after the trigger

![16-Channel EEG Montage](data/montage.png)

## ⚙️ Method

### 🛠️ Shared Preprocessing (MNE-Python)

1. Load each `.mat` file, scale signal amplitudes to volts, and construct an MNE `Raw` object using the 16-channel montage.
2. Extract left- and right-hand events from the trigger channel.
3. Band-pass filter between **8–30 Hz** (mu + beta rhythms).
4. Epoch **2–8 s** post-trigger (motor-imagery window) with a **2.0–2.5 s** baseline.
5. Run **5-fold stratified cross-validation** on the training run (`seed=42`), then refit on the full training run and evaluate on the unseen test run.

### 🧩 Pipelines

| Notebook | Pipeline | Approach |
| :--- | :--- | :--- |
| `StrokeRehab.ipynb` | **CSP + LDA** | Common Spatial Patterns (4 components, reg `0.5`, log-variance) + LDA (standard clinical baseline) |
| `PCA.ipynb` | **PCA + LDA**, **TVLDA**, **PCA + TVLDA** | Temporal-variance (log-variance) features with LDA, following Gruenwald et al. (2019) |
| `MDRM.ipynb` | **MDRM** | Ledoit-Wolf shrinkage covariance → Minimum Distance to Riemannian Mean |
| `FGMDRM.ipynb` | **FgMDRM** | MDRM after geodesic filtering in the tangent space |
| `TSLDA.ipynb` | **TS-LDA** | Covariance → Riemannian tangent-space projection → LDA |
| `TSLDA-Filterbanked.ipynb` | **FB-TS-LDA** ⭐ | TS-LDA across 5 sub-bands (`8–12`, `12–16`, `16–20`, `20–24`, `24–30` Hz), concatenated and z-scored per band → LDA |

> 💡 **Why Riemannian geometry + filter banks?** Spatial covariance matrices of EEG trials capture power and synchronization across the sensorimotor cortex. Because symmetric positive-definite (SPD) matrices lie on a curved Riemannian manifold rather than Euclidean space, computing geodesic distances or projecting into the tangent space preserves manifold geometry while allowing linear classifiers (such as LDA) to operate cleanly. Splitting `8–30 Hz` into mu and beta sub-bands lets the model leverage patient-specific frequency reactivity.

## 📊 Results

### 🎯 Unseen Test-Run Accuracy (%)

Trained solely on the training run of the corresponding session:

| Method | P1 PRE | P1 POST | P2 PRE | P2 POST | P3 PRE | P3 POST | Mean |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Reference: CSP+LDA¹ | 77.1 | 93.9 | 68.4 | 96.1 | 74.4 | 79.7 | 81.6 |
| Reference: PCA+TVLDA² | 92.9 | 97.0 | 72.4 | 97.4 | 93.6 | 100.0 | 92.2 |
| PCA + LDA | 51.3 | 51.3 | 48.8 | 47.5 | 57.5 | 48.8 | 50.8 |
| MDRM | 73.8 | 73.8 | 58.8 | 81.3 | 84.8 | 95.0 | 77.9 |
| CSP + LDA (ours) | 78.8 | 90.0 | 70.0 | 91.3 | 85.0 | 91.3 | 84.4 |
| PCA + TVLDA (ours) | 91.3 | 90.0 | 62.5 | 86.3 | 87.5 | 92.5 | 85.0 |
| TVLDA | 91.3 | 88.8 | 71.3 | 88.8 | 86.3 | 90.0 | 86.0 |
| FgMDRM | 90.0 | 91.3 | 73.8 | 91.3 | 93.7 | 95.0 | 89.2 |
| TS-LDA | 90.0 | 91.3 | 73.8 | 91.3 | 93.7 | 95.0 | 89.2 |
| **FB-TS-LDA ⭐** | **95.0** | **96.3** | **82.5** | **97.5** | **93.7** | **97.5** | **93.7** |

¹ Standard motor-imagery pipeline (Sebastián-Romagosa et al.), from the hackathon brief.  
² Pipeline adapted from Gruenwald et al. (2019), from the hackathon brief.

**5-fold CV accuracy of FB-TS-LDA on training runs (PRE / POST):**
- **P1:** 96.3% / 100.0%
- **P2:** 87.5% / 96.3%
- **P3:** 98.7% / 92.5%

## 🔍 What We Learned

- 🌐 **Tangent-space features + filter banking:** Riemannian tangent-space representations match or beat CSP+LDA across every session, and adding sub-band decomposition provides the largest single jump (**+4.6** percentage points mean gain over plain TS-LDA).
- 🛡️ **Early-rehab robustness:** `P2 PRE` is the hardest session across all models, yet FB-TS-LDA improves it by **+10.1** points over the reference PCA+TVLDA baseline—valuable when motor-imagery signals are still weak early in therapy.
- 📉 **PRE vs. POST progression:** `POST` sessions decode more accurately than `PRE` sessions across all patients with FB-TS-LDA, aligning with stronger, more consistent motor-imagery patterns after rehabilitation.
- ⚠️ **Raw amplitude vs. covariance/power:** PCA on raw epochs stays near chance (~50.8% mean), confirming that class separability lives in oscillatory power and spatial covariance rather than raw voltages.
- 🧪 **Test set vs. training CV:** High or 100% training scores can mask overfitting or shift between training and feedback-contingent test runs (for example, `P3 POST` shows 92.5% training CV vs. 97.5% test accuracy), making held-out test-run evaluation essential.

## 🗂️ Repository Structure

```text
Hackathon/
├── assets/
│   └── overview.png                              # Banner diagram of pipeline & results
├── data/
│   ├── P{1,2,3}_{pre,post}_{training,test}.mat   # EEG recordings (12 files)
│   ├── DatasetInformation.pdf                    # Task and protocol description
│   ├── overview.pdf                              # File list and reference accuracies
│   ├── StrokeRehab.pdf                           # Background on BCI stroke rehabilitation
│   ├── Gruenwald et al. - 2019 - ....pdf         # TVLDA reference paper
│   └── montage.png                               # 16-channel electrode layout
├── notebooks/
│   ├── StrokeRehab.ipynb          # Data exploration, visualisation, CSP + LDA
│   ├── PCA.ipynb                  # PCA + LDA, TVLDA, PCA + TVLDA
│   ├── MDRM.ipynb                 # Minimum Distance to Riemannian Mean
│   ├── reiman MDM.ipynb           # Earlier MDM experiments
│   ├── FGMDRM.ipynb               # Geodesic-filtered MDRM
│   ├── TSLDA.ipynb                # Tangent Space + LDA
│   ├── TSLDA-Filterbanked.ipynb   # ⭐ Filter-bank Tangent Space + LDA (best)
│   └── test.ipynb                 # Preprocessing experiments (CAR, z-scoring, CSP variants)
└── requirements.txt
