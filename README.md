<div align="center">

# Voice Intercom

**Speaker recognition with a CNN trained from scratch on log-mel spectrograms**

*Speak into the mic, and the door opens only for team members.*

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.15-EE4C2C?logo=pytorch&logoColor=white)
![librosa](https://img.shields.io/badge/librosa-1.0-4B8BBE)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.128-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-TypeScript-61DAFB?logo=react&logoColor=black)
![Vite](https://img.shields.io/badge/Vite-646CFF?logo=vite&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-notebooks-F37626?logo=jupyter&logoColor=white)

[Report (PDF)](report/main.pdf) · [Demo](#demo-bunker-7) · [Results](#results) · [Quick start](#quick-start)

<img src="docs/images/demo_bunker.jpg" alt="Bunker 7 demo: the start screen" width="720">

</div>

## About

Access to our floor is restricted by a door with a voice intercom. A person speaks into the microphone,
and the system decides whether to open the door.

It is a **binary classification task on the speaker's voice**: the audio is turned into
**log-mel spectrograms**, and a **convolutional neural network trained from scratch** decides who gets in.
The class depends only on **who** is speaking, not on **what** is said.

| Class | Meaning | Who |
|:---:|---|---|
| **1** | allowed | Victor, Ulyana, Inigo, Mohammed, Damian, Obama |
| **0** | not allowed | everyone else |

Introduction to Machine Learning, academic year 2026/2027.

## Highlights

| | |
|---|---|
| **Dataset** | 965 recordings, 282 min of speech: 121 allowed / 844 not-allowed recordings |
| **Model** | 4-block CNN (16–32–64–128 channels, dropout 0.1, **0.8 M parameters**), trained from scratch |
| **Test set** | **EER 0.074 · macro F1 0.879** · FAR 0.094 · FRR 0.047 |
| **Demo, whole recordings** | no allowed person denied, **3 of 89** stranger recordings admitted (FAR 0.034) |
| **Uncertainty** | 30× MC dropout: unsure cases get *"please repeat"* instead of a wrong decision |
| **Robustness** | most robust model to white noise: EER 0.106 at 10 dB SNR (ResNet18: 0.30–0.38) |

## Demo: Bunker 7

A cartoon bunker in the browser. Tap the mic and speak for 5 seconds:
**ADMIT** plays the *Earth saved* cutscene, **DENY** plays *Earth doomed*,
and **REPEAT** / **NO SPEECH** keep the door shut and show a hint.

<table>
  <tr>
    <td width="50%"><img src="docs/images/demo_listening.jpg" alt="Listening: the mic records 5 s"></td>
    <td width="50%"><img src="docs/images/demo_scanning.jpg" alt="Verifying the voiceprint"></td>
  </tr>
  <tr>
    <td align="center"><sub>1. Listening: 5 s of speech are recorded</sub></td>
    <td align="center"><sub>2. The model scores the recording</sub></td>
  </tr>
  <tr>
    <td width="50%"><img src="docs/images/demo_admit.jpg" alt="ADMIT: Earth saved"></td>
    <td width="50%"><img src="docs/images/demo_deny.jpg" alt="DENY: Earth doomed"></td>
  </tr>
  <tr>
    <td align="center"><sub>3a. Team member (test recording): ADMIT, p(allowed) 0.99</sub></td>
    <td align="center"><sub>3b. Stranger (test recording): DENY, p(allowed) 0.00</sub></td>
  </tr>
</table>

<sub>Real screenshots of the running demo with test-set recordings as microphone input.</sub>

```bash
# terminal 1: API
source .venv/bin/activate
uvicorn demo_api.main:app --reload --port 8000

# terminal 2: UI
cd frontend && npm install && npm run dev
```

Open http://127.0.0.1:5173, allow the microphone, **tap the mic** and speak for 5 s.
Health check: `curl -s http://127.0.0.1:8000/health`. Details: [`demo_api/README.md`](demo_api/README.md);
override the checkpoint with `BUNKER_CHECKPOINT`.

No browser? The same decision logic (`src.demo.Intercom`) runs in a notebook and in the terminal:

```bash
jupyter notebook notebooks/06_demo.ipynb      # run the "Listen" cell and speak for 5 s
python -m src.demo --listen 5                 # the same from the terminal
python -m src.demo path/to/recording.m4a      # decide for an audio file
```

On macOS, allow microphone access for the terminal, Jupyter or the browser.

## How it works

```mermaid
flowchart LR
    A["Audio<br/>any format"] --> B["WAV, mono<br/>16 kHz"]
    B --> C["Silence removed<br/>3 s clips"]
    C --> D["Log-mel spectrogram<br/>64 × 188"]
    D --> E["CNN<br/>4 conv blocks"]
    E --> F["30× MC dropout<br/>mean p(allowed)"]
    F --> G{"vs. validation<br/>EER threshold"}
    G -->|above| H["ADMIT"]
    G -->|below| I["DENY"]
    G -->|near| J["please repeat"]
```

Every 3 s clip of a recording is scored, and the mean probability is compared with the threshold chosen at the
**equal error rate (EER)** point of the validation set. Less than about 1 s of voice gives **NO SPEECH**.

<details>
<summary><b>Pipeline in detail</b></summary>

| Step | What happens |
|---|---|
| Conversion | any format → 16-bit PCM WAV |
| Clips | mono, resample to **16 kHz**, remove silence (> 30 dB below the peak), peak normalization, cut into **3 s** clips (remainders < 1.5 s are dropped, longer ones padded) |
| Spectrograms | log-mel, **64 mel bands**, window 1024 (64 ms), hop 256 (16 ms) → array **64 × 188** |
| Split | **class 0 by speaker** (strangers in val/test are never seen in training), **class 1 by recording** within each allowed speaker (every allowed person in all parts, different sessions); ≈ 70 / 15 / 15 of the recordings, seed 42, built on `metadata.csv` so it is the same for all preprocessing variants (`src/model/split.py`) |
| Model | config-driven CNN (P3, `configs/architecture`, see `docs/P3_RESULTS.md`); final: `depth_4_dropout_01` (4 conv blocks 16–32–64–128, dropout 0.1, 0.8 M parameters), saved as `models/best.pt`. Baseline of Milestone 1: CNN from the PyTorch CIFAR10 tutorial |
| Training | Adam (lr 0.001), batch 16, 30 epochs, class-weighted cross-entropy, augmentation of the training set with white noise (10–30 dB SNR) and time shift; the epoch with the best validation macro F1 is saved |
| Decision | accept if p(allowed) ≥ threshold; threshold = EER point of the validation set (`src/model/evaluate.py`) |

</details>

## Data

<p align="center"><img src="docs/images/p1_dataset.png" alt="Recording minutes per class and per allowed speaker" width="90%"></p>

- **Split:** strangers are split **by speaker** (people in val/test are never heard in training); allowed people
  are split **by recording**, so every allowed person appears in all parts with different sessions.
- **Imbalance** of about 1 : 5 (49 vs. 233 min) is handled with a class-weighted loss.
- File names follow `{class}_{speaker}_{n}`, e.g. `1_Victor_2.wav` (see [docs/data_format_spec.md](docs/data_format_spec.md)).

## Results

Final split, 30 epochs, metrics on the **test set at the validation EER threshold**.
Details, plots and findings: [`notebooks/05_training_evaluation.ipynb`](notebooks/05_training_evaluation.ipynb).

| Run | val EER | test EER | test macro F1 | test FAR | test FRR |
|---|---|---|---|---|---|
| **`aug_noise_shift`** – `depth_4` + dropout 0.1, noise + shift augmentation (**final model, `models/best.pt`**) | 0.045 | **0.074** | **0.879** | 0.094 | 0.047 |
| `aug_shift_specaug` – same, shift + SpecAugment | 0.040 | 0.100 | 0.857 | 0.104 | 0.087 |
| `mcd_dropout_01` – same network, no augmentation | 0.066 | 0.081 | 0.830 | 0.149 | 0.040 |
| `adam_cosine` – `depth_4`, Adam + cosine schedule (best of #4) | 0.067 | 0.120 | 0.805 | 0.168 | 0.067 |
| `adam` / `adamw_wd1e-2` – `depth_4`, Adam / AdamW wd 1e-2 | 0.081 / 0.092 | 0.112 / 0.126 | 0.785 / 0.786 | | |
| `sgd_lr1e-3` – SGD, momentum 0.9 | 0.089 | 0.123 | 0.726 | 0.272 | 0.053 |
| `sgd_lr1e-2` – SGD, lr 1e-2 | 0.506 | 0.500 | 0.162 | (diverged) | |
| `resnet18_finetune` – ImageNet-pretrained, all layers (reference, not trained from scratch) | 0.010 | 0.035 | 0.914 | 0.072 | 0.007 |
| `resnet18_scratch` – same network, random init | 0.030 | 0.087 | 0.871 | 0.097 | 0.060 |
| `resnet18_frozen` – pretrained, last layer only | 0.133 | 0.126 | 0.756 | 0.227 | 0.067 |

- **Final split is harder than the earlier one** (plain CNN: test EER ≈ 0.04 → 0.12): the new not-allowed
  speakers are recorded like the allowed ones, so the network can no longer use the recording channel.
- **#4:** Adam variants are within noise; weight decay gives no gain; SGD is worse and with lr 1e-2 the network
  collapsed to a constant output (roadblock, dead ReLUs, see notebook 05).
- **#8 MC dropout:** entropy separates wrong from correct test decisions (AUROC 0.92); asking the 15 % most
  uncertain clips to repeat lowers the test error from 13.8 % to 5.9 %.
- **#10:** pretraining clearly helps on the final split (fine-tuned 0.035 vs. same ResNet18 from scratch 0.087),
  but the task requires a network trained from scratch, so it is a reference only.
- **Final model** (chosen on validation): noise + shift augmentation; errors are on the people with the least
  training audio (test FRR Victor 0.17, Ulyana 0.10, others ≤ 0.07) and on strangers recorded like the allowed
  people (FAR 0.16 vs. 0.03 for the public dataset).
- **Noise and reverberation:** the final model is the most robust to white noise (EER 0.106 at 10 dB vs.
  0.21 for the CNN without augmentation and 0.30–0.38 for ResNet18); reverberation (RT60 ≥ 0.6 s) raises FAR to
  ≈ 0.3 for every model.

### Robustness to noise and reverberation

<p align="center"><img src="docs/images/p4_robustness.png" alt="EER under white noise and FAR under reverberation" width="95%"></p>

### Preprocessing experiments

Experiments #1 (augmentation, silence) and #2 (clip length, normalization) re-run on the final split with
the `depth_4` CNN; dotted lines mark the baseline. Numbers: [`results/p2_experiments_depth4.csv`](results/p2_experiments_depth4.csv).

<p align="center"><img src="docs/images/p2_fig_far_frr.png" alt="FAR and FRR for augmentation, silence, clip length and normalization" width="95%"></p>

<details>
<summary><b>Milestone 2 table (previous split)</b></summary>

938 recordings (117 allowed, 821 not allowed; 6 allowed and 109 not-allowed speakers),
split 658 / 140 / 140 recordings (train / val / test), simple CNN, 30 epochs, seed 42.
Each row changes one option of the baseline (3 s clips, silence removed, per-clip normalization, no augmentation).
Full results with the train part: `results/p2_experiments.csv`.
This table is the Milestone 2 snapshot (previous split). The experiments were re-run on the final split with
`depth_4`: see section 3 of the report and `results/p2_experiments_depth4.csv`.

| Run | Change | val macro F1 | test macro F1 | test FAR | test FRR |
|---|---|---|---|---|---|
| `baseline` | – | 0.784 | 0.807 | 0.116 | 0.207 |
| `aug_noise` | augmentation: noise | 0.791 | 0.776 | 0.106 | 0.319 |
| `aug_shift` | augmentation: time shift | **0.845** | **0.896** | 0.061 | 0.103 |
| `aug_specaug` | augmentation: SpecAugment | 0.800 | 0.768 | 0.099 | 0.353 |
| `aug_mixup` | augmentation: mixup | 0.777 | 0.819 | 0.106 | 0.198 |
| `aug_all` | all four augmentations | 0.832 | 0.813 | 0.106 | 0.216 |
| `silence_kept` | silence not removed | 0.789 | 0.825 | 0.092 | 0.222 |
| `len_1s` | 1 s clips | 0.818 | 0.835 | 0.045 | 0.319 |
| `len_2s` | 2 s clips | 0.785 | 0.813 | 0.109 | 0.212 |
| `len_5s` | 5 s clips | 0.785 | 0.727 | 0.161 | 0.329 |
| `norm_global` | global normalization | 0.780 | 0.778 | 0.125 | 0.267 |
| `norm_global_band` | per-mel-band normalization | 0.761 | 0.812 | 0.051 | 0.362 |
| `norm_none` | no normalization | 0.458 | 0.445 | 0.000 | 1.000 |

- Time shift is the best single option: highest validation F1 and FAR / FRR close to each other.
- Without input normalization the network does not learn and predicts only class 0 (FRR = 1.0).
- FRR is usually higher than FAR: class 1 is ~7 times smaller than class 0.
- Every run reaches train F1 ≈ 1.0, so the model still overfits.

Milestone 1 results (77 recordings, old labels) are kept in `notebooks/02_training.ipynb`.

</details>

<details>
<summary><b>Architecture ablations (P3)</b></summary>

Layers, BatchNorm placement, skip connections, dropout, activation × init: see [`docs/P3_RESULTS.md`](docs/P3_RESULTS.md)
and [`results/p3_architectures.csv`](results/p3_architectures.csv).

</details>

<details>
<summary><b>Metrics used</b></summary>

Measured separately on the train, validation and test sets:

- **FAR** (False Acceptance Ratio): class-0 samples accepted as class 1, divided by the number of class-0 samples
- **FRR** (False Rejection Ratio): class-1 samples rejected as class 0, divided by the number of class-1 samples
- **macro F1**

A false accept (a stranger let in) is the worse error, but FAR and FRR are kept close to each other: with only 89
allowed validation clips a cost-weighted threshold would be unstable. In the demo, borderline cases get "please repeat".

- **EER** (Equal Error Rate): FAR = FRR point of the FAR/FRR-vs-threshold curve; does not depend on a threshold and is used to rank models on validation
- the **decision threshold** is the EER threshold of the validation set, applied unchanged to the test set (`argmax` = fixed 0.5 is reported as well)

</details>

## Quick start

Run all commands from the repository root.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m src.demo --listen 5                # try the trained model (models/best.pt) right away
python -m src.preprocessing.preprocess all   # wav → clips → spectrograms
python -m src.model.train                    # split → training → metrics
```

<details>
<summary><b>All experiments and options</b></summary>

Preprocessing options (experiments #1 and #2):

```bash
python -m src.preprocessing.preprocess variants     # 1 / 2 / 3 / 5 s, silence removed / kept
python -m src.model.train --clip-sec 2 --norm global --augment noise,specaug --name my_run
python -m src.preprocessing.experiments             # all runs of #1 and #2 -> results/p2_experiments.csv
# final-split re-run on depth_4 (report, section 3) -> results/p2_experiments_depth4.csv
python -m src.preprocessing.experiments --arch configs/architecture/depth_4.yaml \
    --optimizer adamw --weight-decay 1e-2 --prefix p2d4 --out results/p2_experiments_depth4.csv
```

| Option | Values | Default |
|---|---|---|
| `--clip-sec` | 1, 2, 3, 5 | 3 |
| `--keep-silence` | silence kept instead of removed | removed |
| `--norm` | `clip` (per clip), `global`, `global_band` (per mel band), `none` – global stats from the training set only | `clip` |
| `--augment` | `none` or any of `noise,shift,specaug,mixup` (training set only) | `none` |

Training and evaluation (P4, see `notebooks/05_training_evaluation.ipynb`):

```bash
# final model (models/best.pt is in git; this re-trains it from scratch, ~10 min on CPU)
python -m src.model.p4_experiments --group augment --only aug_noise_shift
cp models/p4_aug_noise_shift.pt models/best.pt
python -m src.model.evaluate models/best.pt          # metrics at 0.5 and at the validation EER threshold

python -m src.model.p4_experiments --list            # runs of each group
python -m src.model.p4_experiments --group optim     # #4  -> results/p4_experiments.csv
python -m src.model.p4_experiments --group mcdropout # models with dropout for #8
python -m src.model.p4_experiments --group transfer  # #10 (downloads ResNet18 weights, ~45 MB)
python -m src.model.p4_experiments --group augment   # final model candidates (augmentation)
python -m src.model.mc_dropout models/p4_mcd_dropout_01.pt models/p4_mcd_dropout_025.pt   # -> results/p4_mc_dropout.csv
python -m src.model.robustness models/p4_aug_noise_shift.pt models/p4_adamw_wd1e-2.pt \
       models/p4_resnet18_finetune.pt models/p4_resnet18_scratch.pt                       # -> results/p4_robustness.csv
python notebooks/build_p4_notebook.py                # rebuild + execute notebook 05
```

| Option | Values | Default |
|---|---|---|
| `--optimizer` | `adam`, `adamw`, `sgd` (`--momentum`, default 0.9) | `adam` |
| `--weight-decay` | e.g. `1e-4`, `1e-2` | `0` |
| `--scheduler` | `none`, `step` (×0.1 after 1/3 and 2/3 of the epochs), `cosine`, `plateau` (×0.5 after 3 epochs without val F1 gain) | `none` |

All P4 runs: 30 epochs on CPU, about 5 min for `depth_4` and 30 min for ResNet18 (fine-tuned / scratch).

After adding new recordings to `data/raw/`, first convert them and rebuild the metadata:

```bash
cd src/tools && python SoundFileConverter.py && python CSVMaker.py && cd ../..
```

The notebooks in `notebooks/` are saved with all outputs and can be read without running them.

</details>

<details>
<summary><b>Repository structure</b></summary>

```
data/
  raw/            original recordings (any format), never modified
  wav/            converted to 16-bit PCM WAV
  metadata.csv    file | class | speaker_id | audio_number
  splits/         train.txt / val.txt / test.txt (recording ids, speaker/session split, in git)
  clips/          3 s clips              (generated, not in git)
  spectrograms/   log-mel .npy + index   (generated, not in git)
  clips_2s/, spectrograms_5s_keepsil/, ...   other preprocessing variants (generated)
src/
  tools/          SoundFileConverter.py (raw → wav), CSVMaker.py (metadata), NoiseAdder.py
  preprocessing/  preprocess.py: wav → clips → spectrograms (+ variants)
                  augment.py: noise, time shift, SpecAugment, mixup
                  experiments.py: experiments #1 and #2
  model/          dataset, split, CNN, metrics, training
                  builder.py, blocks.py: config-driven CNNs (P3)
                  evaluate.py: scores, EER, threshold chosen on validation
                  p4_experiments.py: P4 runner (#4, models for #8, #10, final model)
                  mc_dropout.py (#8), transfer.py (#10, ResNet18), robustness.py (noise / reverb)
configs/
  architecture/   P3 architecture configs (YAML)
  transfer/       pretrained ResNet18: frozen / finetune / scratch
notebooks/
  01_eda.ipynb        exploratory data analysis
  02_training.ipynb   training, learning curves, metrics
  03_eda_dataset.ipynb        EDA of the Milestone 2 dataset
  04_model_exploration.ipynb  model-based exploration (hard samples, embeddings)
  05_training_evaluation.ipynb  optimizers, threshold, MC dropout, transfer learning, final model, noise / reverb
  06_demo.ipynb               interactive intercom demo (microphone)
  build_p2_notebooks.py       regenerates notebooks 03 and 04
  build_p4_notebook.py        builds and executes notebook 05
  build_demo_notebook.py      builds notebook 06
results/          p2_experiments_depth4.csv (#1, #2, final split), p2_experiments.csv (#1, #2, Milestone 2),
                  p3_architectures.csv (P3, final split),
                  p3_architectures_old_split.csv (P3 archive), p4_*.csv (P4)
models/           trained networks (generated, not in git) – except best.pt + best.json (model and thresholds of the demo)
demo_api/         Bunker 7 FastAPI live-predict service
frontend/         Bunker 7 Vite + React UI
docs/             P3_RESULTS.md (architecture ablations), data_format_spec.md (naming rules), images/ (README figures)
report/           LaTeX report (main.tex, sections/, figures/) and the built main.pdf
```

</details>

## Known limitations

- **Class imbalance:** 121 allowed vs. 844 not-allowed recordings (49 vs. 233 min, ≈ 1 : 5), handled with a class-weighted loss.
- **Uneven allowed speakers:** Damian has 51 recordings, Victor only 8; the final model makes most of its rejection errors on
  the people with the least training audio (Victor, Ulyana), see notebook 05.
- **Channel shortcut (reduced, not gone):** 68 % of the class-0 audio comes from a public dataset (clean read speech).
  The final data adds 75 min of strangers recorded like the allowed people; the model rejects the public-dataset strangers
  almost always (test FAR 0.03) but accepts 16 % of the clips of strangers recorded on phones / in videos.
- **Small validation set:** 89 allowed clips (half of them from one person), so one clip = 1.1 % FRR; the threshold chosen on
  validation transfers imperfectly to test, and differences of 1–2 points between models are within noise.
- **Short recordings:** with 3 s clips, 16 recordings are too short after silence removal and produce no clip.
- **Overfitting:** train F1 ≈ 0.99 against ≈ 0.88 on test; dropout and augmentation reduce the gap but do not close it.
- **Reverberation:** no model saw reverberant speech in training; in a reverberant room (RT60 ≥ 0.6 s) about 30 % of
  strangers' clips are accepted (see Results).
- **Single seed:** every P2 / P3 / P4 run was trained once (seed 42); differences of 1–2 points are within noise.
  All of them use the final split (`p2_experiments_depth4.csv`, `p3_architectures.csv`, `p4_*.csv`); only the
  Milestone 2 table above and the error analysis of notebook 04 use the previous split.

## Team

| | Role |
|---|---|
| **Victor Díez** | Data: naming rules and metadata format, recordings, dataset charts |
| **Iñigo De Los Santos** | Data: most of the recordings and their relabelling, dataset analysis |
| **Damian Scharmach** | Preprocessing: clips, log-mel spectrograms, split, augmentation experiments |
| **Mohammed Shaikh** | Repository setup, config-driven CNN architectures and ablations, Bunker 7 web demo |
| **Ulyana Frolova** | Training and evaluation: optimizers, decision threshold, MC dropout, transfer learning, final model, noise / reverberation tests, notebook demo, final split, report |

Full write-up: [report/main.pdf](report/main.pdf). Demo assets and their licenses: [frontend/ATTRIBUTION.md](frontend/ATTRIBUTION.md).
