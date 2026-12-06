# Running SFE-GAT+ on a free cloud GPU (Kaggle, recommended)

**Approved by you on 2026-12-05.** This is an exception to CLAUDE.md rule 1, for training only.

**What leaves the laptop:** only `silentassist_cloud.zip` (55,548 bytes of research code, 20 files; rebuilt 2026-12-06 to add `sfegat/atcnet.py`). No data, docs, POC or personal files. The notebook downloads the public BCI IV-2a files itself, from the same BNCI mirror we used, and checks their SHA-256 hashes.

## Files in this folder
- `silentassist_cloud.zip`: the code. To rebuild it: `research/.venv/Scripts/python.exe research/scripts/make_cloud_bundle.py`
- `silentassist_kaggle.ipynb`: the notebook. It works on both Kaggle and Colab.

## Kaggle, step by step (about 10 minutes of clicking, then it runs by itself)
1. Log in at kaggle.com. Under **Settings → Phone verification**, verify your phone. Without this Kaggle gives no GPU and no internet.
2. **Datasets → New Dataset.** Upload `silentassist_cloud.zip`, name it e.g. `silentassist-code`, keep it **Private**, and click Create.
3. **Code → New Notebook → File → Import Notebook.** Choose `silentassist_kaggle.ipynb`.
4. In the right panel:
   - **Session options → Accelerator:** `GPU T4 x2` (or `GPU P100`).
   - **Internet:** ON.
   - **Add Input:** your `silentassist-code` dataset.
5. **Pre-flight check (1 minute):** click ▶ on the **first code cell only**. It must print `code in /kaggle/working/research`, a GPU name (e.g. `Tesla T4`) and `internet OK`. If it says NO GPU or WARNING, fix the setting it names and run the cell again. (If Kaggle shows your dataset as a folder instead of a zip, that is fine: the notebook handles both.)
6. Click **Save Version → Save & Run All (Commit)**. It now runs in the background, and you can close the browser. Limits are 12 h per run and about 30 GPU-hours per week.
7. When it is done, open the version, go to the **Output** tab, and download `silentassist_results.zip`.
8. Unzip it so that the `runs/` folders land in `C:\Users\AK\Documents\FYP\research\runs\`. Then tell Claude: "cloud results are in". Claude will check them, fill in `docs/improving-results.md`, compute the hybrid, and export the browser model.

## Colab (alternative; you have to keep the tab open)
1. **Runtime → Change runtime type → T4 GPU.**
2. Upload the notebook. Then upload `silentassist_cloud.zip` in the left **Files** panel, into `/content`.
3. **Runtime → Run all.** Keep the tab open: free Colab disconnects idle or long sessions, and `/content` is wiped when it does, so download `/content/silentassist_results.zip` as soon as the last cell finishes.

## If it stops halfway
Run it again. Every finished stage leaves a `runs/cloud_state/<stage>.done` marker and is skipped.

On Kaggle, a new version starts with an empty disk. If a run dies halfway on Kaggle:
1. Download what it produced.
2. Tell Claude.
3. Claude will rebuild the zip with the finished `runs/` included, so the next run resumes where it stopped.

## What it runs (rules fixed before any result: see the header of `research/scripts/cloud_pipeline.sh`)
| Stage | What | Uses session E? |
|---|---|---|
| 0 | Download + verify data, build the PLV/PSD cache | — |
| 1 | Select the best GNN on session-T 4-fold CV: plus_recon, small_recon, small_recon_mix, dual_recon, atc_dual_recon (EEGNet and ATCNet as references only; they can never be selected) | **no** |
| 2 | SD T → E: best GNN, EEGNet and ATCNet, 5 seeds each | test only |
| 3 | LOSO: best GNN, EEGNet and ATCNet | test only |
| 4 | LOSO-pretrain + fine-tune: 4-fold T-CV, then T → E with 5 seeds | test only |
| 5 | Ablations of the best GNN: no evolution, no recon loss, no EA, mean readout, permuted graph, no graph | test only |

**Time on the GPU:** not measured yet. A rough guess is 2–4 h on a T4 or P100.

**Extra time from the 2026-12-06 additions:** the ATCNet baseline (stages 1–3) and atc_dual_recon (a fifth stage-1 candidate) add roughly 1 h. If atc_dual_recon is selected as BEST, stages 2–5 then train a 300-epoch, 146 K-parameter model, which adds about 1 h more. Both figures are guesses, not measurements. The only measurement is a 2-epoch smoke test on the laptop CPU (one thread, 14 training steps plus 2 validation passes): 5.1 s for ATCNet and 6.8 s for atc_dual_recon. Even the worst of these guesses (about 6 h in total) is under Kaggle's 12 h limit.

---

## Version 2: calibration-free and few-shot run (prepared 2026-12-06)

**What it tests** (pre-registered rules in the header of `research/scripts/cloud_pipeline_v2.sh`):
- **LOSO with longer training.** 4 models × 3 seeds: plus_recon (30 epochs), small_recon_mix_long (60), eegnet_long (200), atcnet_long (200).
- **Label-free AdaBN.** The network's normalisation statistics are re-estimated on the new user's unlabelled trials.
- **Few-shot calibration.** Each LOSO model is fine-tuned on 5, 10, 20 or 72 trials per class from the new user's session T, then tested on session E. At roughly 7.5-8 s per cued trial, that is about 3, 5, 10 and 36-40 minutes of recording (72 per class = a full session).

**Files:** `silentassist_cloud_v2.zip` + `silentassist_kaggle_v2.ipynb`, in this folder. They are separate from v1, so the two runs cannot mix.

**Steps:** the same as v1, with these changes:
1. **Create → New Dataset.** Upload `silentassist_cloud_v2.zip`, name it `silentassist-code-v2`, and keep it **Private**.
2. **Create → New Notebook → File → Import Notebook.** Choose `silentassist_kaggle_v2.ipynb`.
3. Set **Accelerator = GPU T4 x2**, **Internet = ON**, and **Add Input** = `silentassist-code-v2`. Do not add the v1 dataset.
4. Click ▶ on the first cell. It must show `code in /kaggle/working/research`, the GPU and `internet OK`. Then click **Save Version → Save & Run All**.
5. When it has finished, go to the **Output** tab and download **`silentassist_results_v2.zip`**. Unzip it into `research\runs\` and tell Claude "v2 results are in".

**When to start it:** Kaggle may refuse a second GPU session while v1 is running. In that case, start v2 after v1 finishes, or run v2 on Colab.

**Time (estimate updated 2026-12-07 from the measured v1 job times on 2 × T4):** about 7-8 h. ATCNet LOSO at 200 epochs is about three quarters of it (27 jobs of about 45 min each); the few-shot stage is under 1 h. This is under Kaggle's 12 h limit but without much margin, so start it with a fresh session.

**What happened (2026-12-08):** the pipeline ran 7 h 19 min (7 Dec 20:47 → 8 Dec 04:07 UTC) and finished every stage. After the last log lines (`NbConvertApp ... __results__.html`), Kaggle kept showing "Running" with Output 0 B for about 3 more hours while it saved `/kaggle/working`. That step is Kaggle's own, not our code. Do not cancel a version in that state: stopping it before the save would most likely lose the output. For a future run, delete the raw data and loose files after zipping, so that the Output holds only the one zip. The results are in `research/runs/cloud-v2/` (all 540 jobs verified) and in report §6.8.
