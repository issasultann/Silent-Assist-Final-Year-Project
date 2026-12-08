# SilentAssist-CL: Closing the Loop Around a Graph-Attention Motor-Imagery Decoder with a Smart-Home Knowledge Graph and Error-Related Potentials

**Ali Farqaleet, Abdul Haseeb, Issa Sultan** · Supervisor: **Dr. Adil Majeed**
Department of AI & Data Science, FAST-NUCES Islamabad · Technical report **v3**, 8 December 2026 (v1: 6 December 2026; v2: 7 December 2026, cloud-GPU results; v3 adds the second GPU run, on new users, §6.8) · not peer reviewed

> **Read this first.** (1) Every number in this report is copied from a run folder under `research/runs/` and floored to two decimals (three for ErrP rates); nothing is rounded up. Differences are floors of the signed difference (ours − reference), so gaps to the paper are never understated. Two conservative exceptions: p-values are rounded up, and ablation contributions are floored as explained under Table 4b. Clock times are the laptop's (UTC−5), except the Kaggle runs, which are given in UTC. (2) Nothing here is clinically validated. (3) Session E of BCI IV-2a was never used to choose a model, a hyperparameter or an epoch. (4) The closed-loop results in §6.6 are a **simulation** that is driven by real decoder outputs and real ErrP error rates, and they are labelled as such wherever they appear. (5) **Against the base paper's 77.70 % (subject-dependent):** our pre-registered GPU pipeline reaches 79.89 % with a 5-seed ensemble and 79.97 % with a hybrid that fuses it with FB-TS (an equal-weight rule fixed on 5 December for the CPU model; applying it to the GPU model was not part of the GPU pre-registration), above the paper on 6 of 9 subjects. With 9 subjects this difference is **not statistically significant** (Wilcoxon p = 0.301 and 0.250, uncorrected). A single model of ours reaches 75.24 %, and the published ATCNet trained with our pipeline does as well: 79.89 % as an ensemble and 80.28 % with the same fusion (§6.1). Cross-subject (LOSO) accuracy stays far below the paper: 53.51 % in the first GPU run and at best 56.79 % in the second (a 3-seed ensemble with label-free AdaBN), against 66.59 %. With 20 labelled trials per class from the new user (about 10 minutes), a single ATCNet reaches 66.31 %, level with the paper's calibration-free number but under a different protocol (§6.8). (6) The GPU results come from two Kaggle runs. Before use, every one of their 657 and 540 jobs was re-scored locally from its saved predictions and matched exactly (`research/scripts/verify_cloud_runs.py`).

## Highlights

- **A new closed-loop architecture, SilentAssist-CL.** It wraps a graph-attention motor-imagery decoder with a smart-home knowledge graph (Bayesian intent inference) and error-related-potential feedback (rollback, belief update, KG history gating).
- **Above the base paper's subject-dependent accuracy, under a strict protocol.** On a cloud GPU, a pre-registered pipeline (model selection on the training session only, last epoch, no test-session tuning) selected a dual-branch graph-attention decoder, ATC-dual SFE-GAT+. Its 5-seed ensemble (pre-registered) reaches 79.89 % and its fusion with FB-TS (a rule fixed on 5 December) 79.97 %, against the paper's 77.70 %: above it on 6 of 9 subjects, but not significantly (Wilcoxon p = 0.250, 9 subjects). A single model reaches 75.24 %, and ATCNet alone, trained the same way, does as well (79.89 % ensemble, 80.28 % fused).
- **Closed loop with the GPU decoder (simulation on real EEG outputs).** Open loop already completes 96.52 % of goals; Bayesian intent inference raises this to 99.23 % and the speed by 25 % (pre-registered condition C1). With the two best ErrP detectors (a post-hoc per-detector analysis), the full loop reaches 99.33-99.55 % goal success with 2.22-3.38 wrong actions per 100 goals (open loop: 6.84) at the same speed; with weak detectors it is slower and makes more wrong actions than open loop. With the weaker CPU hybrid, the full loop raises goal success from 85.02 % to 95.80 % and cuts committed command errors from 32.87 % to 13.84 %.
- **New users: no calibration, or about ten minutes of it.** With decoders trained only on other people, the closed loop raises goal success from 33.77-58.37 % (open loop) to 78.10-90.41 % (simulation), but single-trial accuracy stays well below the paper (at best 56.79 %, with label-free AdaBN). A second GPU run shows what a little calibration buys: 20 labelled trials per class (about 10 minutes) lift a single ATCNet from 50.97 % to 66.31 %, level with the paper's calibration-free 66.59 % (which uses no labels of the new user), and a full session lifts a 3-seed ensemble to 77.70 %.
- **Honest ablations.** Euclidean Alignment is worth 9.27 pp and a wrong (permuted) brain graph costs 2.86 pp, but removing the graph edges altogether costs nothing in the dual-branch model. With ATCNet alone matching the dual model, this says its accuracy comes from alignment, temporal attention and ensembling, not from the graph.
- **Two evidence-based design rules for assistive BCIs.** Never use a knowledge prior without an error signal, and enable ErrP rollback only for users whose detector has a low false-positive rate.
- **Transparent by design.** The main rules were fixed before the results they govern, and post-hoc analyses are labelled as such. Every number is generated by a script from a logged run, both GPU runs were re-scored locally, and 138 automated tests pass. The base paper's method could not be reproduced as published (35.68 %), and we report that openly.

## Abstract

Motor-imagery (MI) brain-computer interfaces (BCIs) could let people with ALS or tetraplegia operate their home, but at 65-80 % single-trial accuracy between one command in five and one in three is wrong. The base paper of this project, SFE-GAT (Gao, Cao & Ma, *Sensors* 2026), reports 77.70 % subject-dependent (SD) and 66.59 % leave-one-subject-out (LOSO) accuracy on BCI Competition IV-2a. It evaluates the decoder in open loop, one trial at a time. We make three contributions.

1. **Replication and diagnosis.** A paper-literal replication reaches 35.68 % SD. The fixed per-channel PSD node features cap even a linear classifier at about 52 %, and the GNN memorises its 288 training graphs.
2. **SFE-GAT+ and ATC-dual SFE-GAT+.** SFE-GAT+ keeps the structure of the SFE-GAT body (PLV graph, GATv2 layers, three evolution blocks) but learns graph-filtered band-power node features, uses Euclidean Alignment (EA), makes the evolution blocks trainable with a GAE reconstruction loss, and can pre-train on other subjects (all changes are listed in Table 1). On a laptop CPU it reaches 66.42 % SD, and 71.75 % in a pre-registered fusion with a Riemannian filter-bank model (FB-TS). On a cloud GPU, a pre-registered selection on session-T cross-validation chose a dual-branch variant that adds an ATCNet temporal-attention branch. Its 5-seed ensemble reaches 79.89 % and its fusion with FB-TS (the CPU rule, fixed in advance) 79.97 %, above the paper's 77.70 % on 6 of 9 subjects but not significantly (Wilcoxon p = 0.250, 9 subjects); a single model reaches 75.24 %. The ablations show that alignment matters and that the graph branch adds no measurable accuracy, and the published ATCNet trained with our pipeline does as well (79.89 % ensemble, 80.28 % fused), so the gain comes from alignment, temporal attention and ensembling.
3. **SilentAssist-CL.** This is a closed loop around any such decoder. It performs Bayesian intent inference over the four-token interface, with a goal prior from the CogLign smart-home knowledge graph (KG). An error-related-potential (ErrP) layer then rolls back detected errors, re-decides with the second-best option, feeds the ErrP evidence into the goal belief, and keeps unconfirmed actions out of the KG history. A fourth ErrP use, online bias adaptation of the decoder, is evaluated separately.

We evaluated the loop in a pre-registered, trace-driven simulation that uses real IV-2a session-E posteriors and real cross-session ErrP detector rates from BNCI 013-2015. With the CPU hybrid decoder (71.75 %), the full loop raises goal success from 85.02 % to 95.80 %, cuts committed token errors from 32.87 % to 13.84 % and wrong home actions from 18.33 to 13.47 per 100 goals, and narrows the between-subject SD of goal success from 22.31 to 6.23 points. With the GPU hybrid (79.97 %), open loop already reaches 96.52 % goal success, and Bayesian intent inference alone raises it to 99.23 %. Averaged over all six ErrP detectors, the full loop reaches 98.35 % but is slower than open loop (1.28 vs 1.61 goals per minute). With the two best detectors (false-positive rate ≈ 0.11; post-hoc per-detector analysis) it reaches 99.33-99.55 % and cuts wrong actions from 6.84 to 2.22-3.38 per 100 goals at the same or slightly higher throughput (1.63-1.67 goals per minute), at the cost of 12.44-13.11 false rollbacks per 100 goals; with weak detectors it is slower and makes more wrong actions than open loop. A KG prior without ErrP increases wrong actions. For a brand-new user with no calibration data (LOSO decoders, 44.09-53.51 % single-trial accuracy), the loop raises goal success from 33.77-58.37 % to 78.10-90.41 % (simulation); single-trial LOSO accuracy itself stays far below the paper's 66.59 %. A second GPU run shows that a little of the user's own labelled data closes much of this gap: label-free AdaBN reaches at most 56.79 %, but 20 trials per class (about 10 minutes) lift a single ATCNet from 50.97 % to 66.31 %, and a full session lifts a 3-seed ensemble to 77.70 %. ErrP-gated bias adaptation raises the CPU hybrid from 71.75 % to 73.92 % (simulated ErrP outcomes; self-training instead lowers it to 70.52 %), but adds nothing to the GPU hybrid.

## 1. Introduction

A motor-imagery BCI maps imagined movements to commands. SilentAssist uses four MI classes as four navigation tokens: right hand = NEXT, left hand = PREVIOUS, both feet = SELECT, tongue = BACK. With these, a person with severe motor impairment can browse and operate a simulated smart home. The project's base paper, SFE-GAT [GaoSFEGAT26], builds a phase-locking-value (PLV) brain graph per trial and uses filter-bank power-spectral-density node features. A graph-attention (GATv2) encoder then refines graph structure and node features jointly over three "evolution" blocks, each with a graph auto-encoder (GAE) and Monte Carlo edge masking. The paper reports 77.70 % SD and 66.59 % LOSO accuracy on BCI IV-2a [GaoSFEGAT26].

Like most MI papers, SFE-GAT scores each trial in isolation (open loop). A deployed assistive system is different in two ways that the decoder alone cannot exploit.

- **Context.** Not every command makes sense at every moment. A light that is already on cannot be turned on; the user is in the bedroom; some routines recur. A smart-home knowledge graph holds exactly this information.
- **The user's own error signal.** When a BCI does something the user did not intend, the brain produces an error-related potential (ErrP), a fronto-central deflection a few hundred milliseconds after the feedback [Ferrez08; Chavarriaga14]. ErrPs can be detected in single trials and used to undo errors [Schmidt12; Spuler12a] or to adapt the decoder [Llera11; Spuler12b; Iturrate15].

**Contributions.**
1. A faithful replication of SFE-GAT and an evidence-based diagnosis of why it does not reproduce (§3).
2. **SFE-GAT+**, a decoder that keeps the structure of the SFE-GAT body but replaces the fixed node features and adds EA, a trainable evolution and cross-subject pre-training. Every deviation is documented (Table 1). Its GPU dual-branch variant, ATC-dual SFE-GAT+, adds an ATCNet temporal-attention branch (§4.4).
3. **SilentAssist-CL**, a knowledge-guided, error-aware closed loop around the decoder (§4.2-4.3, Fig. 1).
4. A pre-registered evaluation built on real data: decoder posteriors from BCI IV-2a session E and ErrP detector rates from BNCI 013-2015 (§5). We include the negative results: where the KG hurts, where weak ErrP detectors hurt, where the graph branch adds nothing measurable, and where we stay below the base paper (single models; LOSO).

![SilentAssist-CL architecture](figures/fig1_architecture.png)

*Figure 1. SilentAssist-CL. Forward path per MI trial: EEG → Euclidean Alignment → ATC-dual SFE-GAT+ (graph branch + ATCNet branch, one head; the CPU model SFE-GAT+ is the graph branch alone) fused with FB-TS → calibrated class posterior → Bayesian intent inference with the CogLign KG goal prior → interface/home action. ErrP-driven feedback (dashed): (1) rollback + second-best, (2) belief update, (3) KG history gating, (4) decoder bias adaptation (evaluated separately, §6.5; not part of the simulated loop C5).*

## 2. Related work

**MI decoding on BCI IV-2a.** The dataset has 9 subjects, 22 EEG channels at 250 Hz, 4 classes, and two sessions of 288 trials each: T for training and E for evaluation [Brunner08]. Classical pipelines use filter-bank CSP [Ang12] or Riemannian tangent-space features [Barachant12]. Compact CNNs such as EEGNet [Lawhern18] followed. Later temporal-convolution and attention models, EEG-TCNet [Ingolfsson20], ATCNet [Altaheri22] and EEG Conformer [Song23], report 77-85 % SD under their own protocols. Graph models build electrode graphs from connectivity, as in DGCNN-style learnable adjacency [SongDGCNN18] and PLV graphs [GaoSFEGAT26]. Two cautions apply.

First, protocol details move IV-2a numbers by more than the gaps between methods:
- ATCNet's original training script validates and checkpoints on session E and keeps the best of 10 runs by test accuracy. Its repository now reports 81.10 % under a train/validation/test split, against the 85.38 % in the paper [Altaheri22].
- EEG Conformer's 78.66 % is the best per-epoch *test* accuracy [Song23].
- EEGNet's own paper used within-subject cross-validation [Lawhern18]. Independent T→E reruns of it range from 68.67 % (ATCNet repository [Altaheri22]) through 73.15 % (FBCNet authors [Mane21]) to 77.39 % (CTNet authors [Zhao24]). SFE-GAT's own table lists EEGNet at 72.22 % SD [GaoSFEGAT26].

Second, our own paper-literal replication of SFE-GAT did not reproduce its numbers (§3).

**ErrPs in BCIs.** ErrPs appear when a user observes or experiences an error of an interface. They have a fronto-central negativity and positivity over FCz/Cz [Ferrez08; Chavarriaga14]. The BNCI 013-2015 dataset [Chavarriaga10] records ErrPs in a cursor-monitoring task: the cursor moves toward or away from a target, and the error rate is about 20 %. Online ErrP detection has been used to correct errors in spellers in three ways:
- **veto and repeat:** +49 % spelling speed [Schmidt12];
- **automatic deletion:** +0.52 bit/trial, including motor-impaired users [Spuler12a];
- **fallback to the classifier's second-best guess:** [Perrin12], the precedent for our re-decision rule.

In MI, ErrPs and MI have been decoded simultaneously. Cancelling the MI decision after a detected ErrP cut MI errors from about 30 % to 7 %, at the cost of rejecting 30-35 % of trials [FerrezGraz08]. ErrPs have also served as reward or label signals for adaptive classifiers [Llera11; Spuler12b] and for teaching a device the user's goal from ErrPs alone [Iturrate15]. The closest MI precedent for our two ErrP uses is [Tao23]: there the ErrP both corrects the MI output and labels trials for online adaptive training (13 subjects; online MI accuracy 72.76 %, whole system 82.61 %). A contextual-bandit study streamed BCI IV-2b trials with ErrP rewards but assumed a perfect ErrP detector [XavierFidencio25]; our simulation uses measured detector rates instead. A caution comes from P300 adaptation: the classifier's own confidence selected pseudo-labels better than the ErrP score [Zeyl16a]. We therefore test confidence-only baselines (§6.5). Reviews summarise ErrP detection performance [Chavarriaga14; Yasemin23].

**Context priors and knowledge.** Combining a language-model prior with EEG evidence in a Bayesian way is a standard tool in BCI spellers, where it raises speed and accuracy (+40-60 % bit rate in [Speier12]; [Orhan12]). It has also been used in an MI speller evaluated with end-users [Perdikis14]. Shared control and context-aware assistive BCIs use environmental information to make up for imperfect decoding [Millan10]. A brain-actuated wheelchair, for example, turns its sensed context into a probability distribution over commands and filters out unlikely BCI commands [Vanacker07]. Our CogLign KG models devices, rooms, states and commands with SAREF (devices, functions, commands, states), BOT (building topology) and SOSA (observations) [SAREF; BOT; SOSA].

We did not find a prior MI-BCI that turns a smart-home knowledge graph into a Bayesian goal prior over an interface, combines it with sequential intent inference, and uses ErrPs to decide what enters the KG's history. This claim is UNVERIFIED as exhaustive: it reflects our search, not a systematic review. The individual ingredients (ErrP correction and adaptation in MI [Tao23], context filtering [Vanacker07], LM priors [Speier12]) are not new.

**Cross-session adaptation.** Session-to-session shift is a main error source in MI. Euclidean Alignment whitens each session by its mean covariance [HeWu20], and Riemannian re-centering does the analogous operation on the manifold [Zanini18]. Adapting only a linear classifier's bias recovers much of the cross-session loss [Shenoy06; Vidaurre11]. Prior-shift correction of posteriors is described in [Saerens02], and temperature scaling for calibration in [Guo17]. Throughput is usually reported as Wolpaw ITR [Wolpaw02]; for discrete BCIs with error correction, a utility metric was proposed in [DalSeno10]. We report goal-level throughput and error counts directly instead (§5.3).

## 3. The base paper and our replication

**SFE-GAT as published** [GaoSFEGAT26]:
- **Graph.** A broadband Hilbert-phase PLV graph is built per trial, z-scored over the whole matrix and thresholded (τ = 0.3, the default in the authors' public code; the paper gives no value).
- **Node features.** 8 Butterworth bands with Welch PSD.
- **Body.** A stem GATv2 (4 heads × 32), then L = 3 evolution blocks, each GATv2 → ReLU → BN → GAE (GCN encoder, inner-product decoder) → Monte Carlo edge mask (evaluation threshold η = 0.5, our resolution; the paper gives no value).
- **Classifier.** GATv2 → BN → mean pool → dropout 0.5 → FC; about 0.15 M parameters (149,796 in our implementation).
- **Training.** SGD, lr 0.01, 500 epochs, 2-6 s window.

**Paper-literal result.** Implemented as written (docs/replication.md; ADR 0001), the model reaches **35.68 % SD (925/2592)** against the paper's 77.70 %, with 1 seed. The verdict is "not reproduced". The diagnosis, with evidence on disk:
- **The node features cap performance.** The paper's PSD features fed to shrinkage LDA reach only 51.23-52.01 % T→E. Riemannian tangent space + logistic regression on the same trials reaches 66.98 %. Per-channel band power discards the cross-channel covariance that CSP and Riemannian methods rely on.
- **The GNN memorises.** Train accuracy is 91-100 %, but held-out session-T accuracy is 28-35 % for every paper-faithful variant we tested (log features, z-scoring, residuals, node identity, crops, flatten readout).
- **The evolution blocks are inert.** Under a cross-entropy-only loss the GAE receives no gradient, and the evaluation keep fraction is 1.0.
- **No alternative protocol reproduces 77.70 %.** Choosing the best epoch on session E, which is not allowed, reaches only 39.66 %.

The authors were contacted by email and had not replied when this report was written.

## 4. SilentAssist-CL

### 4.1 Decoder: SFE-GAT+

SFE-GAT+ changes mainly what the diagnosis blames: the node features. It keeps the structure of the SFE-GAT body: the PLV graph (same construction), the stem GATv2, the three evolution blocks with GAE and Monte Carlo masking, and the GATv2 + BN classifier stage. Seven further changes (alignment, cropping, optimiser, flatten readout, root weight, GAE loss, pre-training) are listed in Table 1.

```
raw EEG (22 ch, 1.5-6 s) → 4-40 Hz Butterworth (zero phase) → ↓2 (125 Hz) → Euclidean Alignment (per session, label-free)
→ random 4 s crop (train) / mean of 3 crops (test)
→ TemporalBank: 8 learned FIR filters (31 taps) shared by all channels, BN
→ GraphSpatial: y_i = Σ_{j ∈ N_PLV(i) ∪ {i}} W[f,s,i,j] x_j   (signed, learned, 2 maps per band, restricted to the trial's PLV graph)
→ LogPower: log mean power in 4 one-second segments → node features [22 × 64], LayerNorm, dropout 0.25
→ SFE-GAT body: stem GATv2 → 3 × [GATv2 → ReLU → BN → GAE (GCN enc., inner-product dec.) → MC edge mask] → GATv2 → BN → flatten → dropout 0.5 → FC
```

The graph spatial filter is a graph convolution with a learnable, signed adjacency restricted to the PLV topology (cf. DGCNN [SongDGCNN18]). It lets a node become a local Laplacian-like or CSP-like spatial filter of its PLV neighbours. That is exactly the cross-channel information the paper's features lack. The training loss is cross-entropy (label smoothing 0.1) plus λ = 0.1 × the GAE reconstruction loss, which makes the evolution trainable. Training uses AdamW (lr 1e-3, weight decay 1e-2, cosine schedule) for 100 epochs and keeps the last epoch.

**Cross-subject pre-training + fine-tuning (pretrain+FT).** Each subject's model starts from its own LOSO model, trained on the other 8 subjects only. It is then fine-tuned on the subject's session T (50 epochs, lr 3e-4). The pre-registered rule makes the headline variant whichever of from-scratch and pretrain+FT has the higher session-T CV score. Pretrain+FT won, 70.98 % vs 68.67 %.

**Pre-registered hybrid.** Fixed on 2026-12-05 15:10, before any subject-dependent (T → E) SFE-GAT+ result existed (only a 1-epoch LOSO smoke test had touched session E): p = ½ · softmax(mean logits of the 3 headline SFE-GAT+ seeds) + ½ · p(FB-TS+LR+EA). The FB-TS model uses 8 bands (4-40 Hz), OAS covariances, the Riemannian tangent space and logistic regression [Barachant12]. Equal weights, no tuning.

**Calibration.** The closed loop multiplies probabilities, so every decoder gets one temperature [Guo17], fitted by negative log-likelihood on session-T CV fold-0 held-out trials (648 trials pooled over the 9 subjects), never on session E. The fitted temperatures: FB-TS 0.807, EEGNet 0.821, SFE-GAT+ scratch 1.012, pretrain+FT 1.104, hybrid 0.649; GPU decoders (§6.6): ATC-dual SFE-GAT+ 0.904, ATCNet 1.225, GPU hybrid 0.585. For a seed ensemble the temperature is fitted on the seed-0 fold-0 logits, the only cross-validated seed.

*Table 1. Deviations of SFE-GAT+ from the paper (all labelled "SFE-GAT+", never "SFE-GAT").*

| # | Paper | SFE-GAT+ | Why |
|---|---|---|---|
| D-1 | Fixed Butterworth bank + Welch PSD | Learned FIR bank + PLV-graph spatial filter + log power | Removes the ~52 % feature ceiling (§3) |
| D-2 | No alignment | Euclidean Alignment per session (label-free) | Session shift; removing it costs about 20 pp on the CPU model (confounded, §6.3) and 9.27 pp on the GPU model (Table 4b) |
| D-3 | 2-6 s at 250 Hz | 1.5-6 s, 4 s crops at 125 Hz | Augmentation; CPU budget |
| D-4 | SGD lr 0.01, 500 epochs | AdamW, cosine, label smoothing, 100 epochs | Standard for conv front ends |
| D-5 | Mean pool | Flatten readout | Mean pool cannot tell C3 from C4 |
| D-6 | GATv2 without root weight | PyG `residual=True` | Over-smoothing |
| D-7 | CE loss only (GAE untrained) | CE + 0.1 × GAE reconstruction | Makes the evolution blocks trainable (+5.55 pp T-CV) |
| D-8 | Train on own T only | LOSO pre-training + fine-tuning on own T | Pre-registered rule selected it on T-CV |
| D-9 | Graph network only | GPU model: graph branch + ATCNet temporal-attention branch [Altaheri22], one linear head, 300 epochs (ATC-dual SFE-GAT+) | Selected by the pre-registered rule R1 on session-T CV (§4.4) |

### 4.2 Knowledge-guided Bayesian intent inference

**Interface model.** The SilentAssist interface is a menu graph (README §2-3, mirrored from `POC/js/ui/screens.js`). It has 59 (screen, focus) states and 37 executable goals: light on/off/brightness × 3 fixtures, fan speeds, AC power/temperature/mode, TV power/channel/volume, and 4 semantic presets. From any state *s* and goal *g*, the shortest-path token opt(*s*, *g*) ∈ {PREV, NEXT, SELECT, BACK} is fixed. A unit test checks, for every goal, that following it from the home hub takes the breadth-first-search minimum number of tokens.

**Goal belief.** During one goal episode the system keeps a belief *b*(*g*) over goals, initialised from a prior. At state *s* the token prior is

p(k | s) = (1 − ε) Σ_g b(g) · [opt(s, g) = k] + ε / 4,  with ε = 0.2,

and the decision is argmax_k p_MI(k | x) · p(k | s). Because each trial's evidence x is used once, Bayes' rule over the episode gives the belief update b(g) ← b(g) · p_MI(opt(s, g) | x), renormalised. A wrongly decoded step therefore lowers the belief of every goal it contradicts, and later decisions use the whole history of evidence. Spellers use a language model the same way [Speier12; Orhan12].

**KG goal prior.** The CogLign resolver scores a candidate as S = gate · (0.35 f_T + 0.30 f_S + 0.20 f_X + 0.15 f_R) (docs/kg.md, ADR 0003). We turn the same weights into a prior over goals:

P_KG(g) ∝ gate(g) · (0.35 + 0.30 f_S(g) + 0.20) · (n_g + 1)

- gate / f_X: the command changes the device state; the policy rejects no-ops.
- f_S: the device is in the active room.
- n_g: the number of KG-recorded confirmed executions of g. This term replaces the 10-event recency f_R, a documented deviation, because a prior needs a normalisable habit term.

Without the KG, the system knows nothing about feasibility, room or habit, so the prior is uniform over all 37 goals (condition C1).

### 4.3 ErrP-aware execution and adaptation

**Detector.** Shrinkage LDA on 8 fronto-central channels (Fz, FC1, FCz, FC2, C1, Cz, C2, CPz) × 9 windows of 0.2-0.7 s after feedback, with CAR, a causal 1-10 Hz band-pass and baseline correction (docs/errp.md). It is trained on session 1 of each BNCI 013-2015 subject. Its threshold is fixed on session-1 out-of-fold scores (balanced-accuracy maximum) and then scored once on session 2. Table 5 gives the resulting cross-session TPR = P(detect | error) and FPR = P(detect | correct).

After every applied token, the system shows feedback and reads the ErrP. If an ErrP is detected:
1. **Rollback + second-best.** The step is undone, including the README rollback of an executed home action. The system then applies the next-best token from the same trial's evidence, followed by one more ErrP check. This is the fallback of [Perrin12]; [FerrezGraz08] instead cancelled the MI decision.
2. **Belief update.** ErrP evidence updates the goal belief: b(g) ← b(g) · TPR if opt(s, g) differs from the applied token, and b(g) ← b(g) · FPR otherwise. If no ErrP is detected, the update uses 1 − TPR and 1 − FPR.
3. **KG history gating.** Only actions that survive the ErrP check are written to the KG history n_g. Without ErrPs, every executed action, right or wrong, counts as confirmed.
4. **Decoder bias adaptation.** A 4-vector bias b_dec on the calibrated log-posteriors is updated online: b_dec ← b_dec − η(softmax(log p + b_dec) − t), with η = 0.05. The target t is one-hot(ŷ) when no ErrP is detected and uniform over the other three classes when one is. This is bias adaptation [Shenoy06; Vidaurre11] driven by ErrP labels [Llera11; Spuler12b]. It is evaluated separately, in the recorded order of session E (§5.4, §6.5), and is not part of the simulated loop C5.

### 4.4 GPU decoder: ATC-dual SFE-GAT+ (selected by a pre-registered rule)

The laptop (i7-10510U, no usable GPU) limits training to about 100 epochs and 3 seeds. The cloud-GPU pipeline `research/scripts/cloud_pipeline.sh` was pre-registered on 2026-12-05 at about 16:10, before any of its runs existed. An amendment on 2026-12-06, made before any session-E result of these models existed, added the `atc_dual_recon` candidate and the ATCNet baseline. The rules, from the script header:
- **R1, selection** on session T only: StratifiedKFold(4), all four folds, seed 0. GNN candidates: `plus_recon`, `small_recon` and `small_recon_mix` (smaller bodies against overfitting), `dual_recon` (graph branch + EEGNet branch, one head) and `atc_dual_recon` (graph branch + ATCNet branch, one head). EEGNet and ATCNet run as baselines and can never be selected.
- **R2:** SD (T → E) with 5 seeds, reported as the per-seed mean and as the 5-seed logit ensemble. **R3:** LOSO, seed 0. **R4:** LOSO-pretrain + fine-tune; the headline is whichever of from-scratch and pretrain+FT has the higher 4-fold T-CV. **R5:** six ablations of the selected model, 3 seeds.

**The run.** Kaggle Notebooks, 2 × Tesla T4, PyTorch 2.11.0 (CUDA 13.0), Python 3.13.16. It ran from 6 Dec 2026 23:40 to 7 Dec 2026 09:04 (UTC; the laptop clock used elsewhere in this report is UTC−5), 9 h 24 min, and finished every stage. Before any number was used, all 657 jobs were re-scored locally: for each job, the accuracy recomputed from its saved logits with our local copy of the labels matched the job's own record exactly. This also shows that the cloud machine saw the trials in our order (`research/scripts/verify_cloud_runs.py`).

*Table 1b. Rule R1: 4-fold session-T CV accuracy (%), 2592 held-out trials per model. Session E is not involved.*

| Model | Role | Training epochs | T-CV accuracy |
|---|---|---|---|
| `atc_dual_recon` (**ATC-dual SFE-GAT+**) | candidate, **selected** | 300 | **76.58** (1985/2592) |
| `small_recon_mix` | candidate | 100 | 70.02 (1815/2592) |
| `dual_recon` | candidate | 100 | 68.13 (1766/2592) |
| `plus_recon` (the CPU SFE-GAT+) | candidate | 100 | 68.01 (1763/2592) |
| `small_recon` | candidate | 100 | 64.85 (1681/2592) |
| ATCNet | baseline (cannot be selected) | 300 | 76.31 (1978/2592) |
| EEGNet | baseline (cannot be selected) | 300 | 72.26 (1873/2592) |

The training budgets were set in `research/configs/improve.yaml` before the run: 300 epochs for the ATCNet-based models and EEGNet, 100 for the others. The selection therefore compares configurations, not architectures at equal budget.

Rule R4 then compared from-scratch training with LOSO-pretrain + fine-tuning on the same 4-fold T-CV: 76.58 % vs 75.50 % (1957/2592). From-scratch training is therefore the headline; pretrain+FT is still reported (Table 2b).

**ATC-dual SFE-GAT+** (`atc_dual_recon`, 146,364 parameters) has two branches, trained jointly:
- a small SFE-GAT+ graph branch: the §4.1 front end and body with 16 hidden units × 2 heads (D = 32), three evolution blocks and the flatten readout, without its own classifier;
- an ATCNet branch: our PyTorch port of ATCNet [Altaheri22] (`research/sfegat/atcnet.py`), adapted to 125 Hz and 500-sample crops (temporal kernel 32, pools 4 and 7, five sliding windows, two-head attention, a two-layer TCN with 32 filters). Its window-averaged 32-d features replace its per-window classifiers.

The two embeddings are concatenated and fed to one linear head. The loss is cross-entropy plus 0.1 × the GAE reconstruction loss, and training runs for 300 epochs with the §4.1 optimiser (AdamW, cosine schedule, label smoothing 0.1, last epoch). The ATCNet baseline alone has 113,220 parameters and EEGNet 2,164. Table 1 lists this change as D-9.

A second GPU run (**v2**, pre-registered on 6 December 2026: the script was saved at 13:57, before any v2 result existed, although its header says "~14:30" by mistake; `research/scripts/cloud_pipeline_v2.sh`) targets the new-user case of §6.7. It runs:
- LOSO with longer training (EEGNet and ATCNet for 200 epochs; a regularised graph model), 3 seeds;
- label-free AdaBN on the new user's unlabelled trials;
- few-shot calibration: fine-tuning each cross-subject model on 5, 10, 20 or 72 trials per class from the new user's session T.

It ran on the same Kaggle set-up from 7 Dec 2026 20:47 to 8 Dec 2026 04:07 (UTC), 7 h 19 min, and finished every stage. All 540 of its jobs were re-scored locally in the same way and matched exactly (`verify_cloud_runs.py --expect v2`). The results are in §6.8.

## 5. Experimental protocol

### 5.1 Data
- **BCI Competition IV-2a** (BNCI 001-2014) [Brunner08]: 9 subjects, 22 EEG channels, 250 Hz, 4 MI classes, sessions T and E with 288 trials each (72 per class). Files are downloaded from the BNCI mirror and checked by SHA-256.
- **BNCI 013-2015 "Monitoring error-related potentials"** [Chavarriaga10]: 6 subjects, 2 sessions, 64 channels at 512 Hz. The error class covers 16.5-24.1 % of epochs per file.

### 5.2 Decoder protocol
- **SD:** train on T, test once on E (the paper's protocol).
- **LOSO:** train on the other 8 subjects (T+E), test on the held-out subject's E.
- **Selection:** all local model choices use fold 0 of StratifiedKFold(4, shuffle, random state 0) on session T only (72 held-out trials per subject); the GPU pipeline uses all four folds.
- **Training:** last epoch, fixed budgets, no early stopping.
- **Seeds:** on the CPU, 3 for SFE-GAT+ SD and 1 for EEGNet SD, LOSO and the ablations; on the GPU, 5 for SD, 3 for the ablations and 1 for LOSO; in the second GPU run (§6.8), 3 for LOSO and for few-shot calibration.
- **Pre-registration:** the selection rules, the hybrid and the pretrain+FT rule were written into the scripts before the corresponding session-E results existed (timestamps in `docs/improving-results.md` §4.2 and §5).
- **Statistics (added in v2; post-hoc, not pre-registered):** an exact two-sided Wilcoxon signed-rank test over the 9 per-subject differences from the paper's numbers, and a Wilson 95 % interval for pooled accuracy, which covers trial sampling only (`research/scripts/compare_paper.py`). There is no correction for multiple comparisons.

### 5.3 Closed-loop simulation (pre-registered in `research/configs/closedloop.yaml`, saved 2026-12-06 12:06; the main run started at 12:09)

One simulated session pairs a BCI IV-2a subject with a BNCI 013-2015 ErrP subject and runs 200 home-control goals.

- **Real evidence.** When the simulated user imagines token k, the decoder evidence is the calibrated session-E posterior of a real trial whose true class is k. Trials cycle through each class's 72 trials.
- **Real ErrP error rates.** The ErrP decision is drawn with the paired subject's real cross-session TPR/FPR.
- **User model (assumed).** The user always imagines the shortest-path token toward the goal from the current interface state, correcting any earlier error.
- **Goals (assumed).** Goals are drawn from P_true = (1 − λ) · habit + λ · uniform over feasible goals. The habit is Zipf(1) over a per-subject random goal order. λ is the share of goals the KG's habit model cannot predict; λ = 0.5 is primary, with 0 and 1 as sensitivity.
- **Episode.** It ends when the goal is executed and not rolled back, or after 30 MI trials (failure). Two edge cases: if a wrong action already sets the goal's target state (for example, the light is now on), the goal counts as achieved; if a wrong action makes a relative goal impossible (for example, channel up while the TV is off), it counts as failed.
- **Time model.** 4.5 s per MI trial (the 1.5-6 s decoding window) and 1.0 s per ErrP check (feedback + 0.8 s epoch).
- **Conditions** (ablation: C1-C2 add to C0 step by step, C3-C4 add ErrP to C0, C5 combines them): C0 decoder only (open loop; the paper's setting), C1 + Bayesian intent inference with a uniform prior, C2 + KG goal prior, C3 decoder + ErrP rollback, C4 decoder + ErrP rollback + second-best, C5 full SilentAssist-CL (everything except decoder bias adaptation, which is evaluated separately in §6.5).
- **Metrics:**
  - goal success (%)
  - committed token errors (% of MI trials whose wrong token stayed applied)
  - MI trials per goal
  - completed goals per minute
  - wrong home actions per 100 goals (executed, non-goal, not rolled back)
  - false rollbacks of the correct action per 100 goals
- **Averaging.** Results are means over 9 subjects × 6 ErrP pairings: 54 sessions per decoder, condition and λ, 4,860 sessions in total.
- **Smoke run.** A 2-subject, 20-goal smoke run was executed before the main run to check speed and catch bugs; it was deleted, and no parameter was changed afterwards.

### 5.4 ErrP-gated adaptation protocol

This experiment is prequential, in the recorded order of session E: each trial is predicted first and then used for the update. ErrP outcomes are drawn with the measured TPR/FPR of each of the 6 ErrP subjects, and the 6 results are averaged. We also report "no adaptation", and "true-label adaptation" as a reference that a real system cannot run. With this simple update rule it is not a strict upper bound: noisy ErrP labels sometimes do slightly better. η = 0.05 was fixed before the run; η ∈ {0.02, 0.1} is reported only as sensitivity.

## 6. Results

### 6.1 Subject-dependent decoding (T → E)

*Table 2. SD accuracy (%) on BCI IV-2a session E. Paper numbers are as reported [GaoSFEGAT26, Fig. 3]. "Mean" is the mean of per-subject accuracies.*

| Model | A01 | A02 | A03 | A04 | A05 | A06 | A07 | A08 | A09 | Mean |
|---|---|---|---|---|---|---|---|---|---|---|
| SFE-GAT, paper (reported) | 80.21 | 61.46 | 89.24 | 70.49 | 72.92 | 71.88 | 86.11 | 85.07 | 81.94 | **77.70** |
| SFE-GAT, our paper-literal replication (1 seed) | — | — | — | — | — | — | — | — | — | **35.68** (925/2592) |
| TS+LR+EA (baseline) | 83.68 | 46.18 | 85.76 | 60.76 | 42.01 | 46.87 | 80.20 | 83.33 | 84.37 | 68.13 |
| FB-TS+LR+EA (baseline) | 76.73 | 48.26 | 84.72 | 59.72 | 57.63 | 48.61 | 79.16 | 83.68 | 79.51 | 68.67 |
| EEGNet+EA (baseline, 1 seed) | 84.37 | 59.02 | 92.01 | 65.97 | 57.63 | 52.43 | 87.84 | 86.45 | 86.11 | **74.65** |
| SFE-GAT+ scratch, 3-seed mean | 80.90 | 52.19 | 88.65 | 55.09 | 34.25 | 45.60 | 67.70 | 80.20 | 77.43 | 64.67 |
| SFE-GAT+ scratch, 3-seed ensemble | 84.02 | 51.38 | 91.66 | 58.33 | 40.97 | 48.95 | 68.40 | 81.59 | 78.81 | 67.12 |
| **SFE-GAT+ pretrain+FT (headline), 3-seed mean** | 84.83 | 52.31 | 89.58 | 53.00 | 29.74 | 51.85 | 79.28 | 79.16 | 78.00 | **66.42** |
| SFE-GAT+ pretrain+FT, 3-seed ensemble | 85.41 | 52.08 | 88.88 | 52.43 | 29.51 | 51.38 | 79.16 | 80.20 | 77.77 | 66.31 |
| **SFE-GAT+ ⊕ FB-TS hybrid (pre-registered)** | 88.19 | 53.47 | 93.40 | 62.50 | 35.41 | 55.20 | 89.23 | 84.02 | 84.37 | **71.75** (1860/2592) |
| SFE-GAT+ scratch ⊕ FB-TS (not the pre-registered variant) | 87.84 | 56.94 | 91.31 | 67.01 | 56.59 | 52.77 | 83.33 | 87.50 | 82.29 | 73.95 (1917/2592) |

*Table 2b. GPU decoders (Kaggle, 2 × T4; the pre-registered pipeline of §4.4): SD accuracy (%) on session E. Hybrid = ½ softmax(5-seed ensemble logits) + ½ p(FB-TS+LR+EA), the equal-weight rule fixed on 2026-12-05 for the CPU model; the GPU pre-registration (rules R1-R5) did not mention it.*

| Model | A01 | A02 | A03 | A04 | A05 | A06 | A07 | A08 | A09 | Mean |
|---|---|---|---|---|---|---|---|---|---|---|
| ATC-dual SFE-GAT+, single model (mean of 5 seeds) | 86.80 | 57.56 | 90.90 | 66.45 | 62.63 | 57.08 | 87.70 | 83.95 | 84.09 | **75.24** |
| **ATC-dual SFE-GAT+, 5-seed ensemble** | 90.62 | 61.11 | 92.36 | 76.04 | 69.79 | 62.84 | 93.05 | 86.11 | 87.15 | **79.89** (2071/2592) |
| **ATC-dual SFE-GAT+ ⊕ FB-TS hybrid (the CPU rule of 5 Dec)** | 89.58 | 60.06 | 92.36 | 73.26 | 71.52 | 61.80 | 94.44 | 89.23 | 87.50 | **79.97** (2073/2592) |
| ATC-dual SFE-GAT+ pretrain+FT, mean of 5 seeds (lost rule R4) | 87.29 | 59.16 | 91.66 | 67.84 | 48.19 | 65.00 | 86.18 | 87.36 | 81.52 | 74.91 |
| ATC-dual SFE-GAT+ pretrain+FT ⊕ FB-TS hybrid | 88.19 | 60.06 | 90.62 | 70.48 | 57.63 | 64.58 | 89.93 | 89.58 | 83.68 | 77.19 (2001/2592) |
| ATCNet (baseline), mean of 5 seeds | 86.87 | 57.08 | 89.30 | 70.00 | 65.48 | 56.80 | 91.59 | 86.25 | 84.79 | 76.46 |
| ATCNet (baseline), 5-seed ensemble | 89.93 | 60.06 | 91.66 | 78.12 | 68.40 | 61.80 | 93.75 | 88.88 | 86.45 | 79.89 (2071/2592) |
| ATCNet (baseline) ⊕ FB-TS hybrid (same rule; not pre-registered) | 89.58 | 59.72 | 92.36 | 75.00 | 71.87 | 62.84 | 94.09 | 89.58 | 87.50 | 80.28 (2081/2592) |
| EEGNet+EA (baseline), mean of 5 seeds | 83.68 | 57.01 | 92.36 | 65.48 | 63.12 | 50.97 | 85.27 | 85.62 | 85.48 | 74.33 |
| EEGNet+EA (baseline), 5-seed ensemble | 86.80 | 60.06 | 93.05 | 71.87 | 69.44 | 60.41 | 89.93 | 88.19 | 87.15 | 78.54 (2036/2592) |
| EEGNet+EA (baseline) ⊕ FB-TS hybrid (same rule; not pre-registered) | 88.19 | 57.29 | 94.09 | 69.79 | 74.30 | 55.90 | 90.97 | 89.23 | 85.41 | 78.35 (2031/2592) |

Single seeds of ATC-dual SFE-GAT+ range from 73.61 % to 76.35 % (ATCNet 75.65-76.89 %, EEGNet 73.30-75.30 %).

*Table 2c. GPU decoders against the paper's per-subject SD numbers (mean 77.70 %). POST-HOC statistics, not pre-registered. Differences are floored; the Wilson interval covers trial sampling only; the Wilcoxon test is exact and two-sided over the 9 subjects, uncorrected for multiple comparisons, and p is rounded up.*

| Decoder | Pooled accuracy % | Wilson 95 % CI | Difference vs paper (pp) | Subjects above the paper | Wilcoxon p |
|---|---|---|---|---|---|
| ATC-dual SFE-GAT+, single model (mean of 5 seeds) | 75.24 (9752/12960) | 73.54-76.87 | −2.46 | 4/9 | 0.497 |
| ATC-dual SFE-GAT+, 5-seed ensemble | 79.89 (2071/2592) | 78.31-81.39 | +2.19 | 6/9 | 0.301 |
| **ATC-dual SFE-GAT+ ⊕ FB-TS hybrid** | **79.97** (2073/2592) | 78.39-81.47 | **+2.27** | 6/9 | 0.250 |
| ATCNet (baseline), single model | 76.46 (9910/12960) | 74.79-78.05 | −1.24 | 5/9 | 0.911 |
| ATCNet (baseline), 5-seed ensemble | 79.89 (2071/2592) | 78.31-81.39 | +2.19 | 6/9 | 0.360 |
| ATCNet (baseline) ⊕ FB-TS hybrid (not pre-registered) | 80.28 (2081/2592) | 78.70-81.77 | +2.58 | 6/9 | 0.204 |
| EEGNet+EA (baseline), single model | 74.33 (9634/12960) | 72.61-75.98 | −3.37 | 4/9 | 0.301 |
| EEGNet+EA (baseline), 5-seed ensemble | 78.54 (2036/2592) | 76.92-80.08 | +0.84 | 6/9 | 0.426 |
| EEGNet+EA (baseline) ⊕ FB-TS hybrid (not pre-registered) | 78.35 (2031/2592) | 76.72-79.89 | +0.65 | 6/9 | 0.426 |

![SD accuracy](figures/fig2_sd_accuracy.png)

*Figure 2. Per-subject SD accuracy: the paper (reported), our CPU hybrid (pre-registered), the GPU ATC-dual SFE-GAT+ single model (mean of 5 seeds) and the GPU hybrid (the CPU fusion rule applied to the GPU model). Exact values are in Tables 2 and 2b.*

**Reading (CPU, Table 2).**
- SFE-GAT+ raises our SFE-GAT pipeline from 35.68 % to 66.42 % (+30.73 pp, 3-seed mean). It does this while keeping the paper's graph and evolution-block structure (the other changes are in Table 1).
- On the laptop it stays **11.28 pp below the paper's reported 77.70 %**. The pre-registered hybrid closes part of the gap (71.75 %), and EEGNet+EA reaches 74.65 %. That baseline is above the EEGNet number in the paper's own comparison table (72.22 % SD [GaoSFEGAT26, Table 3]), which suggests our data pipeline is not handicapped.
- A05 is the outlier: 29.74 % for pretrain+FT, against 72.92 % in the paper. Its session-E predictions collapse onto one class: 266 of 288 trials are predicted as feet (SELECT).
- The scratch hybrid scores higher (73.95 %) than the pre-registered hybrid, but the rule chose pretrain+FT on session-T CV, so 71.75 % is the reported number.

**Reading (GPU, Tables 1b, 2b and 2c).**
- **The GPU ensemble and hybrid are above the paper:** 79.89 % (5-seed ensemble, pre-registered by rule R2) and 79.97 % (hybrid: the CPU fusion rule, not part of the GPU pre-registration) against 77.70 %, i.e. +2.19 and +2.27 pp. The hybrid is above the paper on A01, A03, A04, A07, A08 and A09, and below it on A02 (−1.40 pp), A05 (−1.40) and A06 (−10.08).
- **The difference is not statistically significant.** With 9 subjects, Wilcoxon p = 0.250 for the hybrid and 0.301 for the ensemble (Table 2c, uncorrected). The paper's 77.70 % lies below the Wilson interval of the hybrid's pooled accuracy (78.39-81.47 %), but that interval ignores the sampling of subjects.
- **A single model is still below the paper:** 75.24 % (−2.46 pp; single seeds 73.61-76.35 %). The paper does not say whether its 77.70 % comes from one model per subject, a mean over runs or a best run, so the single-model row is the conservative comparison. A 5-seed ensemble costs five times the training and inference compute.
- **The gain does not come from the graph.** The published ATCNet, trained with exactly our pipeline (EA, crops, AdamW recipe, last epoch), reaches 76.46 % as a single model and the same 79.89 % as a 5-seed ensemble, and the ablations agree (§6.3). What lifts our numbers above the paper is the pipeline, the temporal-attention branch, seed ensembling and the fusion with FB-TS. Under this stricter protocol, ATCNet scores below the 85.38 % of its own paper, which selected on session E [Altaheri22]. The same fusion applied to ATCNet gives 80.28 %, the highest SD number in this report (not pre-registered).
- **More compute closed the CPU gap.** The hybrid rose from 71.75 % (CPU, pre-registered) to 79.97 % (GPU, same rule). A05, whose CPU predictions had collapsed onto one class, reaches 62.63 % with a single model and 71.52 % with the hybrid.
- **Pretrain+FT did not help on the GPU** (T-CV 75.50 % vs 76.58 %; T → E 74.91 % vs 75.24 %), the opposite of the CPU result, so rule R4 made from-scratch training the headline.

### 6.2 Subject-independent decoding (LOSO)

*Table 3. LOSO accuracy (%): train on the other 8 subjects, test on the held-out subject's session E.*

| Model | A01 | A02 | A03 | A04 | A05 | A06 | A07 | A08 | A09 | Mean |
|---|---|---|---|---|---|---|---|---|---|---|
| SFE-GAT, paper (reported) | 70.14 | 52.08 | 77.43 | 67.71 | 55.21 | 56.94 | 74.31 | 79.17 | 66.32 | **66.59** |
| SFE-GAT+ (`plus_recon`, seed 0) | 65.62 | 32.29 | 72.56 | 36.45 | 25.34 | 37.15 | 36.80 | 61.80 | 64.58 | 48.07 |
| EEGNet+EA (seed 0) | 72.22 | 33.68 | 72.22 | 42.01 | 32.29 | 40.62 | 45.83 | 70.48 | 67.36 | 52.97 |
| GPU: ATC-dual SFE-GAT+ (seed 0) | 70.48 | 35.76 | 75.69 | 42.01 | 34.02 | 48.95 | 36.45 | 72.22 | 65.97 | **53.51** (1387/2592) |
| GPU: ATCNet (baseline, seed 0) | 71.87 | 33.68 | 78.81 | 35.41 | 39.58 | 40.62 | 42.36 | 65.97 | 66.66 | 52.77 (1368/2592) |
| GPU: EEGNet+EA (baseline, seed 0) | 72.91 | 31.25 | 68.05 | 39.23 | 35.06 | 39.93 | 50.69 | 69.79 | 60.76 | 51.96 (1347/2592) |

Our CPU LOSO models were trained for 30 epochs (60 for EEGNet): SFE-GAT+ is 18.52 pp and EEGNet+EA 13.62 pp below the paper's 66.59 %. On the GPU (60 epochs, rule R3), ATC-dual SFE-GAT+ is the best LOSO model at 53.51 %. That is still 13.08 pp below the paper; it is above the paper on only 1 of 9 subjects, and the Wilcoxon p is 0.008 (post-hoc, uncorrected). More compute did not close the cross-subject gap, and neither did the second GPU run's longer training, 3-seed ensembles and AdaBN (at best 56.79 %, §6.8). §6.7 reports the attempts to raise single-trial LOSO accuracy and the closed loop for a brand-new user; §6.8 measures how much calibration data from the new user closes the gap.

### 6.3 Ablations

*Table 4. Ablations (SD accuracy, %).*

| Variant (SD, seed 0 unless stated) | Mean SD accuracy |
|---|---|
| SFE-GAT+ `plus_recon` (reference, seed 0) | 64.31 |
| `plus` without GAE reconstruction loss (session-T CV fold 0) | 63.11 (vs 68.67 with it) |
| `plus` with mean-pool readout (the paper's readout) | 63.69 |
| `plus` without Euclidean Alignment | **43.05** |

- **EA is the single most important change.** Removing it costs about 20 pp on session E.
- **The trainable evolution helps.** The GAE loss adds 5.55 pp on session-T CV (36 of 648 trials).
- **Mean pooling vs flatten readout:** within 1 pp in this comparison.
- **Caveat.** The mean-pool and no-EA ablations were run on the `plus` configuration (no GAE loss), whose own SD number was not run. Their difference from the reference therefore mixes two factors. The pre-registered GPU ablations below do not have this problem.

*Table 4b. Pre-registered GPU ablations of ATC-dual SFE-GAT+ (rule R5; SD, seeds 0-2, 7776 test trials each). Δ = ablated − full model; the component's contribution (full − ablated) is floored, so no component's benefit is overstated.*

| Variant | Mean SD accuracy (3 seeds) | Seeds 0 / 1 / 2 | Δ vs full (pp) | 3-seed ensemble |
|---|---|---|---|---|
| Full model (seeds 0-2 of Table 2b) | 75.30 (5856/7776) | 76.35 / 73.61 / 75.96 | — | 78.97 |
| No evolution blocks (≈ the paper's FE-GAT) | 75.02 (5834/7776) | 75.77 / 74.15 / 75.15 | −0.28 | 78.27 |
| No GAE reconstruction loss | 74.58 (5800/7776) | 75.69 / 74.15 / 73.91 | −0.72 | 78.12 |
| No Euclidean Alignment | 66.03 (5135/7776) | 66.20 / 66.82 / 65.08 | **−9.27** | 68.75 |
| Mean-pool readout (the paper's) | 76.01 (5911/7776) | 75.61 / 76.23 / 76.19 | +0.71 | 78.78 |
| Node-permuted PLV graph (≈ the paper's R-GAT) | 72.44 (5633/7776) | 71.83 / 73.57 / 71.91 | **−2.86** | 75.38 |
| No graph edges (and no evolution) | 76.08 (5916/7776) | 76.00 / 76.31 / 75.92 | +0.78 | 78.89 |

**Reading (GPU ablations).**
- **EA is again the largest single factor:** −9.27 pp without it.
- **A wrong graph hurts:** the node-permuted PLV graph costs 2.86 pp, and even its best seed (73.57 %) is below the full model's worst seed (73.61 %; one trial apart), so the graph branch does use the PLV topology it is given.
- **But no graph is as good as the right graph.** Removing the graph edges altogether (+0.78 pp), removing the evolution blocks (−0.28 pp), dropping the GAE loss (−0.72 pp) or using the paper's mean readout (+0.71 pp) all change accuracy by less than 1 pp, inside the seed-to-seed range (single seeds of the full model span 73.61-76.35 %). In this dual model the ATCNet branch carries the accuracy, consistent with ATCNet alone (Table 2b). The CPU result that the trainable evolution helps (+5.55 pp on T-CV, `plus` without an ATCNet branch) does not carry over once a strong temporal-attention branch is present.

### 6.4 ErrP detector (BNCI 013-2015, cross-session)

*Table 5. Threshold fixed on session 1; scored once on session 2 (docs/errp.md, run `errp-B-slda-20261014-160835-36b562d0`).*

| ErrP subject | TPR | FPR | S2 AUC |
|---|---|---|---|
| S01 | 0.760 | 0.114 | 0.890 |
| S02 † | 0.744 | 0.211 | 0.847 |
| S03 | 0.685 | 0.109 | 0.867 |
| S04 † | 0.509 | 0.261 | 0.668 |
| S05 | 0.532 | 0.302 | 0.693 |
| S06 | 0.760 | 0.469 | 0.713 |
| Mean | 0.665 | 0.244 | 0.780 |

† S2 data of these subjects were viewed during design (see the contamination ledger in docs/errp.md). Mean cross-session balanced accuracy is 0.710, close to the balanced accuracy of about 69.5 % implied by the cross-session TNR (75.81 %) and TPR (63.21 %) that [Chavarriaga10] report with a different protocol (the 69.5 % is our arithmetic).

### 6.5 ErrP-gated bias adaptation (simulated ErrP outcomes)

*Table 6. Prequential session-E accuracy (%), mean over 6 ErrP pairings, η = 0.05. CPU decoders: run `20261206-120900-closedloop-main`; GPU decoders (5-seed ensembles; post-hoc decoder input, same protocol): run `20261207-044120-closedloop-gpu`. Per-subject columns are ErrP-gated.*

| Decoder | A01 | A02 | A03 | A04 | A05 | A06 | A07 | A08 | A09 | No adaptation | **ErrP-gated** | True labels (reference) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FB-TS+LR+EA | 77.08 | 48.32 | 84.43 | 59.78 | 56.30 | 47.62 | 78.93 | 82.92 | 79.28 | 68.67 | **68.29** | 68.40 |
| EEGNet+EA | 84.37 | 59.66 | 92.36 | 67.18 | 57.81 | 52.54 | 87.55 | 85.41 | 88.13 | 74.65 | **75.00** | 75.11 |
| SFE-GAT+ scratch (ens.) | 83.96 | 53.87 | 91.43 | 61.57 | 40.50 | 49.65 | 76.04 | 80.84 | 79.28 | 67.12 | **68.57** | 68.71 |
| SFE-GAT+ pretrain+FT (ens.) | 84.83 | 55.09 | 89.75 | 53.93 | 37.32 | 51.33 | 84.02 | 79.97 | 79.05 | 66.31 | **68.37** | 68.90 |
| Hybrid (FT ⊕ FB-TS) | 88.25 | 55.09 | 92.47 | 62.61 | 52.60 | 56.01 | 90.56 | 84.31 | 83.39 | 71.75 | **73.92** | 73.95 |
| GPU: ATC-dual SFE-GAT+ (ens.) | 91.20 | 59.83 | 92.36 | 75.40 | 71.23 | 64.23 | 94.73 | 86.16 | 87.67 | 79.89 | **80.31** | 80.13 |
| GPU: ATCNet (ens.; baseline) | 90.39 | 61.22 | 91.43 | 79.80 | 72.39 | 61.92 | 93.75 | 89.00 | 86.92 | 79.89 | **80.76** | 81.09 |
| GPU: hybrid (ATC-dual ⊕ FB-TS) | 90.33 | 59.72 | 92.12 | 73.32 | 72.39 | 61.34 | 94.15 | 88.94 | 87.44 | 79.97 | **79.97** | 79.70 |

Sensitivity of the ErrP-gated mean to η (0.02 / 0.05 / 0.1): hybrid 73.32 / 73.92 / 73.82; pretrain+FT 67.51 / 68.37 / 68.82; EEGNet 75.02 / 75.00 / 74.74; GPU ATC-dual 80.07 / 80.31 / 80.45; GPU ATCNet 80.58 / 80.76 / 80.90; GPU hybrid 79.86 / 79.97 / 79.75.

*Table 6b. POST-HOC baselines (not pre-registered), added after the main run because of the [Zeyl16a] caution: the same bias update, but labelled by the decoder's own argmax with no ErrP (run `20261206-122132-closedloop-adapt-baselines`).*

| Decoder | None | Self-training, every trial | Self-training, only if max p > 0.5 | ErrP-gated | True labels |
|---|---|---|---|---|---|
| FB-TS+LR+EA | 68.67 | 68.24 | 68.05 | 68.29 | 68.40 |
| EEGNet+EA | 74.65 | 72.33 | 73.14 | 75.00 | 75.11 |
| SFE-GAT+ scratch (ens.) | 67.12 | 65.43 | 64.89 | 68.57 | 68.71 |
| SFE-GAT+ pretrain+FT (ens.) | 66.31 | 66.28 | 66.08 | 68.37 | 68.90 |
| Hybrid (FT ⊕ FB-TS) | 71.75 | 70.52 | 70.71 | 73.92 | 73.95 |

Self-training on the decoder's own outputs reinforces its bias and lowers accuracy for every decoder. The ErrP labels are what make the bias adaptation work here. This differs from [Zeyl16a], who studied P300 classifier retraining rather than bias adaptation under session shift.

![Adaptation](figures/fig3_adaptation.png)

*Figure 3. ErrP-gated bias adaptation. Gains are floored. The dashed line is the paper's open-loop SFE-GAT number, for orientation only: the protocols differ.*

**Reading.**
- ErrP-gated bias adaptation adds **+2.16 pp to the CPU hybrid** (71.75 → 73.92) and +2.05 pp to SFE-GAT+ pretrain+FT (gains are floored differences of the unrounded means).
- Most of the gain comes from A05 (hybrid 35.41 → 52.60), whose problem is a class bias.
- Noisy ErrP labels lose almost nothing compared with true labels (73.92 vs 73.95).
- The already well-calibrated FB-TS model loses 0.38 pp, so adaptation is not free.
- **For the GPU decoders the gain is small or zero:** +0.41 pp for ATC-dual SFE-GAT+ (79.89 → 80.31), +0.86 pp for ATCNet, and 0.00 for the GPU hybrid, whose true-label reference is even lower (79.70). Bias adaptation repairs biased decoders (A05 on the CPU) and does little for well-calibrated ones.
- All of these numbers rely on simulated ErrP outcomes.

### 6.6 Closed-loop simulation (main result; SIMULATION with real posteriors and real ErrP rates)

*Table 7. λ = 0.5; mean of 9 subjects × 6 ErrP pairings (run `20261206-120900-closedloop-main`). Upper block: hybrid decoder; lower block: SFE-GAT+ pretrain+FT.*

| Condition (Hybrid FT ⊕ FB-TS) | Goal success % | Committed token errors % | MI trials / goal | s / goal | Goals / min | Wrong actions / 100 goals | False rollbacks / 100 goals |
|---|---|---|---|---|---|---|---|
| C0 decoder only (open loop; paper setting) | 85.02 | 32.87 | 12.24 | 55.11 | 1.19 | 18.33 | 0.00 |
| C1 + Bayesian intent inference, uniform prior | 89.08 | 25.89 | 9.64 | 43.41 | 1.67 | 16.39 | 0.00 |
| C2 + CogLign KG goal prior | 89.78 | 23.85 | 8.80 | 39.61 | **1.77** | 25.58 | 0.00 |
| C3 decoder + ErrP rollback | 88.11 | **10.82** | 12.72 | 69.98 | 0.91 | **9.41** | 29.93 |
| C4 decoder + ErrP rollback + 2nd-best | 92.58 | 17.82 | 11.16 | 65.84 | 0.96 | 14.21 | 30.45 |
| **C5 full SilentAssist-CL** | **95.80** | 13.84 | 9.26 | 54.12 | 1.18 | 13.47 | 33.19 |

| Condition (SFE-GAT+ pretrain+FT) | Goal success % | Committed token errors % | MI trials / goal | s / goal | Goals / min | Wrong actions / 100 goals | False rollbacks / 100 goals |
|---|---|---|---|---|---|---|---|
| C0 decoder only (open loop; paper setting) | 76.92 | 38.84 | 14.36 | 64.66 | 0.97 | 26.13 | 0.00 |
| C1 + Bayesian intent inference, uniform prior | 85.37 | 31.78 | 11.13 | 50.12 | 1.45 | 23.91 | 0.00 |
| C2 + CogLign KG goal prior | 86.21 | 29.63 | 10.14 | 45.64 | 1.56 | 34.34 | 0.00 |
| C3 decoder + ErrP rollback | 82.44 | 12.92 | 14.44 | 79.43 | 0.78 | 11.33 | 27.62 |
| C4 decoder + ErrP rollback + 2nd-best | 86.38 | 21.28 | 12.75 | 75.72 | 0.83 | 22.23 | 26.84 |
| **C5 full SilentAssist-CL** | **90.82** | 17.25 | 10.46 | 61.69 | 1.07 | 26.37 | 29.47 |

*Table 7b. The same pre-registered protocol with the GPU hybrid. Its settings were copied unchanged into `research/configs/closedloop_gpu.yaml` (only the decoder list differs). POST-HOC decoder input: these decoders did not exist when the protocol was fixed (run `20261207-044120-closedloop-gpu`).*

| Condition (GPU hybrid: ATC-dual SFE-GAT+ ⊕ FB-TS) | Goal success % | Committed token errors % | MI trials / goal | s / goal | Goals / min | Wrong actions / 100 goals | False rollbacks / 100 goals |
|---|---|---|---|---|---|---|---|
| C0 decoder only (open loop; paper setting) | 96.52 | 19.74 | 8.97 | 40.39 | 1.61 | 6.84 | 0.00 |
| C1 + Bayesian intent inference, uniform prior | **99.23** | 13.19 | 6.79 | 30.58 | 2.03 | 6.83 | 0.00 |
| C2 + CogLign KG goal prior | 98.93 | 11.64 | 6.50 | 29.26 | **2.09** | 8.86 | 0.00 |
| C3 decoder + ErrP rollback | 97.22 | **6.61** | 10.24 | 56.34 | 1.14 | **2.50** | 34.38 |
| C4 decoder + ErrP rollback + 2nd-best | 96.04 | 14.55 | 10.15 | 59.41 | 1.07 | 6.66 | 32.49 |
| **C5 full SilentAssist-CL** | 98.35 | 10.93 | 8.53 | 49.53 | 1.28 | 5.91 | 34.09 |

![Closed loop](figures/fig4_closed_loop.png)

*Figure 4. Closed-loop condition ablation (λ = 0.5) for the CPU hybrid (71.75 % single-trial) and the GPU hybrid (79.97 %). Exact values are in Tables 7 and 7b.*

*Table 8. Open loop (C0) vs full SilentAssist-CL (C5) for every decoder (λ = 0.5).*

| Decoder | Single-trial E acc. | Success C0 → C5 | Wrong actions / 100: C0 → C5 | Goals / min: C0 → C5 | Committed token errors: C0 → C5 |
|---|---|---|---|---|---|
| FB-TS+LR+EA | 68.67 | 86.65 → 97.05 | 19.06 → 11.24 | 1.04 → 1.17 | 32.24 → 13.58 |
| EEGNet+EA | 74.65 | 85.00 → 98.08 | 6.37 → 6.18 | 1.34 → 1.21 | 27.27 → 12.45 |
| SFE-GAT+ scratch (ens.) | 67.12 | 75.12 → 93.52 | 16.55 → 17.76 | 0.95 → 1.08 | 35.82 → 15.51 |
| SFE-GAT+ pretrain+FT (ens.) | 66.31 | 76.92 → 90.82 | 26.13 → 26.37 | 0.97 → 1.07 | 38.84 → 17.25 |
| Hybrid (FT ⊕ FB-TS) | 71.75 | 85.02 → 95.80 | 18.33 → 13.47 | 1.19 → 1.18 | 32.87 → 13.84 |
| GPU: ATC-dual SFE-GAT+ (ens.) | 79.89 | 96.94 → 98.46 | 6.08 → 6.33 | 1.64 → 1.30 | 19.22 → 10.84 |
| GPU: ATCNet (ens.; baseline) | 79.89 | 96.51 → 98.56 | 6.56 → 6.28 | 1.68 → 1.29 | 18.72 → 10.97 |
| GPU: hybrid (ATC-dual ⊕ FB-TS) | 79.97 | 96.52 → 98.35 | 6.84 → 5.91 | 1.61 → 1.28 | 19.74 → 10.93 |

*Table 9. Sensitivity to λ (hybrid): goal success % / wrong actions per 100 goals / goals per min.*

| Condition | λ = 0 | λ = 0.5 | λ = 1 |
|---|---|---|---|
| C0 | 85.09 / 18.47 / 1.20 | 85.02 / 18.33 / 1.19 | 84.51 / 19.12 / 1.17 |
| C1 | 89.60 / 14.74 / 1.71 | 89.08 / 16.39 / 1.67 | 89.19 / 17.62 / 1.65 |
| C2 | 90.82 / 27.79 / 1.83 | 89.78 / 25.58 / 1.77 | 90.16 / 32.46 / 1.72 |
| C5 | 95.72 / 13.17 / 1.22 | 95.80 / 13.47 / 1.18 | 96.11 / 13.37 / 1.17 |

*Table 10. POST-HOC diagnostics (not pre-registered), hybrid, λ = 0.5 (run `*-closedloop-diagnostics`).*

| Case | Goal success % | Wrong actions / 100 | Goals / min | False rollbacks / 100 | Committed token errors % |
|---|---|---|---|---|---|
| C2 as pre-registered | 89.78 | 25.58 | 1.77 | 0.00 | 23.85 |
| C2 with the KG history frozen | 91.52 | 22.71 | 1.76 | 0.00 | 23.43 |
| C5, ErrP detector S01 (FPR 0.114) | 98.61 | 6.33 | 1.58 | 12.00 | 7.07 |
| C5, ErrP detector S03 (FPR 0.109) | 98.00 | 9.00 | 1.56 | 11.27 | 8.82 |
| C5, ErrP detector S02 (FPR 0.211) | 98.22 | 8.05 | 1.31 | 26.83 | 9.99 |
| C5, ErrP detector S04 (FPR 0.261) | 93.72 | 21.27 | 0.98 | 31.50 | 21.32 |
| C5, ErrP detector S05 (FPR 0.302) | 93.66 | 22.05 | 0.91 | 39.00 | 21.73 |
| C5, ErrP detector S06 (FPR 0.469) | 92.61 | 14.11 | 0.74 | 78.55 | 14.14 |
| C5, perfect ErrP detector (TPR 1, FPR 0) | 100.00 | 0.00 | 2.04 | 0.00 | 0.00 |

*Table 10b. POST-HOC diagnostics with the GPU hybrid, λ = 0.5 (run `20261207-044322-closedloop-diagnostics-gpu`).*

| Case | Goal success % | Wrong actions / 100 | Goals / min | False rollbacks / 100 | Committed token errors % |
|---|---|---|---|---|---|
| C0 open loop (Table 7b) | 96.52 | 6.84 | 1.61 | 0.00 | 19.74 |
| C2 as pre-registered | 98.93 | 8.86 | 2.09 | 0.00 | 11.64 |
| C2 with the KG history frozen | 99.39 | 7.96 | 2.10 | 0.00 | 11.43 |
| C5, ErrP detector S01 (FPR 0.114) | 99.55 | 2.22 | 1.67 | 12.44 | 5.36 |
| C5, ErrP detector S03 (FPR 0.109) | 99.33 | 3.38 | 1.63 | 13.11 | 6.26 |
| C5, ErrP detector S02 (FPR 0.211) | 99.33 | 3.55 | 1.42 | 26.61 | 7.69 |
| C5, ErrP detector S04 (FPR 0.261) | 98.16 | 8.83 | 1.11 | 32.66 | 16.73 |
| C5, ErrP detector S05 (FPR 0.302) | 97.33 | 9.00 | 1.02 | 41.61 | 17.24 |
| C5, ErrP detector S06 (FPR 0.469) | 96.38 | 8.50 | 0.79 | 78.11 | 12.30 |
| C5, perfect ErrP detector (TPR 1, FPR 0) | 100.00 | 0.00 | 2.08 | 0.00 | 0.00 |

**Reading.**
1. **The full loop raises goal success for every decoder.** For the hybrid, goal success rises from 85.02 % to 95.80 % and committed token errors fall from 32.87 % to 13.84 %; MI trials per goal drop from 12.24 to 9.26. For the hybrid the gain is largest for the weakest subjects: per-subject success at C0 → C5 is A05 31.75 → 79.50 %, A04 72.66 → 98.16 % and A06 79.83 → 97.91 %. Across the five CPU decoders, success rises by 10.39 to 18.40 pp (Table 8), and the between-subject SD of goal success falls (FB-TS 12.53 → 1.86, EEGNet 29.31 → 1.28, SFE-GAT+ scratch 28.65 → 10.50, pretrain+FT 29.05 → 17.85, hybrid 22.31 → 6.23 points). Wrong actions fall for FB-TS, EEGNet and the hybrid, but not for the two pure SFE-GAT+ decoders (point 6). Among the GPU decoders they fall for ATCNet (6.56 → 6.28) and the GPU hybrid (6.84 → 5.91) but rise slightly for ATC-dual SFE-GAT+ (6.08 → 6.33).
2. **Most of the knowledge gain is the interface structure, not habit.** Sequential Bayesian intent inference with a uniform prior (C1) already gives most of the throughput gain: 1.19 → 1.67 goals/min for the hybrid. The KG prior (C2) adds a little more (1.77). It hardly depends on λ (Table 9), so the habit term contributes little in this simulated home.
3. **A KG prior without ErrP increases wrong actions** (hybrid 16.39 → 25.58 per 100 goals). Freezing the KG history removes only part of this increase (22.71, Table 10). Our interpretation of the rest, not tested by a separate diagnostic: the prior pushes SELECT on plausible but wrong items when the decoder is unsure. Knowledge priors therefore need an error signal. With ErrP (C5), wrong actions fall to 13.47.
4. **ErrP rollback alone (C3) is the safest but the slowest option:** 9.41 wrong actions per 100 goals, but 0.91 goals/min. With a mean FPR of 0.244, about 30 correct actions per 100 goals are rolled back by mistake.
5. **Detector quality decides whether the loop pays off** (Table 10). With the two detectors whose FPR is about 0.11 (S01, S03), the full loop beats open loop for the hybrid on success (98.00-98.61 % vs 85.02 %), wrong actions (6.33-9.00 vs 18.33 per 100 goals), committed token errors (7.07-8.82 % vs 32.87 %) and throughput (1.56-1.58 vs 1.19 goals/min); the price is 11.27-12.00 false rollbacks per 100 goals. S02 (FPR 0.211) also beats open loop on these four metrics (98.22 %, 8.05, 9.99 %, 1.31 goals/min), but its session 2 was viewed during the ErrP design. With the weaker detectors (S04-S06), wrong actions or throughput are worse than open loop. ADR 0002 already flagged that auto-rollback is not worth it for every user. A perfect detector would give 100 % success at 2.04 goals/min.
6. **The graph decoder benefits too, but its wrong-action count does not fall** (26.13 → 26.37 per 100 goals). For A05 its session-E predictions have collapsed onto one class (SELECT; 29.51 % accuracy), so the loop often executes wrong items: A05's wrong actions rise from 81.91 to 141.33 per 100 goals while its success rises from 15.75 % to 43.58 %. This argues for the hybrid as the deployed decoder.
7. **With the GPU hybrid, the loop's role shifts from rescue to safety** (Tables 7b, 8 and 10b; post-hoc decoder input).
   - Open loop is already strong: 96.52 % goal success, 6.84 wrong actions per 100 goals, 1.61 goals/min.
   - Bayesian intent inference and the KG prior still raise throughput by 25-29 % (2.03 and 2.09 goals/min) and goal success to 99.23 % and 98.93 %. The KG prior again adds wrong actions (6.83 → 8.86 per 100 goals).
   - With the two best ErrP detectors (S01, S03; post-hoc, Table 10b), the full loop reaches 99.33-99.55 % goal success and cuts wrong actions by 50-67 % (to 2.22-3.38 per 100 goals) at the same or slightly higher speed than open loop (1.63-1.67 goals/min), at 12.44-13.11 false rollbacks per 100 goals.
   - Averaged over all six detectors (the pre-registered C5), the loop is slower than open loop (1.28 vs 1.61 goals/min) and helps mainly the weakest subjects: A02 and A06 lose more than half of their wrong actions (19.83 → 7.66 and 25.50 → 12.00 per 100 goals), and A04's goal success rises from 84.75 % to 98.25 %. For 7 of 9 subjects wrong actions rise slightly (e.g. A03 0.00 → 4.25) and for 6 of 9 goal success falls slightly; the mean improves (6.84 → 5.91) because A02 and A06 improve so much. Bayesian intent inference alone (C1) gives higher success (99.23 %) and speed (2.03 goals/min) than this six-detector average. The better the decoder, the more the per-user ErrP mode gate matters.
   - The between-subject SD of goal success falls from 5.12 to 0.44 points, partly because the best subjects lose a little.

### 6.7 Calibration-free use: a brand-new user (LOSO decoders)

These analyses were added after the first draft. They were pre-registered in `research/configs/loso_boost.yaml`, saved at 13:35 (file time; its header says "~13:50" by mistake), seconds before the run `20261206-133528-loso-boost` started and before any of these numbers existed. In v2 the same analyses were applied to the GPU LOSO models (Tables 11b-12b), and §6.8 applies them to the second GPU run, which adds few-shot calibration.

A new user has no calibration session, so the decoder has to be trained on other people (LOSO). We tried three ways to raise single-trial LOSO accuracy:
- cross-subject Riemannian models with per-session EA;
- the pre-registered hybrid rule;
- ErrP-gated bias adaptation.

We then ran the closed loop with every LOSO decoder. LOSO posteriors are used with temperature 1, because a new user has no data to calibrate on.

*Table 11. Single-trial LOSO accuracy (%) on the held-out subject's session E, with ErrP-gated bias adaptation (simulated ErrP outcomes, η = 0.05) and the true-label reference.*

| Decoder (LOSO) | A01 | A02 | A03 | A04 | A05 | A06 | A07 | A08 | A09 | Mean | ErrP-gated | True labels |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SFE-GAT+ | 65.62 | 32.29 | 72.56 | 36.45 | 25.34 | 37.15 | 36.80 | 61.80 | 64.58 | **48.07** (1246/2592) | 49.65 | 50.27 |
| EEGNet+EA | 72.22 | 33.68 | 72.22 | 42.01 | 32.29 | 40.62 | 45.83 | 70.48 | 67.36 | **52.97** (1373/2592) | 53.26 | 54.86 |
| TS+LR+EA | 63.88 | 32.63 | 75.69 | 43.05 | 32.29 | 39.58 | 51.73 | 68.40 | 59.37 | **51.85** (1344/2592) | 52.23 | 52.04 |
| FB-TS+LR+EA | 56.94 | 30.55 | 53.81 | 36.11 | 34.37 | 44.44 | 37.50 | 50.69 | 52.43 | **44.09** (1143/2592) | 43.85 | 44.05 |
| Hybrid SFE-GAT+ + FB-TS | 63.54 | 30.20 | 63.54 | 36.80 | 27.43 | 44.09 | 37.84 | 59.37 | 56.94 | **46.64** (1209/2592) | 48.11 | 47.41 |

*Table 11b. The same pre-registered analyses (L1-L4, `configs/loso_boost.yaml`, planned before the GPU run) applied to the GPU LOSO models (run `20261207-044410-loso-boost-gpu`). TS+LR+EA and FB-TS+LR+EA do not depend on the GPU and are unchanged from Table 11.*

| Decoder (GPU LOSO) | A01 | A02 | A03 | A04 | A05 | A06 | A07 | A08 | A09 | Mean | ErrP-gated | True labels |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ATC-dual SFE-GAT+ | 70.48 | 35.76 | 75.69 | 42.01 | 34.02 | 48.95 | 36.45 | 72.22 | 65.97 | **53.51** (1387/2592) | **55.27** | 55.82 |
| ATCNet+EA (baseline) | 71.87 | 33.68 | 78.81 | 35.41 | 39.58 | 40.62 | 42.36 | 65.97 | 66.66 | **52.77** (1368/2592) | 54.08 | 54.20 |
| EEGNet+EA (baseline) | 72.91 | 31.25 | 68.05 | 39.23 | 35.06 | 39.93 | 50.69 | 69.79 | 60.76 | **51.96** (1347/2592) | 52.50 | 53.89 |
| Hybrid ATC-dual SFE-GAT+ + FB-TS | 64.23 | 31.94 | 64.23 | 40.62 | 34.02 | 45.48 | 38.54 | 62.50 | 54.16 | **48.41** (1255/2592) | 50.16 | 49.72 |

*Table 12. Closed loop with LOSO decoders (λ = 0.5; SIMULATION). Each cell: goal success % / wrong actions per 100 goals / goals per min / committed token errors %.*

| Decoder (LOSO) | C0 decoder only | C1 + Bayesian intent | C2 + KG prior | C5 full SilentAssist-CL |
|---|---|---|---|---|
| SFE-GAT+ | 33.77 / 40.46 / 0.29 / 59.64 | 57.88 / 74.00 / 0.70 / 49.95 | 61.63 / 211.68 / 0.78 / 48.66 | 78.85 / 38.25 / 0.74 / 24.17 |
| EEGNet+EA | 58.37 / 43.27 / 0.48 / 49.84 | 70.12 / 60.28 / 0.88 / 46.96 | 63.29 / 564.60 / 0.89 / 53.21 | 90.41 / 29.27 / 0.95 / 20.18 |
| TS+LR+EA | 47.57 / 36.26 / 0.45 / 51.80 | 74.11 / 66.87 / 0.91 / 44.85 | 75.89 / 199.74 / 1.00 / 43.17 | 89.91 / 27.28 / 0.92 / 19.98 |
| FB-TS+LR+EA | 38.58 / 52.33 / 0.23 / 57.56 | 57.88 / 72.12 / 0.42 / 52.70 | 61.21 / 86.56 / 0.46 / 51.54 | 78.10 / 26.53 / 0.56 / 26.38 |
| Hybrid SFE-GAT+ + FB-TS | 41.96 / 61.48 / 0.30 / 56.55 | 67.22 / 75.23 / 0.77 / 49.06 | 69.93 / 191.10 / 0.86 / 47.64 | 85.67 / 30.76 / 0.81 / 22.04 |

*Table 12b. Closed loop with the GPU LOSO models (λ = 0.5; SIMULATION). Each cell: goal success % / wrong actions per 100 goals / goals per min / committed token errors %.*

| Decoder (GPU LOSO) | C0 decoder only | C1 + Bayesian intent | C2 + KG prior | C5 full SilentAssist-CL |
|---|---|---|---|---|
| ATC-dual SFE-GAT+ | 48.21 / 71.72 / 0.43 / 54.78 | 65.87 / 93.53 / 0.81 / 50.82 | 70.12 / 272.33 / 0.88 / 49.00 | 86.54 / 33.55 / 0.84 / 21.90 |
| ATCNet+EA (baseline) | 44.70 / 41.16 / 0.42 / 55.67 | 65.95 / 106.12 / 0.81 / 48.83 | 69.41 / 264.51 / 0.89 / 46.49 | 85.47 / 27.83 / 0.81 / 21.46 |
| EEGNet+EA (baseline) | 46.64 / 25.82 / 0.34 / 53.22 | 71.40 / 55.72 / 0.84 / 45.00 | 68.35 / 413.04 / 0.89 / 49.47 | 89.34 / 33.76 / 0.93 / 20.53 |
| Hybrid ATC-dual SFE-GAT+ + FB-TS | 44.72 / 54.22 / 0.31 / 55.12 | 68.83 / 94.75 / 0.81 / 50.14 | 72.08 / 263.39 / 0.91 / 48.32 | 88.39 / 29.96 / 0.86 / 20.88 |

**Reading.**
1. **Single-trial LOSO accuracy did not improve.**
   - The cross-subject Riemannian models (TS+LR+EA 51.85 %, FB-TS+LR+EA 44.09 %) and the hybrid rule (46.64 %) are no better than EEGNet+EA (52.97 %).
   - The hybrid rule even lowers the graph decoder (48.07 → 46.64 %), because the filter-bank model transfers poorly across people.
   - ErrP-gated adaptation adds at most 1.58 pp (SFE-GAT+ 48.07 → 49.65 %).
   - The best CPU single-trial LOSO number is 53.26 % (EEGNet+EA with adaptation), still well below the paper's 66.59 % (item 5 gives the GPU models). Our CPU LOSO networks were trained for only 30 epochs (60 for EEGNet) on CPU.
2. **The closed loop makes calibration-free use workable.** Across all five CPU LOSO decoders (Table 12):
   - goal success rises from 33.77-58.37 % (C0) to 78.10-90.41 % (C5);
   - committed token errors more than halve (e.g. EEGNet+EA 49.84 → 20.18 %);
   - throughput about doubles or more (SFE-GAT+ 0.29 → 0.74, EEGNet+EA 0.48 → 0.95 goals/min);
   - wrong actions fall for every decoder (hybrid 61.48 → 30.76, FB-TS+LR+EA 52.33 → 26.53, but SFE-GAT+ only 40.46 → 38.25 per 100 goals).
3. **For uncalibrated users, a KG prior without ErrP is dangerous.** At C2, wrong actions reach 86.56-564.60 per 100 goals (EEGNet+EA: 564.60), against 36.26-61.48 at C0. With ErrP (C5) they fall to 26.53-38.25. This is the strongest evidence for the design rule in §8. Our interpretation: biased, uncalibrated posteriors plus the prior produce repeated plausible-but-wrong selections, and without ErrP every one of them enters the KG history.
4. These goal-level numbers are simulated and are not comparable with the paper's single-trial, open-loop LOSO accuracy (66.59 %).
5. **The GPU LOSO models raise single-trial LOSO accuracy only slightly** (Tables 11b-12b). ATC-dual SFE-GAT+ is the best single-trial LOSO decoder (53.51 %), and with ErrP-gated adaptation it reaches 55.27 %, the best single-trial LOSO number in this report that needs no true labels, still 11.32 pp below the paper's 66.59 %. The hybrid rule again lowers accuracy (48.41 %). In the closed loop, goal success rises from 44.70-48.21 % (C0) to 85.47-89.34 % (C5), and the KG prior without ErrP again multiplies wrong actions (263.39-413.04 per 100 goals at C2). At C5, wrong actions fall for three of the four GPU models but rise for EEGNet+EA (25.82 → 33.76 per 100 goals).


### 6.8 How much calibration does a new user need? (second GPU run)

§6.7 showed that decoders trained only on other people stay far below the paper. The second GPU run (§4.4; rules V1-V4 in `research/scripts/cloud_pipeline_v2.sh`, saved before the run) asks two questions: can longer training, seed ensembles and label-free adaptation close the gap, and how much of the new user's own labelled data does it take? Four models were trained LOSO with 3 seeds each:
- SFE-GAT+ (`plus_recon`, 30 epochs, as in the first run);
- a smaller SFE-GAT+ body with mixup (`small_recon_mix_long`, 60 epochs), because in our CPU LOSO run (§6.2) the graph model memorised its training subjects (training accuracy 97.3 %);
- EEGNet (200 epochs instead of 60, because it under-fitted in that run: training accuracy 69.1 %);
- ATCNet (200 epochs).

Each LOSO model was then tested on the new user's session E in three ways:
- **no calibration** (plain LOSO);
- **AdaBN** [Li18]: every BatchNorm layer re-estimates its statistics on the user's unlabelled session-E trials. No labels are used; this is the same transductive assumption as the per-session Euclidean Alignment used throughout this report;
- **few-shot calibration**: the LOSO model of the same seed is fine-tuned (50 epochs, learning rate 3 × 10⁻⁴) on k = 5, 10, 20 or 72 labelled trials per class, drawn at random from the user's own session T (k = 72 is all of T), and then tested on session E.

Session E chose nothing, and every model, seed and k is reported (V4). The analysis (`research/scripts/calibration_v2.py`, run `20261208-023433-calibration-v2`) re-checked all 648 logit files against the jobs' records, and an independent re-computation matched every accuracy and test.

**Three caveats.**
1. *Alignment.* Session T was aligned (EA) on all 288 of its trials, without labels, before the k calibration trials were drawn. A deployed system would have to align on the calibration trials alone; we did not test that.
2. *Ensembles.* Each seed drew its own k trials, so a 3-seed ensemble at k < 72 has seen more than k distinct trials per class: on average 13.94, 25.89 and 43.81 for k = 5, 10 and 20. We therefore lead with the single-model numbers (mean of 3 seeds). The ensembles are clean comparisons only at k = 0 and k = 72.
3. *Minutes.* These are estimates: 4k cued trials of 7.5-8 s each (fixation at 0 s, cue at 2 s, imagery until 6 s, then a short break whose length the dataset description does not state [Brunner08]), without set-up time or the breaks between runs. Upper bounds are rounded up.

*Table 13. A new user: session-E accuracy (%) after k labelled calibration trials per class from the user's own session T. Each cell: single model (mean of 3 seeds) / 3-seed ensemble, pooled over the 9 subjects. The paper reports 66.59 % (LOSO, no calibration) and 77.70 % (SD, all of session T).*

| Calibration from the new user | Minutes (estimate) | SFE-GAT+ | small SFE-GAT+ | EEGNet | ATCNet |
|---|---|---|---|---|---|
| none (LOSO) | 0 | 47.94 / 50.11 | 49.47 / 51.81 | 53.06 / 53.20 | 50.97 / 51.54 |
| none + AdaBN (unlabelled session-E trials) | 0 | 51.17 / 53.54 | 52.94 / 54.59 | 56.01 / **56.79** | 54.48 / 55.86 |
| k = 5 per class | 2.5-2.7 | 55.96 / 60.37 † | 58.10 / 61.34 † | 56.44 / 57.79 † | 57.36 / 61.57 † |
| k = 10 per class | 5.0-5.4 | 59.15 / 63.73 † | 59.86 / 63.58 † | 58.05 / 58.95 † | 61.85 / 65.43 † |
| k = 20 per class | 10.0-10.7 | 61.61 / 65.66 † | 63.85 / 67.16 † | 60.66 / 62.03 † | **66.31** / 70.13 † |
| k = 72 per class (all of T) | 36.0-38.4 | 68.33 / 70.94 | 70.46 / 73.14 | 67.52 / 68.71 | 75.37 / **77.70** (2014/2592) |

† The ensemble saw more than k distinct trials per class (caveat 2).

![New-user calibration](figures/fig5_calibration.png)

*Figure 5. A new user (second GPU run). (a) Session-E accuracy against the number of labelled calibration trials per class (single models, mean of 3 seeds; bars: range over the seeds; open markers: AdaBN, no labels). The x axis is ordinal, not to scale. (b) The closed loop with the same single models (SIMULATION; λ = 0.5, temperature 1; mean over 3 seeds, 9 subjects and 6 ErrP pairings; colours as in (a)): solid lines and filled markers, full SilentAssist-CL (C5); dashed lines and open markers, decoder only (C0). Exact values are in Tables 13 and 15.*

*Table 14. Against the paper (post-hoc; exact two-sided Wilcoxon test over the 9 subjects, uncorrected, p rounded up). Each cell: mean difference from the paper in pp (floored) · subjects above the paper · p.*

| Comparison | Paper reference | SFE-GAT+ | small SFE-GAT+ | EEGNet | ATCNet |
|---|---|---|---|---|---|
| none (LOSO), single model | LOSO 66.59 | −18.65 · 0/9 · 0.004 | −17.12 · 1/9 · 0.012 | −13.53 · 1/9 · 0.012 | −15.62 · 2/9 · 0.020 |
| none + AdaBN, 3-seed ensemble | LOSO 66.59 | −13.05 · 0/9 · 0.004 | −12.00 · 2/9 · 0.020 | −9.80 · 3/9 · 0.055 | −10.73 · 3/9 · 0.055 |
| k = 20, single model (context only ‡) | LOSO 66.59 | −4.98 · 3/9 · 0.360 | −2.74 · 3/9 · 0.426 | −5.93 · 3/9 · 0.129 | −0.28 · 4/9 · 1.000 |
| k = 72, single model | SD 77.70 | −9.37 · 2/9 · 0.028 | −7.25 · 3/9 · 0.075 | −10.18 · 2/9 · 0.028 | −2.33 · 5/9 · 0.571 |
| k = 72, 3-seed ensemble | SD 77.70 | −6.76 · 3/9 · 0.165 | −4.56 · 3/9 · 0.360 | −9.00 · 2/9 · 0.055 | −0.01 · 6/9 · 0.653 |

‡ Not like for like: the paper's LOSO uses no labelled trial of the new user; k = 20 uses 80.

*Table 15. Closed loop with the second-run decoders (SIMULATION; λ = 0.5, temperature 1; single models, mean over 3 seeds × 9 subjects × 6 ErrP pairings). Each cell: goal success % in open loop (C0) → with the full SilentAssist-CL (C5); then wrong actions per 100 goals, C0 → C5. For the no-calibration rows (LOSO, AdaBN) this is the pre-registered L3-L4 analysis of §6.7, averaged over the 3 seeds (seed 0 alone is stored too); for the few-shot rows it is post-hoc. C1, C2, speed and committed token errors are in the run's `report.md`.*

| Calibration from the new user | SFE-GAT+ | small SFE-GAT+ | EEGNet | ATCNet |
|---|---|---|---|---|
| none (LOSO) | 41.15 → 81.14; 56.53 → 38.73 | 33.41 → 82.93; 49.77 → 37.12 | 50.83 → 88.60; 47.05 → 35.26 | 41.50 → 79.38; 61.96 → 33.27 |
| none + AdaBN | 51.02 → 87.86; 52.52 → 29.73 | 48.45 → 91.20; 38.88 → 24.84 | 53.56 → 91.21; 29.80 → 25.54 | 52.70 → 88.67; 34.76 → 23.76 |
| k = 5 per class | 63.27 → 88.58; 44.33 → 29.22 | 64.97 → 90.22; 34.94 → 26.74 | 65.39 → 91.54; 44.21 → 30.58 | 62.19 → 90.38; 28.85 → 18.76 |
| k = 10 per class | 67.83 → 90.70; 40.90 → 26.75 | 66.66 → 90.85; 32.30 → 23.25 | 65.66 → 92.91; 41.60 → 26.63 | 65.91 → 92.39; 21.29 → 16.09 |
| k = 20 per class | 75.12 → 91.36; 35.08 → 24.16 | 74.13 → 93.01; 27.89 → 21.98 | 71.00 → 93.69; 33.77 → 24.29 | 77.89 → 94.82; 14.34 → 10.80 |
| k = 72 per class (all of T) | 85.08 → 93.43; 27.26 → 17.42 | 85.90 → 94.74; 20.29 → 17.82 | 83.22 → 95.86; 25.62 → 17.85 | 89.65 → 97.81; 10.61 → 7.94 |

**Reading.**
1. **Without calibration, the gap to the paper remains.** Longer training and three seeds did not lift LOSO: the best single model (EEGNet, 200 epochs) reaches 53.06 %, no better than the first run's best (53.51 %). AdaBN, which needs no labels, adds 2.95-3.51 pp to each of the four single models. The best calibration-free number in this report is now the EEGNet ensemble with AdaBN, 56.79 %: still 9.80 pp below the paper's 66.59 %, with 3 of 9 subjects above it (p = 0.055). In that model A01, A03 and A09 are above the paper, A08 is 6.95 pp below, and A02 and A04-A07 are 13.20-24.31 pp below. The shift between people, not the amount of training, is the bottleneck.
2. **A few labelled trials close much of the gap.** Twenty trials per class (80 trials, about 10 minutes) raise the single models by 7.60-15.34 pp over plain LOSO. ATCNet reaches 66.31 %, level with the paper's 66.59 % (−0.28 pp; 4 of 9 subjects above; p = 1.000). This is not a like-for-like comparison, because the paper's LOSO uses no labelled trial of the new user: about 10 minutes of calibration buy what the paper reports without any. Even 5 trials per class (about 2.5 minutes) beat AdaBN for every model, though for EEGNet only by 0.42 pp.
3. **With a full session, pre-training does not beat training from scratch.** At k = 72 (all of session T), the ATCNet ensemble reaches 77.70 % (2014/2592): the paper's subject-dependent number to two decimals (floored difference −0.01 pp; 6 of 9 subjects above; p = 0.653). A single model reaches 75.37 %. Both are below our ATCNet trained on session T alone in the first run (76.46 % single, 79.89 % ensemble; 300 epochs and 5 seeds, Table 2b), as rule R4 found for the dual model (§4.4). EEGNet gains least from fine-tuning (67.52 % at k = 72, against 74.33 % from scratch): it under-fits the fixed fine-tuning budget (50 epochs, learning rate 3 × 10⁻⁴; training accuracy 74.49 % at k = 72, against 92-100 % for the other models).
4. **The closed loop matters most when calibration is short (simulation; Table 15, Figure 5b).**
   - Goal success, open loop (C0) → full loop (C5): without calibration 33.41-50.83 % → 79.38-88.60 %; with AdaBN 48.45-53.56 % → 87.86-91.21 %, about as high as with 5 labelled trials per class (88.58-91.54 %); with 20 trials per class 71.00-77.89 % → 91.36-94.82 %; with all of T 83.22-89.65 % → 93.43-97.81 %. The gain shrinks from 35.97-49.51 pp without labels to 8.15-12.63 pp with a full session.
   - For all 24 decoders the full loop raises goal success and cuts wrong actions relative to open loop, and a KG prior without ErrP (C2) raises wrong actions above open loop (up to 549.26 per 100 goals, EEGNet without calibration). The design rule of §6.7 holds at every amount of calibration.
   - Averaged over the six ErrP detectors, the full loop is no faster than open loop once the decoder is well calibrated (k = 72: 1.10-1.22 against 1.10-1.38 goals per minute; slower for SFE-GAT+ and ATCNet, slightly faster for the other two), while Bayesian intent inference alone (C1) reaches 1.48-1.85. For ATCNet at k = 72, C1 gives 98.32 % goal success with 12.03 wrong actions per 100 goals, and the full loop 97.81 % with 7.94: as in §6.6, with a strong decoder the loop trades speed for safety, and the per-user ErrP mode gate matters most.
   - ErrP-gated bias adaptation adds 1.16-2.71 pp to the plain LOSO models, but only −0.31 to +1.24 pp once AdaBN or calibration is used.

## 7. Discussion

### 7.1 Did we improve on the base paper?

- **Single-trial SD accuracy: yes for our pre-registered ensemble and hybrid, by about 2 pp, but not significantly.** On the GPU, the pre-registered 5-seed ensemble (79.89 %) and the hybrid (79.97 %; the CPU fusion rule) are above the 77.70 % that SFE-GAT reports, on 6 of 9 subjects (Wilcoxon p = 0.301 and 0.250 with 9 subjects, uncorrected). A single model of ours (75.24 %) stays 2.46 pp below. The credit goes to alignment, the temporal-attention branch, ensembling and fusion: the published ATCNet trained with our pipeline matches the ensemble (and reaches 80.28 % with the same fusion), and the graph branch adds no measurable accuracy (§6.3). We could not reproduce SFE-GAT itself (35.68 %), so we cannot say whether its number reflects the method, unreported protocol details or the paper.
- **Over our own replication: yes, by a wide margin.** 35.68 % (paper-literal) → 66.42 % (CPU SFE-GAT+) → 71.75 % (CPU hybrid) → 75.24 % (GPU single model) → 79.97 % (GPU hybrid).
- **Cross-subject (LOSO) accuracy: no.** 53.51 % against 66.59 %, below the paper on 8 of 9 subjects (uncorrected Wilcoxon p = 0.008). The second GPU run's longer training, 3-seed ensembles and label-free AdaBN reach at most 56.79 % (3 of 9 subjects above the paper, p = 0.055). What does close the gap is a little of the new user's labelled data: with 20 trials per class (about 10 minutes), a single ATCNet reaches 66.31 %, and with a full session a 3-seed ensemble reaches 77.70 %, the paper's subject-dependent number (§6.8). These use labels that the paper's LOSO protocol does not have, so they answer a different question: how much calibration a new user needs.
- **System level: yes, in simulation.** For every decoder we tested, the knowledge-guided, error-aware loop raises goal success and substantially cuts committed token errors relative to the open-loop setting that SFE-GAT evaluates (e.g. 32.87 → 13.84 % for the CPU hybrid and 19.74 → 10.93 % for the GPU hybrid). With a good ErrP detector (post-hoc per-detector analysis) it also cuts wrong home actions by about half to two thirds: with about 30 % more throughput for the CPU hybrid, and at open-loop speed for the GPU hybrid. With weak detectors it can be slower and less safe than open loop. The paper does not report these quantities, so this is a comparison with **its setting**, not with **its numbers**.

### 7.2 Threats to validity

- **Simulation assumptions.**
  - The user is goal-directed and always imagines the optimal token.
  - The ErrP detectability of a BNCI 013-2015 subject is assumed independent of the MI decodability of the paired IV-2a subject. These are different people; we average over all 6 pairings.
  - The ErrPs in BNCI 013-2015 come from a *monitoring* paradigm. Interaction ErrPs in an MI loop may differ [Ferrez08; Chavarriaga14].
  - MI trials are cue-paced (4.5 s), not self-paced.
  - Posteriors are re-used across the simulated session, so temporal correlations within session E are lost (they are preserved in the prequential adaptation experiment).
  - The habit model and goal mix are synthetic.
- **Statistics.** Nine MI subjects and six ErrP subjects. CPU decoders have 1-3 seeds; GPU decoders have 5 (3 for the ablations; for LOSO 1 in the first run and 3 in the second). Table 2c adds post-hoc Wilcoxon tests and Wilson intervals, with no correction for multiple comparisons. The closed-loop comparisons have no significance tests; the between-subject SDs show the spread.
- **Comparing with a reported number.** The paper gives only per-subject accuracies (its Fig. 3), so the only possible test is over the 9 subjects. It does not say whether 77.70 % comes from one model, a mean over runs or a best run.
- **GPU run.** GPU kernels are not bit-for-bit reproducible, so a re-run can move single-seed numbers (our single seeds already span 2.73 pp). The run's outputs were re-scored locally before use (§4.4).
- **New-user protocol (§6.8).**
  - Session T was aligned on all 288 of its trials before the calibration trials were drawn, and AdaBN and the alignment of session E use all of the user's unlabelled session-E trials.
  - The 3-seed ensembles at k < 72 saw more than k distinct trials per class, so the single-model numbers are the clean ones.
  - Calibration minutes are estimates from the cued trial length.
  - All second-run decoders enter the closed loop at temperature 1, as in the pre-registered LOSO analyses; no temperature was fitted.
- **Calibration of ensembles.** The closed-loop temperature of a 5-seed ensemble is fitted on seed-0 logits only (§4.1), which may over-soften the ensemble.
- **ErrP contamination.** S02 and S04 session-2 data were viewed during the ErrP design phase (ledger in docs/errp.md). Both are reported, not excluded.
- **Protocol comparability.** Published IV-2a numbers differ in windows, validation and model selection.
  - ATCNet's original script uses session E as validation data for checkpointing and early stopping, and keeps the best of 10 runs by test accuracy. Its README says this "does not align with current best practices", and its corrected train/validation/test script reports 81.10 % instead of 85.38 % [Altaheri22].
  - EEG Conformer's 78.66 % is a best-epoch test accuracy [Song23].
  - Our rule (no session-E selection, last epoch) is stricter.
  - We do not know which protocol produced SFE-GAT's 77.70 %; our protocol probe found that even choosing the epoch on E does not reach it (§3).

### 7.3 Ethics and limitations

SilentAssist is an assistive-technology prototype. Both datasets come from able-bodied volunteers. Nothing here is clinically validated, and real use would need caregiver oversight, risk tiers (already in the POC policy), and an online study with target users. The browser POC always labels its EEG as synthetic or replayed from a public dataset.

### 7.4 External tools and generative-AI use (disclosure)

The project used the external tools below. The same information is given in Form 13 (Appendix B).

*Table 16. External tools, APIs, models and data.*

| Tool / API / model / data | Used for | How its output was checked |
|---|---|---|
| **Anthropic Claude via the Claude Code agent** (this report's final session used Claude Opus 5.5) | Writing most of the code in `research/` and `POC/` under the team's direction. Drafting the design records (`docs/adr/`), the research briefs, the study guide and this report's text, tables and figures. Running the local experiments. Searching and checking the literature (read-only web access). | 138 automated tests: preprocessing invariants, tensor shapes, parameter counts, JS↔Python parity. Every reported number is produced by a script from a run folder and floored. Selection rules were pre-registered, and session E was never used for tuning. Every citation is labelled verified or UNVERIFIED with a DOI or URL. An independent automated fact-check of the report was run. |
| **Google Antigravity** (AI pair-programming assistant) | The FYP-1 mid-term report only: LaTeX template restructuring, diagrams in Mermaid notation, CI workflow syntax checks | As disclosed by the team in the mid-term report |
| **Open-source libraries:** PyTorch, PyTorch Geometric, NumPy, SciPy, scikit-learn, MNE-Python, pyRiemann, matplotlib | Standard building blocks (autograd, filters, LDA and logistic regression, Riemannian geometry, plots) | Library versions are recorded with each run (`env.json` or inside `config.json`); unit tests |
| **Kaggle Notebooks** (free GPU) | The two pre-registered GPU training runs (§4.4 and §6.8; 6-7 Dec 2026, 9 h 24 min, and 7-8 Dec 2026, 7 h 19 min, on 2 × T4) | Only the code bundles (55 KB and 59 KB) were uploaded. The public data are downloaded there and checked by SHA-256. The notebooks and datasets are private. All 657 + 540 downloaded jobs were re-scored locally before use. |
| **Public datasets:** BCI Competition IV-2a (BNCI 001-2014); BNCI 013-2015 (licence CC BY-NC-ND 4.0) | All EEG results | Files checked by hash; the data are not redistributed |
| **Reference material:** the base paper and its authors' public repository; the SAREF, BOT and SOSA ontologies | Method reference; KG vocabulary | Every deviation is documented (Table 1, ADR 0001, ADR 0003) |

**What the team did beyond the tools,** per the project records: chose the problem and the base paper; wrote the prototype specification (`README.md`) and the project rules (local-only processing, no tuning on the test session, honesty labels); took the design and compute decisions recorded in the ADRs and run logs; and ran the GPU job. The team members must be able to explain and defend every part.

**Risks and how they were controlled:**
- *Plausible but wrong output from the AI tool:* tests, parity checks, scripted numbers and the fact-check above.
- *Overclaiming:* the report states that the decoder stays below the paper's number, and it labels the simulation as a simulation.
- *Hidden test-set tuning:* pre-registration and logged run folders.

### 7.5 Privacy and security

- **No personal data.** No new data were collected from people. Both EEG datasets are public recordings of anonymous volunteers.
- **Local processing.** All processing ran on the team's laptop, except the GPU run, to which only code was uploaded. No API keys, credentials or personal details are in the code or the bundle.
- **The browser prototype** runs offline from a local file. It does not send data anywhere, and it labels its EEG as synthetic or replayed.
- **Audit log.** The caregiver audit log is tamper-evident (a hash chain). It is not keyed yet, so someone who can rewrite the whole chain could recompute it; a keyed (HMAC) version is future work.
- **Safety.** High-risk actions need caregiver approval (risk tiers, the thermal rule), and ErrP auto-rollback is enabled only when the per-user mode gate allows it (docs/errp.md, mode gate D14; ADR 0002). Table 10 shows why this matters.

## 8. Conclusion and future work

The SFE-GAT decoder could not be reproduced as published (35.68 %). A graph decoder that learns graph-filtered features and aligns sessions recovers much of the lost ground on a laptop (66.42 %, hybrid 71.75 %). On a cloud GPU, a pre-registered pipeline selected a dual-branch graph and temporal-attention model. Its 5-seed ensemble (79.89 %) and its fusion with FB-TS (79.97 %) are above the paper's 77.70 %, although not significantly with nine subjects, and a single model (75.24 %) is still below. The ablations and the ATCNet baseline (79.89 % ensemble, 80.28 % fused) show that this accuracy comes from alignment, temporal attention and ensembling rather than from the graph. Without calibration, cross-subject accuracy stays well below the paper (at best 56.79 % vs 66.59 %). About 10 minutes of the new user's labelled trials bring a single ATCNet level with the paper's calibration-free number (66.31 %), and a full session brings a 3-seed ensemble to the paper's subject-dependent 77.70 % (§6.8).

The larger gain for the people SilentAssist is for comes from closing the loop. Bayesian intent inference over the interface, a knowledge-graph prior and ErrP feedback together raise goal success from 85.02 % to 95.80 % with the CPU hybrid. With the GPU hybrid, open loop is already strong (96.52 %); with a good ErrP detector the loop reaches 99.33-99.55 % goal success with half to two thirds fewer wrong actions at open-loop speed, but averaged over all six detectors it is slower than open loop. They also narrow the gap between users and make calibration-free use workable (§6.7). Two design rules follow from the negative results: **never deploy a knowledge prior without an error signal**, and **turn ErrP rollback on only for users whose detector has a low false-positive rate** (the POC's mode gate already does this). The stronger the decoder, the more the second rule matters.

Next steps:
1. A deployable calibration protocol for new users. §6.8 aligned and adapted on the user's whole sessions (unlabelled). Next: alignment and AdaBN from the calibration trials alone, a fine-tuning budget per model (EEGNet under-fits), and calibration trials collected inside the loop with ErrP labels.
2. Making the graph branch earn its place: graph models that must beat the no-graph ablation (Table 4b), e.g. per-class or learned graphs.
3. Running bias adaptation inside the closed loop, with class-balanced updates.
4. Better ErrP detectors (xDAWN + Riemannian, CNNs) to push the FPR below 0.1.
5. An online pilot with real interaction ErrPs.

## References

Status labels: **V-1208** = checked against the bibliographic record (DBLP) on 2026-12-08; **V-1206** = checked against the source on 2026-12-06 (docs/research/closed-loop-literature.md); **V-1014** = checked on 2026-10-14 (docs/research/*.md); **UNVERIFIED** = not checked.

- **[GaoSFEGAT26]** X. Gao, G. Cao, G. Ma. "SFE-GAT: Structure-Feature Evolution Graph Attention Network for Motor Imagery Decoding." *Sensors* 26(5):1730, 2026. doi:10.3390/s26051730. V-1014.
- **[Brunner08]** C. Brunner, R. Leeb, G. R. Müller-Putz, A. Schlögl, G. Pfurtscheller. "BCI Competition 2008 – Graz data set A." https://www.bbci.de/competition/iv/desc_2a.pdf. V-1014.
- **[Chavarriaga10]** R. Chavarriaga, J. d. R. Millán. "Learning from EEG error-related potentials in noninvasive brain-computer interfaces." *IEEE Trans. Neural Syst. Rehabil. Eng.* 18(4):381–388, 2010. doi:10.1109/TNSRE.2010.2053387. V-1014.
- **[Chavarriaga14]** R. Chavarriaga, A. Sobolewski, J. d. R. Millán. "Errare machinale est: the use of error-related potentials in brain-machine interfaces." *Front. Neurosci.* 8:208, 2014. doi:10.3389/fnins.2014.00208. V-1014.
- **[Ferrez08]** P. W. Ferrez, J. d. R. Millán. "Error-related EEG potentials generated during simulated brain–computer interaction." *IEEE Trans. Biomed. Eng.* 55(3):923–929, 2008. doi:10.1109/TBME.2007.908083. V-1014.
- **[FerrezGraz08]** P. W. Ferrez, J. d. R. Millán. "Simultaneous real-time detection of motor imagery and error-related potentials for improved BCI accuracy." Proc. 4th Int. BCI Workshop, Graz, 2008. https://publications.idiap.ch/attachments/papers/2008/ferrez_graz_2008.pdf. V-1014.
- **[Schmidt12]** N. M. Schmidt, B. Blankertz, M. S. Treder. "Online detection of error-related potentials boosts the performance of mental typewriters." *BMC Neurosci.* 13:19, 2012. doi:10.1186/1471-2202-13-19. V-1206.
- **[Spuler12a]** M. Spüler, M. Bensch, S. Kleih, W. Rosenstiel, M. Bogdan, A. Kübler. "Online use of error-related potentials in healthy users and people with severe motor impairment increases performance of a P300-BCI." *Clin. Neurophysiol.* 123(7):1328–1337, 2012. doi:10.1016/j.clinph.2011.11.082. V-1206 (abstract).
- **[Spuler12b]** M. Spüler, W. Rosenstiel, M. Bogdan. "Online adaptation of a c-VEP brain-computer interface (BCI) based on error-related potentials and unsupervised learning." *PLoS ONE* 7:e51077, 2012. doi:10.1371/journal.pone.0051077. V-1014.
- **[Perrin12]** M. Perrin, E. Maby, S. Daligault, O. Bertrand, J. Mattout. "Objective and subjective evaluation of online error correction during P300-based spelling." *Adv. Hum.-Comput. Interact.* 2012:578295. doi:10.1155/2012/578295. V-1014.
- **[Llera11]** A. Llera, M. A. J. van Gerven, V. Gómez, O. Jensen, H. J. Kappen. "On the use of interaction error potentials for adaptive brain computer interfaces." *Neural Networks* 24:1120–1127, 2011. https://www.mbfys.ru.nl/staff/v.gomez/Llera10_final.pdf. V-1014.
- **[Iturrate15]** I. Iturrate, R. Chavarriaga, L. Montesano, J. Minguez, J. d. R. Millán. "Teaching brain-machine interfaces as an alternative paradigm to neuroprosthetics control." *Sci. Rep.* 5:13893, 2015. doi:10.1038/srep13893. V-1014.
- **[Tao23]** T. Tao, Y. Jia, G. Xu, et al. "Enhancement of motor imagery training efficiency by an online adaptive training paradigm integrated with error related potential." *J. Neural Eng.* 20(1):016029, 2023. doi:10.1088/1741-2552/acb102. V-1206 (abstract).
- **[XavierFidencio25]** A. Xavier Fidêncio, F. Grün, C. Klaes, I. Iossifidis. "Hybrid brain-computer interface using error-related potential and reinforcement learning." *Front. Hum. Neurosci.* 19:1569411, 2025. doi:10.3389/fnhum.2025.1569411. V-1206.
- **[Zeyl16a]** T. Zeyl, E. Yin, M. Keightley, T. Chau. "Partially supervised P300 speller adaptation for eventual stimulus timing optimization: target confidence is superior to error-related potential score as an uncertain label." *J. Neural Eng.* 13(2):026008, 2016. doi:10.1088/1741-2560/13/2/026008. V-1206 (abstract).
- **[Yasemin23]** M. Yasemin, A. Cruz, U. J. Nunes, G. Pires. "Single trial detection of error-related potentials in brain–machine interfaces: a survey and comparison of methods." *J. Neural Eng.* 20(1):016015, 2023. doi:10.1088/1741-2552/acabe9. V-1014.
- **[Speier12]** W. Speier, C. Arnold, J. Lu, R. K. Taira, N. Pouratian. "Natural language processing with dynamic classification improves P300 speller accuracy and bit rate." *J. Neural Eng.* 9(1):016004, 2012. doi:10.1088/1741-2560/9/1/016004. V-1206 (abstract).
- **[Orhan12]** U. Orhan, K. E. Hild II, D. Erdogmus, B. Roark, B. Oken, M. Fried-Oken. "RSVP Keyboard: an EEG based typing interface." Proc. IEEE ICASSP 2012. doi:10.1109/ICASSP.2012.6287966. V-1206 (page numbers UNVERIFIED).
- **[Perdikis14]** S. Perdikis, R. Leeb, J. Williamson, et al. "Clinical evaluation of BrainTree, a motor imagery hybrid BCI speller." *J. Neural Eng.* 11(3):036003, 2014. doi:10.1088/1741-2560/11/3/036003. V-1206 (abstract).
- **[Millan10]** J. d. R. Millán, R. Rupp, G. R. Müller-Putz, et al. "Combining brain–computer interfaces and assistive technologies: state-of-the-art and challenges." *Front. Neurosci.* 4:161, 2010. doi:10.3389/fnins.2010.00161. V-1206.
- **[Vanacker07]** G. Vanacker, J. d. R. Millán, E. Lew, P. W. Ferrez, F. Galán Moles, J. Philips, H. Van Brussel, M. Nuttin. "Context-based filtering for assisted brain-actuated wheelchair driving." *Comput. Intell. Neurosci.* 2007:25130. doi:10.1155/2007/25130. V-1206 (abstract).
- **[SAREF]** ETSI SmartM2M. *SAREF: the Smart Applications REFerence ontology* (ETSI TS 103 264), v4.1.1. https://saref.etsi.org/core/v4.1.1/. V-1014.
- **[BOT]** *Building Topology Ontology (BOT)*. https://w3id.org/bot#. V-1014 (docs/research/knowledge-graph.md).
- **[SOSA]** *SOSA (Sensor, Observation, Sample, and Actuator) ontology*. http://www.w3.org/ns/sosa/. V-1014 (docs/research/knowledge-graph.md).
- **[HeWu20]** H. He, D. Wu. "Transfer learning for brain–computer interfaces: a Euclidean space data alignment approach." *IEEE Trans. Biomed. Eng.* 67(2):399–410, 2020. doi:10.1109/TBME.2019.2913914. V-1206.
- **[Li18]** Y. Li, N. Wang, J. Shi, X. Hou, J. Liu. "Adaptive Batch Normalization for practical domain adaptation." *Pattern Recognit.* 80:109–117, 2018. doi:10.1016/j.patcog.2018.03.005. V-1208 (AdaBN; used in §6.8).
- **[Zanini18]** P. Zanini, M. Congedo, C. Jutten, S. Said, Y. Berthoumieu. "Transfer learning: a Riemannian geometry framework with applications to brain–computer interfaces." *IEEE Trans. Biomed. Eng.* 65(5):1107–1116, 2018. doi:10.1109/TBME.2017.2742541. V-1206.
- **[Shenoy06]** P. Shenoy, M. Krauledat, B. Blankertz, R. P. N. Rao, K.-R. Müller. "Towards adaptive classification for BCI." *J. Neural Eng.* 3(1):R13–R23, 2006. doi:10.1088/1741-2560/3/1/R02. V-1206.
- **[Vidaurre11]** C. Vidaurre, M. Kawanabe, P. von Bünau, B. Blankertz, K.-R. Müller. "Toward unsupervised adaptation of LDA for brain–computer interfaces." *IEEE Trans. Biomed. Eng.* 58(3):587–597, 2011. doi:10.1109/TBME.2010.2093133. V-1206 (abstract).
- **[Saerens02]** M. Saerens, P. Latinne, C. Decaestecker. "Adjusting the outputs of a classifier to new a priori probabilities: a simple procedure." *Neural Computation* 14(1):21–41, 2002. doi:10.1162/089976602753284446. V-1206.
- **[Guo17]** C. Guo, G. Pleiss, Y. Sun, K. Q. Weinberger. "On calibration of modern neural networks." Proc. ICML 2017, PMLR 70:1321–1330. https://proceedings.mlr.press/v70/guo17a.html. V-1206.
- **[Wolpaw02]** J. R. Wolpaw, N. Birbaumer, D. J. McFarland, G. Pfurtscheller, T. M. Vaughan. "Brain–computer interfaces for communication and control." *Clin. Neurophysiol.* 113(6):767–791, 2002. doi:10.1016/S1388-2457(02)00057-3. V-1206.
- **[DalSeno10]** B. Dal Seno, M. Matteucci, L. T. Mainardi. "The utility metric: a novel method to assess the overall performance of discrete brain–computer interfaces." *IEEE Trans. Neural Syst. Rehabil. Eng.* 18(1):20–28, 2010. doi:10.1109/TNSRE.2009.2032642. V-1206.
- **[Lawhern18]** V. J. Lawhern et al. "EEGNet: a compact convolutional neural network for EEG-based brain–computer interfaces." *J. Neural Eng.* 15(5):056013, 2018. arXiv:1611.08024. V-1014; the rerun range 68.67-77.39 % is from docs/research/closed-loop-literature.md.
- **[Mane21]** R. Mane et al. "FBCNet: a multi-view convolutional neural network for brain-computer interface." arXiv:2104.01233, 2021. V-1014 (its EEGNet rerun: 73.15 %).
- **[Zhao24]** W. Zhao, X. Jiang, B. Zhang, S. Xiao, S. Weng. "CTNet: a convolutional transformer network for EEG-based motor imagery classification." *Sci. Rep.* 14:20237, 2024. doi:10.1038/s41598-024-71118-7. V-1014 (its EEGNet rerun: 77.39 %).
- **[Ingolfsson20]** T. M. Ingolfsson, M. Hersche, X. Wang, N. Kobayashi, L. Cavigelli, L. Benini. "EEG-TCNet: an accurate temporal convolutional network for embedded motor-imagery brain–machine interfaces." Proc. IEEE SMC 2020, 2958–2965. doi:10.1109/SMC42975.2020.9283028. V-1206.
- **[Altaheri22]** H. Altaheri, G. Muhammad, M. Alsulaiman. "Physics-informed attention temporal convolutional network for EEG-based motor imagery classification." *IEEE Trans. Ind. Informat.* 19(2):2249–2258, 2023. doi:10.1109/TII.2022.3197419. Code and README (81.10 % train/val/test; test-set validation in `main_TrainTest.py`): https://github.com/Altaheri/EEG-ATCNet. V-1206.
- **[Song23]** Y. Song, Q. Zheng, B. Liu, X. Gao. "EEG Conformer: convolutional transformer for EEG decoding and visualization." *IEEE Trans. Neural Syst. Rehabil. Eng.* 31:710–719, 2023. doi:10.1109/TNSRE.2022.3230250. V-1014.
- **[SongDGCNN18]** T. Song, W. Zheng, P. Song, Z. Cui. "EEG emotion recognition using dynamical graph convolutional neural networks." *IEEE Trans. Affect. Comput.* 11:532–541. doi:10.1109/TAFFC.2018.2817622. Citation as given by [GaoSFEGAT26] and docs/improving-results.md; UNVERIFIED this session.
- **[Ang12]** K. K. Ang et al. "Filter bank common spatial pattern algorithm on BCI competition IV datasets 2a and 2b." *Front. Neurosci.* 6:39, 2012. doi:10.3389/fnins.2012.00039. Citation as given by [GaoSFEGAT26]; UNVERIFIED this session.
- **[Barachant12]** A. Barachant et al. "Multiclass brain–computer interface classification by Riemannian geometry." *IEEE Trans. Biomed. Eng.* 59(4):920–928, 2012. UNVERIFIED this session (cited for the tangent-space method used by the FB-TS baseline).

Project documents: `docs/replication.md` (paper-literal replication), `docs/improving-results.md` (SFE-GAT+ runs and pre-registration), `docs/errp.md` (ErrP detector), `docs/kg.md` (CogLign KG and resolver), `docs/research/closed-loop-literature.md` (literature base for this report).

## Appendix A. Reproducibility

All code is in `research/`. Clock times in run names and in this report are the laptop's (UTC−5), except the Kaggle runs (UTC). Tests: `pytest research/tests` (closed loop: `tests/test_closedloop.py`, 9 tests, including parity of FB-TS+LR+EA with the reported 1780/2592).

*Table 17. Commands and run folders behind every result.*

| Result | Command (from `research/`) | Run folder(s) |
|---|---|---|
| Classic baselines | `scripts/improve_results.py --kind classic` | `20261205-143254-improve-classic` |
| T-CV selection | `scripts/improve_pipeline.sh` (stage 1) | `20261205-144050-improve-cv-select` |
| SD scratch / EEGNet | stage 2 | `20261205-153322-improve-sd-final`, `20261205-165132-improve-sd-eegnet` |
| LOSO | stage 3 | `20261205-172857-improve-loso-final` |
| Ablations | stage 4 | `20261205-205754-improve-sd-ablation` |
| Pretrain+FT | `scripts/improve_stage5.sh` (+ resumed jobs) | `20261206-030132-improve-ftcv-ft`, `20261206-031547-improve-ft-ft`, `20261206-115649-improve-ft-ftrest7`, `20261206-115649-improve-ft-ftrest89` |
| Results tables | `scripts/improve_report.py --classic runs/20261205-143254-improve-classic` | `runs/improve_report.md` |
| Closed loop + adaptation | `scripts/closedloop_eval.py` (config `configs/closedloop.yaml`) | `20261206-120900-closedloop-main` |
| Post-hoc diagnostics | `scripts/closedloop_diagnostics.py` | `20261206-121304-closedloop-diagnostics` |
| Calibration-free LOSO analyses | `scripts/loso_boost.py` (config `configs/loso_boost.yaml`) | `20261206-133528-loso-boost` |
| Post-hoc self-training baselines | `closedloop.adapt.prequential(..., "self" / "conf")` | `20261206-122132-closedloop-adapt-baselines` |
| GPU run: selection, SD, LOSO, pretrain+FT, ablations | `scripts/cloud_pipeline.sh` on Kaggle (2 × T4), bundle `cloud/silentassist_cloud.zip` | `runs/cloud-v1/runs/`: `20261206-234244-improve-cv-select4`, `20261207-011409-improve-sd-final5`, `20261207-031523-improve-loso-final`, `20261207-043929-improve-ftcv-ft4`, `20261207-044708-improve-ft-ft5`, six `20261207-*-improve-sd-abl-*`; log `runs/cloud-v1/runs/cloud_pipeline.log` |
| GPU run verification | `scripts/verify_cloud_runs.py runs/cloud-v1/runs --expect v1` | 657 jobs, 0 problems |
| GPU tables and statistics vs the paper | `scripts/improve_report.py --runs runs/cloud-v1/runs --classic runs/20261205-143254-improve-classic --out runs/cloud-v1/improve_report_gpu.md`; `scripts/compare_paper.py --runs runs/cloud-v1/runs --classic runs/20261205-143254-improve-classic` | `runs/cloud-v1/improve_report_gpu.md`, `runs/cloud-v1/compare_paper.md` |
| Closed loop + adaptation, GPU decoders | `scripts/closedloop_eval.py --config configs/closedloop_gpu.yaml --tag gpu` | `20261207-044120-closedloop-gpu` |
| Post-hoc diagnostics, GPU decoders | `scripts/closedloop_diagnostics.py --config configs/closedloop_gpu.yaml --tag diagnostics-gpu` | `20261207-044322-closedloop-diagnostics-gpu` |
| Calibration-free LOSO analyses, GPU models | `scripts/loso_boost.py --loso-run cloud-v1/runs/20261207-031523-improve-loso-final --gnn atc_dual_recon --baselines eegnet atcnet --tag loso-boost-gpu` | `20261207-044410-loso-boost-gpu` |
| Second GPU run: LOSO × 4 models × 3 seeds, AdaBN, few-shot k = 5-72 | `scripts/cloud_pipeline_v2.sh` on Kaggle (2 × T4), bundle `cloud/silentassist_cloud_v2.zip` | `runs/cloud-v2/runs/`: `20261207-204957-improve-loso-v2`, `20261208-034639-improve-fs-v2`; log `runs/cloud-v2/runs/cloud_pipeline_v2.log` |
| Second GPU run verification | `scripts/verify_cloud_runs.py runs/cloud-v2/runs --expect v2` | 540 jobs, 0 problems |
| New-user tables, tests, adaptation and closed loop (§6.8) | `scripts/calibration_v2.py --loso runs/cloud-v2/runs/20261207-204957-improve-loso-v2 --fs runs/cloud-v2/runs/20261208-034639-improve-fs-v2` | `20261208-023433-calibration-v2` |
| ErrP detector | `python -m errp.evaluate` | `errp-B-slda-20261014-160835-36b562d0` |
| Figures / this report | `scripts/make_report_figures.py --closedloop runs/20261206-120900-closedloop-main --closedloop-gpu runs/20261207-044120-closedloop-gpu --calibration runs/20261208-023433-calibration-v2`, `scripts/build_report.py --pdf` | `docs/report/` |

## Appendix B. FYP auxiliary forms (Forms 10-13)

These forms come from the FYP handbook (pp. 44-46). The team has filled in every field that can be stated from the project records. Fields marked **[team]** need information that only the team or the panel has, and fields marked **[panel]** are for the panel or supervisor. Nothing in these forms is invented.

### Form 10 - Panel Action Register

Students update this register before every evaluation; the panel checks the status and the evidence link.

| Action ID | Raised at | Required action / criticism | Owner(s) | Due by | Status | Evidence link / note | Panel status |
|---|---|---|---|---|---|---|---|
| A1 | Supervisor review, FYP-1 [team: date] | Better report alignment | Abdul Haseeb | Next evaluation | **Done** | This report: method, results and every deviation aligned with the base paper (Table 1) and with the code; every number scripted from run folders (Appendix A); responsible-use section (§7.3-7.5) | [panel] Accepted / Carry forward |
| A2 | Supervisor review, FYP-1 [team: date] | Get closer to the base paper's results | Ali Farqaleet, Issa Sultan, Abdul Haseeb | Next evaluation | **Done** for SD (ensemble and hybrid above the paper, not significantly; single model below); the LOSO gap remains without calibration, and about 10 minutes of the new user's calibration data closes it (§6.8, a different protocol) | GPU run (§4.4): pre-registered 5-seed ensemble 79.89 % and hybrid with FB-TS 79.97 % against the paper's 77.70 % (subject-dependent; above on 6 of 9 subjects; not significant with 9 subjects, Wilcoxon p = 0.250); a single model 75.24 %; the ATCNet baseline does as well (Tables 2b-2c). Path: 35.68 % (paper-literal) → 66.42 % (CPU SFE-GAT+) → 71.75 % (CPU hybrid) → 79.97 % (GPU hybrid). LOSO stays below the paper (53.51 % vs 66.59 %, §6.2). Second GPU run (§6.8, Tables 13-15): without calibration at best 56.79 % (AdaBN ensemble); with 20 labelled trials per class from the new user, a single ATCNet reaches 66.31 %, level with the paper's LOSO 66.59 % (which uses no labels of the new user); with a full session a 3-seed ensemble reaches 77.70 %. The paper's exact parameters are still unpublished (authors emailed, no reply). | [panel] |
| A3 | Supervisor review, FYP-1 [team: date] | Improve the UI and commit to the functionality: for a room light, show which room, which light, and whether it is on | Issa Sultan | Next evaluation | **Done** | Each light card shows its ON/OFF state (Lights screen); the home hub shows how many lights are on ("1 Active of 3"); the active room is shown in the context panel and set by the room selector (README Screens 2-4) | [panel] |
| A4 | Supervisor review, FYP-1 [team: date] | Email the base paper's authors to get the parameters they used | [team] | Next evaluation | **Done** (no reply yet) | Email sent to the authors [team: attach the sent email]; no reply as of 6 Dec 2026 (§3); unreported details are documented as ambiguities in `docs/replication.md` | [panel] |

**Evidence bank**: further work done since FYP-1, which can be linked to any additional panel comment.

| Topic | Evidence (file or run folder) | Status |
|---|---|---|
| Replicate the base paper | `docs/replication.md`; paper-literal result 35.68 % vs 77.70 %; diagnosis in §3 | Done (not reproduced; documented) |
| Improve the results | CPU: SFE-GAT+ 66.42 %, hybrid 71.75 % (§4.1); GPU: ATC-dual SFE-GAT+ ensemble 79.89 %, hybrid 79.97 % (§4.4, Tables 2b-2c); new users with a little calibration (§6.8, Tables 13-15); `docs/improving-results.md`; `research/runs/*-improve-*`, `research/runs/cloud-v1/`, `research/runs/cloud-v2/` | Done for SD (ensemble/hybrid above the paper, not significantly; single model below); LOSO below the paper without calibration, level with it after about 10 minutes of calibration (a different protocol) |
| Complete the evaluation protocol (LOSO, ablations, seeds) | GPU run (§4.4): 4-fold T-CV selection, 5-seed SD, LOSO, pretrain+FT, six ablations with 3 seeds (Tables 1b, 2b, 2c, 3 and 4b); post-hoc statistics (Table 2c); second GPU run: LOSO with 3 seeds, AdaBN and few-shot calibration (§6.8, Tables 13-15) | Done |
| ErrP track | `docs/errp.md`; Table 5; ErrP rollback and adaptation (§4.3, §6.5-6.6) | Done |
| Knowledge-graph integration | `docs/kg.md`; KG goal prior (§4.2); closed-loop results (§6.6) | Done (in simulation) |
| Testing and validation | `pytest research/tests`: 138 passing, 1 known expected failure (xfail); Node: 57 POC unit tests, 54 knowledge-graph tests and 71 in-page self-tests passing; pre-registration in `research/configs/closedloop.yaml` | Done |
| Report, ethics, GenAI disclosure | this report; §7.3-7.5; Form 13 | Done |

### Form 11 - Individual Contribution Adjustment Form

The panel uses this form only when there is evidence of unequal contribution. The team lists the owned modules, and the panel fills in the rest.

| Member | Owned module / artefact claimed | Evidence checked | Defense result | Multiplier |
|---|---|---|---|---|
| Member 1: Ali Farqaleet | MI decoder research (shared); ErrP track; CogLign knowledge graph and policy | [panel] Repo / demo / report / Q&A | [panel] | [panel] |
| Member 2: Abdul Haseeb | MI decoder research (shared); closed-loop evaluation and report | [panel] | [panel] | [panel] |
| Member 3: Issa Sultan | MI decoder research (shared); browser prototype and UI | [panel] | [panel] | [panel] |

Module locations: (1) MI decoder research track (`research/sfegat/`, replication and SFE-GAT+); (2) ErrP track (`research/errp/`, `docs/errp.md`); (3) CogLign knowledge graph and policy (`kg/`, `POC/js/kg`, `POC/js/policy`); (4) browser prototype and UI (`POC/`); (5) closed-loop evaluation and report (`research/closedloop/`, `docs/report/`).

### Form 12 - Controlled Change Request

To be completed by the panel or supervisor if a change is issued (FYP-1 final or FYP-2 mid). The team leaves this form blank.

| Field | To be completed by panel / supervisor |
|---|---|
| Change request | [panel] |
| Reason for request | [panel] Design weakness / missing edge case / quality issue / validation gap / API risk / other |
| Expected evidence by next evaluation | [panel] Code change / test case / design update / report update / demo scenario / evaluation result |
| Difficulty and time expectation | [panel] Small / Medium / Large; estimated effort ___ days |
| Owner(s) | [panel] Member(s): ___ |
| Acceptance test | [panel] How the panel will know it is done |

### Form 13 - External Tool / API / GenAI Disclosure Sheet

| Tool / API / model / template used | Used in which part? | Support / core category | Student contribution beyond tool | Validation / risk control |
|---|---|---|---|---|
| Anthropic Claude via the Claude Code agent (final session: Claude Opus 5.5) | Writing the code: the research package (`research/`: data, preprocessing, SFE-GAT and SFE-GAT+, training, ErrP, closed-loop simulation, tests) and the browser prototype (`POC/`) | **Core-replacement** for writing the code (generated by the tool under the team's direction) | Requirements and specification (`README.md`), choice of base paper, project rules, design and compute decisions, running the experiments, understanding and defending the code. [team: add any code you wrote or changed yourselves] | 138 automated tests (invariants, shapes, parameter counts, JS↔Python parity); pre-registered rules; no tuning on session E; logged run folders |
| Anthropic Claude via the Claude Code agent | Research and writing: literature search (read-only web), design records (ADRs), documentation, study guide, and this report's text, tables and figures | **Core-replacement** for drafting; **Core-assist** for literature checking | Topic, questions and decisions; review of the drafts. [team: describe your own edits and review] | Every citation carries a DOI or URL and a verified or UNVERIFIED label; every number is scripted from a run folder; independent fact-check pass |
| Google Antigravity (AI pair-programming assistant), as disclosed in the FYP-1 mid report | Mid-term report only: LaTeX template restructuring, transcribing diagrams into Mermaid notation, checking CI workflow syntax | Support | [team: describe what you wrote or checked yourselves] | [team: how the output was checked] |
| Open-source libraries (PyTorch, PyTorch Geometric, NumPy, SciPy, scikit-learn, MNE-Python, pyRiemann, matplotlib) | Building blocks for all code | Support | Using and configuring the libraries | Versions recorded with each run; unit tests |
| Kaggle Notebooks (free GPU) | Two GPU training runs (pre-registered pipelines; completed 7 and 8 Dec 2026) | Support | The team uploaded the code bundles and ran the notebooks | Only code uploaded; public data downloaded and checked by SHA-256; private notebooks; all results re-scored locally |
| Public data and templates: BCI IV-2a; BNCI 013-2015 (CC BY-NC-ND 4.0); SAREF / BOT / SOSA ontologies; the base paper's public repository | EEG data; KG vocabulary; method reference | Support | Selecting the datasets and ontologies; mapping them to the project | Licences respected (no redistribution); every deviation documented |

*Student declaration: We confirm that the above disclosure is accurate to the best of our knowledge. Hiding core tool/API/GenAI use may lead to mark deduction, re-defense, re-scoping or academic integrity action.*

| Member | Signature | Date |
|---|---|---|
| Member 1: Ali Farqaleet | | |
| Member 2: Abdul Haseeb | | |
| Member 3: Issa Sultan | | |
