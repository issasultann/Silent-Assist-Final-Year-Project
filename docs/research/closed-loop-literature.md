# SilentAssist-CL: literature base for the closed-loop section

**Date:** 2026-12-06 · **For:** the report section "SilentAssist-CL: a knowledge-guided, error-aware closed-loop motor-imagery BCI" · **Method:** read-only WebSearch/WebFetch (publisher pages, PubMed Central, Europe PMC, Crossref, arXiv, author repositories). Nothing was installed. One fetched PDF ([Shenoy06]) was text-extracted in the session scratchpad so it could be read.

**System being positioned.** A 4-class MI decoder (SFE-GAT family [SFE-GAT]) → Bayesian fusion with a context prior from a smart-home KG → ErrP detection after each feedback event, used for (a) automatic undo plus fallback to the runner-up class and (b) ErrP-gated online adaptation (pseudo-labels or bias). Evaluation is a trace-driven simulation with real BCI IV-2a decoder posteriors and real ErrP detector operating points measured on BNCI 013-2015 [BNCI013].

**Verification rule and status labels.**
- **V-1014 (file):** verified on 2026-10-14 in the named `docs/research/` file. Reused here without re-checking.
- **V-1206:** checked today against the source named in the entry (full text, or the parts quoted).
- **V-1206 (abstract):** checked today against the abstract or bibliographic record only; the full text was not read.
- **UNVERIFIED:** not confirmed. Do not state it as fact in the report.
- Numbers are copied as each source reports them, under that source's own protocol. Rows are not comparable unless the protocol matches. Anything that is our own arithmetic is marked *[our arithmetic]*.
- Our own measured numbers (SFE-GAT+ accuracies, ErrP operating points) are not repeated here. They are in `docs/improving-results.md`, `docs/errp.md` and `research/runs/`.

**Corrections to the brief found while verifying.**
1. Llera et al., "Adaptive classification … using reinforcement signals", is *Neural Computation* **2012**, not 2011. The 2011 Llera paper is in *Neural Networks*. Both are listed ([Llera11], [Llera12]).
2. Schmidt, Blankertz & Treder 2012 is in **BMC Neuroscience** 13:19, not *J. Neural Eng.*
3. The ATCNet repository has no `main.py` on its main branch (HTTP 404 today). Its scripts are `main_TrainTest.py` and `main_TrainValTest.py` (§E.2).
4. "Kindermans et al. 2012" is two papers: PLoS ONE and NIPS. Both are listed.
5. [Saerens02] and [Labutin24] were UNVERIFIED in the older briefs. Both are now verified.

---

## A. Error-related potentials (ErrPs) in BCIs

### A.1 The signal

**[Ferrez08]** P. W. Ferrez, J. d. R. Millán. "Error-related EEG potentials generated during simulated brain–computer interaction." *IEEE Trans. Biomed. Eng.* 55(3):923–929, 2008. doi:10.1109/TBME.2007.908083 · https://infoscience.epfl.ch/record/145985
- Supports: names and characterises the **interaction ErrP**, which appears when the interface misreads the user's command. The error-minus-correct wave at FCz has a positivity at ≈ 200 ms, a negativity at ≈ 250 ms, a positivity at ≈ 320 ms and a broader negativity at ≈ 450 ms. The focus is fronto-central. Preprocessing is CAR plus a 1–10 Hz band-pass.
- Number: 5 subjects at a 20% error rate. Single-trial detection 79.2% (error) / 83.5% (correct), with a classifier trained about 3 months earlier.
- Status: V-1014 (errp.md).

**[FerrezGraz08]** P. W. Ferrez, J. d. R. Millán. "Simultaneous real-time detection of motor imagery and error-related potentials for improved BCI accuracy." Proc. 4th Int. BCI Workshop & Training Course, Graz, 2008. https://publications.idiap.ch/attachments/papers/2008/ferrez_graz_2008.pdf
- Supports: the first online system that decodes **MI and ErrP at the same time**. A detected ErrP cancels the wrong cursor step, and the decision is ready ≈ 400 ms after feedback. Peaks: Ne at 270 ms, Pe at 330 ms, late negativity at 430 ms.
- Number: 2 subjects. Online ErrP detection 84.7% (correct) / 78.8% (error). MI error ≈ 30% → 7% after cancellation, with 30–35% of trials rejected. Bit rate ×3.
- Status: V-1014 (errp.md).

**[Chavarriaga10]** R. Chavarriaga, J. d. R. Millán. "Learning from EEG error-related potentials in noninvasive brain-computer interfaces." *IEEE Trans. Neural Syst. Rehabil. Eng.* 18(4):381–388, 2010. doi:10.1109/TNSRE.2010.2053387 · https://infoscience.epfl.ch/record/149292
- Supports: (i) the **monitoring (observation) paradigm** behind BNCI 013-2015, where the subject only watches a cursor that moves the wrong way with p ≈ 0.20; (ii) observation ErrPs resemble interaction ErrPs (peaks +200, −260 and +330 ms at FCz) and are stable across sessions; (iii) single-trial ErrPs used as a **negative reward** for a learning agent.
- Number: cross-session (session 1 → 2) TNR 75.81% and TPR 63.21%, so BA ≈ 69.5% and LR+ ≈ 2.61 *[our arithmetic, errp.md]*. At p = 0.4: 64.4 / 59.4%. The optimal policy was learned in "much less than 50 trials".
- Status: V-1014 (errp.md).

**[BNCI013]** R. Chavarriaga, J. d. R. Millán. "Monitoring error-related potentials", BNCI Horizon 2020 data set 013-2015, description PDF. https://lampx.tugraz.at/~bci/database/013-2015/description.pdf · listing: http://bnci-horizon-2020.eu/database/data-sets · MOABB `BNCI2015_013`
- Supports: the source of our ErrP operating points. 6 subjects × 2 sessions recorded 51–643 days apart; 64-channel Biosemi at 512 Hz; error probability ≈ 0.20; 10 blocks per session. Licence CC BY-NC-ND 4.0.
- Status: V-1014 (errp.md §5).

**[Chavarriaga14]** R. Chavarriaga, A. Sobolewski, J. d. R. Millán. "Errare machinale est: the use of error-related potentials in brain-machine interfaces." *Front. Neurosci.* 8:208, 2014. doi:10.3389/fnins.2014.00208
- Supports: the standard review. ErrP types (response, feedback, interaction, observation); features at fronto-central sites (FCz, Cz), 200–600 ms, low-passed below 10–20 Hz; two uses, correction and learning. The false-positive rate dominates usefulness, and learning-style use "may mask these false detections".
- Number: single-trial methods "seem to obtain comparable results", typically 70–80%.
- Status: V-1014 (errp.md; also assistive-ux-safety.md ref 47).

**[Yasemin23]** M. Yasemin, A. Cruz, U. J. Nunes, G. Pires. "Single trial detection of error-related potentials in brain–machine interfaces: a survey and comparison of methods." *J. Neural Eng.* 20(1):016015, 2023. doi:10.1088/1741-2552/acabe9
- Supports: an 11-dataset benchmark. Shrinkage LDA on windowed means is the most robust detector.
- Number: 77.14% BA on BNCI 013-2015 (10-fold, within-session); 72.35% mean over 11 datasets.
- Status: V-1014 (errp.md).

**[Keyl19]** P. Keyl et al. "Differences in characteristics of error-related potentials between individuals with spinal cord injury and age- and sex-matched able-bodied controls." *Front. Neurol.* 9:1192, 2019. doi:10.3389/fneur.2018.01192
- Supports: ErrPs are smaller after SCI. Number: wN1 window mean at FCz −0.27 µV (SCI) vs −1.55 µV (controls).
- Status: V-1014 (errp.md).

**[LopesDias21]** C. Lopes-Dias et al. "Online asynchronous detection of error-related potentials in participants with a spinal cord injury using a generic classifier." *J. Neural Eng.* 18:046022, 2021. https://arxiv.org/abs/2011.13347
- Supports: a calibration-free ErrP classifier tested online with SCI participants. Number: above chance in 11 of 16 participants; 4 of 8 SCI participants showed no clear ErrP.
- Status: V-1014 (errp.md).

### A.2 ErrP-triggered automatic correction (undo, veto, re-decide)

| Study | Paradigm | What happens after a detected ErrP | Runner-up / second-best? | Key result |
|---|---|---|---|---|
| [FerrezGraz08] | MI cursor | The wrong step is cancelled | No | MI error ≈ 30% → 7% |
| [DalSeno10a] | P300 speller | "cancels the last selection" | No | ErrP ≈ 60%; utility gain 1.0011 and 0.8733 |
| [Schmidt12] | ERP speller | Selection "vetoed" and the stimulus sequence repeated | No | Speed +49.0% |
| [Spuler12a] | P300 speller | "the incorrect letter was automatically deleted" | No | +0.52 bit/trial |
| **[Perrin12]** | P300 speller | **Re-decides with the second-best guess** of the probabilistic classifier | **Yes** | 16 participants |
| [Cruz18] | ERP speller | Automatic correction; a **second ErrP** checks the correction | Replacement rule UNVERIFIED | Spelling 89.9% |
| [Zeyl16b] | P300 speller | Auto-correction using Bayesian ranks plus the ErrP score | Rule UNVERIFIED | Accuracy +13.67% |
| [Mainsah15] | P300 (offline simulation) | ErrP method flags, deletes and replaces | Rule UNVERIFIED | −47% to 0% |
| [Artusi11] | Movement potentials (simulation) | Theory plus simulation with measured accuracies | n/a | Error 26% → 14% |

**[DalSeno10a]** B. Dal Seno, M. Matteucci, L. Mainardi. "Online detection of P300 and error potentials in a BCI speller." *Comput. Intell. Neurosci.* 2010:307254. doi:10.1155/2010/307254 · https://pmc.ncbi.nlm.nih.gov/articles/PMC2821756/
- Supports: an early online P300 + ErrP speller. The ErrP detector "overrides the P300 speller and cancels the last selection".
- Number: 3 subjects, with ErrP results for 2. ErrP detection ≈ 60% (58–69% per class). Utility gain 1.0011 (B1) and 0.8733 (B3, a loss).
- Status: V-1206 (PMC full text).

**[Schmidt12]** N. M. Schmidt, B. Blankertz, M. S. Treder. "Online detection of error-related potentials boosts the performance of mental typewriters." *BMC Neurosci.* 13:19, 2012. doi:10.1186/1471-2202-13-19 · https://pmc.ncbi.nlm.nih.gov/articles/PMC3315432/
- Supports: an ErrP **veto**. "The selection … is vetoed and the stimulus sequence is immediately repeated." The ErrP classifier's bias was set for "a false alarm rate of at most 5%".
- Number: 11 participants. Single-trial ErrP accuracy 89.1% (AUC 0.90). Spelling speed +49.0%.
- Status: V-1206 (PMC full text).

**[Spuler12a]** M. Spüler, M. Bensch, S. Kleih, W. Rosenstiel, M. Bogdan, A. Kübler. "Online use of error-related potentials in healthy users and people with severe motor impairment increases performance of a P300-BCI." *Clin. Neurophysiol.* 123(7):1328–1337, 2012. doi:10.1016/j.clinph.2011.11.082
- Supports: online ErrP correction that includes motor-impaired users. On detection, "the incorrect letter was automatically deleted".
- Number: offline +0.44 bit/trial (6 ALS patients). Online copy-spelling +0.52 bit/trial (17 healthy and 6 motor-impaired participants).
- Status: V-1206 (abstract, Europe PMC); bibliographic details also V-1014 (errp.md).

**[Perrin12]** M. Perrin, E. Maby, S. Daligault, O. Bertrand, J. Mattout. "Objective and subjective evaluation of online error correction during P300-based spelling." *Adv. Hum.-Comput. Interact.* 2012:578295. doi:10.1155/2012/578295
- Supports: **the direct precedent for our fallback rule.** After a detected ErrP, the system re-decides using the second-best guess of its probabilistic classifier. Some users still preferred the speller without automatic correction (per [Chavarriaga14] §8).
- Number: 16 participants.
- Status: V-1014 (errp.md; knowledge-graph.md [L7]).

**[Cruz18]** A. Cruz, G. Pires, U. J. Nunes. "Double ErrP detection for automatic error correction in an ERP-based BCI speller." *IEEE Trans. Neural Syst. Rehabil. Eng.* 26(1):26–36, 2018. doi:10.1109/TNSRE.2017.2755018 · dataset: https://ieee-dataport.org/node/2116
- Supports: automatic correction after a "primary" ErrP. The correction is itself evaluated, "eventually eliciting a 'Secondary ErrP' if the correction is wrong". This is the closest precedent for "one automatic alternative, then stop".
- Number: online ErrP accuracy 88.4% (primary) and 84.8% (secondary). Spelling accuracy 89.9% (≈ +5%) at 2.92 symbols/min.
- Which symbol replaces the wrong one: UNVERIFIED.
- Status: V-1206 (abstract; catalogue records; IEEE DataPort page).

**[Zeyl16b]** T. Zeyl, E. Yin, M. Keightley, T. Chau. "Adding real-time Bayesian ranks to error-related potential scores improves error detection and auto-correction in a P300 speller." *IEEE Trans. Neural Syst. Rehabil. Eng.* 24(1):46–56, 2016. doi:10.1109/TNSRE.2015.2461495
- Supports: fusing the speller's own Bayesian confidence with the ErrP score. The gain "was primarily attributable to the inclusion of P300 confidence in error detection".
- Number: 11 adults. Error detection ≈ 87% sensitivity and 97% specificity. Auto-correction raised selection accuracy by 13.67% and utility by a factor of 4.48.
- Status: V-1206 (abstract, Europe PMC). The replacement rule is UNVERIFIED (it is not in the abstract).

**[Mainsah15]** B. O. Mainsah, K. D. Morton, L. M. Collins, E. W. Sellers, C. S. Throckmorton. "Moving away from error-related potentials to achieve spelling correction in P300 spellers." *IEEE Trans. Neural Syst. Rehabil. Eng.* 23(5):737–743, 2015. doi:10.1109/TNSRE.2014.2374471 · https://pmc.ncbi.nlm.nih.gov/articles/PMC5051344
- Supports: **counter-evidence.** In offline simulations, an ErrP method that flags, deletes and replaces characters did worse than correction from the classifier's own confidences plus a dictionary.
- Number: ErrP-based correction −47% to 0%; dictionary correction +35% to +185%; Bayesian dictionary correction with P300 confidences +44% to +416%, against +43% to +433% for an oracle method with perfect ErrPs.
- Status: V-1206 (abstract); also knowledge-graph.md [L10].

**[Artusi11]** X. Artusi, I. K. Niazi, M.-F. Lucas, D. Farina. "Performance of a simulated adaptive BCI based on experimental classification of movement-related and error potentials." *IEEE J. Emerg. Sel. Topics Circuits Syst.* 1(4):480–488, 2011. doi:10.1109/JETCAS.2011.2177920
- Supports: a **methodological precedent for our trace-driven evaluation**. It combines theoretical expressions with experimentally estimated decoding accuracies for movement-related cortical potentials and ErrPs, and simulates an adaptive BCI.
- Number: error 26% → 14% when ErrPs are added. This figure is reported for the companion EMBC 2011 paper (pp. 3688–3691) and cited as "Artusi 2011" in [Chavarriaga14].
- Status: V-1206 (abstract-level records; full text not read). The 26% → 14% figure is V-1014 via [Chavarriaga14] in errp.md.

### A.3 ErrP as a reward or label for adaptation

**[Llera11]** A. Llera, M. A. J. van Gerven, V. Gómez, O. Jensen, H. J. Kappen. "On the use of interaction error potentials for adaptive brain computer interfaces." *Neural Networks* 24:1120–1127, 2011. https://www.mbfys.ru.nl/staff/v.gomez/Llera10_final.pdf
- Supports: interaction ErrPs used as a reinforcement signal to adapt classifier parameters, including an analysis of how sensitive this is to ErrP misclassification (MEG and simulation).
- Status: V-1014 (errp.md).

**[Llera12]** A. Llera, V. Gómez, H. J. Kappen. "Adaptive classification on brain-computer interfaces using reinforcement signals." *Neural Computation* 24(11):2900–2923, 2012. doi:10.1162/NECO_a_00348 · https://www.mbfys.ru.nl/staff/v.gomez/Llera12_final.pdf
- Supports: the formal model behind ErrP-gated adaptation. The user's intended class is a hidden variable, observed through task features and a binary reinforcement signal. Fitting by EM shows that several existing adaptive classifiers are special cases, and the paper proposes a "constrained means" adaptive classifier.
- Number: significantly outperforms state-of-the-art adaptive classifiers on EEG with *simulated* reinforcement signals. The abstract gives no single figure.
- Status: V-1206 (Crossref abstract).

**[Spuler12b]** M. Spüler, W. Rosenstiel, M. Bogdan. "Online adaptation of a c-VEP brain-computer interface (BCI) based on error-related potentials and unsupervised learning." *PLoS ONE* 7:e51077, 2012. doi:10.1371/journal.pone.0051077
- Supports: online classifier adaptation driven by ErrPs plus unsupervised learning. It shows that ErrPs can be used online to improve adaptive classification.
- Number: 96% accuracy, 144 bit/min.
- Status: V-1014 (errp.md).

**[Zeyl16a]** T. Zeyl, E. Yin, M. Keightley, T. Chau. "Partially supervised P300 speller adaptation for eventual stimulus timing optimization: target confidence is superior to error-related potential score as an uncertain label." *J. Neural Eng.* 13(2):026008, 2016. doi:10.1088/1741-2560/13/2/026008 (PMID 26861029)
- Supports: **the key caution for ErrP-gated pseudo-labelling.** The speller was retrained on confident online trials, labelled with its own output. The P300 posterior ("target confidence") selected trials better than the ErrP score, and the authors conclude that ErrPs are not needed for partially supervised adaptation.
- Number: 11 able-bodied adults, 3 sessions on separate days. Same-day supervised retraining gave +0.9 and +1.9 pp AUC.
- Status: V-1206 (abstract, Europe PMC).

**[Iturrate15]** I. Iturrate, R. Chavarriaga, L. Montesano, J. Minguez, J. d. R. Millán. "Teaching brain-machine interfaces as an alternative paradigm to neuroprosthetics control." *Sci. Rep.* 5:13893, 2015. doi:10.1038/srep13893
- Supports: ErrPs as a ±1 reward for Q-learning, so the device learns the user's goal from ErrPs alone. Shown in three tasks.
- Number: online ErrP decoding 72.5–74.3% (12 subjects). About 12.4 targets reached per run, against about 2.3 for a random policy.
- Status: V-1014 (errp.md).

**[Kim17]** S. K. Kim, E. A. Kirchner, A. Stefes, F. Kirchner. "Intrinsic interactive reinforcement learning – Using error-related potentials for real world human-robot interaction." *Sci. Rep.* 7:17562, 2017. doi:10.1038/s41598-017-17682-7 · https://pmc.ncbi.nlm.nih.gov/articles/PMC5730605/
- Supports: ErrPs as "intrinsically generated implicit feedback (rewards)" and as the "exclusive reward source" for a robot that learns a mapping from gestures to actions. Tested first in simulation, then on a real robot.
- Number: 7 subjects in the simulated scenario. Online single-trial ErrP bACC 91%.
- Status: V-1206 (PMC abstract and introduction).

**[XavierFidencio22]** A. Xavier Fidêncio, C. Klaes, I. Iossifidis. "Error-related potentials in reinforcement learning-based brain-machine interfaces." *Front. Hum. Neurosci.* 16:806517, 2022. doi:10.3389/fnhum.2022.806517
- Supports: a review of non-invasive BMIs that use ErrPs as *learning* signals in an RL framework. It notes that fewer works aim to reduce future mistakes than to correct the current one.
- Status: V-1206 (abstract).

### A.4 MI + ErrP closed loops, 2019–2025

**[Bevilacqua19]** M. Bevilacqua, S. Perdikis, J. d. R. Millán. "On error-related potentials during sensorimotor-based brain-computer interface: explorations with a pseudo-online brain-controlled speller." *IEEE Open J. Eng. Med. Biol.* 1:17–22 (the repository record dates it 2019). doi:10.1109/OJEMB.2019.2962879 · https://repository.essex.ac.uk/26638/
- Supports: ErrPs remain detectable while users operate an MI speller, and there was no evidence that MI feedback interferes with ErrP generation.
- Number: 10 subjects. Pseudo-online ErrP accuracy ≈ 74% with BCI feedback and ≈ 78% without.
- Status: V-1206 (abstract).

**[Mousavi20]** M. Mousavi, L. R. Krol, V. R. de Sa. "Hybrid brain-computer interface with motor imagery and error-related brain activity." *J. Neural Eng.* 17(5):056041, 2020. doi:10.1088/1741-2552/abaa9d · https://pages.ucsd.edu/~desa/JNE2020.pdf
- Supports: a real-time MI BCI that uses MI and error-related activity at the same time, with a per-user logistic regression weighting the two. Offline, the error-related activity was the more reliable source.
- Number: 12 participants. Real-time control was significantly better than with a conventional MI BCI.
- Status: V-1206 (Crossref and abstract).

**[Tao23]** T. Tao, Y. Jia, G. Xu, et al. "Enhancement of motor imagery training efficiency by an online adaptive training paradigm integrated with error related potential." *J. Neural Eng.* 20(1):016029, 2023. doi:10.1088/1741-2552/acb102
- Supports: **the closest MI precedent for both of our ErrP uses.** The ErrP corrects the MI classifier's output *and* generates labels for online adaptive training.
- Number: 13 subjects (experimental and control groups), 6 sessions. Online MI accuracy was 69.76% after 3 sessions and 72.76% after 6. Whole-system (MI + ErrP) online accuracy was 82.61%.
- Status: V-1206 (abstract).

**[XavierFidencio25]** A. Xavier Fidêncio, F. Grün, C. Klaes, I. Iossifidis. "Hybrid brain-computer interface using error-related potential and reinforcement learning." *Front. Hum. Neurosci.* 19:1569411, 2025. doi:10.3389/fnhum.2025.1569411 · https://pmc.ncbi.nlm.nih.gov/articles/PMC12174104/
- Supports: **the nearest methodological neighbour of our simulation.** Contextual bandits (LinUCB, NeuralUCB) learn the mapping from MI features to actions, using ErrPs as the reward, while BCI IV-2b trials are streamed one at a time. It **assumes perfect ErrP classification**: rewards come from the true labels.
- Number: accumulated errors were significantly smaller in the second half of training (p = 0.002). There was no difference between the two agents (p = 0.91).
- Status: V-1206 (PMC full text).

### A.5 What this means for SilentAssist-CL (our synthesis, with the evidence)

1. **Undo plus runner-up has one direct precedent.** [Perrin12] re-decides with the second-best guess. Most systems only cancel, veto or delete [FerrezGraz08; DalSeno10a; Schmidt12; Spuler12a]. With 4 MI classes the runner-up is a real choice, which it is not in a 2-class cursor task.
2. **False positives dominate.** Systems that worked tuned the detector for specificity (false alarms ≤ 5% in [Schmidt12]) [Chavarriaga14].
3. **ErrP-labelled adaptation works in principle** [Spuler12b; Llera12; Tao23]. But **the decoder's own confidence can be the better label** [Zeyl16a; Zeyl16b; Mainsah15]. The simulation should therefore include a confidence-only pseudo-label baseline without ErrPs.
4. **Positioning of the evaluation.** [XavierFidencio25] simulates ErrP-rewarded learning on BCI IV-2b with *perfect* ErrPs. [Artusi11] simulates using measured accuracies. Our simulation injects *measured* cross-session operating points from BNCI 013-2015.
5. **Validity limits to state.** BNCI 013-2015 gives observation ErrPs, not interaction ErrPs [Chavarriaga10; Ferrez08]. ErrPs are smaller, or absent, in some SCI users [Keyl19; LopesDias21].

---

## B. Context priors and knowledge in BCIs

### B.1 Language-model priors fused with EEG evidence (the speller precedent for "prior × likelihood")

**[Speier12]** W. Speier, C. Arnold, J. Lu, R. K. Taira, N. Pouratian. "Natural language processing with dynamic classification improves P300 speller accuracy and bit rate." *J. Neural Eng.* 9(1):016004, 2012. doi:10.1088/1741-2560/9/1/016004 · https://pmc.ncbi.nlm.nih.gov/articles/PMC3360927
- Supports: fuses a trigram language-model prior with EEG classifier evidence (stepwise LDA plus naive Bayes). This is the same posterior ∝ prior × likelihood structure as our KG fusion.
- Number: 6-subject pilot. Significant accuracy gains and a 40–60% higher bit rate.
- Status: V-1206 (abstract).

**[Kindermans12a]** P.-J. Kindermans, D. Verstraeten, B. Schrauwen. "A Bayesian model for exploiting application constraints to enable unsupervised training of a P300-based BCI." *PLoS ONE* 7(4):e33758, 2012. doi:10.1371/journal.pone.0033758
- Supports: application constraints encoded as structure in a Bayesian model, which enables unsupervised training.
- Status: V-1206 (Europe PMC record; full text not read).

**[Kindermans12b]** P.-J. Kindermans, H. Verschore, D. Verstraeten, B. Schrauwen. "A P300 BCI for the masses: prior information enables instant unsupervised spelling." *Advances in Neural Information Processing Systems 25* (NIPS 2012). https://papers.nips.cc/paper_files/paper/2012/hash/c042f4db68f23406c6cecf84a7ebb0fe-Abstract.html
- Supports: prior knowledge (a language model, plus other subjects' data via transfer learning) inside a hierarchical probabilistic model. Unsupervised performance "parallels and in some cases even surpasses" supervised models.
- Status: V-1206 (abstract). The page numbers differ between indexes (DBLP 719–727, mlanthology 710–718), so they are UNVERIFIED.

**[Orhan12]** U. Orhan, K. E. Hild II, D. Erdogmus, B. Roark, B. Oken, M. Fried-Oken. "RSVP Keyboard: an EEG based typing interface." Proc. IEEE ICASSP 2012. doi:10.1109/ICASSP.2012.6287966 · https://pmc.ncbi.nlm.nih.gov/articles/PMC3771530
- Supports: "The fusion of language and EEG evidence is achieved using a probabilistic framework". The system "tightly incorporates language models into the decision mechanism". Initial results come from healthy and locked-in users.
- Status: V-1206 (PMC author manuscript). Page numbers are UNVERIFIED.

**[Speier16]** W. Speier, C. Arnold, N. Pouratian. "Integrating language models into classifiers for BCI communication: a review." *J. Neural Eng.* 13(3):031002, 2016. doi:10.1088/1741-2560/13/3/031002
- Supports: a review of how language models enter BCI classifiers: word completion, classification, dynamic stopping, unsupervised learning, error correction and evaluation.
- Status: V-1206 (abstract).

**[Perdikis14]** S. Perdikis, R. Leeb, J. Williamson, A. Ramsay, M. Tavella, L. Desideri, E.-J. Hoogerwerf, A. Al-Khodairy, R. Murray-Smith, J. d. R. Millán. "Clinical evaluation of BrainTree, a motor imagery hybrid BCI speller." *J. Neural Eng.* 11(3):036003, 2014. doi:10.1088/1741-2560/11/3/036003
- Supports: an **MI** BCI that uses contextual information from a language model, together with hybrid error handling. This is evidence that context priors help MI as well as P300.
- Number: 6 severely disabled end-users and 10 able-bodied users. The paper derives a requirement of ≥ 80% command accuracy for code-based application control.
- Status: V-1206 (abstract).

**[Kittler98]** J. Kittler, M. Hatef, R. P. W. Duin, J. Matas. "On combining classifiers." *IEEE Trans. Pattern Anal. Mach. Intell.* 20(3):226–239, 1998. doi:10.1109/34.667881
- Supports: the classic framework for combining evidence from several classifiers (product and sum rules).
- Status: bibliographic details V-1206 (Crossref). The content statement was not re-read this session (UNVERIFIED here); the paper is also cited in assistive-ux-safety.md ref 44.

### B.2 Shared control and context-aware assistive BCIs

**[Millan10]** J. d. R. Millán, R. Rupp, G. R. Müller-Putz, et al. "Combining brain–computer interfaces and assistive technologies: state-of-the-art and challenges." *Front. Neurosci.* 4:161, 2010. doi:10.3389/fnins.2010.00161 · https://pmc.ncbi.nlm.nih.gov/articles/PMC2944670/
- Supports: shared control, where "the outputs of the BCI are combined with the information about the environment" and "shared control can make target-oriented control easier, can inhibit pointless mental commands"; ErrPs, since "errors made by the BCI can be reliably recognized and corrected"; and hybrid BCIs as a main direction.
- Status: V-1206 (PMC full text, quoted).

**[Vanacker07]** G. Vanacker, J. d. R. Millán, E. Lew, P. W. Ferrez, F. Galán Moles, J. Philips, H. Van Brussel, M. Nuttin. "Context-based filtering for assisted brain-actuated wheelchair driving." *Comput. Intell. Neurosci.* 2007:25130. doi:10.1155/2007/25130 · https://pmc.ncbi.nlm.nih.gov/articles/PMC2267887
- Supports: **the closest pre-KG precedent for a context prior.** The system estimates the environmental context, builds a probability distribution over steering commands from it, and uses that to filter out likely erroneous BCI commands.
- Number: 2 healthy subjects on their first training day. Driving performance improved with shared control.
- Status: V-1206 (abstract).

**[Tonin10]** L. Tonin, R. Leeb, M. Tavella, S. Perdikis, J. d. R. Millán. "The role of shared-control in BCI-based telepresence." Proc. IEEE Int. Conf. Systems, Man and Cybernetics 2010, pp. 1462–1466. doi:10.1109/ICSMC.2010.5642338
- Supports: with shared control, users drove a telepresence robot through a task with several targets and obstacles in less time and with fewer mental commands.
- Status: V-1206 (Crossref and abstract).

**[Leeb15]** R. Leeb, L. Tonin, M. Rohm, L. Desideri, T. Carlson, J. d. R. Millán. "Towards independence: a BCI telepresence robot for people with severe motor disabilities." *Proc. IEEE* 103(6):969–982, 2015. doi:10.1109/JPROC.2015.2419736
- Supports: shared control "interprets the user's commands in context", which lets end-users perform complex tasks with a lower workload.
- Number: 9 end-users with motor disabilities performed similarly to 10 healthy users who knew the environment.
- Status: V-1206 (abstract).

### B.3 Smart-home BCIs, ontologies and knowledge graphs

**[Kosmyna16]** N. Kosmyna, F. Tarpin-Bernard, N. Bonnefond, B. Rivet. "Feasibility of BCI control in a realistic smart home environment." *Front. Hum. Neurosci.* 10:416, 2016. doi:10.3389/fnhum.2016.00416 · https://pmc.ncbi.nlm.nih.gov/articles/PMC4999433
- Supports: BCI control of lighting, a TV, shutters and an appliance in a real smart-home platform (Domus). The BCI paradigm was not checked (UNVERIFIED).
- Number: 12 healthy and 2 disabled participants. Task accuracy 77% (healthy) and 81% (disabled).
- Status: V-1206 (abstract).

**[BCIO18]** S. J. Rodríguez Méndez, J. K. Zao. "BCI Ontology: a context-based sense and actuation model for brain-computer interactions." Proc. 9th Semantic Sensor Networks Workshop (SSN@ISWC 2018), CEUR-WS Vol-2213, pp. 32–47. https://ceur-ws.org/Vol-2213/paper3.pdf · namespace https://w3id.org/BCI-ontology#
- Supports: an OWL 2 ontology for BCI metadata with a context model ("surroundings"). It is aligned to SOSA/SSN, SAN/IoT-O and DUL, has a sense model (context → subject) and an actuation model (subject → context), and is meant to support semantic queries for "Adaptive BCI".
- It models sessions and context. It is **not** a decoder prior.
- Status: V-1206 (abstract and records).

**[Labutin24]** I. A. Labutin, S. I. Chuprina. "Ontology-based neurointerface IoT integration approach." *Proc. ISP RAS* 36(2):91–108, 2024. doi:10.15514/ISPRAS-2024-36(2)-8 · https://www.mathnet.ru/eng/tisp876
- Supports: a managing ontology drives automatic generation of a "smart mediator" between a neurointerface and an IoT infrastructure. The abstract mentions no context-scored device selection and no SAREF.
- Status: V-1206 (Math-Net.Ru record). This resolves the UNVERIFIED details in knowledge-graph.md [L5].

**[SAREF]** ETSI SmartM2M. *SAREF: the Smart Applications REFerence ontology* (core, ETSI TS 103 264), v4.1.1 documentation. https://saref.etsi.org/core/v4.1.1/
- Supports: the device, function, command and state vocabulary used by our KG.
- Status: V-1014 (knowledge-graph.md [S1], [S2]).

**[Daniele15]** L. Daniele, F. den Hartog, J. Roes. "Created in close interaction with the industry: the Smart Appliances REFerence (SAREF) ontology." In *Formal Ontologies Meet Industry (FOMI 2015)*, LNBIP 225, Springer, pp. 100–112, 2015. doi:10.1007/978-3-319-21545-7_9
- Supports: the original SAREF paper, which ETSI recommends citing for SAREF v1.1.1.
- Status: V-1206 (Springer and Canberra records; full text not read).

**[Shiinoki25]** S. Shiinoki, S. Iwama, J. Ushiba. "Human intention inference with a large language model can enhance brain-computer interface control: a proof-of-concept study." bioRxiv 2025. doi:10.1101/2025.06.01.657282
- Supports: a knowledge-driven intent prior. An LLM agent fuses neural and oculomotor signals with the screen context, and is reported to beat data-driven decoding.
- Status: V-1206 (abstract-level records only). It is a preprint, not peer-reviewed. Its numbers are UNVERIFIED because bioRxiv returned HTTP 403.

**[L1]/[L3]** Deployed assistants resolve under-specified device commands from the user's room: Amazon US 11,756,541 B1 (2023); Home Assistant "Year of the Voice – Chapter 5" (2023). URLs are in knowledge-graph.md.
- Status: V-1014 (knowledge-graph.md [L1], [L3]).

**Novelty statement: word it as "we did not find".**
- Searches on 2026-10-14 (knowledge-graph.md §3.1) and today (BCI ontology, smart-home BCI, "knowledge graph" + BCI intent) found **no published system** that fuses an MI decoder's posterior with a smart-home ontology/KG context prior by Bayes' rule **and** closes the loop with ErrPs.
- The nearest pieces: context filtering without a KG [Vanacker07]; language-model priors in spellers [Speier12; Perdikis14]; ontologies for integration rather than decoding [BCIO18; Labutin24]; MI + ErrP without a context prior [Mousavi20; Tao23]; LLM context fusion, preprint only [Shiinoki25].
- Status: **UNVERIFIED as exhaustive.**

---

## C. Adaptation across sessions

**[Shenoy06]** P. Shenoy, M. Krauledat, B. Blankertz, R. P. N. Rao, K.-R. Müller. "Towards adaptive classification for BCI." *J. Neural Eng.* 3(1):R13–R23, 2006. doi:10.1088/1741-2560/3/1/R02 · https://homes.cs.washington.edu/~rao/neng-bci06.pdf
- Supports: **bias adaptation** as the main cross-session fix: "a bias adaptation in combination with an offline feature selection scheme significantly increases BCI performance", and "the strongest source of non-stationarity stems from the difference between calibration and feedback sessions". It compares the REBIAS, RETRAIN and RECSP schemes.
- Status: V-1206 (full text read).

**[Vidaurre11]** C. Vidaurre, M. Kawanabe, P. von Bünau, B. Blankertz, K.-R. Müller. "Toward unsupervised adaptation of LDA for brain–computer interfaces." *IEEE Trans. Biomed. Eng.* 58(3):587–597, 2011. doi:10.1109/TBME.2010.2093133
- Supports: label-free adaptation of an LDA classifier against EEG non-stationarity in MI BCIs.
- Number: 3 procedures compared on 19 datasets. The chosen one was evaluated on 80 healthy users and 4 high-level SCI patients. Online, it was significantly better than the supervised state of the art (per a university repository record).
- Status: V-1206 (abstract-level records).

**[HeWu20]** H. He, D. Wu. "Transfer learning for brain–computer interfaces: a Euclidean space data alignment approach." *IEEE Trans. Biomed. Eng.* 67(2):399–410, 2020. doi:10.1109/TBME.2019.2913914 · arXiv:1808.05464
- Supports: Euclidean alignment (EA), an unsupervised alignment of trials in Euclidean space that needs no labels from the new subject or session. Evaluated on MI and ERP tasks. SFE-GAT+ uses it (docs/improving-results.md, D-2).
- Status: V-1206 (Crossref and arXiv abstract).

**[Zanini18]** P. Zanini, M. Congedo, C. Jutten, S. Said, Y. Berthoumieu. "Transfer learning: a Riemannian geometry framework with applications to brain–computer interfaces." *IEEE Trans. Biomed. Eng.* 65(5):1107–1116, 2018. doi:10.1109/TBME.2017.2742541 · https://hal.archives-ouvertes.fr/hal-01923278
- Supports: Riemannian re-centring, an affine transform of each session's or subject's covariance matrices that makes them comparable, for cross-session and cross-subject transfer.
- Status: V-1206 (HAL record and abstract).

**[Saerens02]** M. Saerens, P. Latinne, C. Decaestecker. "Adjusting the outputs of a classifier to new a priori probabilities: a simple procedure." *Neural Computation* 14(1):21–41, 2002. doi:10.1162/089976602753284446
- Supports: re-weighting a trained classifier's posteriors to new class priors without retraining, with an EM procedure that estimates the new priors from unlabelled data. This is the formal basis for swapping the decoder's training prior for the KG context prior, and for shifting the ErrP detector to the deployment error rate.
- Status: V-1206 (Crossref and UCLouvain records). It was UNVERIFIED in errp.md.

---

## D. Metrics and calibration

**[Wolpaw02]** J. R. Wolpaw, N. Birbaumer, D. J. McFarland, G. Pfurtscheller, T. M. Vaughan. "Brain–computer interfaces for communication and control." *Clin. Neurophysiol.* 113(6):767–791, 2002. doi:10.1016/S1388-2457(02)00057-3
- Supports: the standard ITR, B = log₂N + P log₂P + (1 − P) log₂[(1 − P)/(N − 1)] bits per selection. It assumes errors are spread evenly over the classes and that every selection takes the same time.
- Status: citation V-1206 (PubMed record). The formula is verified via [McFarland03] Eq. 1 in assistive-ux-safety.md (2026-10-14).

**[McFarland03]** D. J. McFarland, W. A. Sarnacki, J. R. Wolpaw. "Brain–computer interface (BCI) operation: optimizing information transfer rates." *Biol. Psychol.* 63:237–251, 2003. doi:10.1016/S0301-0511(03)00073-5
- Supports: the ITR formula (Eq. 1). 4 targets maximised bit rate for 6 of 8 users.
- Status: from assistive-ux-safety.md ref 4 (2026-10-14, "Eq. 1 verified").

**[DalSeno10b]** B. Dal Seno, M. Matteucci, L. T. Mainardi. "The utility metric: a novel method to assess the overall performance of discrete brain–computer interfaces." *IEEE Trans. Neural Syst. Rehabil. Eng.* 18(1):20–28, 2010. doi:10.1109/TNSRE.2009.2032642
- Supports: a utility metric that accounts for both the classifier and the interface. It was tested on a P300 speller with and without an error-correction system (ECS) of given recall. Monte Carlo simulations show that it predicts performance better than ITR. This makes it the natural metric for undo and fallback policies.
- Closed form for a fully synchronous speller with N − 1 symbols plus backspace, accuracy p and time per selection c: **U = (2p − 1)·log₂(N − 1)/c for p > 0.5, else 0**, as restated in [Ma23] Eq. (7).
- Status: citation V-1206 (Crossref and abstract). The closed form is V-1206 via the secondary source [Ma23] only.

**[Ma23]** G. Ma, J. Kang, D. E. Thompson, J. E. Huggins. "BCI-Utility metric for asynchronous P300 brain-computer interface systems." *IEEE Trans. Neural Syst. Rehabil. Eng.* 31:3968–3977, 2023. doi:10.1109/TNSRE.2023.3322125 · https://pmc.ncbi.nlm.nih.gov/articles/PMC10681042/
- Supports: restates the Dal Seno closed form and extends utility to asynchronous systems.
- Status: V-1206 (PMC full text).

**[Thompson14]** D. E. Thompson, L. R. Quitadamo, L. Mainardi, et al. "Performance measurement for brain–computer or brain–machine interfaces: a tutorial." *J. Neural Eng.* 11(3):035001, 2014. doi:10.1088/1741-2560/11/3/035001
- Supports: notes and checklists for reporting BCI performance, from a 2013 International BCI Meeting workshop. Use it to justify reporting accuracy, ITR and utility together, each with its assumptions.
- Status: V-1206 (abstract). Its specific recommendations are UNVERIFIED (full text not read).

**[Guo17]** C. Guo, G. Pleiss, Y. Sun, K. Q. Weinberger. "On calibration of modern neural networks." Proc. ICML 2017, PMLR 70:1321–1330. https://proceedings.mlr.press/v70/guo17a.html
- Supports: temperature scaling, "a single-parameter variant of Platt Scaling", is "surprisingly effective at calibrating predictions". It is needed because Bayesian fusion and cost thresholds assume calibrated posteriors.
- Status: V-1206 (PMLR page).

**[Elkan01]** C. Elkan. "The foundations of cost-sensitive learning." Proc. IJCAI 2001.
- Supports: the Bayes-optimal threshold t\* = (C_FP − C_TN)/[(C_FP − C_TN) + (C_FN − C_TP)], used for the undo decision (errp.md §9).
- Status: V-1014 (errp.md); page numbers UNVERIFIED.

**[Platt99]** J. Platt. Probabilistic outputs for SVMs (1999). UNVERIFIED (errp.md). Cite it only through [Guo17].

---

## E. MI decoders on BCI Competition IV-2a

### E.1 Dataset and reference points

**[Brunner08]** C. Brunner, R. Leeb, G. R. Müller-Putz, A. Schlögl, G. Pfurtscheller. "BCI Competition 2008 – Graz data set A." https://www.bbci.de/competition/iv/desc_2a.pdf
- Supports: 9 subjects; 4 MI classes (left hand, right hand, both feet, tongue); 2 sessions on different days (T labelled, E originally held out) with 288 trials each; 22 EEG + 3 EOG channels at 250 Hz, 0.5–100 Hz band-pass; cue at t = 2 s, MI until t = 6 s, no feedback.
- Status: V-1014 (bci-eeg.md [R1]).

**[Tangermann12]** M. Tangermann, K.-R. Müller, A. Aertsen, N. Birbaumer, C. Braun, C. Brunner, R. Leeb, C. Mehring, K. J. Miller, G. R. Müller-Putz, G. Nolte, G. Pfurtscheller, H. Preissl, G. Schalk, A. Schlögl, C. Vidaurre, S. Waldert, B. Blankertz. "Review of the BCI Competition IV." *Front. Neurosci.* 6:55, 2012. doi:10.3389/fnins.2012.00055
- Supports: the official review of the competition that released IV-2a. The winners of data sets 1, 2a and 2b used CSP variants.
- Status: V-1206 (abstract). The author list matches the TU Berlin BibTeX key.

**[CompIV]** BCI Competition IV results, data set 2a. https://www.bbci.de/competition/iv/results/index.html
- Number: the winner was FBCSP (Ang et al.) with κ 0.57.
- Status: V-1014 (bci-eeg.md [R2]). The FBCSP paper is Ang et al., *Front. Neurosci.* 6:39 (2012), doi:10.3389/fnins.2012.00039 (bci-eeg.md [R34]; improving-results.md). That DOI was not re-checked today.

**[SFE-GAT]** X. Gao, G. Cao, G. Ma. "SFE-GAT: Structure-Feature Evolution Graph Attention Network for Motor Imagery Decoding." *Sensors* 26(5):1730, 2026. doi:10.3390/s26051730 (local copy `sensors-26-01730-v2.pdf`)
- Supports: our base decoder.
- Number: 77.70% SD and 66.59% SI (Table 3). Our paper-literal replication reached 35.68% SD (docs/improving-results.md).
- Status: V-1014 (base-paper.md; bci-eeg.md [R23]).

### E.2 ATCNet, and whether its training validates on session E

**[ATCNet22]** H. Altaheri, G. Muhammad, M. Alsulaiman. "Physics-informed attention temporal convolutional network for EEG-based motor imagery classification." *IEEE Trans. Ind. Informat.* 19(2):2249–2258, 2023 (online 9 Aug 2022). doi:10.1109/TII.2022.3197419 · code: https://github.com/Altaheri/EEG-ATCNet (Apache-2.0)
- Number: **85.38% SD and 70.97% SI** (abstract; Papers with Code lists 85.4% / κ 0.81). The repository README lists **81.10%** under its Train/Val/Test methodology; same table: EEGNet 68.67, EEG-TCNet 65.36, TCNet_Fusion 69.83, MBEEG_SENet 69.21, ShallowConvNet 67.48, DeepConvNet 42.78.
- Architecture (code defaults in `models.py` and `attention_models.py`; the braindecode docs list the same values "as in [1]", i.e. the paper: https://braindecode.org/stable/generated/braindecode.models.ATCNet.html): input 4.5 s (1.5–6 s = 1,125 samples at 250 Hz); EEGNet-style conv block F1 = 16, D = 2, kernels 64 then 16, pooling 8 then 7, dropout 0.3; **5 sliding windows**; multi-head self-attention with **2 heads**, head dimension 8, dropout 0.5; TCN **depth 2, kernel 4**, 32 filters, dropout 0.3, ELU; window outputs averaged.
- Training: `main_TrainTest.py` uses Adam with lr 0.001, batch 64, **1,000 epochs**, early-stopping patience 300 and 10 runs per subject. `main_TrainValTest.py` uses 500 epochs, patience 100, and `n_train` 1 in its default config.
- Status: V-1206 (abstract via an IEEE-record mirror; repository code, README and braindecode docs read today). Earlier entries: bci-eeg.md [R26], [R26b]; improving-results.md.

**Finding: yes. The paper-era script uses session E as validation data for checkpoint selection, early stopping, and best-of-10-run selection.** Read today, 2026-12-06:
- `preprocess.py` loads the test set from the E file: `a = sio.loadmat(data_path+'A0'+str(subject)+'E.mat')` (called as `X_test, y_test = load_BCI2a_data(path, subject+1, False)`).
- `main_TrainTest.py`:
  - `history = model.fit(X_train, y_train_onehot, validation_data=(X_test, y_test_onehot),`
  - `ModelCheckpoint(filepath, monitor='val_accuracy', verbose=0, save_best_only=True, save_weights_only=True, mode='max'),`
  - `EarlyStopping(monitor='val_accuracy', verbose=1, mode='max', patience=patience)`
  - Best run per subject: `y_pred = model.predict(X_test).argmax(axis=-1)` … `acc[sub, train] = accuracy_score(labels, y_pred)` … `best_run = np.argmax(acc[sub,:])`
- README: "The current `main_TrainTest.py` follows the methodology described in Paper 1 and Paper 2, but its evaluation approach does not align with current best practices", and it points to `main_TrainValTest.py`.
- `main_TrainValTest.py` fixes this: `train_test_split(X_train, y_train_onehot, test_size=0.2, random_state=42)` takes validation from session T; `ModelCheckpoint(filepath, monitor='val_loss', …, mode='min')`; the best run is selected on `X_val`; the reported figure is the average over runs.
- `main.py` does not exist on the main branch (HTTP 404).
- **Implication.** By the README's own account, the paper's 85.38% comes from the test-validated protocol. For a fair session-T → session-E comparison, cite **81.10%**, with 85.38% as the paper's number in a footnote. The inference that 85.38% was produced by `main_TrainTest.py` rests on the README's wording; we did not read the paper's methods section.

### E.3 Other convolutional and transformer references

**[EEGNet18]** V. J. Lawhern et al. "EEGNet: a compact convolutional neural network for EEG-based brain–computer interfaces." *J. Neural Eng.* 15(5):056013, 2018. arXiv:1611.08024
- Number: the original paper used within-subject 4-fold CV on IV-2a, not T→E. Independent T→E reruns: 73.15% (FBCNet authors), 68.67% (ATCNet repository, Train/Val/Test), 77.39% (CTNet). SFE-GAT Table 3: 72.22% SD / 59.72% SI.
- Status: V-1014 (bci-eeg.md [R32], [R24], [R26], [R27]).

**[EEGTCNet20]** T. M. Ingolfsson, M. Hersche, X. Wang, N. Kobayashi, L. Cavigelli, L. Benini. "EEG-TCNet: an accurate temporal convolutional network for embedded motor-imagery brain–machine interfaces." Proc. IEEE SMC 2020, pp. 2958–2965. doi:10.1109/SMC42975.2020.9283028 · arXiv:2006.00622
- Number: **77.35%** with one fixed hyperparameter set, and 83.84% with per-subject hyperparameters. How the per-subject choices were selected relative to session E is UNVERIFIED. The ATCNet-repository rerun gives 65.36%.
- Status: V-1206 (arXiv abstract; Crossref via search).

**[Conformer23]** Y. Song, Q. Zheng, B. Liu, X. Gao. "EEG Conformer: convolutional transformer for EEG decoding and visualization." *IEEE Trans. Neural Syst. Rehabil. Eng.* 31:710–719, 2023. doi:10.1109/TNSRE.2022.3230250 · https://github.com/eeyhsong/EEG-Conformer
- Number: **78.66%** hold-out (repository). The code returns the best per-epoch *test* accuracy (`bestAcc`), so this number is selected on test. CTNet rerun: 77.66%. SFE-GAT Table 3: 70.14%.
- Status: V-1014 (bci-eeg.md [R25], [R25b]).

**[FBCNet21]** R. Mane et al. "FBCNet: a multi-view convolutional neural network for brain-computer interface." arXiv:2104.01233, 2021.
- Number: **76.20%** hold-out T→E (0–4 s post-cue, 20% of T used for validation, κ 0.683); 79.03% with 10-fold CV.
- Status: V-1014 (bci-eeg.md [R24]).

**[CTNet24]** W. Zhao, X. Jiang, B. Zhang, S. Xiao, S. Weng. "CTNet: a convolutional transformer network for EEG-based motor imagery classification." *Sci. Rep.* 14:20237, 2024. doi:10.1038/s41598-024-71118-7
- Number: 82.52% SD and 58.64% LOSO.
- Status: V-1014 (bci-eeg.md [R27]).

### E.4 Recent graph-neural-network MI decoders (2023–2026)

**[MBGANet23]** W. Ma, C. Wang, X. Sun, X. Lin, L. Niu, Y. Wang. "MBGA-Net: a multi-branch graph adaptive network for individualized motor imagery EEG classification." *Comput. Methods Programs Biomed.* 240:107641, 2023. doi:10.1016/j.cmpb.2023.107641
- Number: 87.49% mean accuracy, κ 0.83 (SD of κ 0.08) on IV-2a. The abstract does not state the evaluation protocol (UNVERIFIED).
- Status: V-1206 (abstract, Europe PMC).

**[Tan24]** X. Tan, D. Wang, M. Xu, J. Chen, S. Wu. "Efficient multi-view graph convolutional network with self-attention for multi-class motor imagery decoding." *Bioengineering* 11(9):926, 2024. doi:10.3390/bioengineering11090926 · https://pmc.ncbi.nlm.nih.gov/articles/PMC11428916/
- Number: 78.26% mean on IV-2a. Trained on session 1 and tested on session 2, with an 80/20 train/validation split inside session 1.
- Status: V-1206 (PMC full text).

**[AGTCNet25]** G. B. S. Lim, B. G. S. Lim, A. A. Bandala, J. A. C. Jose, T. S. C. Chu, E. Sybingco. "AGTCNet: a graph-temporal approach for principled motor imagery EEG classification." arXiv:2506.21338, 2025. The arXiv metadata gives *IEEE Access* 13:187383–187409 (2025).
- Number: 66.82% subject-independent (moving average); 82.88% after subject-specific fine-tuning.
- Status: V-1206 (arXiv abstract). The journal details come from the arXiv metadata only.

**[PLVCNNM23]** A PLV-based graph CNN ("PLV-CNNM"). *Front. Neurosci.* 2023. doi:10.3389/fnins.2023.1288433
- Number: 75.10% SD.
- Status: cited 2026-12-05 in docs/improving-results.md §2. Authors and title were not re-checked (UNVERIFIED here).

---

## Key numbers

| Claim | Number | Source key | Status |
|---|---|---|---|
| Interaction ErrP peaks at FCz | +200 / −250 / +320 / −450 ms | [Ferrez08] | V-1014 |
| Observation ErrP peaks (BNCI paradigm) | +200 / −260 / +330 ms | [Chavarriaga10] | V-1014 |
| BNCI 013-2015 design | 6 subjects × 2 sessions, 64 ch at 512 Hz, P(error) ≈ 0.20 | [BNCI013] | V-1014 |
| Cross-session ErrP detection on BNCI | TNR 75.81%, TPR 63.21% | [Chavarriaga10] | V-1014 |
| Within-session sLDA on BNCI | 77.14% BA | [Yasemin23] | V-1014 |
| Typical single-trial ErrP accuracy | 70–80% | [Chavarriaga14] | V-1014 |
| MI + ErrP online cancellation | MI error ≈ 30% → 7% (30–35% rejected) | [FerrezGraz08] | V-1014 |
| ErrP veto in a speller | Speed +49.0%; ErrP 89.1%, AUC 0.90; false alarms ≤ 5% | [Schmidt12] | V-1206 |
| ErrP deletion in a P300 speller | +0.52 bit/trial online | [Spuler12a] | V-1206 (abstract) |
| Second-best re-decision after an ErrP | Used online with 16 participants | [Perrin12] | V-1014 |
| Double-ErrP correction | ErrP 88.4% / 84.8%; spelling 89.9% | [Cruz18] | V-1206 (abstract) |
| Bayesian rank + ErrP auto-correction | Sensitivity 87% / specificity 97%; accuracy +13.67%; utility ×4.48 | [Zeyl16b] | V-1206 (abstract) |
| ErrP correction vs confidence/dictionary | −47–0% vs +35–185% | [Mainsah15] | V-1206 (abstract) |
| Movement potentials + ErrP (simulation) | Error 26% → 14% | [Artusi11] via [Chavarriaga14] | V-1014 |
| ErrP-adapted c-VEP BCI | 96%, 144 bit/min | [Spuler12b] | V-1014 |
| ErrP-driven RL "teaching" | Online ErrP 72.5–74.3%; 12.4 vs 2.3 targets per run | [Iturrate15] | V-1014 |
| ErrP as the only reward for a robot | bACC 91% (online, single-trial) | [Kim17] | V-1206 |
| Target confidence vs ErrP as a pseudo-label | Confidence better; ErrPs "not needed" | [Zeyl16a] | V-1206 (abstract) |
| ErrP during an MI speller | ≈ 74% (with feedback) / ≈ 78% (without), pseudo-online | [Bevilacqua19] | V-1206 (abstract) |
| MI + ErrP correction and adaptive training | MI online 72.76%; whole system 82.61% | [Tao23] | V-1206 (abstract) |
| ErrP amplitude in SCI | wN1 −0.27 µV vs −1.55 µV | [Keyl19] | V-1014 |
| SCI users with no clear ErrP | 4 of 8 | [LopesDias21] | V-1014 |
| Language-model prior in a P300 speller | Bit rate +40–60% | [Speier12] | V-1206 (abstract) |
| MI speller with a language model: accuracy needed | ≥ 80% command accuracy | [Perdikis14] | V-1206 (abstract) |
| Shared-control telepresence | 9 end-users ≈ 10 healthy controls | [Leeb15] | V-1206 (abstract) |
| Smart-home BCI task accuracy | 77% healthy / 81% disabled | [Kosmyna16] | V-1206 (abstract) |
| ITR | B = log₂N + P log₂P + (1−P) log₂[(1−P)/(N−1)] | [Wolpaw02], [McFarland03] | V-1014 (formula) |
| Utility, synchronous speller | U = (2p−1)·log₂(N−1)/c for p > 0.5 | [DalSeno10b] via [Ma23] | V-1206 (secondary) |
| IV-2a design | 9 subjects, 4 classes, 2 × 288 trials, 22 EEG at 250 Hz | [Brunner08] | V-1014 |
| Competition IV-2a winner | κ 0.57 (FBCSP) | [CompIV] | V-1014 |
| SFE-GAT | 77.70% SD / 66.59% SI | [SFE-GAT] | V-1014 |
| ATCNet, paper (test-validated protocol) | 85.38% SD / 70.97% SI | [ATCNet22] | V-1206 (abstract) |
| ATCNet, repository Train/Val/Test | 81.10% | [ATCNet22] README | V-1206 |
| ATCNet hyperparameters | 5 windows; 2 heads × dim 8; TCN depth 2, kernel 4; F1 16, D 2, kernel 64; 1,000 epochs | [ATCNet22] code | V-1206 |
| EEG-TCNet | 77.35% (fixed) / 83.84% (per-subject hyperparameters) | [EEGTCNet20] | V-1206 |
| EEG Conformer | 78.66% (best test epoch) | [Conformer23] | V-1014 |
| FBCNet | 76.20% T→E | [FBCNet21] | V-1014 |
| EEGNet, independent T→E reruns | 68.67–77.39% | [EEGNet18] + reruns | V-1014 |
| CTNet | 82.52% SD / 58.64% LOSO | [CTNet24] | V-1014 |
| MBGA-Net (GNN) | 87.49%, κ 0.83 (protocol UNVERIFIED) | [MBGANet23] | V-1206 (abstract) |
| Multi-view GCN (GNN) | 78.26%, session 1 → 2 | [Tan24] | V-1206 |
| AGTCNet (GNN) | 66.82% SI / 82.88% fine-tuned | [AGTCNet25] | V-1206 (abstract) |

**Reference count:** 72 keyed entries.
- **47 checked today (V-1206).** Of these, [Kittler98] and [Kindermans12a] were checked at the bibliographic level only, and [Shiinoki25] at the abstract level with its results UNVERIFIED.
- **23 reused** from the 2026-10-14 briefs (V-1014; [McFarland03] comes from assistive-ux-safety.md).
- **2 UNVERIFIED:** [Platt99] and [PLVCNNM23]. The novelty statement (§B.3) is also UNVERIFIED as exhaustive.
- Field-level flags (page numbers, replacement rules, protocols) are marked inside the entries.
