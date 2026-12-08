# SilentAssist: FYP auxiliary forms 10-13

**Ali Farqaleet, Abdul Haseeb, Issa Sultan** · Supervisor: **Dr. Adil Majeed** · FAST-NUCES Islamabad · 8 December 2026 (v3)

The same content is Appendix B of `docs/report/SilentAssist-CL-report.pdf`. Section and table numbers (§, Table) refer to that report.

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
