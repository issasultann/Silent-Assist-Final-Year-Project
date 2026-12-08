# SilentAssist — FYP-1 Final Evaluation Speaker Script

**Project:** F26-192-GRIND  |  **Presentation:** `FYP-1-Final-Evaluation-Presentation.pptx` (12 Slides)
**Speaker Order:** Issa Sultan (Slides 1–4) → Abdul Haseeb Siddiqui (Slides 5–8) → Ali Farqaleet (Slides 9–12)
**Estimated Duration:** ~9–10 minutes total (~3 minutes per member) + Live Demo & Q&A

---

## Slide 01 — SilentAssist (Issa Sultan)

Assalam-o-Alaikum respected panel members and Dr. Adil. I am Issa Sultan, presenting SilentAssist — Project F26-192-GRIND — alongside my teammates Abdul Haseeb Siddiqui and Ali Farqaleet, supervised by Dr. Adil Majeed. SilentAssist is an adaptive EEG-based assistive smart-home system built for patients with severe motor impairment who cannot rely on touch, mouse, or voice controls. Our vision is built on three pillars: decoding four motor-imagery thoughts from EEG, understanding the room and device context through a knowledge graph, and acting safely through risk-gated home control.

## Slide 02 — Fixed Actions (Issa Sultan)

Starting directly with the feedback from our Proposal Defense, the panel asked us to clearly define the controlled activities, actions, and fixed movements. On the left, we locked the system to four fixed motor-imagery movements from BCI Competition IV-2a: Right Hand moves Next, Left Hand moves Previous, Both Feet selects or confirms, and Tongue goes Back or cancels. Because navigation uses discrete scanning tokens instead of free cursor movement, there is zero cursor drift. On the right, we fixed five smart-home activity groups across two rooms: three lights with ON/OFF and brightness, a multi-speed ceiling fan, an air conditioner guarded strictly between 18 and 30 degrees Celsius, a smart TV, and four multi-device presets.

## Slide 03 — System Pipeline (Issa Sultan)

Here is how a single command flows through our five-stage closed-loop pipeline. First, 22-channel EEG is sampled at 250 Hz and bandpass filtered between 4 and 40 Hz. Second, our neural decoder classifies the signal into one of the four fixed navigation commands with a confidence score. Third, the CogLign knowledge graph runs a SPARQL query over the patient's active room and device state to resolve the exact target. Fourth, our safety policy multiplies neural confidence by semantic confidence and applies risk tiers — executing low-risk actions directly, confirming medium-risk ones, and routing unsafe thermal requests to a caregiver. Finally, during development we also added a post-action verification layer that checks the user's response right after a command and automatically reverses unintended actions before they stick.

## Slide 04 — Core Results (Issa Sultan)

Moving to our core experimental results on BCI Competition IV-2a across all nine subjects on held-out Session E. Our base paper, SFE-GAT, reported 82.34 percent subject-dependent accuracy. When we first replicated it faithfully on CPU, we got 35.68 percent and diagnosed the exact preprocessing and alignment gap. Adding Euclidean Alignment and architectural improvements lifted CPU accuracy to 66.42 percent — a gain of over 30 percentage points. Scaling to pre-registered GPU runs, our ATC-Dual ensemble reached 79.89 percent, statistically indistinguishable from the base paper with p equals 0.250, and our SilentAssist Hybrid model reached 79.97 percent, beating the base paper on 6 out of 9 subjects. For cross-subject deployment, just 10 minutes of calibration brings accuracy to 66.31 percent. With that, I'll hand it over to Haseeb to walk through our testing suite, CI/CD pipeline, and live demo.

## Slide 05 — Testing Suite (Abdul Haseeb Siddiqui)

Thank you, Issa. Assalam-o-Alaikum everyone, I am Abdul Haseeb. To make sure SilentAssist is not just a research notebook but a dependable software system, we built a four-layer automated testing suite with 321 tests — and all 321 pass. This includes 139 Python pytest checks for signal processing and model export, 57 Node.js unit tests for core state and safety logic, 54 knowledge-graph SPARQL and policy tests, and 71 headless Chromium browser selftests that replay complete user journeys end to end. Most importantly, we verified numerical parity between our PyTorch models and our pure-JavaScript browser engine: across 20 replayed EEG trials, the maximum difference is at or below 10 to the minus 14 — proving the live web app runs the exact same math as our trained models.

## Slide 06 — CI/CD Pipeline (Abdul Haseeb Siddiqui)

Every single push and pull request to main or develop automatically runs through our five-gate GitHub Actions CI/CD pipeline defined in ci.yml. Gate 1 checks syntax across all 87 browser JavaScript modules and enforces our strict 450-line modularity cap. Gates 2 and 3 run in parallel — executing the 111 Node and Knowledge Graph tests alongside all 139 Python parity tests. Gate 4 launches headless Chromium to run all 71 live UI selftests. Once every test passes, Gate 5 packages the self-contained offline prototype and FYP-1 deliverables. All five gates are currently green on our main branch.

## Slide 07 — Live Demo (Abdul Haseeb Siddiqui)

Rather than only running locally, we deployed the complete application live on Railway inside a lightweight Caddy Alpine container — and the URL is right here on the slide. Everything runs 100 percent in the browser with no backend server required, and it also works completely offline by opening POC/index.html directly. On the left you can see our Assistive Home Hub alongside the live CogLign context panel. During the demo, we can navigate completely hands-free using just four keys — Left, Right, Space, and Escape — press H for the shortcut sheet, or switch to the Caregiver Dashboard to inspect high-risk approvals and the tamper-evident audit log.

## Slide 08 — Project Poster (Abdul Haseeb Siddiqui)

Here is our official FYP-1 project poster for F26-192-GRIND, which brings the entire engineering story onto one visual board. It summarizes the patient accessibility problem we are solving, our full stack combining ATC-Dual decoding, the CogLign knowledge graph, and risk-gated safety policy, and our concrete FYP-1 deliverables: the live web demo, the 80-page report, 321 automated tests, and our five-gate CI/CD pipeline. Now I will hand it over to Ali to present our Form 10, Form 13, references, and FYP-2 roadmap.

## Slide 09 — Form 10 (Ali Farqaleet)

Thank you, Haseeb. Assalam-o-Alaikum everyone, I am Ali Farqaleet. Here is our Form 10 Panel Action Register following the FYP Handbook format, which is also included in full in our LaTeX report. For A1 from our Proposal Defense on 14 September, we addressed the panel's request by locking the four fixed motor-imagery tokens and defining all five controlled smart-home device groups. For A2 from Mid Evaluation on 4 November, no specific changes were requested, so we proceeded with our GPU runs, full test suite, and Railway deployment. For A3 through A6 from supervisor reviews, we aligned the report with our code, closed the accuracy gap to 79.97 percent with 6 out of 9 subjects above the base paper, upgraded the UI to show active rooms and ON/OFF states, and emailed the base paper authors with the correspondence archived. Every item is marked Done.

## Slide 10 — Form 13 (Ali Farqaleet)

Slide 10 presents our Form 13 External Tool and GenAI Disclosure, also included in our report as required by page 46 of the FYP Handbook. We transparently disclose our use of Claude Code for code scaffolding and drafting, Google Antigravity for LaTeX formatting and CI verification, open-source scientific libraries including PyTorch, MNE, and SciPy for DSP and modeling, and Kaggle dual-T4 GPUs for pre-registered training runs. Crucially, every architecture decision, experiment, dataset check, and verification audit was led and validated by our team through 321 automated tests, SHA-256 checksums, and local re-scoring.

## Slide 11 — Key References (Ali Farqaleet)

Keeping the same four-column literature format from our proposal, Slide 11 summarizes our core research foundations. Gao et al. introduced SFE-GAT and Altaheri et al. introduced ATCNet for motor-imagery decoding on BCI IV-2a, while Rong et al. introduced CogLign for aligning brain graphs with knowledge graphs in sentiment analysis. Prior smart-home BCIs lacked semantic risk gating or context-aware control. SilentAssist bridges that gap by combining ATC-Dual decoding, CogLign SPARQL reasoning, and a risk-gated safety policy on top of BCI Competition IV-2a and standard SAREF, BOT, and SOSA smart-home ontologies.

## Slide 12 — FYP-2 & Q&A (Ali Farqaleet)

To wrap up, in FYP-1 we delivered 79.97 percent hybrid motor-imagery accuracy with 6 of 9 subjects above the base paper, a complete CogLign knowledge graph and safety policy engine, 321 passing tests, a green five-gate CI/CD pipeline, and a live Railway web demo. In FYP-2, we will connect real EEG headset streaming over Lab Streaming Layer, bridge our controller to physical IoT appliances via MQTT, and run structured multi-user usability evaluations. Thank you very much for your time — we would be happy to take your questions and show the live demo now.
