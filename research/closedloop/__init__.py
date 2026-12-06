"""SilentAssist-CL: closed-loop evaluation of the MI decoder with the CogLign KG and ErrPs.

Nothing in this package is in the SFE-GAT paper. It evaluates the SYSTEM around the decoder:

  homeui      the 4-token SilentAssist interface (mirrors POC/js/ui/screens.js) and home state
  kgprior     a goal prior from the knowledge graph (resolver weights from docs/kg.md + history)
  posteriors  real decoder posteriors on BCI IV-2a session E, temperature-calibrated on session T
  errp        real ErrP detector operating points measured on BNCI 013-2015 (session 2)
  simulate    trace-driven closed-loop simulation (KG Bayesian intent inference, ErrP rollback)
  adapt       prequential ErrP-gated bias adaptation of the decoder on session E

Honesty: the closed loop is SIMULATED. The EEG posteriors and the ErrP error rates are real
measurements. The user model, the goal distribution, and the pairing of MI subjects with ErrP
subjects are assumptions, and every result produced here is labelled "simulation".
"""
