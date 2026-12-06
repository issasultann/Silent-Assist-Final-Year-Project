"""Prequential ErrP-gated bias adaptation of a decoder on session E (simulation).

Cross-session MI decoders often fail through a class bias: the session-T model over-predicts
some classes on session E. Adapting only the bias of a linear classifier recovers much of that
loss (Shenoy et al., J. Neural Eng. 2006, doi:10.1088/1741-2560/3/1/R02; Vidaurre et al., IEEE
TBME 2011). Here a 4-vector bias b is added to the calibrated log-posteriors and is updated
online, trial by trial, in the recorded order of session E:

  predict  y_hat_t = argmax(log p_t + b)          (scored BEFORE the update: prequential)
  ErrP     fires with the subject's real TPR if y_hat_t is wrong, with FPR if it is right
  target   one-hot(y_hat_t) if no ErrP (confirmed); uniform over the other 3 classes if ErrP
  update   b <- b - eta (softmax(log p_t + b) - target)

"none" never updates; "self" / "conf" (post-hoc baselines, added 2026-12-06 after the main run)
use the decoder's own argmax with no ErrP, always / only when max p > 0.5; "oracle" uses the true label (an upper bound that a real system cannot
reach). The true label is used only to simulate the ErrP outcome, at the measured error rates.
eta = 0.05 is fixed in configs/closedloop.yaml before any run; it is not tuned.
"""
import numpy as np


def _softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


def prequential(P, y, method="none", tpr=None, fpr=None, eta=0.05, seed=0):
    rng = np.random.default_rng(seed)
    logp = np.log(np.clip(P, 1e-12, None))
    b = np.zeros(P.shape[1])
    correct = 0
    for t in range(len(y)):
        z = logp[t] + b
        yh = int(np.argmax(z))
        correct += int(yh == y[t])
        if method == "none":
            continue
        if method == "oracle":
            target = np.eye(P.shape[1])[y[t]]
        elif method == "self":                       # post-hoc baseline: own argmax as label (no ErrP)
            target = np.eye(P.shape[1])[yh]
        elif method == "conf":                       # post-hoc baseline: own argmax if p_max > 0.5 (cf. Zeyl et al. 2016)
            if _softmax(z).max() <= 0.5:
                continue
            target = np.eye(P.shape[1])[yh]
        elif method == "errp":
            fired = rng.random() < (tpr if yh != y[t] else fpr)
            target = np.eye(P.shape[1])[yh]
            if fired:
                target = (1.0 - target) / (P.shape[1] - 1)
        else:
            raise ValueError(method)
        b -= eta * (_softmax(z) - target)
    return correct / len(y)
