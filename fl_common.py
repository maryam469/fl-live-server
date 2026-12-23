# ============================================================
# Shared by live_server.py and live_client.py
#
# Two models, both trained with federated learning:
#   - SENTIMENT (Positive / Negative): 2^20 hashed features (the project's
#     federated_sentiment_model.pkl, 97% accuracy)
#   - CAPITAL (16 categories): 2^18 hashed features (demo_capital_model.npz,
#     made by prepare_capital_model.py) so it is small enough to send each round
#
# HashingVectorizer (no shared vocabulary) + SGD logistic regression.
# A HashingVectorizer turns words into numbers with a fixed hash, so the server
# only ever sees weight positions and values, never words or messages.
# ============================================================
import io

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier

from text_preprocessing import TOKEN_PATTERN, clean_text  # noqa: F401  (re-exported)

N_FEATURES = 2 ** 20            # sentiment
CAP_FEATURES = 2 ** 18          # capital
CLASSES = ["Negative", "Positive"]

VECTORIZER = HashingVectorizer(n_features=N_FEATURES, ngram_range=(1, 2), alternate_sign=False,
                               norm="l2", token_pattern=TOKEN_PATTERN)
CAPITAL_VECTORIZER = HashingVectorizer(n_features=CAP_FEATURES, ngram_range=(1, 2),
                                       alternate_sign=False, norm="l2", token_pattern=TOKEN_PATTERN)


def features(texts):
    return VECTORIZER.transform([clean_text(t) for t in texts])


def capital_features(texts):
    return CAPITAL_VECTORIZER.transform([clean_text(t) for t in texts])


def make_model(coef, intercept, eta0=2.0):
    """SGD logistic regression starting from the given (global) weights.
    Works for the binary sentiment model (coef 1 x n) and the 16-class capital
    model (coef 16 x n). penalty=None: local training changes ONLY the weights of
    words in the client's own messages, so the update sent to the server is small."""
    coef = np.asarray(coef, dtype=np.float64)
    coef = coef.reshape(1, -1) if coef.ndim == 1 else coef
    n_cls = 2 if coef.shape[0] == 1 else coef.shape[0]
    m = SGDClassifier(loss="log_loss", penalty=None, learning_rate="constant", eta0=eta0,
                      random_state=0)
    vec = VECTORIZER if coef.shape[1] == N_FEATURES else CAPITAL_VECTORIZER
    X0 = vec.transform(["init"] * n_cls)
    m.partial_fit(X0, np.arange(n_cls), classes=np.arange(n_cls))
    m.coef_ = coef.copy()
    m.intercept_ = np.asarray(intercept, dtype=np.float64).reshape(-1).copy()
    return m


def to_bytes(**arrays):
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    return buf.getvalue()


def from_bytes(data):
    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}
