"""Float64 exact cosine primitives; no approximate index or trust score."""
import numpy as np
from .embedding_models import checked_vector
from .models import ContractError


def unit_vector(values):
    vector = np.array(checked_vector(values), dtype=np.float64)
    scale = np.max(np.abs(vector))
    vector /= scale
    vector /= np.sqrt(np.dot(vector, vector))
    if not np.all(np.isfinite(vector)) or not np.any(vector):
        raise ContractError("Unable to safely normalize the vector")
    vector.flags.writeable = False
    return vector


def cosine_scores(matrix, query):
    scores = np.asarray(matrix @ query, dtype=np.float64)
    if not np.all(np.isfinite(scores)):
        raise ContractError("Cosine calculation produced invalid values")
    return np.clip(scores, -1.0, 1.0)
