import numpy as np

from model import similarity


class _FakeModel:
    def __init__(self, mapping):
        self.mapping = mapping

    def encode(self, texts, convert_to_numpy=True):
        vectors = []
        for text in texts:
            lower_text = (text or "").lower()
            vector = self.mapping.get("default", np.array([0.5, 0.5], dtype=float))
            for needle, candidate_vector in self.mapping.items():
                if needle == "default":
                    continue
                if needle in lower_text:
                    vector = candidate_vector
                    break
            vectors.append(np.array(vector, dtype=float))
        return np.array(vectors, dtype=float)


def test_generate_title_recommendations_omits_risky_fallbacks(monkeypatch):
    fake_model = _FakeModel(
        {
            "library": np.array([1.0, 0.0], dtype=float),
            "default": np.array([0.0, 1.0], dtype=float),
        }
    )
    monkeypatch.setattr(similarity, "get_model", lambda: fake_model)

    recommendations = similarity.generate_title_recommendations(
        proposed_title="Library Usage Pattern System",
        similar_titles=["Library Usage Pattern Platform"],
        overall_color="warning",
        proposed_objectives="Track how learners use library resources over time.",
        all_existing_titles=["Library Usage Pattern Platform"],
        rejected_titles=["Library Usage Pattern Study"],
    )

    assert recommendations == []


def test_generate_title_recommendations_keep_low_risk_candidates(monkeypatch):
    fake_model = _FakeModel(
        {
            "dormitory": np.array([1.0, 0.0], dtype=float),
            "crop": np.array([0.0, 1.0], dtype=float),
            "default": np.array([0.5, 0.5], dtype=float),
        }
    )
    monkeypatch.setattr(similarity, "get_model", lambda: fake_model)

    recommendations = similarity.generate_title_recommendations(
        proposed_title="Dormitory Energy Usage Tracker",
        similar_titles=["Crop Disease Detection Platform"],
        overall_color="warning",
        proposed_objectives="Monitor energy usage patterns inside dormitory rooms.",
        all_existing_titles=["Crop Disease Detection Platform"],
        rejected_titles=["Crop Disease Detection Study"],
    )

    assert recommendations
    assert all(rec["risk_label"] == "Low Risk" for rec in recommendations)
    assert all(rec["risk_color"] == "success" for rec in recommendations)
    assert all(rec["est_risk_pct"] < 65.0 for rec in recommendations)


def test_generate_dynamic_word_swaps_skips_program_acronyms(monkeypatch):
    similarity._embedding_cache.clear()
    fake_model = _FakeModel(
        {
            "bsit": np.array([1.0, 0.0], dtype=float),
            "text": np.array([0.99, 0.01], dtype=float),
            "default": np.array([0.0, 1.0], dtype=float),
        }
    )
    monkeypatch.setattr(similarity, "get_model", lambda: fake_model)

    swaps = similarity.generate_dynamic_word_swaps(
        proposed_title="Smart Laboratory Equipment Borrowing and Damage Reporting System for BSIT Laboratories",
        similar_titles=["Context-Aware Laboratory Equipment Borrowing and Fault Reporting System for BSIT Laboratories"],
        all_titles=[
            "Context-Aware Laboratory Equipment Borrowing and Fault Reporting System for BSIT Laboratories",
            "Smart Classroom Equipment Supply and Damage Logging System for Text Facilities",
        ],
    )

    assert all(swap["original"] != "BSIT" for swap in swaps)
    assert all(swap["replacement"] != "Text" for swap in swaps)