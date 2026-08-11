from collections import Counter
import re

# =========================================================
# NORMALIZATION HELPERS
# =========================================================

PATTERN_PREFIXES = [
    "instance.method() ",
    "inline.instance.method() ",
    "module.function() ",
    "Variable.method() ",
    "attribute/subscript ",
]

def strip_pattern_prefix(api: str) -> str:
    for p in PATTERN_PREFIXES:
        if api.startswith(p):
            return api[len(p):]
    return api


def canonical_api_name(api: str) -> str:
    """
    Collapse syntactic variants into a single conceptual API.
    """

    api = strip_pattern_prefix(api)

    # -----------------------------
    # pandas operations
    # -----------------------------
    if api.endswith(".fillna"):
        return "fillna"

    if api.endswith(".replace"):
        return "replace"

    if api.endswith(".get_dummies"):
        return "get_dummies"

    if api.endswith(".cut"):
        return "cut"

    if api.endswith(".qcut"):
        return "qcut"

    if api.endswith(".corr"):
        return "corr"

    # -----------------------------
    # sklearn-style APIs
    # -----------------------------
    parts = api.split(".")

    # e.g., sklearn.preprocessing.StandardScaler.fit_transform
    if len(parts) >= 2:
        cls = parts[-2]
        method = parts[-1]

        if method in {"fit", "transform", "fit_transform"}:
            return cls

    # -----------------------------
    # NLP vectorizers
    # -----------------------------
    if "CountVectorizer" in api:
        return "CountVectorizer"

    if "TfidfVectorizer" in api:
        return "TfidfVectorizer"

    if "TfidfTransformer" in api:
        return "TfidfTransformer"

    # -----------------------------
    # Dimensionality reduction
    # -----------------------------
    if "PCA" in api:
        return "PCA"

    if "PolynomialFeatures" in api:
        return "PolynomialFeatures"

    # -----------------------------
    # Resampling
    # -----------------------------
    if "SMOTE" in api:
        return "SMOTE"

    if "ADASYN" in api:
        return "ADASYN"

    if "RandomOverSampler" in api:
        return "RandomOverSampler"

    if "RandomUnderSampler" in api:
        return "RandomUnderSampler"

    # -----------------------------
    # Feature selection
    # -----------------------------
    if "SelectKBest" in api:
        return "SelectKBest"

    if "SelectFromModel" in api:
        return "SelectFromModel"

    if "VarianceThreshold" in api:
        return "VarianceThreshold"

    # -----------------------------
    # Imputation
    # -----------------------------
    if "SimpleImputer" in api:
        return "SimpleImputer"

    if "KNNImputer" in api:
        return "KNNImputer"

    if "IterativeImputer" in api:
        return "IterativeImputer"

    # -----------------------------
    # Fallback (safe)
    # -----------------------------
    return parts[-1]


# =========================================================
# COLLAPSE + RANK
# =========================================================

def collapse_api_counter(raw_counter: Counter) -> Counter:
    collapsed = Counter()
    for api, count in raw_counter.items():
        canonical = canonical_api_name(api)
        collapsed[canonical] += count
    return collapsed


def print_top_k(collapsed: Counter, k: int = 10):
    print(f"\n=== Top {k} Most Frequent Conceptual APIs ===")
    for api, cnt in collapsed.most_common(k):
        print(f"{api:25s} {cnt}")


# =========================================================
# ENTRY POINT
# =========================================================

def run_postprocessing(results: dict, top_k: int = 10):
    """
    results: output of analyze_corpus(...)
    """
    raw_api_counter = results["leaky_api_usage"]

    collapsed = collapse_api_counter(raw_api_counter)

    print_top_k(collapsed, top_k)

    return collapsed
