import math
import re
import warnings
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parent / "models" / "best_hybrid_phishing_bundle_v2.joblib"
)

# Exact regex patterns and keyword lists from training (Cells 27 & 39)
V2_BRAND_PATTERN = (
    r"(?:paypal|apple|icloud|google|amazon|microsoft|office365|outlook|netflix|"
    r"facebook|instagram|ebay|linkedin|dropbox|adobe|docusign|yahoo|chase|"
    r"wellsfargo|citibank|bank|signin|sign-in|log-?in|verify|account|secure|"
    r"update|confirm|webscr|cmd=|banking|wallet|password|credential)"
)
V2_WP_PATTERN = r"(?:wp-content|wp-includes|wp-admin|wp-login|/wp/)"
V2_HEX_LONG_PATTERN = r"[0-9a-fA-F]{12,}"

_V2_IPV4_RE = re.compile(r"^(?:\d{1,3}\.){3}\d{1,3}$")
_V2_SHORTENERS = {
    "bit.ly", "goo.gl", "tinyurl.com", "t.co", "ow.ly", "is.gd", "buff.ly",
    "adf.ly", "bit.do", "mcaf.ee", "su.pr", "tiny.cc", "rb.gy", "cutt.ly", "shorturl.at",
}
_V2_SUSPICIOUS_KW = [
    "login", "signin", "verify", "account", "update", "secure", "banking",
    "confirm", "password", "webscr", "paypal", "ebayisapi", "admin", "support",
]

# Verified official root domains (prevents brand-name false positives)
TRUSTED_OFFICIAL_DOMAINS = {
    "google.com", "google.co.in", "youtube.com", "gmail.com",
    "wikipedia.org", "github.com", "microsoft.com", "live.com",
    "outlook.com", "office.com", "apple.com", "icloud.com",
    "amazon.com", "amazon.in", "paypal.com", "linkedin.com",
    "facebook.com", "instagram.com", "netflix.com", "ebay.com",
    "dropbox.com", "adobe.com", "docusign.com", "yahoo.com",
    "chase.com", "wellsfargo.com", "citibank.com", "openai.com",
    "stackoverflow.com", "python.org", "reddit.com", "x.com",
    "twitter.com", "whatsapp.com", "spotify.com", "zoom.us",
}

# Subdomains where attackers can host user-generated phishing pages (always scan with ML)
ALWAYS_SCAN_SUBDOMAINS = {
    "sites.google.com",
    "docs.google.com",
    "drive.google.com",
    "forms.google.com",
    "script.google.com",
    "storage.googleapis.com",
}


def is_trusted_official_domain(host: str, clean_u: str) -> bool:
    """Strictly verify if a URL belongs to an official trusted domain without spoofing."""
    # Never auto-trust URLs using @ masking or embedded // redirect tricks
    if "@" in host or "//" in clean_u:
        return False

    host_lower = host.split(":", 1)[0].lower().rstrip(".")
    if not host_lower or host_lower in ALWAYS_SCAN_SUBDOMAINS:
        return False

    return any(
        host_lower == domain or host_lower.endswith("." + domain)
        for domain in TRUSTED_OFFICIAL_DOMAINS
    )


def load_bundle(model_path: str | Path = DEFAULT_MODEL_PATH) -> dict:
    """Load the saved V2 hybrid phishing model bundle."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Model bundle not found at: {path}")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning, module="xgboost")
        return joblib.load(path)


def _shannon_entropy_v2(text: str) -> float:
    n = len(text)
    if n == 0:
        return 0.0
    inv_n = 1.0 / n
    counts = Counter(text).values()
    return -sum((c * inv_n) * math.log2(c * inv_n) for c in counts)


def extract_25_lexical_features_v2(clean_urls: pd.Series) -> pd.DataFrame:
    """Compute the 25 engineered lexical features from scheme-stripped URLs."""
    s = clean_urls.astype(str)
    s_lower = s.str.lower()

    clean_url_len = s.str.len().astype(np.float32)
    denom = np.maximum(clean_url_len.to_numpy(dtype=np.float32), 1.0)

    host = s.str.split(r"[/?#]", n=1, regex=True).str[0].fillna("")
    host_lower = host.str.lower()
    host_len = host.str.len().astype(np.float32)
    path_query_len = np.maximum(clean_url_len - host_len, 0.0).astype(np.float32)

    count_slash = s.str.count("/").astype(np.float32)
    count_qmark = s.str.count(r"\?").astype(np.float32)
    count_equal = s.str.count("=").astype(np.float32)
    count_amp = s.str.count("&").astype(np.float32)
    count_pct = s.str.count("%").astype(np.float32)
    count_underscore = s.str.count("_").astype(np.float32)
    count_upper = s.str.count(r"[A-Z]").astype(np.float32)

    clean_digits = s.str.count(r"[0-9]").to_numpy(dtype=np.float32)
    clean_special = s.str.count(r"[^A-Za-z0-9]").to_numpy(dtype=np.float32)
    digit_ratio = (clean_digits / denom).astype(np.float32)
    upper_ratio = (count_upper.to_numpy(dtype=np.float32) / denom).astype(np.float32)
    special_ratio = (clean_special / denom).astype(np.float32)
    host_ratio = (host_len.to_numpy(dtype=np.float32) / denom).astype(np.float32)

    has_php = s_lower.str.contains(r"\.php\b", regex=True).astype(np.float32)
    has_html = s_lower.str.contains(r"\.html?\b", regex=True).astype(np.float32)
    has_wp = s_lower.str.contains(V2_WP_PATTERN, regex=True).astype(np.float32)
    has_brand = s_lower.str.contains(V2_BRAND_PATTERN, regex=True).astype(np.float32)
    has_www = host_lower.str.contains("www.", regex=False).astype(np.float32)

    host_no_port = host.str.split(":", n=1).str[0]
    has_dot_in_host = host_no_port.str.contains(".", regex=False)
    tld_str = host_no_port.str.rsplit(".", n=1).str[-1].fillna("")
    tld_len = np.where(has_dot_in_host, tld_str.str.len(), 0).astype(np.float32)
    host_digits = host.str.count(r"[0-9]").astype(np.float32)
    host_hyphens = host.str.count("-").astype(np.float32)

    has_hex_long = s.str.contains(V2_HEX_LONG_PATTERN, regex=True).astype(np.float32)
    has_double_slash = s.str.contains("//", regex=False).astype(np.float32)
    entropy = np.fromiter(
        (_shannon_entropy_v2(u) for u in s.tolist()),
        dtype=np.float32,
        count=len(s),
    )

    return pd.DataFrame(
        {
            "clean_url_len": clean_url_len.to_numpy(dtype=np.float32),
            "host_len": host_len.to_numpy(dtype=np.float32),
            "path_query_len": path_query_len.to_numpy(dtype=np.float32),
            "count_slash": count_slash.to_numpy(dtype=np.float32),
            "count_qmark": count_qmark.to_numpy(dtype=np.float32),
            "count_equal": count_equal.to_numpy(dtype=np.float32),
            "count_amp": count_amp.to_numpy(dtype=np.float32),
            "count_pct": count_pct.to_numpy(dtype=np.float32),
            "count_underscore": count_underscore.to_numpy(dtype=np.float32),
            "count_upper": count_upper.to_numpy(dtype=np.float32),
            "digit_ratio": digit_ratio,
            "upper_ratio": upper_ratio,
            "special_ratio": special_ratio,
            "host_ratio": host_ratio,
            "has_php": has_php.to_numpy(dtype=np.float32),
            "has_html": has_html.to_numpy(dtype=np.float32),
            "has_wp": has_wp.to_numpy(dtype=np.float32),
            "has_brand": has_brand.to_numpy(dtype=np.float32),
            "has_www": has_www.to_numpy(dtype=np.float32),
            "tld_len": tld_len,
            "host_digits": host_digits.to_numpy(dtype=np.float32),
            "host_hyphens": host_hyphens.to_numpy(dtype=np.float32),
            "has_hex_long": has_hex_long.to_numpy(dtype=np.float32),
            "has_double_slash": has_double_slash.to_numpy(dtype=np.float32),
            "entropy": entropy,
        },
        index=clean_urls.index,
    )


def _score_hybrid_from_bundle_v2(
    X_tab_df: pd.DataFrame, X_tfidf_mat, bundle: dict
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Run all 5 base models and combine them with the saved best hybrid."""
    base_probs = {}
    for m_name in bundle["base_model_order"]:
        mdl = bundle["base_models"][m_name]
        X_in = X_tfidf_mat if "TF-IDF" in m_name else X_tab_df[bundle["feature_columns"]]
        base_probs[m_name] = mdl.predict_proba(X_in)[:, 1]

    P5 = np.column_stack([base_probs[m] for m in bundle["base_model_order"]])
    best_name = bundle["best_hybrid_name"]

    if "Hybrid 1" in best_name:
        w = np.asarray(bundle["hybrid1_weights"], dtype=np.float64)
        p_best = np.clip(P5 @ w, 0.0, 1.0)
    elif "Hybrid 2" in best_name:
        p_best = bundle["meta_learner"].predict_proba(P5)[:, 1]
    else:
        P3 = np.column_stack([base_probs[m] for m in bundle["h3_models"]])
        w = np.asarray(bundle["hybrid3_weights"], dtype=np.float64)
        p_best = np.clip(P3 @ w, 0.0, 1.0)

    return p_best, base_probs


def extract_features_for_url(raw_url: str) -> tuple[str, str, dict[str, float], list[str]]:
    """Extract all 36 V2 features and matched suspicious keywords for a single URL."""
    clean_u = re.sub(r"^https?://", "", str(raw_url).strip(), flags=re.IGNORECASE)
    clean_lower = clean_u.lower()
    host = re.split(r"[/?#]", clean_u, maxsplit=1)[0]
    host_no_port = host.split(":", 1)[0]
    host_lower = host_no_port.lower()

    matched_keywords = [kw for kw in _V2_SUSPICIOUS_KW if kw in clean_lower]

    orig_11 = {
        "url_length": float(len(clean_u)),
        "hostname_length": float(len(host)),
        "has_ip_address": float(1 if _V2_IPV4_RE.match(host_no_port) else 0),
        "subdomain_depth": float(max(host_no_port.count(".") - 1, 0)),
        "count_dots": float(clean_u.count(".")),
        "count_hyphens": float(clean_u.count("-")),
        "count_at_symbol": float(clean_u.count("@")),
        "count_digits": float(sum(ch.isdigit() for ch in clean_u)),
        "count_special_chars": float(sum(clean_u.count(ch) for ch in "?=&%_;!#$*+,~")),
        "suspicious_keyword_count": float(len(matched_keywords)),
        "has_shortener": float(1 if host_lower in _V2_SHORTENERS else 0),
    }

    lex_25_df = extract_25_lexical_features_v2(pd.Series([clean_u]))
    row_dict = {**orig_11, **{c: float(lex_25_df[c].iloc[0]) for c in lex_25_df.columns}}
    return clean_u, host, row_dict, matched_keywords


def predict_url(
    raw_url: str, bundle: dict, threshold: float | None = None
) -> dict:
    """Predict phishing probability and label for a single raw URL."""
    raw_str = str(raw_url).strip()
    if not raw_str:
        raise ValueError("URL cannot be empty.")

    clean_u, host, row_dict, matched_keywords = extract_features_for_url(raw_str)
    thresh = float(bundle["optimal_threshold"]) if threshold is None else float(threshold)

    # Layer 1: Verified official domain allowlist (prevents brand false positives)
    if is_trusted_official_domain(host, clean_u):
        return {
            "raw_url": raw_str,
            "clean_url": clean_u,
            "prediction": "LEGITIMATE",
            "label": 0,
            "phishing_probability": 0.0,
            "threshold": round(thresh, 4),
            "base_model_probs": {m: 0.0 for m in bundle["base_model_order"]},
            "features": row_dict,
            "matched_keywords": [],
            "trusted_domain": True,
        }

    # Layer 2: 5-Model Hybrid ML Classifier
    X_one_tab = pd.DataFrame(
        [[row_dict[c] for c in bundle["feature_columns"]]],
        columns=bundle["feature_columns"],
        dtype=np.float32,
    )
    X_one_tfidf = bundle["tfidf_vectorizer"].transform([clean_u])

    p_hybrid_arr, base_probs_dict = _score_hybrid_from_bundle_v2(
        X_one_tab, X_one_tfidf, bundle
    )
    prob = float(p_hybrid_arr[0])
    pred_label = 1 if prob >= thresh else 0

    return {
        "raw_url": raw_str,
        "clean_url": clean_u,
        "prediction": "PHISHING" if pred_label == 1 else "LEGITIMATE",
        "label": pred_label,
        "phishing_probability": round(prob, 4),
        "threshold": round(thresh, 4),
        "base_model_probs": {k: round(float(v[0]), 4) for k, v in base_probs_dict.items()},
        "features": row_dict,
        "matched_keywords": matched_keywords,
        "trusted_domain": False,
    }


def predict_urls_batch(
    raw_urls: list[str], bundle: dict, threshold: float | None = None
) -> pd.DataFrame:
    """Run batch predictions for a list of URLs and return a summary DataFrame."""
    records = []
    for u in raw_urls:
        u_str = str(u).strip()
        if not u_str:
            continue
        res = predict_url(u_str, bundle, threshold=threshold)
        records.append(
            {
                "URL": res["raw_url"],
                "Prediction": res["prediction"],
                "Phishing Probability": res["phishing_probability"],
                "Threshold": res["threshold"],
                **res["base_model_probs"],
            }
        )
    return pd.DataFrame(records)


if __name__ == "__main__":
    loaded_bundle = load_bundle()
    test_urls = [
        "google.com",
        "https://www.google.com",
        "https://paypal.com",
        "https://google.com.verify-account-login.xyz/signin.php",
        "https://secure-google.com/login.php",
        "http://google.com@192.168.45.12/login.php",
    ]
    for u in test_urls:
        r = predict_url(u, loaded_bundle)
        print(f"[{r['prediction']:<10s} | p={r['phishing_probability']:.4f}] {u}")