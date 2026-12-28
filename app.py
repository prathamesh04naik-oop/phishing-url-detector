import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from predictor import (
    DEFAULT_MODEL_PATH,
    load_bundle,
    predict_url,
)

st.set_page_config(
    page_title="Phishing URL Detector",
    page_icon="🛡️",
    layout="wide",
)

BRAND_TERMS = [
    "paypal", "apple", "icloud", "google", "amazon", "microsoft", "office365",
    "outlook", "netflix", "facebook", "instagram", "ebay", "linkedin", "dropbox",
    "adobe", "docusign", "yahoo", "chase", "wellsfargo", "citibank", "bank",
]


@st.cache_resource
def get_bundle() -> dict:
    return load_bundle(DEFAULT_MODEL_PATH)


def format_metrics(metrics_obj) -> pd.DataFrame:
    if not isinstance(metrics_obj, dict):
        return pd.DataFrame([{"Metric": "Value", "Score": str(metrics_obj)}])
    rows = []
    for k, v in metrics_obj.items():
        if isinstance(v, bool):
            val_str = str(v)
        elif isinstance(v, (float, np.floating)):
            val_str = f"{float(v):.4f}"
        elif isinstance(v, (int, np.integer)):
            val_str = f"{int(v):,}"
        else:
            val_str = str(v)
        rows.append({"Metric": str(k), "Score": val_str})
    return pd.DataFrame(rows)


def set_sample_url(sample: str) -> None:
    st.session_state["url_input"] = sample


def get_risk_tier(prob: float) -> tuple[str, str]:
    if prob >= 0.85:
        return "CRITICAL RISK", "🔴"
    if prob >= 0.60:
        return "HIGH RISK", "🟠"
    return "MODERATE RISK", "🟡"


def analyze_phishing_threat(result: dict) -> dict:
    """Build dynamic 'why flagged' reasons and browser damage impact from a prediction."""
    raw_url = result["raw_url"]
    clean_url = result["clean_url"]
    clean_lower = clean_url.lower()
    host = re.split(r"[/?#]", clean_url, maxsplit=1)[0]
    features = result["features"]
    matched_kw = result["matched_keywords"]
    base_probs = result["base_model_probs"]

    matched_brands = [b for b in BRAND_TERMS if b in clean_lower]
    models_flagged = [m for m, p in base_probs.items() if p >= 0.50]
    tfidf_prob = base_probs.get("Logistic Regression (URL TF-IDF)", 0.0)
    uses_plain_http = raw_url.lower().startswith("http://")

    reasons: list[dict[str, str]] = []
    damages: list[dict[str, str]] = []

    # ------------------------------------------------------------------
    # 1. WHY IT WAS FLAGGED AS PHISHING
    # ------------------------------------------------------------------
    if features.get("has_ip_address", 0) >= 1:
        reasons.append(
            {
                "title": "Raw IP Address Used as Host",
                "detail": (
                    f"The link points directly to an IP address (`{host}`) instead of a "
                    "registered domain name—commonly used to host disposable phishing kits "
                    "or evade domain blocklists."
                ),
            }
        )

    if matched_brands or matched_kw:
        terms = list(dict.fromkeys(matched_brands + matched_kw))
        terms_str = ", ".join(f"`{t}`" for t in terms[:8])
        reasons.append(
            {
                "title": "Brand Impersonation & Lure Keywords",
                "detail": (
                    f"Contains high-risk brand or account-action terms ({terms_str}) "
                    "frequently used to mimic login, billing, or security verification portals."
                ),
            }
        )

    if features.get("has_shortener", 0) >= 1:
        reasons.append(
            {
                "title": "Obfuscated via URL Shortener",
                "detail": (
                    f"Uses a URL shortening service (`{host}`) that hides the real final "
                    "destination before the browser loads it."
                ),
            }
        )

    if features.get("has_wp", 0) >= 1:
        reasons.append(
            {
                "title": "Compromised WordPress Path Pattern",
                "detail": (
                    "Includes a WordPress directory path (`wp-content`, `wp-admin`, or "
                    "`wp-login`), a frequent indicator of a hacked website being abused "
                    "to host phishing pages."
                ),
            }
        )

    if features.get("has_php", 0) >= 1:
        reasons.append(
            {
                "title": "Server-Side PHP Script Endpoint",
                "detail": (
                    "Points directly to a `.php` script, commonly used in phishing kits "
                    "to capture submitted form credentials and forward them to attackers."
                ),
            }
        )

    if features.get("has_hex_long", 0) >= 1:
        reasons.append(
            {
                "title": "Long Random Hexadecimal Token",
                "detail": (
                    "Contains a 12+ character hexadecimal string, often embedded to uniquely "
                    "track victims, capture session tokens, or bypass static URL filters."
                ),
            }
        )

    if features.get("subdomain_depth", 0) >= 2:
        depth = int(features["subdomain_depth"])
        reasons.append(
            {
                "title": f"Deceptive Subdomain Nesting ({depth} levels)",
                "detail": (
                    f"Stacks multiple subdomains inside `{host}` to make an attacker-owned "
                    "domain appear trustworthy at a quick glance."
                ),
            }
        )

    if features.get("count_at_symbol", 0) >= 1 or features.get("has_double_slash", 0) >= 1:
        reasons.append(
            {
                "title": "URL Redirection / Masking Characters",
                "detail": (
                    "Contains `@` or an extra `//` after the protocol, tricks used to disguise "
                    "the true destination host or trigger unexpected redirects."
                ),
            }
        )

    if features.get("host_hyphens", 0) >= 2 or features.get("host_digits", 0) >= 3:
        reasons.append(
            {
                "title": "Suspicious Hostname Composition",
                "detail": (
                    f"The host `{host}` contains unusually high hyphens "
                    f"({int(features['host_hyphens'])}) or digits "
                    f"({int(features['host_digits'])}), typical of auto-generated lookalike domains."
                ),
            }
        )

    if features.get("entropy", 0) >= 4.2 or features.get("url_length", 0) >= 75:
        reasons.append(
            {
                "title": "High URL Complexity & Randomness",
                "detail": (
                    f"Length of {int(features['url_length'])} characters with Shannon entropy "
                    f"of {features['entropy']:.2f}, indicating obfuscated paths or encoded payload parameters."
                ),
            }
        )

    if uses_plain_http:
        reasons.append(
            {
                "title": "Unencrypted HTTP Connection",
                "detail": (
                    "Uses plain `http://` instead of HTTPS, meaning traffic is neither encrypted "
                    "nor verified by a TLS certificate."
                ),
            }
        )

    if models_flagged:
        reasons.append(
            {
                "title": f"Strong Ensemble Agreement ({len(models_flagged)}/5 Base Models)",
                "detail": (
                    f"{len(models_flagged)} out of 5 classifiers flagged this URL as malicious "
                    f"(URL TF-IDF character-pattern score: **{tfidf_prob * 100:.1f}%**), "
                    f"pushing the stacked meta-learner to **{result['phishing_probability'] * 100:.2f}%**."
                ),
            }
        )
    else:
        reasons.append(
            {
                "title": "Statistical Pattern Match by Stacked Meta-Model",
                "detail": (
                    f"The combined 36 lexical features and TF-IDF character n-grams crossed "
                    f"the calibrated phishing threshold ({result['threshold']:.2f}) with a "
                    f"probability of **{result['phishing_probability'] * 100:.2f}%**."
                ),
            }
        )

    # ------------------------------------------------------------------
    # 2. POTENTIAL DAMAGE IF OPENED DIRECTLY IN A BROWSER
    # ------------------------------------------------------------------
    has_cred_vector = bool(
        matched_brands
        or matched_kw
        or features.get("has_brand", 0) >= 1
        or features.get("has_php", 0) >= 1
    )
    if has_cred_vector:
        brand_note = (
            f" impersonating {', '.join(b.title() for b in matched_brands[:3])}"
            if matched_brands
            else ""
        )
        damages.append(
            {
                "severity": "CRITICAL",
                "title": "Credential Theft & Account Takeover",
                "detail": (
                    f"Opening this URL could load a spoofed login or verification page{brand_note}. "
                    "Any email, password, card number, or OTP entered would go straight to the "
                    "attacker, allowing immediate takeover of your banking, email, or cloud accounts."
                ),
            }
        )

    has_session_vector = bool(
        features.get("has_hex_long", 0) >= 1
        or features.get("count_qmark", 0) >= 1
        or features.get("count_equal", 0) >= 1
    )
    if has_session_vector:
        damages.append(
            {
                "severity": "HIGH",
                "title": "Session Hijacking & MFA Bypass",
                "detail": (
                    "Query parameters and embedded tracking tokens are often used by reverse-proxy "
                    "phishing kits (Adversary-in-the-Middle) to steal active session cookies during "
                    "sign-in—granting attackers access even if Multi-Factor Authentication (MFA) is enabled."
                ),
            }
        )

    has_malware_vector = bool(
        features.get("has_ip_address", 0) >= 1
        or features.get("has_wp", 0) >= 1
        or features.get("has_php", 0) >= 1
        or features.get("entropy", 0) >= 4.2
    )
    if has_malware_vector:
        damages.append(
            {
                "severity": "CRITICAL",
                "title": "Drive-By Malware & Browser Exploitation",
                "detail": (
                    "Visiting untrusted IP hosts or compromised WordPress/PHP endpoints can run "
                    "hidden scripts that probe for unpatched browser vulnerabilities or trigger fake "
                    "update prompts to install info-stealers, ransomware, or malicious browser extensions."
                ),
            }
        )

    has_redirect_vector = bool(
        features.get("has_shortener", 0) >= 1
        or features.get("count_at_symbol", 0) >= 1
        or features.get("has_double_slash", 0) >= 1
        or features.get("subdomain_depth", 0) >= 2
    )
    if has_redirect_vector:
        damages.append(
            {
                "severity": "HIGH",
                "title": "Silent Redirection & Browser Hijacking",
                "detail": (
                    "The browser could be silently chained through multiple redirects to scam pages, "
                    "malicious download servers, or persistent notification/ad-injection scripts "
                    "that alter browser settings."
                ),
            }
        )

    if uses_plain_http:
        damages.append(
            {
                "severity": "MEDIUM",
                "title": "Unencrypted Data Interception",
                "detail": (
                    "Because the URL loads over plain HTTP, anything transmitted—including form inputs "
                    "or cookies—can be intercepted or modified in transit on public or shared networks."
                ),
            }
        )

    damages.append(
        {
            "severity": "MEDIUM",
            "title": "Browser Fingerprinting & Active-Target Confirmation",
            "detail": (
                "Even if you do not type anything, simply loading the page exposes your IP address, "
                "location, OS, and browser version to the attacker and confirms you click links—often "
                "triggering follow-up targeted phishing or scam attempts."
            ),
        }
    )

    return {
        "reasons": reasons,
        "damages": damages,
        "primary_reason": reasons[0]["title"] if reasons else "ML Ensemble Detection",
    }


def get_legit_notes(result: dict) -> list[str]:
    features = result["features"]
    host = re.split(r"[/?#]", result["clean_url"], maxsplit=1)[0]
    notes = []

    if result.get("trusted_domain", False):
        notes.append(
            f"**Verified official domain (`{host}`)** — matched against the trusted domain allowlist"
        )
        notes.append("No spoofing tricks detected (no `@` masking or hidden `//` redirects)")
    if features.get("has_ip_address", 0) == 0:
        notes.append("Uses a standard domain name (no raw IP address)")
    if features.get("has_shortener", 0) == 0:
        notes.append("Not masked behind a known URL shortener")
    if features.get("suspicious_keyword_count", 0) == 0:
        notes.append("No high-risk phishing lure keywords detected")
    elif result.get("trusted_domain", False):
        notes.append("Account/support terms belong to the verified official domain itself")
    if features.get("has_hex_long", 0) == 0 and features.get("has_wp", 0) == 0:
        notes.append("No obfuscated hex tokens or compromised WordPress paths found")
    return notes


# Load model bundle once and cache it
if not Path(DEFAULT_MODEL_PATH).exists():
    st.error(f"Model file not found at `{DEFAULT_MODEL_PATH}`.")
    st.stop()

bundle = get_bundle()
optimal_thresh = float(bundle["optimal_threshold"])
active_threshold = optimal_thresh

# Main Header
st.title("Phishing URL Detector")
st.write(
    "Welcome!!...Scan individual URLs or bulk lists."
)

tab_single, tab_batch = st.tabs(["Single URL Check", "Batch Scan"])

# ---------------------------------------------------------------------------
# Tab 1: Single URL Check
# ---------------------------------------------------------------------------
with tab_single:
    if "url_input" not in st.session_state:
        st.session_state["url_input"] = ""

    st.text_input(
        "Enter a URL to inspect",
        key="url_input",
        placeholder="https://example.com/login",
    )

    col_btn, col_s1, col_s2, col_s3 = st.columns([1.2, 1.4, 1.6, 1.6])
    with col_btn:
        analyze_clicked = st.button("Analyze URL", type="primary")
    with col_s1:
        st.button(
            "Sample: Legit (GitHub)",
            on_click=set_sample_url,
            args=("https://github.com/scikit-learn/scikit-learn",),
        )
    with col_s2:
        st.button(
            "Sample: Phish (PayPal)",
            on_click=set_sample_url,
            args=(
                "http://secure-paypal-login.verify-account-update.com/webscr/"
                "cmd=_login-run/index.php?id=948271625",
            ),
        )
    with col_s3:
        st.button(
            "Sample: Phish (IP URL)",
            on_click=set_sample_url,
            args=(
                "http://192.168.45.12/chase-banking/signin/verify.php"
                "?user=confirm&token=70ffb52d079109dca5664cce",
            ),
        )

    current_url = st.session_state["url_input"].strip()
    if analyze_clicked and not current_url:
        st.warning("Please enter or choose a URL first.")
    elif current_url:
        result = predict_url(current_url, bundle, threshold=active_threshold)
        prob = result["phishing_probability"]
        is_phishing = result["label"] == 1

        st.divider()
        if is_phishing:
            tier_label, tier_icon = get_risk_tier(prob)
            st.error(
                f"{tier_icon} **PHISHING DETECTED ({tier_label})** — Risk score **{prob * 100:.2f}%** "
                f"(above threshold {result['threshold']:.2f}). **Do not open this link directly in your browser.**"
            )
        else:
            if result.get("trusted_domain", False):
                st.success(
                    f"**LEGITIMATE (Verified Official Domain)** — Risk score **{prob * 100:.2f}%** "
                    f"(verified official domain)"
                )
            else:
                st.success(
                    f"**LEGITIMATE** — Risk score **{prob * 100:.2f}%** "
                    f"(below threshold {result['threshold']:.2f})"
                )

        m1, m2, m3 = st.columns(3)
        m1.metric("Prediction", result["prediction"])
        m2.metric("Phishing Probability", f"{prob * 100:.2f}%")
        m3.metric("Threshold Used", f"{result['threshold']:.2f}")

        st.progress(min(max(prob, 0.0), 1.0))

        # -------------------------------------------------------------------
        # Threat Explanation & Potential Browser Damage (shown on PHISHING)
        # -------------------------------------------------------------------
        if is_phishing:
            report = analyze_phishing_threat(result)

            st.subheader("Threat Analysis & Potential Browser Impact")
            why_col, dmg_col = st.columns(2)

            with why_col:
                with st.container(border=True):
                    st.markdown("#### Why This URL Was Classified as Phishing")
                    for item in report["reasons"]:
                        st.markdown(f"- **{item['title']}:** {item['detail']}")

            with dmg_col:
                with st.container(border=True):
                    st.markdown("#### What Damage Opening It in a Browser Could Have Caused")
                    severity_badge = {
                        "CRITICAL": "🔴 **CRITICAL**",
                        "HIGH": "🟠 **HIGH**",
                        "MEDIUM": "🟡 **MEDIUM**",
                    }
                    for dmg in report["damages"]:
                        badge = severity_badge.get(dmg["severity"], "🟡 **MEDIUM**")
                        st.markdown(f"- {badge} — **{dmg['title']}:** {dmg['detail']}")

            st.info(
                "**Recommended Action:** Do not visit this URL or enter any credentials. "
                "If you already opened it in your browser, close the tab immediately, clear site data/cookies, "
                "run an antivirus/malware scan if anything downloaded, and change passwords + enable MFA for any "
                "account whose details were entered."
            )
        else:
            with st.container(border=True):
                st.markdown("#### Safety Check Summary")
                for note in get_legit_notes(result):
                    st.markdown(f"- {note}")
                st.caption(
                    "Note: Automated lexical analysis cannot guarantee a site is risk-free. "
                    "Always verify the domain spelling before entering passwords or payment details."
                )

        with st.expander("View All 36 Extracted Features"):
            feat_rows = [
                {
                    "Feature": feat_name,
                    "Value": (
                        f"{int(val)}"
                        if float(val).is_integer()
                        else f"{float(val):.4f}"
                    ),
                }
                for feat_name, val in result["features"].items()
            ]
            st.dataframe(pd.DataFrame(feat_rows), hide_index=True)

# ---------------------------------------------------------------------------
# Tab 2: Batch Scan
# ---------------------------------------------------------------------------
with tab_batch:
    input_mode = st.radio(
        "Input Source",
        options=["Paste URLs", "Upload CSV"],
        horizontal=True,
    )

    urls_to_scan: list[str] = []

    if input_mode == "Paste URLs":
        raw_text = st.text_area(
            "Paste one URL per line",
            height=180,
            placeholder=(
                "https://www.wikipedia.org/wiki/Machine_learning\n"
                "http://192.168.45.12/chase-banking/signin/verify.php"
            ),
        )
        urls_to_scan = [line.strip() for line in raw_text.splitlines() if line.strip()]
    else:
        uploaded = st.file_uploader("Upload a CSV file containing URLs", type=["csv"])
        if uploaded is not None:
            try:
                upload_df = pd.read_csv(uploaded)
                if upload_df.empty:
                    st.warning("The uploaded CSV is empty.")
                else:
                    cols = list(upload_df.columns)
                    default_idx = next(
                        (i for i, c in enumerate(cols) if "url" in str(c).lower()),
                        0,
                    )
                    url_col = st.selectbox("Select URL column", cols, index=default_idx)
                    urls_to_scan = (
                        upload_df[url_col]
                        .dropna()
                        .astype(str)
                        .str.strip()
                        .loc[lambda s: s != ""]
                        .tolist()
                    )
                    st.caption(f"Ready to scan **{len(urls_to_scan):,}** URLs.")
            except Exception as exc:
                st.error(f"Could not read CSV file: {exc}")

    if st.button("Run Batch Scan", type="primary"):
        if not urls_to_scan:
            st.warning("Add at least one URL (or upload a CSV) before scanning.")
        else:
            with st.spinner(f"Scanning {len(urls_to_scan):,} URLs..."):
                records = []
                for u in urls_to_scan:
                    res = predict_url(u, bundle, threshold=active_threshold)
                    if res["label"] == 1:
                        threat = analyze_phishing_threat(res)
                        primary_reason = threat["primary_reason"]
                        top_damage = threat["damages"][0]["title"]
                    else:
                        primary_reason = "No phishing flags triggered"
                        top_damage = "None detected"
                    records.append(
                        {
                            "URL": res["raw_url"],
                            "Prediction": res["prediction"],
                            "Phishing Probability": res["phishing_probability"],
                            "Primary Reason": primary_reason,
                            "Top Potential Risk": top_damage,
                        }
                    )
                batch_df = pd.DataFrame(records)

            if batch_df.empty:
                st.warning("No valid URLs found to scan.")
            else:
                total_count = len(batch_df)
                phish_count = int((batch_df["Prediction"] == "PHISHING").sum())
                legit_count = total_count - phish_count

                c1, c2, c3 = st.columns(3)
                c1.metric("Total Scanned", f"{total_count:,}")
                c2.metric("Phishing Flagged", f"{phish_count:,}")
                c3.metric("Legitimate", f"{legit_count:,}")

                st.dataframe(batch_df, hide_index=True)

                csv_bytes = batch_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="Download Results CSV",
                    data=csv_bytes,
                    file_name="phishing_scan_results.csv",
                    mime="text/csv",
                )