import os
import re
import ssl
import time
import json
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
import pandas as pd
import numpy as np

OUTPUT_DIR = "data/output"
RHETORIC_CSV = os.path.join(OUTPUT_DIR, "rhetoric_signals.csv")
REGIME_CSV = os.path.join(OUTPUT_DIR, "regime_scores_daily.csv")

SOURCES = {
    "FED": {
        "name": "Federal Reserve",
        "weight": 0.40,
        "url": "https://" + "www.federalreserve.gov/feeds/press_monetary.xml",
    },
    "BOJ": {
        "name": "Bank of Japan",
        "weight": 0.20,
        "url": "https://" + "www.boj.or.jp/en/rss/whatsnew.xml",
    },
    "ECB": {
        "name": "European Central Bank",
        "weight": 0.15,
        "url": "https://" + "www.ecb.europa.eu/rss/press.html",
    },
    "UST": {
        "name": "US Treasury (Fiscal)",
        "weight": 0.15,
        "url": "https://" + "home.treasury.gov/system/files/rss/press_releases.xml",
    },
    "BI": {
        "name": "Bank Indonesia",
        "weight": 0.10,
        "url": "https://" + "www.bi.go.id/id/publikasi/ruang-media/news-release/Pages/default.aspx",
    },
}

LEXICON = {
    "tighten": 12, "tightening": 14, "hike": 16, "hikes": 16, "hiking": 16,
    "raise the target range": 18, "rate increase": 16, "increase the guideline": 18,
    "encourage the uncollateralized overnight call rate": 14,
    "elevated inflation": 14, "inflation remains elevated": 16, "inflationary pressures": 14,
    "restrictive": 14, "sufficiently restrictive": 15, "higher for longer": 16,
    "runoff": 15, "balance sheet reduction": 16, "quantitative tightening": 18,
    "reduce its holdings": 14, "tga rebuild": 18, "increase bill issuance": 15,
    "coupon increase": 14, "normalize policy": 12, "hawkish": 15,
    "suku bunga naik": 16, "pengetatan": 14, "stabilisasi rupiah": 12,
    "penyerapan likuiditas": 15, "menaikkan bi-rate": 18,
    "cut": -15, "cuts": -15, "cutting": -15, "lower the target range": -18,
    "rate reduction": -16, "ease": -14, "easing": -15, "accommodative": -15,
    "slowdown": -12, "labor market cooling": -14, "downside risks to employment": -16,
    "disinflation": -12, "progress toward 2 percent": -12,
    "reserve management": -16, "ample reserves": -13, "slow the pace of runoff": -18,
    "taper qt": -18, "liquidity facility": -20, "standing repo": -15,
    "bill paydown": -16, "tga drawdown": -18, "buyback": -13,
    "monetary easing": -16, "dovish": -15, "maintain the target range": -6,
    "pemangkasan suku bunga": -16, "menurunkan bi-rate": -18,
    "longgar": -14, "stimulus": -15, "ekspansi likuiditas": -16,
    "insentif likuiditas": -15,
}

RELEVANCE_KEYWORDS = [
    "monetary", "policy", "rate", "fomc", "balance sheet", "liquidity",
    "treasury", "refunding", "auction", "bill", "note", "bond", "debt",
    "inflation", "reserve", "repo", "statement", "minutes", "governor",
    "rdg", "bi-rate", "srbi", "rupiah", "inflasi", "likuiditas", "moneter",
    "yield", "jgb", "operation", "decision", "outlook", "mpm", "governing council"
]
def fetch_url_text(url, timeout=15):
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9,id;q=0.8",
    }
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
        return resp.read().decode("utf-8", errors="ignore")

def extract_clean_body(html_text, max_chars=5500):
    cleaned = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", html_text, flags=re.IGNORECASE | re.DOTALL)
    paragraphs = re.findall(r"<p[^>]*>(.*?)</p>", cleaned, flags=re.IGNORECASE | re.DOTALL)
    if paragraphs:
        joined = " ".join(re.sub(r"<[^>]+>", " ", p) for p in paragraphs)
    else:
        joined = re.sub(r"<[^>]+>", " ", cleaned)
    joined = re.sub(r"\s+", " ", joined).strip()
    return joined[:max_chars]

def parse_rss_items(xml_text, source_code, max_items=6):
    items = []
    try:
        root = ET.fromstring(xml_text)
        entries = root.findall(".//item")
        if not entries:
            entries = root.findall(".//{http://w3.org}entry")

        for entry in entries:
            title_el = entry.find("title")
            if title_el is None:
                title_el = entry.find("{http://w3.org}title")

            desc_el = entry.find("description")
            if desc_el is None:
                desc_el = entry.find("{http://w3.org}summary")

            link_el = entry.find("link")
            if link_el is None:
                link_el = entry.find("{http://w3.org}link")

            title = re.sub(r"<[^>]+>", " ", title_el.text or "").strip() if title_el is not None else ""
            desc = re.sub(r"<[^>]+>", " ", desc_el.text or "").strip() if desc_el is not None else ""

            link = ""
            if link_el is not None:
                link = (link_el.text or link_el.attrib.get("href", "")).strip()

            combined = f"{title} {desc}".lower()
            if any(kw in combined for kw in RELEVANCE_KEYWORDS) and len(title) > 5:
                items.append({
                    "source": source_code,
                    "title": re.sub(r"\s+", " ", title)[:220],
                    "summary": re.sub(r"\s+", " ", desc)[:400],
                    "link": link,
                })
            if len(items) >= max_items:
                break
    except Exception as e:
        print(f"[WARN] Gagal parse XML untuk {source_code}: {e}")
    return items

def parse_bi_fallback(html_text, max_items=5):
    items = []
    matches = re.findall(
        r'<a[^>]+href="([^"]*news-release[^"]*)"[^>]*>(.*?)</a>',
        html_text,
        re.IGNORECASE | re.DOTALL,
    )
    seen = set()
    for href, raw_title in matches:
        clean_t = re.sub(r"<[^>]+>", " ", raw_title)
        clean_t = re.sub(r"\s+", " ", clean_t).strip()
        if len(clean_t) > 15 and clean_t not in seen:
            seen.add(clean_t)
            if any(kw in clean_t.lower() for kw in RELEVANCE_KEYWORDS):
                full_link = href if href.startswith("http") else ("https://" + "www.bi.go.id" + href)
                items.append({
                    "source": "BI",
                    "title": clean_t[:220],
                    "summary": clean_t[:400],
                    "link": full_link,
                })
        if len(items) >= max_items:
            break
    return items
def score_text_lexicon(text):
    text_low = text.lower()
    raw_score = 0
    matched_terms = []
    for phrase, weight in LEXICON.items():
        if re.search(r"\b" + re.escape(phrase) + r"\b", text_low):
            raw_score += weight
            matched_terms.append(f"{phrase}({weight:+d})")
    norm_score = float(np.clip(raw_score * 1.5, -100, 100))
    return norm_score, ", ".join(matched_terms[:6]) if matched_terms else "Netral"

def optional_gemini_summary(headlines_text):
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key or not headlines_text.strip():
        return ""
    try:
        base_api = "https://" + "https://googleapis.com"
        endpoint = "/v1beta/models/gemini-2.0-flash:generateContent?key="
        url = base_api + endpoint + api_key
        prompt = (
            "Anda adalah analis likuiditas moneter global. Ringkas 2 kalimat tajam dalam Bahasa Indonesia "
            "implikasi rilis bank sentral & fiskal berikut terhadap likuiditas dolar global dan Rupiah:\n"
            + headlines_text[:3000]
        )
        payload = json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode("utf-8")
        req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data["candidates"][0]["content"]["parts"][0]["text"].strip()
    except Exception as e:
        print(f"[INFO] Gemini summary dilewati: {e}")
        return ""

def get_latest_simpul_a_score():
    if not os.path.exists(REGIME_CSV):
        return 0.0
    try:
        df = pd.read_csv(REGIME_CSV)
        for col in ["Score_Simpul_A", "Simpul_A_Score", "Score_A"]:
            if col in df.columns:
                return float(df[col].dropna().iloc[-1])
    except Exception:
        pass
    return 0.0

def evaluate_divergence(rhetoric_score, simpul_a_score):
    if rhetoric_score >= 12 and simpul_a_score >= 0.25:
        return "STEALTH EASING (Retorika Hawkish vs Pipa Longgar)"
    elif rhetoric_score <= -12 and simpul_a_score <= -0.25:
        return "LIQUIDITY TRAP (Retorika Dovish vs Pipa Ketat)"
    elif abs(rhetoric_score) < 12:
        return "NEUTRAL RHETORIC (Menunggu Katalis Kebijakan)"
    else:
        return "ALIGNED (Narasi & Pipa Moneter Searah)"

def run_rhetoric_engine():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    all_items = []

    for code, meta in SOURCES.items():
        try:
            raw_content = fetch_url_text(meta["url"])
            if code == "BI":
                parsed = parse_bi_fallback(raw_content)
            else:
                parsed = parse_rss_items(raw_content, code)

            for item in parsed[:3]:
                if item.get("link"):
                    try:
                        article_html = fetch_url_text(item["link"], timeout=12)
                        body_text = extract_clean_body(article_html)
                        if len(body_text) > 150:
                            item["full_text"] = f"{item['title']} {body_text}"
                        else:
                            item["full_text"] = f"{item['title']} {item['summary']}"
                    except Exception:
                        item["full_text"] = f"{item['title']} {item['summary']}"
                else:
                    item["full_text"] = f"{item['title']} {item['summary']}"
                time.sleep(0.3)

            for item in parsed[3:]:
                item["full_text"] = f"{item['title']} {item['summary']}"

            all_items.extend(parsed)
            print(f"[OK] {meta['name']}: {len(parsed)} rilis diproses.")
        except Exception as e:
            print(f"[WARN] Gagal menarik {meta['name']}: {e}")

    source_scores = {}
    scored_rows = []

    for code, meta in SOURCES.items():
        src_items = [x for x in all_items if x["source"] == code]
        if not src_items:
            source_scores[code] = 0.0
            continue

        item_scores = []
        for it in src_items:
            sc, terms = score_text_lexicon(it.get("full_text", it["title"]))
            item_scores.append(sc)
            scored_rows.append({
                "Date": today_str,
                "Source": code,
                "Source_Name": meta["name"],
                "Title": it["title"],
                "Item_Score": round(sc, 2),
                "Matched_Terms": terms,
            })
        source_scores[code] = float(np.mean(item_scores))

    weighted_rhetoric = round(
        sum(source_scores.get(code, 0.0) * meta["weight"] for code, meta in SOURCES.items()),
        2,
    )

    simpul_a_score = round(get_latest_simpul_a_score(), 3)
    divergence_status = evaluate_divergence(weighted_rhetoric, simpul_a_score)

    top_headlines = "\n".join(
        [f"[{r['Source']}] {r['Title']} (Skor: {r['Item_Score']:+.0f} | Kata kunci: {r['Matched_Terms']})" for r in scored_rows[:6]]
    )
    ai_note = optional_gemini_summary(top_headlines)

    summary_record = {
        "Date": today_str,
        "Weighted_Rhetoric_Score": weighted_rhetoric,
        "Score_FED": round(source_scores.get("FED", 0.0), 2),
        "Score_BOJ": round(source_scores.get("BOJ", 0.0), 2),
        "Score_ECB": round(source_scores.get("ECB", 0.0), 2),
        "Score_UST": round(source_scores.get("UST", 0.0), 2),
        "Score_BI": round(source_scores.get("BI", 0.0), 2),
        "Simpul_A_Reference": simpul_a_score,
        "Divergence_Status": divergence_status,
        "Top_Headlines": " | ".join([r["Title"] for r in scored_rows[:3]]) if scored_rows else "Tidak ada rilis baru",
        "AI_Summary": ai_note if ai_note else "Mode Leksikal Mendalam Aktif",
    }

    new_df = pd.DataFrame([summary_record])
    if os.path.exists(RHETORIC_CSV):
        hist_df = pd.read_csv(RHETORIC_CSV)
        hist_df = hist_df[hist_df["Date"] != today_str]
        out_df = pd.concat([hist_df, new_df], ignore_index=True)
    else:
        out_df = new_df

    out_df.to_csv(RHETORIC_CSV, index=False)
    pd.DataFrame(scored_rows).to_csv(os.path.join(OUTPUT_DIR, "rhetoric_headlines_latest.csv"), index=False)
    print(f"[DONE] V2 Rhetoric Score: {weighted_rhetoric:+.2f} | Status: {divergence_status}")

if __name__ == "__main__":
    run_rhetoric_engine()
