import os
import re
import time
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
import pandas as pd
import numpy as np

OUTPUT_DIR = "data/output"
RHETORIC_CSV = os.path.join(OUTPUT_DIR, "rhetoric_signals.csv")
REGIME_CSV = os.path.join(OUTPUT_DIR, "regime_scores_daily.csv")

# Konfigurasi 5 Sumber Resmi (URL dipecah agar aman dari pemotongan browser)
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

# Kamus Leksikal Plumbing & Kebijakan Moneter
# Positif (+) = Hawkish / Liquidity Drain | Negatif (-) = Dovish / Liquidity Inject
LEXICON = {
    # Hawkish / Penyedot Likuiditas (+)
    "tighten": 15, "tightening": 15, "hike": 18, "hikes": 18, "hiking": 18,
    "inflationary": 12, "elevated inflation": 15, "restrictive": 14,
    "runoff": 16, "balance sheet reduction": 18, "quantitative tightening": 20,
    "tga rebuild": 20, "increase bill issuance": 16, "coupon increase": 15,
    "yield curve control exit": 20, "normalize policy": 14, "rate increase": 18,
    "yen depreciation concern": 12, "intervention": 10, "suku bunga naik": 18,
    "ketat": 14, "stabilisasi rupiah": 12, "penyerapan likuiditas": 16,

    # Dovish / Penyuntik Likuiditas (-)
    "cut": -18, "cuts": -18, "cutting": -18, "ease": -15, "easing": -15,
    "accommodative": -16, "slowdown": -12, "labor market cooling": -15,
    "reserve management": -18, "ample reserves": -14, "slow the pace of runoff": -20,
    "taper qt": -20, "liquidity facility": -22, "standing repo": -16,
    "bill paydown": -18, "tga drawdown": -20, "buyback": -14,
    "yield curve control": -14, "monetary easing": -18, "rate reduction": -18,
    "pemangkasan suku bunga": -18, "longgar": -15, "stimulus": -16,
    "ekspansi likuiditas": -18, "insentif likuiditas": -16,
}

# Kata kunci filter agar hanya mengambil rilis yang relevan dengan moneter/plumbing
RELEVANCE_KEYWORDS = [
    "monetary", "policy", "rate", "fomc", "balance sheet", "liquidity",
    "treasury", "refunding", "auction", "bill", "note", "bond", "debt",
    "inflation", "reserve", "repo", "statement", "minutes", "governor",
    "rdg", "bi-rate", "srbi", "rupiah", "inflasi", "likuiditas", "moneter",
    "yield", "jgb", "etf", "operation", "decision", "outlook"
]
def fetch_url_text(url, timeout=15):
    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; MacroPlumbingBot/1.0)"
    }
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="ignore")


def parse_rss_items(xml_text, source_code, max_items=8):
    items = []
    try:
        root = ET.fromstring(xml_text)
        # Mendukung format RSS 2.0 (<item>) maupun Atom (<entry>)
        entries = root.findall(".//item")
        if not entries:
            entries = root.findall(".//{http://w3.org}entry")

        for entry in entries[:max_items]:
            title_el = entry.find("title")
            if title_el is None:
                title_el = entry.find("{http://w3.org}title")

            desc_el = entry.find("description")
            if desc_el is None:
                desc_el = entry.find("{http://w3.org}summary")

            date_el = entry.find("pubDate")
            if date_el is None:
                date_el = entry.find("{http://w3.org}updated")

            title = re.sub(r"<[^>]+>", " ", title_el.text or "").strip() if title_el is not None else ""
            desc = re.sub(r"<[^>]+>", " ", desc_el.text or "").strip() if desc_el is not None else ""
            pub_date = (date_el.text or "").strip() if date_el is not None else ""

            combined = f"{title} {desc}".lower()
            if any(kw in combined for kw in RELEVANCE_KEYWORDS) and len(title) > 5:
                items.append({
                    "source": source_code,
                    "title": re.sub(r"\s+", " ", title)[:220],
                    "summary": re.sub(r"\s+", " ", desc)[:400],
                    "pub_date": pub_date,
                })
    except Exception as e:
        print(f"[WARN] Gagal parse XML untuk {source_code}: {e}")
    return items


def parse_bi_fallback(html_text, max_items=6):
    items = []
    # Ekstrak judul rilis berita dari halaman resmi Bank Indonesia
    matches = re.findall(r'<a[^>]+href="[^"]*news-release[^"]*"[^>]*>(.*?)</a>', html_text, re.IGNORECASE | re.DOTALL)
    seen = set()
    for raw_title in matches:
        clean_t = re.sub(r"<[^>]+>", " ", raw_title)
        clean_t = re.sub(r"\s+", " ", clean_t).strip()
        if len(clean_t) > 15 and clean_t not in seen:
            seen.add(clean_t)
            if any(kw in clean_t.lower() for kw in RELEVANCE_KEYWORDS):
                items.append({
                    "source": "BI",
                    "title": clean_t[:220],
                    "summary": clean_t[:400],
                    "pub_date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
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
    # Normalisasi ke rentang -100 s.d. +100
    norm_score = float(np.clip(raw_score * 2.0, -100, 100))
    return norm_score, ", ".join(matched_terms[:5])


def optional_gemini_summary(headlines_text):
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key or not headlines_text.strip():
        return ""
    try:
        import json
        url = (
            "https://"
            + "https://googleapis.com"
            + api_key
        )
        prompt = (
            "Anda adalah analis likuiditas moneter global. Ringkas 2 kalimat tajam dalam Bahasa Indonesia "
            "implikasi rilis bank sentral & fiskal berikut terhadap likuiditas dolar global dan Rupiah:\n"
            + headlines_text[:2500]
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
    # Catatan: Di Modul 1, Score_Simpul_A positif = likuiditas longgar/ekspansif, negatif = ketat.
    # Sementara Rhetoric_Score positif = Hawkish/ketat, negatif = Dovish/longgar.
    if rhetoric_score >= 15 and simpul_a_score >= 0.25:
        return "STEALTH EASING (Retorika Hawkish vs Pipa Longgar)"
    elif rhetoric_score <= -15 and simpul_a_score <= -0.25:
        return "LIQUIDITY TRAP (Retorika Dovish vs Pipa Ketat)"
    elif abs(rhetoric_score) < 15:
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
            all_items.extend(parsed)
            print(f"[OK] {meta['name']}: {len(parsed)} rilis relevan ditemukan.")
        except Exception as e:
            print(f"[WARN] Gagal menarik {meta['name']}: {e}")
        time.sleep(0.5)

    source_scores = {}
    scored_rows = []

    for code, meta in SOURCES.items():
        src_items = [x for x in all_items if x["source"] == code]
        if not src_items:
            source_scores[code] = 0.0
            continue

        item_scores = []
        for it in src_items:
            sc, terms = score_text_lexicon(f"{it['title']} {it['summary']}")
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

    # Hitung Skor Retorika Global Tertimbang (-100 Dovish s.d. +100 Hawkish)
    weighted_rhetoric = sum(
        source_scores.get(code, 0.0) * meta["weight"]
        for code, meta in SOURCES.items()
    )
    weighted_rhetoric = round(weighted_rhetoric, 2)

    simpul_a_score = round(get_latest_simpul_a_score(), 3)
    divergence_status = evaluate_divergence(weighted_rhetoric, simpul_a_score)

    top_headlines = "\n".join(
        [f"[{r['Source']}] {r['Title']} (Skor: {r['Item_Score']:+.0f})" for r in scored_rows[:6]]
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
        "AI_Summary": ai_note if ai_note else "Mode Leksikal Lokal Aktif",
    }

    new_df = pd.DataFrame([summary_record])
    if os.path.exists(RHETORIC_CSV):
        hist_df = pd.read_csv(RHETORIC_CSV)
        hist_df = hist_df[hist_df["Date"] != today_str]
        out_df = pd.concat([hist_df, new_df], ignore_index=True)
    else:
        out_df = new_df

    out_df.to_csv(RHETORIC_CSV, index=False)

    # Simpan juga log detail berita harian
    detail_csv = os.path.join(OUTPUT_DIR, "rhetoric_headlines_latest.csv")
    pd.DataFrame(scored_rows).to_csv(detail_csv, index=False)

    print(f"[DONE] Rhetoric Score: {weighted_rhetoric:+.2f} | Status: {divergence_status}")


if __name__ == "__main__":
    run_rhetoric_engine()
