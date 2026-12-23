import hashlib
import json
import os
import urllib.parse
import urllib.request

ALERT_JSON = "data/output/active_alerts.json"
STATE_LOCK = "data/output/last_tier1_sent_hash.txt"

def run_silent_sentinel():
    if not os.path.exists(ALERT_JSON):
        print("[SILENT] active_alerts.json belum ada. Keluar diam-diam.")
        return

    with open(ALERT_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)

    t1_alerts = [a for a in data.get("alerts", []) if a.get("tier") == "TIER-1"]
    if not t1_alerts:
        print("[SILENT] Tidak ada pemicu TIER-1 aktif. Sistem tetap diam (0 notif).")
        return

    # Buat sidik jari (hash) unik dari daftar pemicu TIER-1 agar tidak spam notif yang sama
    fingerprint_raw = "|".join([f"{a['module']}:{a['title']}:{a['detail']}" for a in t1_alerts])
    curr_hash = hashlib.sha256(fingerprint_raw.encode("utf-8")).hexdigest()

    if os.path.exists(STATE_LOCK):
        with open(STATE_LOCK, "r", encoding="utf-8") as f:
            if f.read().strip() == curr_hash:
                print("[SILENT] Pemicu TIER-1 sudah pernah dikirim sebelumnya. Lewati duplikat.")
                return

    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        print("[WARN] Secrets Telegram belum diatur.")
        return

    lines = [
        "🚨 *SILENT SENTINEL: TIER-1 CRITICAL OVERRIDE TERPENUHI!*",
        f"🕒 Waktu Deteksi: `{data.get('timestamp_utc', 'N/A')}`",
        "⚡ *Indikator yang Menembus Batas Kritis (Global / ID):*",
    ]
    for a in t1_alerts:
        lines.append(f"• *[{a['module']}] {a['title']}* → `{a['detail']}`")
    lines.append("\n🧭 *Instruksi Governance:* Segera cek terminal & terapkan mode proteksi / Hard Override Kondisi 2.")

    msg = "\n".join(lines)
    url = "https://" + "api.telegram.org/bot" + token + "/sendMessage"
    payload = urllib.parse.urlencode({
        "chat_id": chat_id,
        "text": msg,
        "parse_mode": "Markdown",
    }).encode("utf-8")
    urllib.request.urlopen(url, data=payload, timeout=15)

    with open(STATE_LOCK, "w", encoding="utf-8") as f:
        f.write(curr_hash)
    print(f"[SENT] Notifikasi darurat TIER-1 terkirim ({len(t1_alerts)} pemicu).")

if __name__ == "__main__":
    run_silent_sentinel()
