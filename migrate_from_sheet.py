#!/usr/bin/env python3
"""
ย้ายข้อมูลจากระบบเดิม (Google Sheet + Apps Script) ขึ้น Supabase — รันครั้งเดียวตอนเปลี่ยนระบบ (รันซ้ำได้ ไม่เกิดข้อมูลซ้ำ)

  python migrate_from_sheet.py --url "https://script.google.com/macros/s/xxxx/exec"                 # ย้าย "รายการรูปที่อนุมัติลบแล้ว" (สำคัญที่สุด)
  python migrate_from_sheet.py --url "…/exec" --history --adminlog                                   # ย้ายประวัติค้นหา (ล่าสุดไม่เกิน 1,000 แถว) + บันทึกแอดมิน (ล่าสุดไม่เกิน 500 แถว) ด้วย
  python migrate_from_sheet.py --url "…/exec" --dry-run                                              # ดูก่อนว่าจะย้ายอะไรบ้าง ยังไม่เขียนอะไร

ต้องตั้ง env SUPABASE_URL และ SUPABASE_SERVICE_KEY ก่อน (ค่าเดียวกับบน Render) และรัน supabase_schema.sql แล้ว

ทำไมต้องย้ายรายการรูปที่ลบ: ระบบเดิมจำว่ารูปไหนเจ้าของขอให้ลบ (และอนุมัติแล้ว) ไว้ในชีต ถ้าไม่ย้าย รูปเหล่านั้นจะกลับมาโผล่ในผลค้นหา
  ถ้าไฟล์ยังอยู่ใน Drive — ต้องย้ายก่อนเปลี่ยน Render มาใช้ Supabase

รหัสผ่านแอดมินเดิม (ADMIN_KEY ที่ใช้กับ Apps Script) ต้องใช้เฉพาะตอน --history/--adminlog: ใส่ผ่าน env OLD_ADMIN_KEY หรือพิมพ์ตอนถูกถาม
  (ไม่มีออปชันใส่ไว้ในคำสั่งโดยตรง เพื่อไม่ให้รหัสไปค้างในประวัติคำสั่งของเครื่อง)
"""
import argparse, getpass, json, os, re, sys, urllib.parse, urllib.request
from datetime import datetime, timedelta, timezone

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import supa

TH = timezone(timedelta(hours=7))
DRIVE_ID = re.compile(r"[A-Za-z0-9_-]{20,}")


def fetch(url, params):
    full = url + ("&" if "?" in url else "?") + urllib.parse.urlencode(params)
    try:
        with urllib.request.urlopen(urllib.request.Request(full, headers={"User-Agent": "stss-migrate"}), timeout=60) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception as e:
        sys.exit(f"❌ เรียก Apps Script ไม่ได้: {e}")


def to_utc(s):
    """เวลาในชีตเป็นเวลาไทยแบบ 'YYYY-MM-DD HH:MM:SS' → ISO UTC (อ่านไม่ออก = None)"""
    m = re.match(r"^\s*(\d{4})-(\d\d)-(\d\d)[ T](\d\d):(\d\d):(\d\d)", str(s or ""))
    if not m:
        return None
    return datetime(*map(int, m.groups()), tzinfo=TH).astimezone(timezone.utc).isoformat()


def num(v, cast):
    try:
        return cast(float(str(v).strip()))
    except (TypeError, ValueError):
        return None


def chunks(xs, n=400):
    for i in range(0, len(xs), n):
        yield xs[i:i + n]


def migrate_removed(a):
    d = fetch(a.url, {"action": "removed"})
    if "removed" not in d:
        sys.exit(f"❌ Apps Script ตอบกลับไม่ตรงรูปแบบ (ไม่มี removed): {str(d)[:200]} — ตรวจว่า URL เป็นของ Apps Script ตัวเดิม (apps_script.gs)")
    ids = list(dict.fromkeys(i for i in (DRIVE_ID.search(str(x)).group(0) for x in d["removed"] if DRIVE_ID.search(str(x)))))
    have = {r["photo_id"] for r in supa.select_all("hidden_photos", {"select": "photo_id", "order": "photo_id.asc"})}
    new = [i for i in ids if i not in have]
    print(f"รูปที่อนุมัติลบในชีตเดิม {len(ids)} รูป · อยู่ใน Supabase แล้ว {len(ids) - len(new)} · จะเพิ่ม {len(new)}")
    if new and not a.dry_run:
        for part in chunks(new):
            supa.insert("hidden_photos", [{"photo_id": i, "trashed": False, "by_admin": "ย้ายจากชีตเดิม"} for i in part], upsert_on="photo_id")
        print(f"✅ เพิ่มลง hidden_photos {len(new)} รูป (รูปเหล่านี้จะไม่โผล่ในผลค้นหา)")
    return len(new)


def old_key():
    return os.environ.get("OLD_ADMIN_KEY") or getpass.getpass("ADMIN_KEY เดิมของ Apps Script (พิมพ์แล้วจะไม่แสดงบนจอ): ").strip()


def migrate_history(a, key):
    d = fetch(a.url, {"action": "history", "key": key, "limit": 1000})
    if not d.get("ok"):
        sys.exit(f"❌ ดึงประวัติค้นหาไม่ได้: {d.get('error', d)}")
    h = [str(x).strip().lower() for x in d["headers"]]
    col = lambda *names: next((h.index(n) for n in names if n in h), -1)
    c = {"t": col("time", "เวลา"), "ip": col("ip"), "thr": col("threshold"), "out": col("outcome"), "faces": col("faces"), "matches": col("matches"), "ms": col("ms")}
    if c["t"] < 0:
        sys.exit(f"❌ ไม่พบคอลัมน์เวลาในชีตประวัติ (หัวคอลัมน์: {d['headers']})")
    g = lambda row, k: row[c[k]] if c[k] >= 0 and c[k] < len(row) else None
    rows = []
    for r in d["rows"]:
        t = to_utc(g(r, "t"))
        if t:
            rows.append({"created_at": t, "ip": (g(r, "ip") or "")[:64] or None, "threshold": num(g(r, "thr"), float), "outcome": g(r, "out") or None,
                         "faces": num(g(r, "faces"), int), "matches": num(g(r, "matches"), int), "ms": num(g(r, "ms"), int)})
    if not rows:
        print("ประวัติค้นหา: ไม่มีแถวที่อ่านเวลาได้"); return 0
    newest = max(r["created_at"] for r in rows)
    old = supa.select("search_logs", {"select": "created_at", "created_at": "lte." + newest, "limit": 1})
    if old and not a.force:
        print("ประวัติค้นหา: ใน Supabase มีข้อมูลช่วงเดียวกันอยู่แล้ว — ข้าม (ถ้าต้องการย้ายซ้ำจริง ๆ ใส่ --force)"); return 0
    print(f"ประวัติค้นหา: อ่านได้ {len(rows)} แถว")
    if not a.dry_run:
        for part in chunks(rows):
            supa.insert("search_logs", part)
        print(f"✅ เพิ่มลง search_logs {len(rows)} แถว")
    return len(rows)


def migrate_adminlog(a, key):
    d = fetch(a.url, {"action": "adminlog", "key": key})
    if not d.get("ok"):
        sys.exit(f"❌ ดึงบันทึกแอดมินไม่ได้: {d.get('error', d)}")
    rows = []
    for r in d["rows"]:
        r = list(r) + [""] * (6 - len(r)); t = to_utc(r[0])
        if t:
            rows.append({"created_at": t, "admin": str(r[1])[:200], "ip": str(r[2])[:64], "action": str(r[3])[:200], "detail": str(r[4])[:2000], "result": str(r[5])[:50]})
    if not rows:
        print("บันทึกแอดมิน: ไม่มีแถวที่อ่านเวลาได้"); return 0
    newest = max(r["created_at"] for r in rows)
    old = supa.select("admin_logs", {"select": "created_at", "created_at": "lte." + newest, "limit": 1})
    if old and not a.force:
        print("บันทึกแอดมิน: ใน Supabase มีข้อมูลช่วงเดียวกันอยู่แล้ว — ข้าม (ถ้าต้องการย้ายซ้ำจริง ๆ ใส่ --force)"); return 0
    print(f"บันทึกแอดมิน: อ่านได้ {len(rows)} แถว")
    if not a.dry_run:
        for part in chunks(rows):
            supa.insert("admin_logs", part)
        print(f"✅ เพิ่มลง admin_logs {len(rows)} แถว")
    return len(rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", required=True, help="Web app URL ของ Apps Script เดิม (ลงท้าย /exec)")
    p.add_argument("--history", action="store_true", help="ย้ายประวัติค้นหาด้วย (ต้องใช้ ADMIN_KEY เดิม)")
    p.add_argument("--adminlog", action="store_true", help="ย้ายบันทึกแอดมินด้วย (ต้องใช้ ADMIN_KEY เดิม)")
    p.add_argument("--dry-run", action="store_true", help="แสดงว่าจะย้ายอะไร ยังไม่เขียนลง Supabase")
    p.add_argument("--force", action="store_true", help="ย้ายประวัติ/บันทึกซ้ำแม้ใน Supabase มีช่วงเวลาเดียวกันอยู่แล้ว")
    a = p.parse_args(argv)
    if not supa.configured():
        sys.exit("❌ ต้องตั้ง env SUPABASE_URL และ SUPABASE_SERVICE_KEY ก่อน (ค่าเดียวกับที่ตั้งบน Render)")
    migrate_removed(a)
    if a.history or a.adminlog:
        key = old_key()
        if a.history:
            migrate_history(a, key)
        if a.adminlog:
            migrate_adminlog(a, key)
    print("เสร็จแล้ว" + (" (dry-run: ยังไม่ได้เขียนอะไร)" if a.dry_run else " — ในหน้าแอดมินกด “โหลดฐานข้อมูลใบหน้าใหม่” เพื่อให้เซิร์ฟเวอร์อ่านรายการรูปที่ซ่อนทันที (หรือรอ ~5 นาที)"))


if __name__ == "__main__":
    main()
