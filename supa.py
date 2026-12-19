"""
ตัวเชื่อม Supabase แบบบางเบา (ไม่ต้องลงไลบรารีเพิ่ม ใช้ urllib ล้วน ๆ)
 - ฐานข้อมูล: PostgREST  ->  {SUPABASE_URL}/rest/v1/<ตาราง>
 - ไฟล์:      Storage    ->  {SUPABASE_URL}/storage/v1/object/<bucket>/<path>
ใช้กุญแจ service_role (หรือ secret key แบบใหม่ sb_secret_...) ฝั่งเซิร์ฟเวอร์เท่านั้น — ห้ามเอาไปใส่ในหน้าเว็บ

ตัวแปรสภาพแวดล้อม
  SUPABASE_URL          https://xxxx.supabase.co
  SUPABASE_SERVICE_KEY  service_role key (หรือ sb_secret_...)
  SUPABASE_BUCKET       ชื่อ bucket เก็บไฟล์ฐานข้อมูลใบหน้า (ค่าเริ่มต้น stss-data)
  SUPABASE_EMB_PATH     ชื่อไฟล์ใน bucket (ค่าเริ่มต้น embeddings.npz)
"""
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request


class SupaError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(f"Supabase {status}: {message}")
        self.status = status
        self.message = message


def url() -> str:
    return os.getenv("SUPABASE_URL", "").strip().rstrip("/")


def key() -> str:
    return os.getenv("SUPABASE_SERVICE_KEY", "").strip()


def configured() -> bool:
    return bool(url() and key())


def bucket() -> str:
    return os.getenv("SUPABASE_BUCKET", "stss-data").strip() or "stss-data"


def emb_path() -> str:
    return os.getenv("SUPABASE_EMB_PATH", "embeddings.npz").strip().lstrip("/") or "embeddings.npz"


def _headers(extra=None):
    k = key()
    h = {"apikey": k, "User-Agent": "stss-supa"}
    if k.startswith("eyJ"):                      # กุญแจแบบ JWT (service_role เดิม) ส่ง Bearer ด้วย · secret key แบบใหม่ (sb_secret_...) ใช้ apikey อย่างเดียว
        h["Authorization"] = "Bearer " + k
    h.update(extra or {})
    return h


def _qs(params):
    """params = dict หรือรายการ (ชื่อ, ค่า) — ค่าเป็นภาษาไทย/อักขระพิเศษได้"""
    if not params:
        return ""
    items = params.items() if isinstance(params, dict) else params
    return "?" + urllib.parse.urlencode([(k, str(v)) for k, v in items], safe=",.()*:", quote_via=urllib.parse.quote)


def _call(method, full_url, body=None, headers=None, timeout=20, retries=3, raw=False):
    """ลองซ้ำเมื่อเน็ต/เซิร์ฟเวอร์สะดุด (5xx, 429, ต่อไม่ติด) — error ฝั่งเรา (4xx อื่น ๆ) ไม่ลองซ้ำ"""
    data = None if body is None else (body if isinstance(body, (bytes, bytearray)) else json.dumps(body, ensure_ascii=False).encode("utf-8"))
    last = None
    for attempt in range(1, retries + 1):
        req = urllib.request.Request(full_url, data=data, method=method, headers=_headers(headers))
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                payload = r.read()
                return (payload if raw else (json.loads(payload) if payload.strip() else None)), dict(r.headers)
        except urllib.error.HTTPError as e:
            msg = e.read().decode("utf-8", "replace")[:300]
            last = SupaError(e.code, msg)
            if e.code not in (429, 500, 502, 503, 504):
                raise last
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            last = SupaError(0, f"ต่อ Supabase ไม่ได้: {e}")
        if attempt < retries:
            time.sleep(0.6 * attempt)
    raise last


def _table(name):
    return f"{url()}/rest/v1/{urllib.parse.quote(name)}"


# ───────────── ฐานข้อมูล (PostgREST) ─────────────
def select(table, params=None, timeout=20):
    """params ตัวอย่าง: {"select": "*", "status": "eq.รอพิจารณา", "order": "created_at.desc", "limit": 300}"""
    d, _ = _call("GET", _table(table) + _qs(params), timeout=timeout)
    return d or []


def select_all(table, params=None, page=1000, cap=500_000):
    """Supabase ตัดผลลัพธ์ที่ 1,000 แถวต่อครั้ง (max-rows) จึงต้องดึงทีละหน้าจนหมด"""
    out, off = [], 0
    base = dict(params or {})
    while len(out) < cap:
        rows = select(table, {**base, "limit": page, "offset": off})
        out.extend(rows)
        if len(rows) < page:
            break
        off += page
    return out


def count(table, params=None) -> int:
    """นับแถวตามเงื่อนไขโดยไม่ดึงข้อมูล (อ่านจาก Content-Range)"""
    p = {**(params or {}), "select": "*", "limit": 1}
    _, h = _call("GET", _table(table) + _qs(p), headers={"Prefer": "count=exact"})
    cr = next((v for k, v in h.items() if k.lower() == "content-range"), "")
    try:
        return int(cr.split("/")[-1])
    except Exception:
        return 0


def insert(table, rows, upsert_on=None, returning=False, timeout=20):
    """เพิ่มแถว (dict เดียวหรือรายการ) · upsert_on='คอลัมน์' = มีอยู่แล้วให้ทับ"""
    prefer = ["return=representation" if returning else "return=minimal"]
    params = None
    if upsert_on:
        prefer.append("resolution=merge-duplicates")
        params = {"on_conflict": upsert_on}
    d, _ = _call("POST", _table(table) + _qs(params), body=rows, headers={"Prefer": ",".join(prefer), "Content-Type": "application/json"}, timeout=timeout)
    return d


def update(table, filters: dict, patch: dict):
    """แก้แถวตามเงื่อนไข คืนรายการแถวที่ถูกแก้ (ว่าง = ไม่พบแถว)"""
    d, _ = _call("PATCH", _table(table) + _qs(filters), body=patch, headers={"Prefer": "return=representation", "Content-Type": "application/json"})
    return d or []


def delete(table, filters: dict, returning=True):
    """ลบแถวตามเงื่อนไข (ต้องมีเงื่อนไขเสมอ — PostgREST ปฏิเสธการลบทั้งตารางเอง) · returning=False ไม่ต้องส่งแถวที่ลบกลับมา (ลบทีละมาก ๆ)"""
    if not filters:
        raise ValueError("delete ต้องมีเงื่อนไข")
    d, _ = _call("DELETE", _table(table) + _qs(filters), headers={"Prefer": "return=representation" if returning else "return=minimal"})
    return d or []


# ───────────── ไฟล์ (Storage) ─────────────
def _obj(b, path):
    return f"{url()}/storage/v1/object/{urllib.parse.quote(b)}/{urllib.parse.quote(path.lstrip('/'))}"


def storage_download(dest, b=None, path=None, timeout=180):
    """ดาวน์โหลดไฟล์ลง dest (เขียนลงไฟล์ชั่วคราวก่อน แล้วค่อยสลับ — ดาวน์โหลดไม่ครบจะไม่ทับของเดิม)"""
    tmp = dest + ".part"
    req = urllib.request.Request(_obj(b or bucket(), path or emb_path()), headers=_headers())
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r, open(tmp, "wb") as f:
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
    except urllib.error.HTTPError as e:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise SupaError(e.code, e.read().decode("utf-8", "replace")[:300])
    except Exception as e:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise SupaError(0, f"ดาวน์โหลดจาก Storage ไม่ได้: {e}")
    os.replace(tmp, dest)


def storage_upload(src, b=None, path=None, timeout=600):
    """อัปโหลด (ทับของเดิม) — ใช้จาก build_index.py"""
    with open(src, "rb") as f:
        data = f.read()
    _call("POST", _obj(b or bucket(), path or emb_path()), body=data, raw=True, timeout=timeout, retries=2,
          headers={"Content-Type": "application/octet-stream", "x-upsert": "true", "Cache-Control": "no-store"})
