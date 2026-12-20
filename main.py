import asyncio, base64, hashlib, hmac, io, json, math, os, queue, random, re, secrets, threading, time, traceback, urllib.error, urllib.parse, urllib.request
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from typing import Literal

import cv2
import numpy as np
from fastapi import BackgroundTasks, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from insightface.app import FaceAnalysis
from PIL import Image, ImageOps
from pydantic import BaseModel, Field

import supa                                              # ตัวเชื่อม Supabase (supa.py) — ฐานข้อมูล + ที่เก็บไฟล์

MODEL = os.getenv("MODEL_NAME", "buffalo_sc")
ORIGINS = os.getenv("ALLOWED_ORIGINS", "*").split(",")
# ข้อมูลทั้งหมดอยู่บน Supabase (ตั้ง SUPABASE_URL + SUPABASE_SERVICE_KEY — อ่านใน supa.py) ไม่ตั้ง = ค้นหารูปได้ปกติ แต่ไม่มีการบันทึกประวัติ/ใบหน้าแอดมินจากฐานข้อมูล
EMB_URL = os.getenv("EMB_URL", "")                       # (ไม่บังคับ) ลิงก์ดาวน์โหลด embeddings.npz — ใช้เมื่อไม่ได้เก็บไฟล์ไว้ใน Supabase Storage
SELF_URL = os.getenv("KEEPALIVE_URL", "") or os.getenv("RENDER_EXTERNAL_URL", "")
KEEPALIVE_SEC = max(60, int(os.getenv("KEEPALIVE_SEC", "240")))
TOKEN_SECRET = (os.getenv("TOKEN_SECRET") or secrets.token_hex(32)).encode()
MAX_BYTES = 10 * 1024 * 1024
RATE_PER_MIN = int(os.getenv("RATE_PER_MIN", "12"))      # ค้นหา/นาที/IP (โรงเรียนใช้ Wi-Fi เดียวกัน IP ซ้ำกันได้ ปรับเพิ่มได้)
MAX_PARALLEL = int(os.getenv("MAX_PARALLEL", "2"))
TZ_TH = timezone(timedelta(hours=7))
SEARCH_LOG_DAYS = max(0, int(os.getenv("SEARCH_LOG_DAYS", "90")))   # ลบประวัติการค้นหา (มี IP) ที่เก่ากว่ากี่วันทิ้งอัตโนมัติ — 0 = เก็บตลอด

# ── รูปที่ถูกซ่อน ──
HIDDEN_REFRESH_SEC = max(60, int(os.getenv("HIDDEN_REFRESH_SEC", "300")))   # อ่านตาราง hidden_photos ใหม่ทุกกี่วินาที (เผื่อแก้ในหน้า Supabase ตรง ๆ)
DRIVE_SCRIPT_URL = os.getenv("DRIVE_SCRIPT_URL", "")     # (ไม่บังคับ) Web app ของ apps_script_drive.gs — ไว้ย้ายไฟล์ใน Drive เข้าถังขยะเท่านั้น
DRIVE_SCRIPT_KEY = os.getenv("DRIVE_SCRIPT_KEY", "")     # รหัสลับที่ตั้งตรงกันใน Script properties (ใช้คนละตัวกับ ADMIN_KEY)
AUTOHIDE = os.getenv("AUTOHIDE_BROKEN", "1") != "0"      # ซ่อนรูปที่ตรวจแล้วว่าเปิดจาก Drive ไม่ได้ (ปิดด้วย 0)
AUTOHIDE_MAX = max(1, int(os.getenv("AUTOHIDE_MAX_PER_HOUR", "30")))   # ซ่อนอัตโนมัติได้ไม่เกินกี่รูปต่อชั่วโมง — เกินแล้วหยุดซ่อน (กันรูปดีโดนซ่อนยกแผงตอน Google/เน็ตมีปัญหา)
AUTO_TIMES = deque()                                     # เวลาที่ระบบซ่อนรูปอัตโนมัติแต่ละครั้ง (ย้อนหลัง 1 ชม.)
# ── แอดมิน ──
ADMIN_KEY = os.getenv("ADMIN_KEY", "")                   # รหัสผ่านแอดมิน (ไม่ตั้ง = ปิดทั้งระบบแอดมิน)
ADMINS_FILE = os.getenv("ADMINS_FILE", "admins.json")    # ทางสำรอง: ใบหน้าแอดมินจากไฟล์ (ใช้เมื่อใน Supabase ยังไม่มี) — หรือใส่ JSON ทั้งก้อนใน env ADMIN_FACES
ADMIN_REQUIRE_FACE = os.getenv("ADMIN_REQUIRE_FACE", "auto")   # auto = บังคับสแกนใบหน้าเมื่อมีใบหน้าลงทะเบียนแล้ว | 1 = บังคับเสมอ | 0 = ใช้รหัสผ่านอย่างเดียว
ADMIN_FACE_MIN_SIM = float(os.getenv("ADMIN_FACE_MIN_SIM", "0.5"))   # ความเหมือนขั้นต่ำของการสแกนใบหน้าแอดมิน
ADMIN_SESSION_HOURS = max(1, int(os.getenv("ADMIN_SESSION_HOURS", "8")))
GONE_FILE = "data/gone.json"
IDX_PATH = "data/embeddings.npz"


def empty_ix():
    return {"emb": np.zeros((0, 512), np.int8), "inv": np.zeros(0, np.float32), "owner": np.zeros(0, np.int32),
            "names": np.array([], dtype=str), "index": {}, "hide": np.zeros(0, bool)}


# S["ix"] เป็น "ภาพนิ่งของฐานข้อมูล" ทั้งก้อน — โหลดใหม่แล้วสลับทีเดียว ระหว่างนั้นคำค้นหาที่กำลังทำงานจะไม่เห็นข้อมูลครึ่ง ๆ กลาง ๆ
S = {"fa": None, "ix": empty_ix(), "src": "local", "emb_src": "-"}
hits = defaultdict(deque)
bhits = defaultdict(deque)
ahits = defaultdict(deque)
used_tokens = {}
gate = threading.BoundedSemaphore(MAX_PARALLEL)
verify_gate = threading.BoundedSemaphore(3)
GONE_LOCK = threading.Lock()
GONE_AUTO, GONE_MANUAL = set(), set()                    # AUTO = ระบบตรวจเจอว่าเปิดไม่ได้เอง (เก็บในเครื่องเท่านั้น), MANUAL = แอดมินสั่งซ่อนผ่านหน้า /admin (เก็บในตาราง hidden_photos)
HIDDEN_META = {}                                         # photo_id -> {by, at, trashed} ของรายการ MANUAL (แสดงในหน้าแอดมิน)
HIDDEN_STATE = {"ok": False, "error": ""}                # อ่านตาราง hidden_photos สำเร็จหรือยัง
TODAY_CACHE = {"t": 0.0, "n": -1}
HISTORY_HEADERS = ["เวลา", "IP", "ความเหมือนขั้นต่ำ", "ผลลัพธ์", "ใบหน้าที่พบ", "รูปที่ตรง", "ms"]
checked = {}                                             # photo_id -> เวลาที่ตรวจล่าสุด (กันตรวจซ้ำถี่ ๆ)
STARTED = time.time()


def th_time(v) -> str:
    """เวลาจากฐานข้อมูล (ISO, UTC) -> "YYYY-MM-DD HH:MM:SS" เวลาไทย — เขียนเองเพราะ datetime.fromisoformat ของ Python 3.10 อ่านเศษวินาทีบางแบบไม่ได้"""
    m = re.match(r"^(\d{4})-(\d\d)-(\d\d)[T ](\d\d):(\d\d):(\d\d)(?:\.\d+)?(Z|[+-]\d\d(?::?(\d\d))?)?$", str(v or "").strip())
    if not m:
        return str(v or "")
    y, mo, d, h, mi, se = (int(x) for x in m.groups()[:6])
    tz, off = m.group(7), timezone.utc
    if tz and tz != "Z":
        mins = int(tz[1:3]) * 60 + int(m.group(8) or 0)
        off = timezone(timedelta(minutes=mins if tz[0] == "+" else -mins))
    return datetime(y, mo, d, h, mi, se, tzinfo=off).astimezone(TZ_TH).strftime("%Y-%m-%d %H:%M:%S")


# ───────────────────────── รูปที่ถูกลบ ─────────────────────────
def gone_ids():
    return GONE_AUTO | GONE_MANUAL


def build_mask(names):
    gone = gone_ids()
    return np.fromiter((str(n) in gone for n in names), bool, count=len(names)) if gone else np.zeros(len(names), bool)


def refresh_mask():
    ix = S["ix"]
    ix["hide"] = build_mask(ix["names"])


def load_gone_file():
    try:
        with open(GONE_FILE, encoding="utf-8") as f:
            d = json.load(f)
        GONE_AUTO.update(str(x) for x in d.get("auto", []))
        GONE_MANUAL.update(str(x) for x in d.get("manual", []))
    except FileNotFoundError:
        pass
    except Exception as e:
        print(f"[gone] อ่าน {GONE_FILE} ไม่สำเร็จ: {e}", flush=True)


def save_gone_file():
    try:
        os.makedirs("data", exist_ok=True)
        tmp = GONE_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"auto": sorted(GONE_AUTO), "manual": sorted(GONE_MANUAL)}, f)
        os.replace(tmp, GONE_FILE)
    except Exception as e:
        print(f"[gone] บันทึกไม่สำเร็จ: {e}", flush=True)


DRIVE_ID = re.compile(r"[A-Za-z0-9_-]{20,}")


def parse_ids(raw: str):
    """รับได้ทั้ง JSON {"removed":[...]} / [...] / ข้อความบรรทัดละ id / ลิงก์ Drive — ดึงเฉพาะสิ่งที่หน้าตาเป็น Drive ID"""
    return set(DRIVE_ID.findall(raw))


def load_hidden():
    """อ่านรายการรูปที่แอดมินสั่งซ่อนจากตาราง hidden_photos — อ่านไม่ได้ = ใช้รายการเดิมต่อ (ห้ามเขียนทับด้วยรายการว่าง)"""
    if not supa.configured():
        return
    try:
        rows = supa.select_all("hidden_photos", {"select": "photo_id,trashed,by_admin,created_at", "order": "created_at.asc"})
    except Exception as e:
        HIDDEN_STATE.update(ok=False, error=str(e)[:200])
        print(f"[hidden] อ่านตาราง hidden_photos ไม่สำเร็จ (ใช้รายการเดิมต่อ): {e}", flush=True)
        return
    ids = {str(r["photo_id"]) for r in rows}
    meta = {str(r["photo_id"]): {"by": r.get("by_admin") or "", "at": th_time(r.get("created_at")), "trashed": bool(r.get("trashed"))} for r in rows}
    with GONE_LOCK:
        changed = ids != GONE_MANUAL
        GONE_MANUAL.clear(); GONE_MANUAL.update(ids)
        HIDDEN_META.clear(); HIDDEN_META.update(meta)
        if changed:
            refresh_mask()
    if changed:
        save_gone_file()
        print(f"[hidden] อัปเดตรายการรูปที่แอดมินซ่อน: {len(ids)} รูป", flush=True)
    HIDDEN_STATE.update(ok=True, error="")


def drive_state(pid: str):
    """True = เปิดได้ / False = เปิดไม่ได้แน่ ๆ (ถูกลบ/ไม่แชร์) / None = ไม่แน่ใจ (Google จำกัดความถี่, เน็ตมีปัญหา)"""
    req = urllib.request.Request(f"https://drive.google.com/thumbnail?id={pid}&sz=w64", headers={"User-Agent": "Mozilla/5.0 (stss-verify)"})
    try:
        with urllib.request.urlopen(req, timeout=12) as r:
            return str(r.headers.get("Content-Type", "")).startswith("image/")   # 200 แต่เป็น HTML = หน้าล็อกอิน/ไม่พบไฟล์
    except urllib.error.HTTPError as e:
        return False if e.code in (400, 401, 403, 404, 410) else None
    except Exception:
        return None


def confirm_dead(pid: str):
    """ตรวจ 2 รอบห่างกัน 1.5 วินาที ต้องได้ "เปิดไม่ได้" ทั้งคู่ถึงจะถือว่าถูกลบ (กันซ่อนรูปดีเพราะ Google สะดุดชั่วคราว)"""
    with verify_gate:
        if drive_state(pid) is not False:
            return False
        time.sleep(1.5)
        return drive_state(pid) is False


def autohide_paused() -> bool:
    """True = ช่วงนี้ระบบซ่อนรูปอัตโนมัติถี่ผิดปกติ จึงหยุดซ่อนเพิ่มชั่วคราว (แอดมินยังสั่งซ่อนเองได้ตามปกติ)"""
    now = time.time()
    with GONE_LOCK:
        while AUTO_TIMES and now - AUTO_TIMES[0] > 3600:
            AUTO_TIMES.popleft()
        return len(AUTO_TIMES) >= AUTOHIDE_MAX


def drive_reachable() -> bool:
    """ตัวควบคุม: สุ่มรูปอื่นที่ยังไม่ถูกซ่อน 3 รูปมาลองเปิด ถ้าเปิดได้อย่างน้อย 1 รูป = Google ตอบปกติ
    ถ้าเปิดไม่ได้เลยทุกรูป แปลว่าปัญหาอยู่ที่ Google/เน็ต/IP ของเซิร์ฟเวอร์ ไม่ใช่รูปนี้เสีย → ห้ามซ่อน"""
    ix = S["ix"]
    n = len(ix["names"])
    if n == 0:
        return False
    gone = gone_ids()
    picks = []
    for i in random.sample(range(n), min(n, 15)):
        p = str(ix["names"][i])
        if p not in gone:
            picks.append(p)
        if len(picks) == 3:
            break
    with verify_gate:
        return any(drive_state(p) is True for p in picks)


# ───────────────────────── เริ่มระบบ ─────────────────────────
def fetch_embeddings():
    """ดาวน์โหลดไฟล์ฐานข้อมูลใบหน้าลงไฟล์ชั่วคราว ตรวจว่าอ่านได้ แล้วค่อยสลับ — ดาวน์โหลดค้างครึ่งทางไฟล์เดิมไม่พัง
    ลำดับที่มา: Supabase Storage → EMB_URL คืนค่าชื่อที่มา หรือ None ถ้าไม่ได้ตั้งที่มาไว้เลย"""
    os.makedirs("data", exist_ok=True)
    tmp = IDX_PATH + ".tmp"
    src, errs = None, []
    if supa.configured():
        try:
            supa.storage_download(tmp); src = "supabase"
        except Exception as e:
            errs.append(f"Supabase Storage: {e}")
    if src is None and EMB_URL:
        try:
            urllib.request.urlretrieve(EMB_URL, tmp); src = "url"
        except Exception as e:
            errs.append(f"EMB_URL: {e}")
    if src is None:
        if errs:
            raise RuntimeError("; ".join(errs))
        return None
    try:
        with np.load(tmp) as z:
            if "names" not in z or not ("embeddings" in z or "emb" in z):
                raise ValueError("ไฟล์ที่ดาวน์โหลดไม่ใช่ embeddings.npz ที่ถูกต้อง")
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    os.replace(tmp, IDX_PATH)
    return src


def load_index(force_download=False):
    if force_download or not os.path.exists(IDX_PATH):
        src = fetch_embeddings()
        if src:
            S["emb_src"] = src
    if not os.path.exists(IDX_PATH):
        print("⚠️ ไม่พบ data/embeddings.npz — อัปโหลดไฟล์ฐานข้อมูลใบหน้าขึ้น Supabase Storage (python build_index.py upload) หรือรัน build_index.py ในเครื่อง", flush=True)
        return False
    if S["emb_src"] == "-":
        S["emb_src"] = "local"
    z = np.load(IDX_PATH)
    emb = z["embeddings"] if "embeddings" in z else z["emb"]
    inv = np.empty(len(emb), np.float32)
    for a in range(0, len(emb), 20000):
        n = np.linalg.norm(emb[a:a + 20000].astype(np.float32), axis=1)
        inv[a:a + 20000] = np.where(n > 0, 1.0 / np.maximum(n, 1e-9), 0.0)
    owner = z["owner"] if "owner" in z else np.arange(len(emb), dtype=np.int32)
    names = z["names"]
    if "model" in z and str(z["model"]) != MODEL:
        print(f"⚠️ embeddings สร้างจากโมเดล {z['model']} แต่ระบบใช้ {MODEL} — ผลค้นหาจะไม่แม่น", flush=True)
    ix = {"emb": emb, "inv": inv, "owner": owner.astype(np.int32), "names": names,
          "index": {str(n): i for i, n in enumerate(names)}, "hide": None}
    with GONE_LOCK:                                    # สร้างหน้ากากซ่อนรูปกับสลับฐานข้อมูลใต้ล็อกเดียวกัน กันพลาดช่วงที่มีคนเพิ่งซ่อนรูปพอดี
        ix["hide"] = build_mask(names)
        S["ix"], S["src"] = ix, "drive"               # สลับทีเดียว
    print(f"✅ พร้อมใช้งาน: {len(names)} รูป / {len(emb)} ใบหน้า / ซ่อนอยู่ {int(ix['hide'].sum())} รูป / โมเดล {MODEL} / ที่มาไฟล์: {S['emb_src']}", flush=True)
    return True


def load_all():
    try:
        fa = FaceAnalysis(name=MODEL, allowed_modules=["detection", "recognition"], providers=["CPUExecutionProvider"])
        fa.prepare(ctx_id=0, det_size=(640, 640))
        S["fa"] = fa
    except Exception:
        print("❌ โหลดโมเดลไม่สำเร็จ:\n" + traceback.format_exc(), flush=True)
        return
    load_gone_file()
    load_hidden()
    load_admins()                                      # ถ้าอ่านไม่สำเร็จ ลูป maintenance จะลองใหม่เอง (ระหว่างนั้นล็อกอินแอดมินถูกปิด ไม่ถอยไปใช้รหัสผ่านอย่างเดียว)
    for attempt in range(1, 7):                        # เดิมถ้าดาวน์โหลดฐานข้อมูลพลาดครั้งเดียว ระบบจะค้างว่า "กำลังเริ่มทำงาน" ตลอดไปโดยไม่มี log
        try:
            load_index()
            return
        except Exception as e:
            print(f"❌ โหลดฐานข้อมูลไม่สำเร็จ (ครั้งที่ {attempt}/6): {e}", flush=True)
            time.sleep(min(60, 5 * attempt))


def _ping_self():
    try:
        urllib.request.urlopen(urllib.request.Request(SELF_URL.rstrip("/") + "/healthz", headers={"User-Agent": "stss-keepalive"}), timeout=15).read()
    except Exception as e:
        print(f"[keepalive] ping ไม่สำเร็จ: {e}", flush=True)


def purge_search_logs():
    """ลบประวัติการค้นหาที่เก่ากว่า SEARCH_LOG_DAYS วัน (ในนั้นมี IP ของผู้ใช้ — ไม่เก็บไว้เกินจำเป็น)"""
    if not (supa.configured() and SEARCH_LOG_DAYS):
        return
    cutoff = (datetime.now(timezone.utc) - timedelta(days=SEARCH_LOG_DAYS)).isoformat()
    try:
        supa.delete("search_logs", {"created_at": "lt." + cutoff}, returning=False)
    except Exception as e:
        print(f"[db] ลบประวัติค้นหาเก่าไม่สำเร็จ: {e}", flush=True)


async def maintenance():
    now = time.time()
    last_ping = last_hid = last_adm = now
    last_purge = now - 86400 + 600                     # ลบประวัติเก่ารอบแรก ~10 นาทีหลังเปิดเครื่อง แล้วทุก 24 ชม.
    while True:
        await asyncio.sleep(30)
        now = time.time()
        if SELF_URL and os.getenv("KEEPALIVE", "1") != "0" and now - last_ping >= KEEPALIVE_SEC:
            last_ping = now
            await asyncio.to_thread(_ping_self)
        if supa.configured() and S["fa"] is not None and now - last_hid >= HIDDEN_REFRESH_SEC:
            last_hid = now
            await asyncio.to_thread(load_hidden)
        if S["fa"] is not None and (not ADMINS_STATE["loaded"] or ADMINS_STATE["broken"]) and now - last_adm >= 120:
            last_adm = now
            await asyncio.to_thread(load_admins)
        if now - last_purge >= 86400:
            last_purge = now
            await asyncio.to_thread(purge_search_logs)
        prune()


@asynccontextmanager
async def lifespan(_: FastAPI):
    if not os.getenv("TOKEN_SECRET"):
        print("⚠️ ไม่ได้ตั้ง TOKEN_SECRET — ทุกครั้งที่เซิร์ฟเวอร์รีสตาร์ท แอดมินที่ล็อกอินค้างอยู่จะต้องล็อกอินใหม่", flush=True)
    if not supa.configured():
        print("⚠️ ไม่ได้ตั้ง SUPABASE_URL / SUPABASE_SERVICE_KEY — ค้นหารูปได้ แต่ไม่มีประวัติการค้นหา/บันทึกแอดมิน/รายการรูปที่ซ่อนถาวร/ใบหน้าแอดมินจากฐานข้อมูล", flush=True)
    if not ADMIN_KEY:
        print("ℹ️ ไม่ได้ตั้ง ADMIN_KEY — ระบบแอดมินปิดอยู่", flush=True)
    task = asyncio.create_task(maintenance())
    if SELF_URL and os.getenv("KEEPALIVE", "1") != "0":
        print(f"[keepalive] เปิดใช้งาน ทุก {KEEPALIVE_SEC}s → {SELF_URL}", flush=True)
    asyncio.get_running_loop().run_in_executor(None, load_all)
    try:
        yield
    finally:
        task.cancel()


app = FastAPI(title="STSS STUDIO Face Search", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=ORIGINS, allow_methods=["*"], allow_headers=["*"])


# ───────────────────────── ตัวช่วย ─────────────────────────
def urls(n):
    if S["src"] == "drive":
        return {"thumb": f"https://drive.google.com/thumbnail?id={n}&sz=w480", "full": f"https://drive.google.com/thumbnail?id={n}&sz=w1600",
                "open": f"https://drive.google.com/file/d/{n}/view", "download": f"https://drive.google.com/uc?export=download&id={n}"}
    return {"thumb": f"/thumbs/{n}", "full": f"/photos/{n}", "open": f"/photos/{n}", "download": f"/photos/{n}"}


def score(ix, q, rows=None):
    emb, inv = ix["emb"], ix["inv"]
    if rows is not None:
        return (emb[rows].astype(np.float32) @ q) * inv[rows]
    out = np.empty(len(emb), np.float32)
    for a in range(0, len(out), 20000):
        out[a:a + 20000] = (emb[a:a + 20000].astype(np.float32) @ q) * inv[a:a + 20000]
    return out


def client_ip(request: Request):
    return (request.headers.get("x-forwarded-for") or (request.client.host if request.client else "?")).split(",")[0].strip()


def limit(bucket, ip, n, window, msg):
    q, now = bucket[ip], time.time()
    while q and now - q[0] > window:
        q.popleft()
    if len(q) >= n:
        raise HTTPException(429, msg)
    q.append(now)


def guard(request: Request):
    ip = client_ip(request)
    limit(hits, ip, RATE_PER_MIN, 60, "ค้นหาถี่เกินไป รอ 1 นาทีแล้วลองใหม่")
    return ip


def prune():
    now = time.time()
    # list(...) ก่อนวน: prune ทำงานในลูปหลัก ขณะที่ endpoint ทำงานในเธรดอื่น ถ้าวนตรง ๆ แล้วมีคนเพิ่ม key พอดีจะ error "dictionary changed size"
    for bucket, win in ((hits, 60), (bhits, 3600), (ahits, 3600)):
        for k in [k for k, q in list(bucket.items()) if not q or now - q[-1] > win]:
            bucket.pop(k, None)
    for k in [k for k, exp in list(used_tokens.items()) if exp < now]:
        used_tokens.pop(k, None)
    for k in [k for k, t in list(checked.items()) if now - t > 900]:
        checked.pop(k, None)


class BatchWriter:
    """คิวเขียนตารางใน Supabase เบื้องหลัง — รวมหลายแถวส่งทีเดียว (≤ batch แถว / flush วินาที) ไม่ให้หน้าเว็บช้า ล้มแล้วไม่ทำให้คำขอของผู้ใช้พัง"""

    def __init__(self, table, maxsize=2000, batch=50, flush=1.5):
        self.table, self.batch, self.flush = table, batch, flush
        self.q = queue.Queue(maxsize=maxsize)
        self.state = {"sent": 0, "failed": 0, "last_error": "", "worker": False}
        self._lock = threading.Lock()

    def put(self, row: dict):
        if not supa.configured():
            return
        try:
            self.q.put_nowait(row)
        except queue.Full:
            self.state["failed"] += 1
            return
        with self._lock:
            if not self.state["worker"]:
                self.state["worker"] = True
                threading.Thread(target=self._run, daemon=True).start()

    def _send(self, rows):
        try:
            supa.insert(self.table, rows)
            self.state["sent"] += len(rows)
            self.state["last_error"] = ""
        except supa.SupaError as e:
            if 400 <= e.status < 500 and len(rows) > 1:      # แถวใดแถวหนึ่งไม่ผ่านเงื่อนไขตาราง — ส่งทีละแถวเพื่อไม่ให้แถวดีพลอยหายไปด้วย
                for r in rows:
                    self._send([r])
                return
            self.state["failed"] += len(rows)
            self.state["last_error"] = str(e)[:200]
            print(f"[db] เขียนตาราง {self.table} ไม่สำเร็จ ({len(rows)} แถว): {e}", flush=True)

    def _run(self):
        while True:
            rows = [self.q.get()]
            end = time.time() + self.flush
            while len(rows) < self.batch:
                left = end - time.time()
                if left <= 0:
                    break
                try:
                    rows.append(self.q.get(timeout=left))
                except queue.Empty:
                    break
            try:
                self._send(rows)
            except Exception as e:                           # เธรดนี้ห้ามตายเงียบ ๆ
                self.state["failed"] += len(rows)
                self.state["last_error"] = str(e)[:200]


SEARCHLOG = BatchWriter("search_logs")
AUDIT = BatchWriter("admin_logs", maxsize=1000, batch=20, flush=1.0)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def log(ip, thr, outcome, t0, bg: BackgroundTasks = None, faces=0, matches=0):
    ms = int((time.time() - t0) * 1000)
    print(f"[search] ip={ip} thr={thr} outcome={outcome} faces={faces} matches={matches} ms={ms}", flush=True)
    SEARCHLOG.put({"created_at": utc_now(), "ip": str(ip)[:64], "threshold": round(thr, 3) if math.isfinite(thr) else None,
                   "outcome": outcome, "faces": faces, "matches": matches, "ms": ms})


def read_image(file: UploadFile):
    raw = file.file.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "ไฟล์ใหญ่เกิน 10MB")
    try:
        im = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
    except Exception:
        raise HTTPException(400, "อ่านไฟล์รูปไม่ได้ ลองใช้ JPG, PNG หรือ WEBP")
    im.thumbnail((1280, 1280))
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)


def detect(bgr):
    if not gate.acquire(timeout=45):
        raise HTTPException(503, "ระบบกำลังมีผู้ใช้งานจำนวนมาก ลองใหม่อีกครั้งในอีกสักครู่")
    try:
        return S["fa"].get(bgr)
    finally:
        gate.release()


def need_ready():
    if S["fa"] is None:
        raise HTTPException(503, "ระบบกำลังเริ่มทำงาน ลองใหม่อีกครั้งในอีกสักครู่")


# ───────────────────────── API ─────────────────────────
@app.api_route("/healthz", methods=["GET", "HEAD"])      # HEAD ด้วย: บอทเช็กเว็บฟรี (เช่น UptimeRobot) ส่ง HEAD ถ้าไม่รองรับจะได้ 405
def healthz():
    return {"ok": True}


@app.get("/api/info")
def info():
    ix = S["ix"]
    return {"ready": S["fa"] is not None and len(ix["names"]) > 0, "photos": int(len(ix["names"]) - ix["hide"].sum()), "model": MODEL}


@app.post("/api/search")
def search(request: Request, background_tasks: BackgroundTasks, file: UploadFile = File(...), min_similarity: float = Form(0.45)):
    ip = guard(request)
    t0 = time.time()
    need_ready()
    try:
        bgr = read_image(file)
    except HTTPException as e:
        log(ip, min_similarity, "too_large" if e.status_code == 413 else "bad_image", t0, background_tasks)
        raise
    ix = S["ix"]                                       # จับภาพนิ่งไว้ใช้ตลอดคำขอนี้
    if len(ix["names"]) == 0:
        log(ip, min_similarity, "empty_db", t0, background_tasks)
        return {"success": False, "message": "ยังไม่มีรูปในคลัง กรุณาติดต่อผู้ดูแลระบบ"}
    faces = detect(bgr)
    if not faces:
        log(ip, min_similarity, "no_face", t0, background_tasks)
        return {"success": False, "message": "ไม่พบใบหน้าในรูป ลองใช้รูปที่เห็นหน้าตรง สว่าง และชัดเจน"}

    me = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    sims = score(ix, me.normed_embedding.astype(np.float32))
    best = np.full(len(ix["names"]), -1.0, np.float32)
    np.maximum.at(best, ix["owner"], sims)
    best[ix["hide"]] = -1.0                             # รูปที่ถูกลบ/เปิดไม่ได้ ไม่ถูกส่งกลับเป็น "เพลท" เปล่า ๆ อีก
    idx = np.where(best >= min(max(min_similarity, 0.2), 0.8))[0]
    idx = idx[np.argsort(-best[idx])]
    results = [{"id": str(ix["names"][i]), **urls(str(ix["names"][i])), "similarity": round(min(float(best[i]), 1.0) * 100, 1)} for i in idx[:300]]
    log(ip, min_similarity, "ok", t0, background_tasks, faces=len(faces), matches=len(idx))
    return {"success": True, "faces_in_upload": len(faces), "total": int(len(idx)), "shown": len(results), "results": results}


class BrokenReq(BaseModel):
    id: str = Field(min_length=10, max_length=80)


@app.post("/api/broken")
def broken(request: Request, body: BrokenReq, background_tasks: BackgroundTasks):
    """หน้าเว็บแจ้งว่ารูปนี้โหลดไม่ขึ้น — เซิร์ฟเวอร์ไม่เชื่อผู้ใช้ แต่ไปตรวจกับ Drive เองก่อน ถ้าเปิดไม่ได้จริงถึงจะซ่อน"""
    ip = client_ip(request)
    limit(bhits, ip, 60, 600, "แจ้งถี่เกินไป")
    pid = body.id
    if pid not in S["ix"]["index"]:                     # รับเฉพาะ id ที่มีในฐานข้อมูล (กันถูกใช้ยิงลิงก์มั่ว)
        return {"dead": False}
    if pid in gone_ids():
        return {"dead": True}
    if not AUTOHIDE or time.time() - checked.get(pid, 0) < 60:
        return {"dead": False}
    if autohide_paused():
        return {"dead": False}
    checked[pid] = time.time()
    if not confirm_dead(pid):
        return {"dead": False}
    if not drive_reachable():                           # รูปอื่นก็เปิดไม่ได้ด้วย = ปัญหาไม่ได้อยู่ที่รูปนี้ ไม่ซ่อน
        print(f"[broken] ไม่ซ่อน {pid}: รูปอื่นที่สุ่มตรวจก็เปิดจาก Drive ไม่ได้ (น่าจะเป็นที่ Google/เน็ต ไม่ใช่รูปเสีย)", flush=True)
        return {"dead": False}
    with GONE_LOCK:
        GONE_AUTO.add(pid)
        AUTO_TIMES.append(time.time())
        refresh_mask()
    save_gone_file()
    print(f"[broken] ซ่อนรูปที่เปิดจาก Drive ไม่ได้: {pid}", flush=True)
    audit("ระบบ", ip, "ซ่อนรูปอัตโนมัติ", f"รหัส {pid} · {drive_link(pid)} (เปิดจาก Drive ไม่ได้ ตรวจ 2 รอบ)")
    return {"dead": True}


# ───────────────────────── แอดมิน ─────────────────────────
# ล็อกอิน 2 ขั้น
#   (1) POST /api/admin/login  {password}  → ผ่านแล้วได้ "pre-token" อายุ 5 นาที
#   (2) POST /api/admin/face   รูปจากกล้อง + หัว X-Pre-Token → ใบหน้าตรงกับใครใน admins.json ก็ได้ "session-token" ที่ฝังชื่อคนนั้นไว้
# ถ้ายังไม่มีใครลงทะเบียนใบหน้า (ตาราง admin_faces ว่าง) = เข้าด้วยรหัสผ่านอย่างเดียว (ชื่อในบันทึก = env ADMIN_NAME, ค่าเริ่มต้น adminxkhetnxkon_)
# ทุก endpoint ที่เหลือใช้หัว X-Admin-Token (session-token) และบันทึกลงตาราง admin_logs ว่า "ใคร ทำอะไร เมื่อไหร่ จาก IP ไหน"
ADMINS_STATE = {"list": [], "broken": False, "loaded": False, "source": "-", "error": ""}   # loaded = อ่านแหล่งใบหน้าแอดมินสำเร็จแล้วอย่างน้อย 1 ครั้ง (ก่อนนั้นปิดล็อกอิน ไม่ปล่อยให้เข้าด้วยรหัสผ่านอย่างเดียวช่วงเริ่มระบบ)
SESSION_TTL = ADMIN_SESSION_HOURS * 3600
NO_FACE_NAME = (os.getenv("ADMIN_NAME", "adminxkhetnxkon_").strip() or "admin")[:60]   # ชื่อที่แสดง/บันทึกลงฐานข้อมูล ตอนเข้าด้วยรหัสผ่านอย่างเดียว (ยังไม่ได้ลงทะเบียนใบหน้า)


def sign_tok(d: dict) -> str:
    body = base64.urlsafe_b64encode(json.dumps(d, ensure_ascii=False).encode()).decode()
    return body + "." + hmac.new(TOKEN_SECRET, body.encode(), hashlib.sha256).hexdigest()


def unsign_tok(tok: str, kind: str):
    try:
        body, sig = (tok or "").split(".", 1)
        if not hmac.compare_digest(sig, hmac.new(TOKEN_SECRET, body.encode(), hashlib.sha256).hexdigest()):
            return None
        d = json.loads(base64.urlsafe_b64decode(body.encode()))
        return d if d.get("k") == kind and d["e"] > time.time() else None
    except Exception:
        return None


def make_session(name: str, aid: str, role: str, mode: str) -> str:
    return sign_tok({"k": "ses", "name": name, "aid": aid, "role": role, "m": mode, "e": int(time.time()) + SESSION_TTL, "n": secrets.token_hex(6)})


def _parse_admins(data, src):
    out = []
    for e in data.get("admins", []):
        emb = np.asarray(e.get("embeddings") or [], np.float32)
        if emb.ndim != 2 or emb.shape[1] != 512 or len(emb) == 0:
            print(f"⚠️ แอดมิน {e.get('name', '?')}: รูปแบบรหัสใบหน้าไม่ถูกต้อง (ต้องเป็นรายการของเวกเตอร์ 512 ค่า) — ข้าม", flush=True); continue
        n = np.linalg.norm(emb, axis=1, keepdims=True)
        if (n == 0).any():
            print(f"⚠️ แอดมิน {e.get('name', '?')}: มีรหัสใบหน้าเป็นศูนย์ทั้งชุด (ยังเป็นค่าตัวอย่าง?) — ข้าม", flush=True); continue
        out.append({"id": str(e.get("id") or e.get("name")), "name": str(e["name"]), "role": str(e.get("role", "")), "emb": emb / n})
    if data.get("admins") and not out:
        raise ValueError("มีรายชื่อแอดมินแต่ไม่มีใครใช้งานได้")
    return out


def load_admins() -> bool:
    """อ่านใบหน้าแอดมิน: ตาราง admin_faces ใน Supabase ก่อน → ถ้าตารางว่างค่อยใช้ env ADMIN_FACES / ไฟล์ admins.json (ทางสำรอง)
    คืน True = อ่านแหล่งข้อมูลได้ (จะมีแอดมินกี่คนก็ตาม) · False = อ่านแหล่งไม่ได้/ข้อมูลพัง"""
    data, src = None, ""
    if supa.configured():
        try:
            rows = supa.select_all("admin_faces", {"select": "id,name,role,note,added,embeddings", "order": "created_at.asc"})
        except Exception as e:
            # อ่านฐานข้อมูลไม่ได้ = ปิดประตู (ห้ามถอยไปใช้รหัสผ่านอย่างเดียวเงียบ ๆ) — ถ้าเคยโหลดสำเร็จแล้วจะใช้ชุดเดิมต่อ
            ADMINS_STATE["error"] = str(e)[:200]
            print(f"❌ อ่านใบหน้าแอดมินจาก Supabase ไม่ได้: {e}" + (" — ใช้ชุดที่โหลดไว้แล้วต่อ" if ADMINS_STATE["loaded"] else " — ล็อกอินแอดมินปิดจนกว่าจะอ่านได้"), flush=True)
            return False
        if rows:
            data, src = {"admins": rows}, "Supabase (admin_faces)"
    if data is None:
        raw, src = os.getenv("ADMIN_FACES", "").strip(), "env ADMIN_FACES"
        if not raw and os.path.exists(ADMINS_FILE):
            src = ADMINS_FILE
            try:
                with open(ADMINS_FILE, encoding="utf-8") as f:
                    raw = f.read()
            except Exception as e:
                print(f"❌ อ่าน {ADMINS_FILE} ไม่ได้: {e}", flush=True)
                ADMINS_STATE.update(list=[], broken=True, loaded=True, source=src, error=str(e)[:200])
                return False
        if not raw.strip():
            ADMINS_STATE.update(list=[], broken=False, loaded=True, source="-", error="")
            print("ℹ️ ยังไม่มีใบหน้าแอดมินที่ลงทะเบียน — หน้าแอดมินเข้าด้วยรหัสผ่านอย่างเดียว", flush=True)
            return True
        try:
            data = json.loads(raw)
        except Exception as e:
            print(f"❌ ใบหน้าแอดมินใช้ไม่ได้ ({src}): {e} — ล็อกอินแอดมินจะถูกปิดจนกว่าจะแก้", flush=True)
            ADMINS_STATE.update(list=[], broken=True, loaded=True, source=src, error=str(e)[:200])
            return False
    try:
        out = _parse_admins(data, src)
    except Exception as e:
        # ข้อมูลพัง = ปิดประตู (ห้ามถอยไปใช้รหัสผ่านอย่างเดียวเงียบ ๆ)
        print(f"❌ ใบหน้าแอดมินใช้ไม่ได้ ({src}): {e} — ล็อกอินแอดมินจะถูกปิดจนกว่าจะแก้", flush=True)
        ADMINS_STATE.update(list=[], broken=True, loaded=True, source=src, error=str(e)[:200])
        return False
    ADMINS_STATE.update(list=out, broken=False, loaded=True, source=src, error="")
    print(f"✅ ใบหน้าแอดมิน: {len(out)} คน ({src}): {', '.join(a['name'] for a in out) or '-'}", flush=True)
    return True


def face_required() -> bool:
    mode = ADMIN_REQUIRE_FACE
    return mode == "1" or (mode != "0" and (bool(ADMINS_STATE["list"]) or ADMINS_STATE["broken"] or not ADMINS_STATE["loaded"]))


def match_admin(q):
    best, who = -1.0, None
    for a in ADMINS_STATE["list"]:
        s = float((a["emb"] @ q).max())
        if s > best:
            best, who = s, a
    return who, best


def too_many_fails(ip: str) -> bool:
    q, now = ahits[ip], time.time()
    while q and now - q[0] > 600:
        q.popleft()
    return len(q) >= 10


def admin_auth(request: Request, token: str):
    """ตรวจ session-token — คืนข้อมูลคนที่ล็อกอิน {name, role, ip, mode}"""
    d = unsign_tok(token, "ses")
    if not d or d["n"] in used_tokens or (face_required() and d.get("m") != "face"):
        raise HTTPException(401, "เซสชันหมดอายุหรือยังไม่ได้เข้าสู่ระบบ")
    return {"name": d["name"], "aid": d.get("aid", ""), "role": d.get("role", ""), "mode": d.get("m", ""), "ip": client_ip(request), "n": d["n"], "e": d["e"]}


# ── บันทึกการใช้งานแอดมิน (audit log) ──
AUDIT_BUF = deque(maxlen=300)


def audit(who: str, ip: str, action: str, detail: str = "", ok: bool = True):
    """เขียนทุกการกระทำของแอดมิน: เก็บในหน่วยความจำ + ไฟล์ data/admin_log.jsonl + ตาราง admin_logs ใน Supabase เบื้องหลัง (ไม่ทำให้หน้าเว็บช้า)"""
    row = {"time": datetime.now(TZ_TH).strftime("%Y-%m-%d %H:%M:%S"), "admin": who or "-", "ip": str(ip)[:64], "action": action,
           "detail": str(detail)[:400], "result": "สำเร็จ" if ok else "ล้มเหลว"}
    AUDIT_BUF.appendleft(row)
    print(f"[audit] {row['admin']} | {action} | {row['detail']} | {row['result']} | {ip}", flush=True)
    try:
        os.makedirs("data", exist_ok=True)
        with open("data/admin_log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    except Exception:
        pass
    AUDIT.put({"created_at": utc_now(), **{k: row[k] for k in ("admin", "ip", "action", "detail", "result")}})


# ── ล็อกอิน ──
class LoginReq(BaseModel):
    password: str = Field(min_length=1, max_length=200)


@app.post("/api/admin/login")
def admin_login(request: Request, body: LoginReq):
    ip = client_ip(request)
    if too_many_fails(ip):
        audit("-", ip, "ล็อกอิน", "ถูกบล็อกชั่วคราว (ใส่ผิดเกิน 10 ครั้งใน 10 นาที)", False)
        raise HTTPException(429, "ใส่ผิดบ่อยเกินไป รอ 10 นาทีแล้วลองใหม่")
    if not ADMIN_KEY:
        raise HTTPException(503, "ยังไม่ได้ตั้งค่า ADMIN_KEY บนเซิร์ฟเวอร์")
    if not hmac.compare_digest(body.password.encode(), ADMIN_KEY.encode()):
        ahits[ip].append(time.time())
        audit("-", ip, "ล็อกอินด้วยรหัสผ่าน", "รหัสผ่านไม่ถูกต้อง", False)
        raise HTTPException(403, "รหัสผ่านไม่ถูกต้อง")
    if face_required():
        if not ADMINS_STATE["loaded"]:
            raise HTTPException(503, "ระบบกำลังเริ่มทำงาน ยังโหลดใบหน้าแอดมินไม่เสร็จ — รอสักครู่แล้วลองใหม่" + (f" (ล่าสุด: {ADMINS_STATE['error']})" if ADMINS_STATE["error"] else ""))
        if not ADMINS_STATE["list"]:
            audit("-", ip, "ล็อกอินด้วยรหัสผ่าน", "เปิดการสแกนใบหน้าแต่ไม่มีใบหน้าแอดมินที่ใช้งานได้ (ตรวจตาราง admin_faces)", False)
            raise HTTPException(503, "เปิดการสแกนใบหน้าไว้ แต่ยังไม่มีใบหน้าแอดมินที่ลงทะเบียน/ข้อมูลใบหน้าใช้ไม่ได้ — ดู README หัวข้อ “ใบหน้าแอดมิน”")
        audit("-", ip, "ล็อกอินด้วยรหัสผ่าน", "ผ่าน — รอสแกนใบหน้า", True)
        return {"step": "face", "pre": sign_tok({"k": "pre", "e": int(time.time()) + 300, "n": secrets.token_hex(6)}), "expires_in": 300}
    audit(NO_FACE_NAME, ip, "เข้าสู่ระบบ", "ด้วยรหัสผ่านอย่างเดียว (ยังไม่ได้เปิดการสแกนใบหน้า)", True)
    return {"step": "done", "token": make_session(NO_FACE_NAME, "", "", "pw"), "name": NO_FACE_NAME, "role": "", "mode": "pw", "expires_in": SESSION_TTL}


@app.post("/api/admin/face")
def admin_face(request: Request, file: UploadFile = File(...), x_pre_token: str = Header("")):
    ip = client_ip(request)
    if too_many_fails(ip):
        raise HTTPException(429, "สแกนไม่ผ่านบ่อยเกินไป รอ 10 นาทีแล้วลองใหม่")
    pre = unsign_tok(x_pre_token, "pre")
    if not pre or pre["n"] in used_tokens:
        raise HTTPException(401, "หมดเวลายืนยันรหัสผ่าน กรุณากรอกรหัสผ่านใหม่")
    need_ready()
    if not ADMINS_STATE["list"]:
        raise HTTPException(503, "ไม่มีใบหน้าแอดมินที่ลงทะเบียน")
    faces = detect(read_image(file))
    if not faces:
        return {"success": False, "message": "ไม่พบใบหน้าในภาพ ลองอยู่ในที่สว่างและมองกล้องตรง ๆ"}
    me = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    who, sim = match_admin(me.normed_embedding.astype(np.float32))
    if not who or sim < ADMIN_FACE_MIN_SIM:
        ahits[ip].append(time.time())
        audit("-", ip, "สแกนใบหน้า", f"ไม่ผ่าน — ใกล้เคียงที่สุด {max(sim, 0) * 100:.0f}% (ต้อง ≥ {ADMIN_FACE_MIN_SIM * 100:.0f}%)", False)
        return {"success": False, "message": "ใบหน้าไม่ตรงกับแอดมินที่ลงทะเบียนไว้"}
    used_tokens[pre["n"]] = pre["e"]
    audit(who["name"], ip, "เข้าสู่ระบบ", f"รหัสผ่าน + สแกนใบหน้าผ่าน ({sim * 100:.0f}%)", True)
    return {"success": True, "token": make_session(who["name"], who["id"], who["role"], "face"), "name": who["name"], "role": who["role"], "mode": "face", "expires_in": SESSION_TTL}


class AuditReq(BaseModel):
    action: Literal["logout", "export_csv", "export_removed", "export_stats"]


AUDIT_LABEL = {"logout": "ออกจากระบบ", "export_csv": "ดาวน์โหลดประวัติการค้นหา (CSV)", "export_removed": "ดาวน์โหลด removed.txt", "export_stats": "ดาวน์โหลดสถิติการใช้งาน (CSV)"}


@app.post("/api/admin/audit")
def admin_audit(request: Request, body: AuditReq, x_admin_token: str = Header("")):
    """บันทึกการกระทำที่เกิดในเบราว์เซอร์อย่างเดียว (ออกจากระบบ/ดาวน์โหลดไฟล์) — จำกัดเฉพาะรายการที่กำหนด กันเขียนข้อความปลอม"""
    a = admin_auth(request, x_admin_token)
    if body.action == "logout":
        used_tokens[a["n"]] = a["e"]                     # เพิกถอนเซสชันนี้ทันที
    audit(a["name"], a["ip"], AUDIT_LABEL[body.action])
    return {"ok": True}


def drive_trash(pid: str):
    """ย้ายไฟล์ใน Google Drive เข้าถังขยะ (กู้คืนได้ 30 วัน) ผ่าน Apps Script ตัวเล็ก (apps_script_drive.gs) — Supabase ลบไฟล์ใน Drive ให้ไม่ได้"""
    if not (DRIVE_SCRIPT_URL and DRIVE_SCRIPT_KEY):
        raise HTTPException(503, "ยังไม่ได้ตั้งค่า DRIVE_SCRIPT_URL / DRIVE_SCRIPT_KEY (ลบไฟล์ใน Drive ไม่ได้ ซ่อนจากการค้นหาได้อย่างเดียว)")
    url = DRIVE_SCRIPT_URL + ("&" if "?" in DRIVE_SCRIPT_URL else "?") + urllib.parse.urlencode({"action": "trash", "id": pid, "key": DRIVE_SCRIPT_KEY})
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "stss-drive"}), timeout=30) as r:
            d = json.loads(r.read(200_000).decode("utf-8", "replace"))
    except Exception as e:
        raise HTTPException(502, f"คุยกับ Apps Script ไม่สำเร็จ: {e}")
    if not isinstance(d, dict) or d.get("ok") is not True:
        raise HTTPException(502, f"Apps Script ตอบกลับว่า: {d.get('error', 'ผิดพลาด') if isinstance(d, dict) else 'รูปแบบไม่ถูกต้อง'}")


def photo_row(pid: str, **extra):
    u = urls(pid)
    return {"id": pid, "thumb": u["thumb"], "open": f"https://drive.google.com/file/d/{pid}/view", "in_index": pid in S["ix"]["index"], **extra}


def drive_link(pid: str) -> str:
    return f"https://drive.google.com/file/d/{pid}/view"


def searches_today() -> int:
    """จำนวนการค้นหาของวันนี้ (เวลาไทย) นับจากตาราง search_logs — แคช 30 วินาที"""
    c = TODAY_CACHE
    if time.time() - c["t"] < 30:
        return c["n"]
    n = -1
    if supa.configured():
        try:
            start = datetime.now(TZ_TH).replace(hour=0, minute=0, second=0, microsecond=0).astimezone(timezone.utc).isoformat()
            n = supa.count("search_logs", {"created_at": "gte." + start})
        except Exception as e:
            print(f"[db] นับการค้นหาวันนี้ไม่สำเร็จ: {e}", flush=True)
    c.update(t=time.time(), n=n)
    return n


# ── รูปโปรไฟล์แอดมิน (ตาราง admin_profiles) ──
# เป็นข้อมูลส่วนบุคคล: เก็บในฐานข้อมูลส่วนตัว เห็นได้เฉพาะแอดมินที่ล็อกอิน ไม่เอาไปใช้เทียบใบหน้า และแก้ได้เฉพาะรูปของตัวเอง (กุญแจมาจาก session ไม่ใช่จากที่หน้าเว็บส่งมา)
AVATAR_MAX_CHARS = 2_000_000           # ขนาดข้อความ data-URL สูงสุดที่รับ (หน้าเว็บครอป+ย่อมาก่อน ปกติไม่เกิน ~150 KB)
AVATAR_MAX_PIXELS = 40_000_000         # กันไฟล์ภาพบวม (decompression bomb)
AVATAR_SIZE = 256
AV_CACHE: dict = {}                    # key -> (เวลาที่อ่าน, data-URL) — กันยิงฐานข้อมูลทุกครั้งที่รีเฟรชตัวเลข


def _avatar_key(a: dict) -> str:
    return a["aid"] or "_pw"           # เข้าด้วยใบหน้า = ต่อคน · เข้าด้วยรหัสผ่านอย่างเดียว = ใช้ร่วมกันรูปเดียว


def avatar_get(a: dict) -> str:
    if not supa.configured():
        return ""
    key, c = _avatar_key(a), AV_CACHE.get(_avatar_key(a))
    if c and time.time() - c[0] < 300:
        return c[1]
    try:
        rows = supa.select("admin_profiles", {"select": "avatar", "id": f"eq.{key}", "limit": 1})
        v = (rows[0].get("avatar") or "") if rows else ""
    except Exception as e:                                # ตารางยังไม่มี/ฐานข้อมูลสะดุด: ห้ามทำให้หน้าแดชบอร์ดพัง — ใช้ค่าเดิมแล้วลองใหม่ใน 1 นาที
        print(f"[db] อ่านรูปโปรไฟล์ไม่สำเร็จ: {str(e)[:160]}", flush=True)
        v = c[1] if c else ""
        AV_CACHE[key] = (time.time() - 240, v)
        return v
    AV_CACHE[key] = (time.time(), v)
    return v


def _avatar_process(data_url: str) -> str:
    """รับ data-URL ของรูป → เปิดด้วย PIL (ไม่เชื่อไฟล์ที่ส่งมา) → หมุนตาม EXIF → ครอปจัตุรัสกลางภาพ → ย่อ 256×256 → JPEG (ตัด metadata ทิ้ง)"""
    m = re.match(r"^data:image/(?:jpeg|jpg|png|webp|gif);base64,([A-Za-z0-9+/=\s]+)$", data_url or "")
    if not m:
        raise HTTPException(400, "ไฟล์รูปไม่ถูกต้อง — ใช้ได้เฉพาะ JPEG / PNG / WebP")
    try:
        raw = base64.b64decode(m.group(1))
        im = Image.open(io.BytesIO(raw))
        if im.width * im.height > AVATAR_MAX_PIXELS:
            raise HTTPException(413, "รูปมีขนาดพิกเซลใหญ่เกินไป")
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            im = im.convert("RGBA")
            bg = Image.new("RGB", im.size, (255, 255, 255))
            bg.paste(im, mask=im.split()[3])
            im = bg
        else:
            im = im.convert("RGB")
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(400, "เปิดไฟล์รูปนี้ไม่ได้ — ลองรูป JPEG หรือ PNG อื่น")
    w, h = im.size
    side = min(w, h)
    left, top = (w - side) // 2, (h - side) // 2
    im = im.crop((left, top, left + side, top + side)).resize((AVATAR_SIZE, AVATAR_SIZE), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=85, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def _avatar_fail(a: dict, what: str, e: "supa.SupaError"):
    audit(a["name"], a["ip"], what, f"ไม่สำเร็จ: {e.message[:160]}", False)
    hint = " — ยังไม่ได้สร้างตาราง admin_profiles? รันไฟล์ supabase_schema.sql ใน Supabase SQL Editor อีกครั้ง" if e.status in (403, 404) else ""
    return HTTPException(502, f"{what}ไม่สำเร็จ: {e.message[:160]}{hint}")


class AvatarReq(BaseModel):
    image: str = Field(min_length=30, max_length=AVATAR_MAX_CHARS)


@app.post("/api/admin/profile/avatar")
def admin_avatar_set(request: Request, body: AvatarReq, x_admin_token: str = Header("")):
    a = admin_auth(request, x_admin_token)
    _need_db()
    try:
        img = _avatar_process(body.image)
    except HTTPException as e:
        audit(a["name"], a["ip"], "เปลี่ยนรูปโปรไฟล์", e.detail, False)
        raise
    key = _avatar_key(a)
    try:
        supa.insert("admin_profiles", {"id": key, "name": a["name"][:80], "avatar": img, "updated_at": utc_now()}, upsert_on="id")
    except supa.SupaError as e:
        raise _avatar_fail(a, "บันทึกรูปโปรไฟล์", e)
    AV_CACHE[key] = (time.time(), img)
    audit(a["name"], a["ip"], "เปลี่ยนรูปโปรไฟล์", f"ขนาดไฟล์ {len(img) // 1024} KB")
    return {"ok": True, "avatar": img}


@app.post("/api/admin/profile/avatar/delete")
def admin_avatar_delete(request: Request, x_admin_token: str = Header("")):
    a = admin_auth(request, x_admin_token)
    _need_db()
    key = _avatar_key(a)
    try:
        supa.delete("admin_profiles", {"id": f"eq.{key}"})
    except supa.SupaError as e:
        raise _avatar_fail(a, "ลบรูปโปรไฟล์", e)
    AV_CACHE[key] = (time.time(), "")
    audit(a["name"], a["ip"], "ลบรูปโปรไฟล์", "")
    return {"ok": True}


@app.get("/api/admin/stats")
def admin_stats(request: Request, x_admin_token: str = Header("")):
    a = admin_auth(request, x_admin_token)               # เรียกถี่ (รีเฟรชตัวเลข) จึงไม่บันทึก audit
    ix = S["ix"]
    return {"me": {"name": a["name"], "role": a["role"], "mode": a["mode"], "expires_at": a["e"], "ttl": SESSION_TTL, "avatar": avatar_get(a)},
            "ready": S["fa"] is not None and len(ix["names"]) > 0, "model": MODEL, "uptime_sec": int(time.time() - STARTED),
            "photos": int(len(ix["names"])), "faces": int(len(ix["emb"])), "searchable": int(np.unique(ix["owner"]).size),
            "searches_today": searches_today(),
            "hidden": {"auto": len(GONE_AUTO), "manual": len(GONE_MANUAL), "masked_in_index": int(ix["hide"].sum())},
            "face_login": {"required": face_required(), "admins": len(ADMINS_STATE["list"]), "broken": ADMINS_STATE["broken"], "source": ADMINS_STATE["source"]},
            "audit": {"sent": AUDIT.state["sent"], "failed": AUDIT.state["failed"], "queued": AUDIT.q.qsize(), "last_error": AUDIT.state["last_error"]},
            "searchlog": {"sent": SEARCHLOG.state["sent"], "failed": SEARCHLOG.state["failed"], "queued": SEARCHLOG.q.qsize(), "last_error": SEARCHLOG.state["last_error"]},
            "db": {"configured": supa.configured(), "hidden_loaded": HIDDEN_STATE["ok"], "hidden_error": HIDDEN_STATE["error"], "emb_source": S["emb_src"]},
            "config": {"token_secret": bool(os.getenv("TOKEN_SECRET")), "supabase": supa.configured(), "drive_trash": bool(DRIVE_SCRIPT_URL and DRIVE_SCRIPT_KEY),
                       "keepalive": bool(SELF_URL) and os.getenv("KEEPALIVE", "1") != "0", "autohide": AUTOHIDE, "autohide_paused": autohide_paused(),
                       "search_log_days": SEARCH_LOG_DAYS}}


@app.get("/api/admin/hidden")
def admin_hidden(request: Request, x_admin_token: str = Header("")):
    a = admin_auth(request, x_admin_token)
    rows = [photo_row(pid, source=src, **(HIDDEN_META.get(pid, {}) if src == "manual" else {}))
            for src, s in (("manual", GONE_MANUAL), ("auto", GONE_AUTO)) for pid in sorted(s)]
    audit(a["name"], a["ip"], "ดูรายการรูปที่ถูกซ่อน", f"{len(rows)} รายการ")
    return {"rows": rows[:1000], "total": len(rows), "auto": len(GONE_AUTO), "autohide_paused": autohide_paused()}


class HideReq(BaseModel):
    ids: list[str] = Field(min_length=1, max_length=500)
    trash: bool = False                                  # True = ย้ายไฟล์ใน Drive เข้าถังขยะด้วย (ผ่าน Apps Script) ไม่ใช่แค่ซ่อนจากการค้นหา


@app.post("/api/admin/hide")
def admin_hide(request: Request, body: HideReq, x_admin_token: str = Header("")):
    """รับ id หรือลิงก์ Drive หลายอันได้ (วางทั้งก้อน) — ซ่อนเฉพาะที่มีในฐานข้อมูล แล้วบันทึกลงตาราง hidden_photos"""
    a = admin_auth(request, x_admin_token)
    want = parse_ids(" ".join(body.ids))
    known = sorted(p for p in want if p in S["ix"]["index"])
    what = "ลบจาก Drive + ซ่อน" if body.trash else "ซ่อนจากการค้นหา"
    if body.trash and len(known) > 20:
        audit(a["name"], a["ip"], what, f"ปฏิเสธ: เลือก {len(known)} รูป เกินครั้งละ 20", False)
        raise HTTPException(400, "ลบจาก Drive ได้ครั้งละไม่เกิน 20 รูป")
    trashed, failed = [], []
    if body.trash:
        for pid in known:
            try:
                drive_trash(pid); trashed.append(pid)
            except HTTPException as e:
                failed.append({"id": pid, "error": str(e.detail)})
    saved, save_err = True, ""                           # saved = บันทึกลงตาราง hidden_photos จริง (ไม่งั้นรูปจะกลับมาโผล่หลังเซิร์ฟเวอร์รีสตาร์ท)
    if known:
        if not supa.configured():
            saved, save_err = False, "ยังไม่ได้ตั้งค่า SUPABASE_URL / SUPABASE_SERVICE_KEY"
        else:
            try:
                supa.insert("hidden_photos", [{"photo_id": p, "trashed": p in trashed, "by_admin": a["name"]} for p in known], upsert_on="photo_id")
            except Exception as e:
                saved, save_err = False, str(e)[:200]
    with GONE_LOCK:                                      # ซ่อนเสมอ แม้ลบไฟล์/บันทึกฐานข้อมูลไม่สำเร็จ — ผู้ดูแลสั่งให้รูปหายแล้ว ไม่ควรโผล่ในผลค้นหาต่อ
        GONE_MANUAL.update(known)
        for p in known:
            HIDDEN_META[p] = {"by": a["name"], "at": datetime.now(TZ_TH).strftime("%Y-%m-%d %H:%M:%S"), "trashed": p in trashed}
        refresh_mask()
    save_gone_file()
    audit(a["name"], a["ip"], what, f"{len(known)} รูป รหัส: {', '.join(known[:4])}{' …' if len(known) > 4 else ''}"
          + (f" | ลบไฟล์ไม่สำเร็จ {len(failed)}" if failed else "") + (f" | ไม่พบในระบบ {len(want) - len(known)}" if len(want) != len(known) else "")
          + (f" | บันทึกลงฐานข้อมูลไม่สำเร็จ: {save_err}" if not saved else ""), not failed and saved)
    return {"hidden": len(known), "unknown": sorted(want - set(known)), "trashed": trashed, "trash_failed": failed, "saved": saved, "save_error": save_err}


@app.get("/api/admin/history")
def admin_history(request: Request, limit: int = 500, x_admin_token: str = Header("")):
    """ประวัติการค้นหาจากตาราง search_logs (ใหม่สุดก่อน) — คืน {headers, rows}"""
    a = admin_auth(request, x_admin_token)
    try:
        if not supa.configured():
            raise HTTPException(503, "ยังไม่ได้ตั้งค่า SUPABASE_URL / SUPABASE_SERVICE_KEY")
        rows = supa.select("search_logs", {"select": "created_at,ip,threshold,outcome,faces,matches,ms", "order": "created_at.desc", "limit": max(1, min(limit, 1000))})
    except (HTTPException, supa.SupaError) as e:
        msg = e.detail if isinstance(e, HTTPException) else str(e)
        audit(a["name"], a["ip"], "ดูประวัติการค้นหา", str(msg), False)
        raise HTTPException(502, f"อ่านประวัติการค้นหาไม่สำเร็จ: {msg}")
    audit(a["name"], a["ip"], "ดูประวัติการค้นหา", f"{len(rows)} แถว")
    return {"headers": HISTORY_HEADERS, "rows": [[th_time(r["created_at"]), r["ip"], r["threshold"], r["outcome"], r["faces"], r["matches"], r["ms"]] for r in rows]}


class IdReq(BaseModel):
    id: str = Field(min_length=10, max_length=80)


@app.post("/api/admin/unhide")
def admin_unhide(request: Request, body: IdReq, x_admin_token: str = Header("")):
    a = admin_auth(request, x_admin_token)
    if body.id in GONE_MANUAL and supa.configured():     # ลบจากฐานข้อมูลก่อน — ถ้าลบไม่สำเร็จแล้วคืนเฉพาะในหน่วยความจำ รอบโหลดถัดไปรูปจะกลับมาซ่อนเอง
        try:
            supa.delete("hidden_photos", {"photo_id": "eq." + body.id})
        except Exception as e:
            audit(a["name"], a["ip"], "คืนรูปให้ค้นเจอ", f"รหัส {body.id} — ลบจากฐานข้อมูลไม่สำเร็จ: {e}", False)
            raise HTTPException(502, f"ลบออกจากตาราง hidden_photos ไม่สำเร็จ: {e}")
    with GONE_LOCK:
        GONE_AUTO.discard(body.id); GONE_MANUAL.discard(body.id); HIDDEN_META.pop(body.id, None)
        refresh_mask()
    save_gone_file()
    audit(a["name"], a["ip"], "คืนรูปให้ค้นเจอ", f"รหัส {body.id} · {drive_link(body.id)}")
    return {"ok": True, "message": "คืนรูปแล้ว"}


@app.post("/api/admin/unhide_auto")
def admin_unhide_auto(request: Request, x_admin_token: str = Header("")):
    """คืนรูปที่ "ระบบซ่อนให้เอง" ทั้งหมดในครั้งเดียว (ใช้เมื่อผลค้นหาหายเกือบหมดเพราะระบบซ่อนผิด) — ไม่แตะรูปที่แอดมินสั่งซ่อน"""
    a = admin_auth(request, x_admin_token)
    with GONE_LOCK:
        n = len(GONE_AUTO)
        GONE_AUTO.clear(); AUTO_TIMES.clear()
        refresh_mask()
    checked.clear()
    save_gone_file()
    audit(a["name"], a["ip"], "คืนรูปที่ระบบซ่อนอัตโนมัติทั้งหมด", f"{n} รูป")
    return {"ok": True, "restored": n}


@app.post("/api/admin/reload")
def admin_reload(request: Request, x_admin_token: str = Header("")):
    """โหลดใหม่จาก Supabase: ไฟล์ฐานข้อมูลใบหน้า (อัปขึ้น Storage แล้วกดอันนี้ ไม่ต้อง redeploy) + รายการรูปที่ซ่อน + ใบหน้าแอดมิน"""
    a = admin_auth(request, x_admin_token)
    try:
        ok = load_index(force_download=True)
    except Exception as e:
        audit(a["name"], a["ip"], "โหลดฐานข้อมูลใบหน้าใหม่", f"ล้มเหลว: {e}", False)
        raise HTTPException(502, f"โหลดฐานข้อมูลใหม่ไม่สำเร็จ (ยังใช้ชุดเดิมอยู่): {e}")
    load_hidden()
    load_admins()
    ix = S["ix"]
    audit(a["name"], a["ip"], "โหลดฐานข้อมูลใบหน้าใหม่", f"{len(ix['names'])} รูป / {len(ix['emb'])} ใบหน้า / แอดมินที่ลงทะเบียน {len(ADMINS_STATE['list'])} คน")
    return {"success": ok, "photos": int(len(ix["names"])), "faces": int(len(ix["emb"])), "hidden": int(ix["hide"].sum())}


AUDIT_HEADERS = ["เวลา", "ผู้ดูแล", "IP", "การกระทำ", "รายละเอียด", "ผล"]


@app.get("/api/admin/auditlog")
def admin_auditlog(request: Request, x_admin_token: str = Header("")):
    """บันทึกการใช้งานแอดมินจากตาราง admin_logs — ถ้าอ่านฐานข้อมูลไม่ได้ จะแสดงที่เก็บในหน่วยความจำของเซิร์ฟเวอร์แทน"""
    a = admin_auth(request, x_admin_token)
    audit(a["name"], a["ip"], "ดูบันทึกการใช้งานแอดมิน")
    try:
        if not supa.configured():
            raise HTTPException(503, "ยังไม่ได้ตั้งค่า SUPABASE_URL / SUPABASE_SERVICE_KEY")
        rows = supa.select("admin_logs", {"select": "created_at,admin,ip,action,detail,result", "order": "created_at.desc", "limit": 500})
        return {"headers": AUDIT_HEADERS, "rows": [[th_time(r["created_at"]), r["admin"], r["ip"], r["action"], r["detail"], r["result"]] for r in rows], "source": "db"}
    except (HTTPException, supa.SupaError) as e:
        note = e.detail if isinstance(e, HTTPException) else str(e)
        return {"headers": AUDIT_HEADERS,
                "rows": [[r["time"], r["admin"], r["ip"], r["action"], r["detail"], r["result"]] for r in AUDIT_BUF], "source": "memory", "note": str(note)}



# ───────────────────────── ประกาศ / อัปเดตล่าสุด (แอดมินพิมพ์เอง → ขึ้นการ์ดบนเว็บหลัก) ─────────────────────────
ANN_KINDS = {"photos": "เพิ่มรูปแล้ว", "news": "ข่าวสาร", "update": "ปรับปรุงระบบ", "notice": "แจ้งให้ทราบ"}
ANN_PUBLIC_LIMIT = 20
ANN_CACHE = {"t": 0.0, "items": [], "ok": True, "err": ""}
ANN_LOCK = threading.Lock()


def _clean_text(v, n: int, one_line=False) -> str:
    """ตัดอักขระควบคุม/NUL (ฐานข้อมูลรับไม่ได้) และจำกัดความยาว — เก็บการขึ้นบรรทัดใหม่ไว้ยกเว้นช่องหัวข้อ"""
    s = str(v or "").replace("\r\n", "\n").replace("\r", "\n")
    if one_line:
        s = s.replace("\n", " ")
    s = "".join(ch for ch in s if ch == "\n" or (ch >= " " and ch != "\x7f"))
    return s.strip()[:n]


def _ann_day(r: dict) -> str:
    """วันที่ที่ใช้เรียง/แสดง = วันที่กิจกรรมที่แอดมินใส่ ถ้าไม่ใส่ใช้วันที่สร้าง (เวลาไทย)"""
    d = str(r.get("event_date") or "").strip()
    return d[:10] if re.match(r"^\d{4}-\d\d-\d\d", d) else th_time(r.get("created_at"))[:10]


def _ann_item(r: dict, admin=False) -> dict:
    out = {"id": r.get("id"), "title": r.get("title") or "", "body": r.get("body") or "", "kind": r.get("kind") if r.get("kind") in ANN_KINDS else "news",
           "date": _ann_day(r), "event_date": r.get("event_date") or None, "pinned": bool(r.get("pinned")), "created": r.get("created_at")}
    if admin:
        out.update(published=bool(r.get("published", True)), created_by=r.get("created_by") or "", updated=r.get("updated_at"))
    return out


def _ann_sort(items: list) -> list:
    return sorted(items, key=lambda x: (x["pinned"], x["date"], x["id"] or 0), reverse=True)     # ปักหมุดก่อน แล้วใหม่สุดก่อน


def public_announcements() -> list:
    """รายการที่เผยแพร่แล้ว สำหรับหน้าเว็บหลัก — แคช 30 วินาที, ถ้าอ่านฐานข้อมูลไม่ได้ให้ใช้ของเดิมที่แคชไว้ (ไม่ทำให้เว็บหลักพัง)"""
    c = ANN_CACHE
    if time.time() - c["t"] < 30 or not supa.configured():
        return c["items"]
    if not ANN_LOCK.acquire(blocking=False):             # มีคนกำลังรีเฟรชอยู่ — ใช้ของเดิมไปก่อน ไม่ต้องรอ
        return c["items"]
    try:
        try:
            rows = supa.select("announcements", {"select": "id,title,body,kind,event_date,pinned,created_at", "published": "eq.true",
                                                 "order": "created_at.desc", "limit": 100})
            c["items"] = _ann_sort([_ann_item(r) for r in rows])[:ANN_PUBLIC_LIMIT]
            c["ok"], c["err"] = True, ""
        except Exception as e:
            c["ok"] = False
            if str(e) != c["err"]:                       # ล็อกครั้งเดียวต่อข้อผิดพลาดเดิม ไม่ให้ล็อกเต็ม
                print(f"[db] อ่านประกาศไม่สำเร็จ (สร้างตาราง announcements แล้วหรือยัง? รัน supabase_schema.sql): {e}", flush=True)
            c["err"] = str(e)
        c["t"] = time.time()
        return c["items"]
    finally:
        ANN_LOCK.release()


@app.get("/api/announcements")
def announcements():
    return {"items": public_announcements()}


class AnnReq(BaseModel):
    title: str = Field(min_length=1, max_length=120)
    body: str = Field("", max_length=800)
    kind: Literal["photos", "news", "update", "notice"] = "photos"
    event_date: str | None = Field(None, max_length=10)
    pinned: bool = False
    published: bool = True


class AnnEditReq(AnnReq):
    id: int = Field(ge=1)


class AnnIdReq(BaseModel):
    id: int = Field(ge=1)


def _ann_row(b: AnnReq) -> dict:
    title = _clean_text(b.title, 120, one_line=True)
    if not title:
        raise HTTPException(400, "ยังไม่ได้พิมพ์หัวข้อประกาศ")
    day = (b.event_date or "").strip()
    if day:
        try:
            dd = datetime.strptime(day, "%Y-%m-%d").date()
            assert 2000 <= dd.year <= 2100
            day = dd.isoformat()
        except (ValueError, AssertionError):
            raise HTTPException(400, "วันที่ต้องเป็นรูปแบบ ปปปป-ดด-วว เช่น 2026-12-20")
    return {"title": title, "body": _clean_text(b.body, 800), "kind": b.kind, "event_date": day or None, "pinned": bool(b.pinned), "published": bool(b.published)}


def _ann_fail(a, action: str, detail: str, e) -> HTTPException:
    """ฐานข้อมูลปฏิเสธ → บันทึกว่าล้มเหลว + บอกแอดมินตรง ๆ (ส่วนใหญ่เกิดเพราะยังไม่ได้รัน supabase_schema.sql)"""
    msg = str(e)
    hint = " — ยังไม่ได้สร้างตาราง announcements? เปิด Supabase → SQL Editor แล้วรันไฟล์ supabase_schema.sql อีกครั้ง" \
        if isinstance(e, supa.SupaError) and (e.status in (403, 404) or "announcements" in msg) else ""
    audit(a["name"], a["ip"], action, f"{detail} | ไม่สำเร็จ: {msg[:160]}", False)
    return HTTPException(502, f"บันทึกไม่สำเร็จ: {msg[:200]}{hint}")


def _need_db():
    if not supa.configured():
        raise HTTPException(503, "ยังไม่ได้ตั้งค่า SUPABASE_URL / SUPABASE_SERVICE_KEY")


def _ann_tags(row: dict) -> str:
    return f"({ANN_KINDS[row['kind']]}){' · ปักหมุด' if row['pinned'] else ''}{'' if row['published'] else ' · ซ่อนอยู่'}"


@app.get("/api/admin/announcements")
def admin_ann_list(request: Request, x_admin_token: str = Header("")):
    admin_auth(request, x_admin_token)                   # เปิดแท็บถี่ จึงไม่บันทึก audit (ที่บันทึกคือตอนเพิ่ม/แก้/ลบ)
    _need_db()
    try:
        rows = supa.select("announcements", {"select": "*", "order": "created_at.desc", "limit": 300})
    except supa.SupaError as e:
        hint = " — ยังไม่ได้สร้างตาราง announcements? รันไฟล์ supabase_schema.sql ใน Supabase SQL Editor" if e.status in (403, 404) else ""
        raise HTTPException(502, f"อ่านประกาศไม่สำเร็จ: {e.message[:200]}{hint}")
    return {"items": _ann_sort([_ann_item(r, admin=True) for r in rows]), "kinds": ANN_KINDS, "public_limit": ANN_PUBLIC_LIMIT}


@app.post("/api/admin/announcements")
def admin_ann_create(request: Request, body: AnnReq, x_admin_token: str = Header("")):
    a = admin_auth(request, x_admin_token)
    _need_db()
    row = _ann_row(body)
    try:
        res = supa.insert("announcements", {**row, "created_by": a["name"]}, returning=True)
    except supa.SupaError as e:
        raise _ann_fail(a, "เพิ่มประกาศ", f"“{row['title']}”", e)
    ANN_CACHE["t"] = 0.0                                 # ให้หน้าเว็บหลักเห็นทันที
    audit(a["name"], a["ip"], "เพิ่มประกาศ", f"“{row['title']}” {_ann_tags(row)}")
    res = res if isinstance(res, list) else [res]
    return {"ok": True, "item": _ann_item(res[0], admin=True) if res and res[0] else None}


@app.post("/api/admin/announcements/update")
def admin_ann_update(request: Request, body: AnnEditReq, x_admin_token: str = Header("")):
    a = admin_auth(request, x_admin_token)
    _need_db()
    row = _ann_row(body)
    try:
        res = supa.update("announcements", {"id": f"eq.{body.id}"}, {**row, "updated_at": utc_now()})
    except supa.SupaError as e:
        raise _ann_fail(a, "แก้ประกาศ", f"#{body.id} “{row['title']}”", e)
    if not res:
        audit(a["name"], a["ip"], "แก้ประกาศ", f"#{body.id} ไม่พบประกาศนี้ (อาจถูกลบไปแล้ว)", False)
        raise HTTPException(404, "ไม่พบประกาศนี้ (อาจถูกลบไปแล้ว) — กดรีเฟรชรายการ")
    ANN_CACHE["t"] = 0.0
    audit(a["name"], a["ip"], "แก้ประกาศ", f"#{body.id} “{row['title']}” {_ann_tags(row)}")
    return {"ok": True, "item": _ann_item(res[0], admin=True)}


@app.post("/api/admin/announcements/delete")
def admin_ann_delete(request: Request, body: AnnIdReq, x_admin_token: str = Header("")):
    a = admin_auth(request, x_admin_token)
    _need_db()
    try:
        res = supa.delete("announcements", {"id": f"eq.{body.id}"})
    except supa.SupaError as e:
        raise _ann_fail(a, "ลบประกาศ", f"#{body.id}", e)
    if not res:
        audit(a["name"], a["ip"], "ลบประกาศ", f"#{body.id} ไม่พบประกาศนี้", False)
        raise HTTPException(404, "ไม่พบประกาศนี้ (อาจถูกลบไปแล้ว) — กดรีเฟรชรายการ")
    ANN_CACHE["t"] = 0.0
    audit(a["name"], a["ip"], "ลบประกาศ", f"#{body.id} “{res[0].get('title', '')}”")
    return {"ok": True}


# ───────────────────────── สถิติการใช้งาน (กราฟหน้าแอดมิน) ─────────────────────────
ANA_ROWS_CAP = 60_000                                    # อ่านประวัติสูงสุดกี่แถวต่อครั้ง (กันเซิร์ฟเวอร์ช้าเมื่อข้อมูลเยอะมาก)
ANA_CACHE = {}                                           # วัน -> (เวลา, ผลลัพธ์) แคช 60 วินาที — กดเปลี่ยนช่วงไปมาไม่ยิงฐานข้อมูลซ้ำ


def build_analytics(rows, days: int, now=None, with_prev=True) -> dict:
    """รวมแถวจาก search_logs เป็นตัวเลขสำหรับกราฟ — ฟังก์ชันล้วน ๆ (ไม่แตะฐานข้อมูล) ทดสอบง่าย
    นับตามวันเวลาไทย · ช่วงปัจจุบัน = `days` วันล่าสุดรวมวันนี้ · ช่วงก่อนหน้า = `days` วันก่อนหน้านั้น (ไว้เทียบ)
    ผลลัพธ์เป็นตัวเลขรวมเท่านั้น — ไม่ส่ง IP ใครออกไป"""
    today = (now or datetime.now(TZ_TH)).astimezone(TZ_TH).date()
    start = today - timedelta(days=days - 1)
    s0, p0 = start.isoformat(), (start - timedelta(days=days)).isoformat()
    order = [(start + timedelta(days=i)).isoformat() for i in range(days)]
    daily = {d: {"d": d, "total": 0, "found": 0, "no_match": 0, "no_face": 0, "other": 0, "ips": 0} for d in order}
    day_ips = {d: set() for d in order}
    ip_days = defaultdict(set)
    hourly, weekday = [0] * 24, [0] * 7
    wd = {d: (start + timedelta(days=i)).weekday() for i, d in enumerate(order)}
    ms_sum = ms_n = match_sum = 0
    prev = {"searches": 0, "found": 0}
    prev_ips = set()
    oldest = None
    for r in rows:
        t = th_time(r.get("created_at"))
        if len(t) < 19 or t[4] != "-":
            continue
        d = t[:10]
        if oldest is None or d < oldest:
            oldest = d
        out, m = r.get("outcome"), int(r.get("matches") or 0)
        kind = ("found" if m > 0 else "no_match") if out == "ok" else ("no_face" if out == "no_face" else "other")
        ip = str(r.get("ip") or "")
        if d in daily:
            x = daily[d]
            x["total"] += 1
            x[kind] += 1
            if ip:
                day_ips[d].add(ip)
                ip_days[ip].add(d)
            hourly[int(t[11:13])] += 1
            weekday[wd[d]] += 1
            ms = int(r.get("ms") or 0)
            if ms > 0:
                ms_sum, ms_n = ms_sum + ms, ms_n + 1
            if kind == "found":
                match_sum += m
        elif with_prev and p0 <= d < s0:
            prev["searches"] += 1
            prev["found"] += kind == "found"
            if ip:
                prev_ips.add(ip)
    for d in order:
        daily[d]["ips"] = len(day_ips[d])
    tot = {k: sum(daily[d][k] for d in order) for k in ("total", "found", "no_match", "no_face", "other")}
    uniq = set().union(*day_ips.values()) if day_ips else set()
    return {"days": days, "from": s0, "to": today.isoformat(), "daily": [daily[d] for d in order], "hourly": hourly, "weekday": weekday,
            "totals": {"searches": tot["total"], "found": tot["found"], "no_match": tot["no_match"], "no_face": tot["no_face"], "other": tot["other"],
                       "ips": len(uniq), "returning_ips": sum(1 for v in ip_days.values() if len(v) >= 2),
                       "avg_ms": round(ms_sum / ms_n) if ms_n else 0, "avg_matches": round(match_sum / tot["found"], 1) if tot["found"] else 0},
            "prev": {"available": with_prev, "searches": prev["searches"], "found": prev["found"], "ips": len(prev_ips)},
            "oldest": oldest}


@app.get("/api/admin/analytics")
def admin_analytics(request: Request, days: int = 30, x_admin_token: str = Header("")):
    admin_auth(request, x_admin_token)                   # เรียกถี่ (กดเปลี่ยนช่วงวัน) จึงไม่บันทึก audit
    days = days if days in (7, 14, 30, 90) else 30
    _need_db()
    hit = ANA_CACHE.get(days)
    if hit and time.time() - hit[0] < 60:
        return hit[1]
    with_prev = SEARCH_LOG_DAYS == 0 or SEARCH_LOG_DAYS >= days * 2     # ประวัติเก่ากว่านั้นถูกลบทิ้งแล้ว เทียบช่วงก่อนหน้าไม่ได้
    today = datetime.now(TZ_TH).date()
    since = datetime.combine(today - timedelta(days=days * (2 if with_prev else 1) - 1), datetime.min.time(), tzinfo=TZ_TH).astimezone(timezone.utc)
    try:
        rows = supa.select_all("search_logs", {"select": "id,created_at,ip,outcome,matches,ms", "created_at": "gte." + since.isoformat(),
                                               "order": "created_at.desc,id.desc"}, cap=ANA_ROWS_CAP)
    except supa.SupaError as e:
        raise HTTPException(502, f"อ่านประวัติการค้นหาไม่สำเร็จ: {e.message[:200]}")
    seen, uniq = set(), []
    for r in rows:                                       # ระหว่างดึงทีละหน้า ถ้ามีคนค้นหาเพิ่ม แถวอาจเลื่อนซ้ำข้ามหน้า — ตัดซ้ำด้วย id
        if r.get("id") not in seen:
            seen.add(r.get("id"))
            uniq.append(r)
    data = build_analytics(uniq, days, with_prev=with_prev)
    data.update(rows=len(uniq), truncated=len(rows) >= ANA_ROWS_CAP, retention_days=SEARCH_LOG_DAYS,
                generated=datetime.now(TZ_TH).strftime("%Y-%m-%d %H:%M:%S"))
    ANA_CACHE[days] = (time.time(), data)
    return data



for d in ("photos", "thumbs"):
    os.makedirs(f"data/{d}", exist_ok=True)
    app.mount(f"/{d}", StaticFiles(directory=f"data/{d}"), name=d)


@app.api_route("/", methods=["GET", "HEAD"])      # HEAD ด้วย: บอทเช็กเว็บ (UptimeRobot / Better Stack) ส่ง HEAD มา ไม่งั้นได้ 405 แล้วแจ้งว่าเว็บล่มทั้งที่เว็บปกติ
def home():
    return FileResponse("index.html", headers={"Cache-Control": "no-cache"})


# ไอคอนแท็บ (โลโก้เว็บ) — ไฟล์อยู่ข้าง main.py: favicon.ico · favicon-32.png · apple-touch-icon.png (เปลี่ยนโลโก้ = เปลี่ยนไฟล์พวกนี้)
def _icon(name: str, media: str):
    if not os.path.exists(name):
        raise HTTPException(404, "ไม่พบไฟล์ไอคอน")
    return FileResponse(name, media_type=media, headers={"Cache-Control": "public, max-age=86400"})


@app.api_route("/favicon.ico", methods=["GET", "HEAD"], include_in_schema=False)
def favicon_ico():
    return _icon("favicon.ico", "image/x-icon")


@app.api_route("/favicon-32.png", methods=["GET", "HEAD"], include_in_schema=False)
def favicon_png():
    return _icon("favicon-32.png", "image/png")


@app.api_route("/apple-touch-icon.png", methods=["GET", "HEAD"], include_in_schema=False)
def apple_touch_icon():
    return _icon("apple-touch-icon.png", "image/png")


ADMIN_PAGE_HEADERS = {
    "Cache-Control": "no-store",                              # หน้าแอดมินไม่แคช (อัปเดตแล้วเห็นของใหม่ทันที)
    "X-Robots-Tag": "noindex, nofollow, noarchive",           # ห้ามเสิร์ชเอ็นจินเก็บ/แสดงหน้านี้
    "X-Frame-Options": "DENY",                                # ห้ามเว็บอื่นฝังหน้านี้ใน iframe (กันหลอกให้กดปุ่ม)
    "Content-Security-Policy": "frame-ancestors 'none'",
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
}


@app.get("/admin", include_in_schema=False)
def admin_page():
    """หน้าเว็บแอดมิน (admin.html) เปิดที่ /admin บนโดเมนเดียวกับเว็บหลัก
    ตัวไฟล์ไม่มีรหัสผ่าน/กุญแจใดๆ — ต้องล็อกอิน (รหัสผ่าน + สแกนใบหน้า ถ้าเปิดไว้) ก่อนถึงเรียก API แอดมินได้
    ไม่มีลิงก์จากหน้าเว็บหลัก ผู้ใช้ทั่วไปจึงไม่เห็นทางเข้า"""
    if not os.path.exists("admin.html"):
        raise HTTPException(404, "ไม่พบไฟล์ admin.html ในเซิร์ฟเวอร์ (เช็ค .dockerignore ว่าไม่ได้ตัดไฟล์นี้ออก)")
    return FileResponse("admin.html", media_type="text/html; charset=utf-8", headers=ADMIN_PAGE_HEADERS)git add main.py