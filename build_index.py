#!/usr/bin/env python3
"""
จัดการฐานข้อมูลใบหน้า (data/embeddings.npz) แบบ "เพิ่มเฉพาะรูปใหม่ / ตัดรูปที่ถูกลบ" ไม่ต้องสร้างใหม่ทั้งชุด
และ "สร้างไฟล์ใหม่ทั้งชุดโดยไม่เอารูปเบลอ/รูปซ้ำ" (คำสั่ง rebuild)

  python build_index.py info   --emb data/embeddings.npz
  python build_index.py upload --emb data/embeddings.npz       # อัปโหลดไฟล์ขึ้น Supabase Storage (ต้องตั้ง env SUPABASE_URL + SUPABASE_SERVICE_KEY) แล้วกด "โหลดฐานข้อมูลใบหน้าใหม่" ในหน้าแอดมิน
  python build_index.py pull   --emb data/embeddings.npz       # ดึงไฟล์ล่าสุดจาก Supabase Storage ลงเครื่อง (ก่อน sync ถ้าในเครื่องยังไม่มีไฟล์/ไม่ใช่ตัวล่าสุด)
  python build_index.py sync   --folder <DRIVE_FOLDER_ID> --api-key <KEY>          # เทียบโฟลเดอร์ Drive กับฐานข้อมูล: เพิ่มรูปใหม่ + ตัดรูปที่หายไป (รูปใหม่ที่เบลอ/ซ้ำจะถูกข้ามด้วย)
  python build_index.py sync   --folder <ID> --api-key <KEY> --exclude-file removed.txt   # รูปที่ต้องการตัดออก (บรรทัดละ id/ลิงก์ — เช่น คัดลอกจากหน้าแอดมิน แท็บรูปที่ซ่อน → ดาวน์โหลด removed.txt) จะถูกตัดออกด้วย
  python build_index.py remove --ids ID1 ID2 ...  |  --file removed.txt             # ตัดรูปออกจากฐานข้อมูลเฉยๆ ไม่ต้องต่อ Drive
  python build_index.py sync   ... --dry-run                                        # ดูก่อนว่าจะเพิ่ม/ตัดกี่รูป ยังไม่แตะไฟล์

  # สร้างฐานข้อมูลใหม่ทั้งชุด (ไม่เอารูปเบลอ/รูปซ้ำ) → เขียนไฟล์ใหม่ data/embeddings.new.npz ไม่แตะไฟล์เดิม
  python build_index.py rebuild --folder <ID> --api-key <KEY> --analyze 200        # ขั้น 1: สุ่ม 200 รูปดูการกระจายค่าความคม (ไม่เขียนไฟล์) แล้วเลือก --min-sharp
  python build_index.py rebuild --folder <ID> --api-key <KEY> --exclude-file removed.txt   # ขั้น 2: สร้างจริง (หยุดกลางทางแล้วรันซ้ำด้วย --resume ได้) + รายงาน data/quality-report.csv

หมายเหตุ
 - รองรับโฟลเดอร์ย่อย; ต้องแชร์โฟลเดอร์แบบ "ทุกคนที่มีลิงก์" ถ้าใช้ --api-key (ถ้าไม่ได้แชร์สาธารณะ ใช้ --token <OAuth access token> แทน)
 - รูปที่ไม่มีใบหน้าก็ถูกบันทึกชื่อไว้ (ไม่มีแถว embedding) เพื่อไม่ต้องสแกนซ้ำทุกครั้ง — เหมือนไฟล์เดิมของคุณ
 - บันทึกไฟล์แบบอะตอมมิก + checkpoint ทุก N รูป ถ้าหยุดกลางทางรันซ้ำแล้วทำต่อจากเดิมได้
 - ก่อนเขียนทับไฟล์เดิมครั้งแรกของการรัน จะสำรองเป็น embeddings.npz.bak-วันเวลา อัตโนมัติ (เก็บ 3 ชุดล่าสุด)
 - --limit N = โหมดทดสอบ: เพิ่มแค่ N รูปและ "ไม่ตัดรูปใดออก"
 - การตัดรูปออกจะลบ embedding (ข้อมูลชีวมิติ) ของรูปนั้นทิ้งจริง ไม่ใช่แค่ซ่อน

ตัวกรองรูปเบลอ / รูปซ้ำ (ใช้กับ sync และ rebuild; ปิดได้ด้วย --min-sharp 0 / --no-dedupe)
 - เบลอ: วัดความคมของ "ใบหน้าแต่ละใบ" (Laplacian variance ของภาพใบหน้าที่ย่อ/ขยายเป็น 112px) ใบที่ต่ำกว่า --min-sharp (ค่าเริ่มต้น 40) จะไม่ถูกบันทึก embedding
   ถ้ารูปนั้นไม่เหลือใบหน้าคมเลยจะข้ามทั้งรูป; ใบหน้าที่เล็กกว่า 48px ตัดสินไม่ได้ → ไม่ตัด
 - ซ้ำ: (ก) ไฟล์เหมือนกันเป๊ะ — เทียบ md5 จาก Drive ไม่ต้องโหลดรูป (ข) รูปเดียวกันที่ย่อ/บีบอัดใหม่ — เทียบ dHash 256 บิต ต่างไม่เกิน --dup-dist (ค่าเริ่มต้น 8) เก็บไฟล์ที่ใหญ่สุดไว้
   รูปถ่ายต่อเนื่อง (burst) ที่ขยับเล็กน้อยไม่ถือว่าซ้ำ
 - รูปที่ข้ามจะถูกจดไว้ในไฟล์ฐานข้อมูล (skip_ids) ไม่โหลดซ้ำทุกครั้งที่ sync และไม่ถูกเพิ่มกลับมา; ปรับเกณฑ์แล้วอยากตัดสินใหม่ใช้ --rescan-skipped
 - ค่าเริ่มต้น 40 ได้จากการทดลองกับรูปตัวอย่างเดียว ควรรัน --analyze ก่อนเสมอ และเปิดดู quality-report.csv (มีลิงก์รูป) ว่ารูปที่ถูกตัดเบลอจริงไหม
"""
import argparse, csv, io, json, os, random, re, sys, time, urllib.error, urllib.parse, urllib.request
from collections import namedtuple
from concurrent.futures import ThreadPoolExecutor

import numpy as np

SCALE = 255.0                      # ไฟล์เดิม: int8 ของ embedding ที่ normalize แล้ว × 255 (ตรวจจากค่า norm ≈ 255)
DRIVE = "https://www.googleapis.com/drive/v3/files"
FOLDER = "application/vnd.google-apps.folder"
DRIVE_ID = re.compile(r"[A-Za-z0-9_-]{20,}")

# ตัวกรองคุณภาพ
FACE_NORM = 112                    # ย่อ/ขยายภาพใบหน้าให้ด้านยาว 112px ก่อนวัดความคม → เทียบกันได้ไม่ว่าใบหน้าใหญ่/เล็ก
JUDGE_MIN_PX = 48                  # ใบหน้าเล็กกว่านี้ (px ในรูปที่ย่อแล้ว) ตัดสินความเบลอไม่ได้ → ไม่ตัด
HASH_N = 16                        # dHash 16×16 = 256 บิต (32 ไบต์)
Scan = namedtuple("Scan", "faces sharp dh")   # faces=[embedding], sharp=[ความคมต่อใบหน้า|None], dh=bytes(32)|None
POP = np.array([bin(i).count("1") for i in range(256)], np.uint8)


def _blank(model):
    return {"emb": np.zeros((0, 512), np.int8), "owner": np.zeros(0, np.int32), "names": np.array([], dtype=str), "model": model,
            "dh": np.zeros((0, HASH_N * HASH_N // 8), np.uint8), "dh_ok": np.zeros(0, bool), "skip": {}}


def load_db(path, model):
    if not os.path.exists(path):
        return _blank(model)
    z = np.load(path)
    emb = z["emb"] if "emb" in z else z["embeddings"]
    m = str(z["model"]) if "model" in z else model
    if m != model:
        sys.exit(f"❌ ฐานข้อมูลสร้างจากโมเดล {m} แต่สั่งใช้ {model} — embedding ต่างโมเดลกันเทียบกันไม่ได้ (ใช้ --model {m})")
    owner = z["owner"] if "owner" in z else np.arange(len(emb), dtype=np.int32)
    names = z["names"]
    n = len(names)
    # ไฟล์เก่าไม่มี dh/skip → ถือว่าว่าง (ไฟล์เดิมของคุณยังโหลดได้ปกติ)
    dh = z["dh"] if "dh" in z and len(z["dh"]) == n else np.zeros((n, HASH_N * HASH_N // 8), np.uint8)
    dh_ok = z["dh_ok"] if "dh_ok" in z and len(z["dh_ok"]) == n else np.zeros(n, bool)
    skip = dict(zip((str(x) for x in z["skip_ids"]), (str(x) for x in z["skip_why"]))) if "skip_ids" in z and "skip_why" in z else {}
    return {"emb": emb, "owner": owner.astype(np.int32), "names": names, "model": m, "dh": dh, "dh_ok": dh_ok.astype(bool), "skip": skip}


_BACKED = set()


def backup_once(path, keep=3):
    """ก่อนเขียนทับไฟล์เดิมครั้งแรกของการรัน สำเนาเป็น embeddings.npz.bak-วันเวลา (เก็บ 3 ชุดล่าสุด) — ไม่ต้องจำว่าต้องสำรองเอง"""
    if path in _BACKED or not os.path.exists(path):
        return
    _BACKED.add(path)
    dst = f"{path}.bak-{time.strftime('%Y%m%d-%H%M%S')}"
    import shutil
    shutil.copy2(path, dst)
    olds = sorted(f for f in os.listdir(os.path.dirname(os.path.abspath(path))) if f.startswith(os.path.basename(path) + ".bak-"))
    for f in olds[:-keep]:
        os.remove(os.path.join(os.path.dirname(os.path.abspath(path)), f))
    print(f"สำรองไฟล์เดิมไว้ที่ {dst}", flush=True)


def save_db(path, db):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    backup_once(path)
    tmp = path + ".tmp"
    skip = db.get("skip") or {}
    n = len(db["names"])
    dh = db.get("dh"); dh_ok = db.get("dh_ok")
    if dh is None or len(dh) != n:
        dh = np.zeros((n, HASH_N * HASH_N // 8), np.uint8); dh_ok = np.zeros(n, bool)
    with open(tmp, "wb") as f:
        np.savez_compressed(f, emb=db["emb"], owner=db["owner"], names=np.array(db["names"], dtype=str),
                            model=np.array(db["model"]), source=np.array("drive"),
                            dh=dh, dh_ok=dh_ok, skip_ids=np.array(list(skip), dtype=str), skip_why=np.array(list(skip.values()), dtype=str))
    with np.load(tmp) as z:                                        # อ่านกลับมาตรวจก่อนสลับไฟล์จริง
        assert len(z["emb"]) == len(z["owner"]) and (len(z["owner"]) == 0 or z["owner"].max() < len(z["names"]))
        assert len(z["dh"]) == len(z["names"]) == len(z["dh_ok"]) and len(z["skip_ids"]) == len(z["skip_why"])
    os.replace(tmp, path)


def quantize(normed):
    return np.clip(np.rint(np.asarray(normed, np.float32) * SCALE), -127, 127).astype(np.int8)


def purge(db, remove):
    """ตัดรูป (และใบหน้าทั้งหมดของรูปนั้น) ออก แล้วรันเลข owner ใหม่ให้ต่อเนื่อง"""
    names = np.asarray(db["names"])
    keep = np.array([str(n) not in remove for n in names], bool)
    if keep.all():
        return db, 0, 0
    new_idx = np.cumsum(keep) - 1
    rows = keep[db["owner"]]
    out = {"emb": db["emb"][rows], "owner": new_idx[db["owner"][rows]].astype(np.int32), "names": names[keep], "model": db["model"],
           "dh": db["dh"][keep], "dh_ok": db["dh_ok"][keep], "skip": db.get("skip", {})}
    return out, int((~keep).sum()), int((~rows).sum())


def append(db, new_names, faces_per_photo, hashes=None):
    """hashes = รายการ dHash (bytes|None) เรียงตามรูปใหม่ — None = ไม่มี/ใช้เทียบรูปซ้ำไม่ได้"""
    base = len(db["names"])
    rows, owners = [], []
    for j, faces in enumerate(faces_per_photo):
        for f in faces:
            rows.append(quantize(f)); owners.append(base + j)
    emb = np.concatenate([db["emb"], np.stack(rows)]) if rows else db["emb"]
    owner = np.concatenate([db["owner"], np.array(owners, np.int32)]) if owners else db["owner"]
    k = len(new_names)
    hashes = list(hashes) if hashes is not None else [None] * k
    nb = HASH_N * HASH_N // 8
    new_dh = np.zeros((k, nb), np.uint8); new_ok = np.zeros(k, bool)
    for j, h in enumerate(hashes):
        if h is not None and hash_informative(h):
            new_dh[j] = np.frombuffer(h, np.uint8); new_ok[j] = True
    return {"emb": emb, "owner": owner, "model": db["model"], "skip": db.get("skip", {}),
            "names": np.concatenate([np.asarray(db["names"], dtype=str), np.array(new_names, dtype=str)]) if k else db["names"],
            "dh": np.concatenate([db["dh"], new_dh]) if k else db["dh"], "dh_ok": np.concatenate([db["dh_ok"], new_ok]) if k else db["dh_ok"]}


# ───────────────────────── คุณภาพรูป: เบลอ / ซ้ำ ─────────────────────────
def face_sharpness(gray, bbox):
    """ความคมของใบหน้า 1 ใบ = Laplacian variance ของภาพใบหน้าที่ปรับด้านยาวเป็น 112px (ยิ่งสูงยิ่งคม)
    คืน None ถ้าใบหน้าเล็กกว่า JUDGE_MIN_PX (ตัดสินไม่ได้)"""
    import cv2
    h, w = gray.shape[:2]
    x1, y1, x2, y2 = (int(round(float(v))) for v in list(bbox)[:4])
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if max(x2 - x1, y2 - y1) < JUDGE_MIN_PX:
        return None
    c = gray[y1:y2, x1:x2]
    s = FACE_NORM / max(c.shape)
    c = cv2.resize(c, (max(1, round(c.shape[1] * s)), max(1, round(c.shape[0] * s))), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    return float(cv2.Laplacian(c, cv2.CV_64F).var())


def dhash_bytes(gray):
    """dHash 16×16 → 32 ไบต์ (รูปเดียวกันที่ย่อ/บีบอัดใหม่ได้ค่าต่างกันไม่กี่บิต)"""
    import cv2
    s = cv2.resize(gray, (HASH_N + 1, HASH_N), interpolation=cv2.INTER_AREA)
    return np.packbits((s[:, 1:] > s[:, :-1]).flatten()).tobytes()


def hash_informative(hb):
    """ภาพเรียบ/มืดสนิทได้ hash เกือบศูนย์เหมือนกันหมด → ใช้เทียบรูปซ้ำไม่ได้ (กันตัดรูปคนละรูปทิ้งผิด)"""
    n = int(POP[np.frombuffer(hb, np.uint8)].sum())
    return 40 <= n <= HASH_N * HASH_N - 40


def hash_dist(H, hb):
    return POP[np.bitwise_xor(H, np.frombuffer(hb, np.uint8))].sum(axis=1, dtype=np.int32)


def as_scan(r):
    """ตัวตรวจจับแบบเก่า (คืนแค่ลิสต์ embedding) ยังใช้ได้ — ถือว่าไม่มีข้อมูลความคม/hash"""
    if isinstance(r, Scan):
        return r
    r = list(r)
    return Scan(r, [None] * len(r), None)


def decide_faces(scan, min_sharp):
    """→ (ใบหน้าที่เก็บ, สถานะ, จำนวนใบหน้าที่ตัดเพราะเบลอ) สถานะ: noface | ok | blur"""
    faces = list(scan.faces)
    if not faces:
        return [], "noface", 0
    if not min_sharp:
        return faces, "ok", 0
    keep = [f for f, s in zip(faces, scan.sharp) if s is None or s >= min_sharp]
    if not keep:
        return [], "blur", len(faces)
    return keep, "ok", len(faces) - len(keep)


def md5_losers(current, cur_ids, known):
    """ไฟล์เหมือนกันเป๊ะ (md5 ตรงกัน): เก็บ 1 ไฟล์ต่อกลุ่ม — ถ้ามีตัวที่อยู่ในฐานข้อมูลแล้วเก็บตัวนั้น ไม่งั้นเก็บไฟล์ใหญ่สุด/เก่าสุด → คืน {id ที่ข้าม: id ที่เก็บ}"""
    groups = {}
    for i in cur_ids:
        m = current[i].get("md5")
        if m:
            groups.setdefault(m, []).append(i)
    out = {}
    for ids in groups.values():
        if len(ids) < 2:
            continue
        kn = sorted(i for i in ids if i in known)
        win = kn[0] if kn else min(ids, key=lambda i: (-int(current[i].get("size") or 0), str(current[i].get("created") or ""), i))
        for i in ids:
            if i != win and i not in known:
                out[i] = win
    return out


def ids_from(args_ids, file):
    raw = " ".join(args_ids or [])
    if file:
        with open(file, encoding="utf-8") as f:
            raw += " " + f.read()
    return set(DRIVE_ID.findall(raw))


# ───────────────────────── Google Drive ─────────────────────────
UA = "stss-build-index/1.0 (face-search index builder; Drive API client)"
# 403 ที่เป็น "ชั่วคราว" (ลองใหม่ได้): Google สั่งชะลอ/หน้า "Sorry… automated queries" ที่มักเจอเมื่อโหลดจาก IP ของคลาวด์ (เช่น Codespaces)
RETRY_403 = {"google-blocked", "rateLimitExceeded", "userRateLimitExceeded", "backendError"}


def drive_error_reason(body):
    """อ่านเหตุผลจากข้อความ error ที่ Drive ตอบ: หน้า HTML 'Sorry/automated queries' → google-blocked, JSON → ค่า reason (เช่น downloadQuotaExceeded, cannotDownloadFile, forbidden)"""
    try:
        txt = body.decode("utf-8", "replace") if isinstance(body, (bytes, bytearray)) else str(body or "")
    except Exception:
        return ""
    if "automated queries" in txt or "<title>Sorry" in txt:
        return "google-blocked"
    try:
        err = json.loads(txt).get("error") or {}
        errs = err.get("errors") or []
        return str((errs[0].get("reason") if errs else None) or err.get("status") or "")
    except Exception:
        return ""


def http(url, params, key, token, tries=6):
    q = {k: v for k, v in params.items() if v is not None}
    if key:
        q["key"] = key
    headers = {"User-Agent": UA}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url + "?" + urllib.parse.urlencode(q), headers=headers)
    for a in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            try:
                reason = drive_error_reason(e.read()[:4000])
            except Exception:
                reason = ""
            if (e.code in (429, 500, 502, 503, 504) or (e.code == 403 and reason in RETRY_403)) and a < tries - 1:
                time.sleep(min(60, (3 if reason == "google-blocked" else 1) * 2 ** a) + random.random())
                continue
            if e.code == 403 and reason:                        # ให้รายงาน/ข้อความบอกสาเหตุจริง ไม่ใช่แค่ "Forbidden"
                raise urllib.error.HTTPError(e.url, e.code, f"{e.reason} ({reason})", e.headers, None)
            raise
        except (urllib.error.URLError, TimeoutError):
            if a < tries - 1:
                time.sleep(2 ** a); continue
            raise


def list_images(folder, key, token):
    """คืน {id: {"name","md5","size","created"}} ของรูปทั้งหมดในโฟลเดอร์และโฟลเดอร์ย่อย (ไม่รวมที่อยู่ในถังขยะ)"""
    found, stack = {}, [folder]
    while stack:
        cur, page = stack.pop(), None
        while True:
            data = json.loads(http(DRIVE, {"q": f"'{cur}' in parents and trashed=false", "fields": "nextPageToken,files(id,name,mimeType,md5Checksum,size,createdTime)", "pageSize": 1000,
                                           "pageToken": page, "supportsAllDrives": "true", "includeItemsFromAllDrives": "true"}, key, token))
            for f in data.get("files", []):
                if f["mimeType"] == FOLDER:
                    stack.append(f["id"])
                elif f["mimeType"].startswith("image/"):
                    found[f["id"]] = {"name": f.get("name", ""), "md5": f.get("md5Checksum"), "size": int(f.get("size") or 0), "created": f.get("createdTime") or ""}
            page = data.get("nextPageToken")
            if not page:
                break
    return found


def _listing(raw):
    """lister เก่า/ตัวทดสอบคืน {id: ชื่อ} ได้ — แปลงเป็น {id: {"name":..}} ให้เหมือนกันหมด"""
    return {k: (v if isinstance(v, dict) else {"name": str(v)}) for k, v in raw.items()}


def download(pid, key, token):
    return http(f"{DRIVE}/{pid}", {"alt": "media", "supportsAllDrives": "true"}, key, token)


# ───────────────────────── ตรวจจับใบหน้า ─────────────────────────
def make_detector(model, det_size, max_side):
    import cv2
    from insightface.app import FaceAnalysis
    from PIL import Image, ImageOps
    fa = FaceAnalysis(name=model, allowed_modules=["detection", "recognition"], providers=["CPUExecutionProvider"])
    fa.prepare(ctx_id=0, det_size=(det_size, det_size))

    def faces_of(data):
        im = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
        im.thumbnail((max_side, max_side))
        bgr = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)
        fs = fa.get(bgr)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        return Scan([f.normed_embedding for f in fs], [face_sharpness(gray, f.bbox) for f in fs], dhash_bytes(gray))
    return faces_of


# ───────────────────────── คำสั่ง ─────────────────────────
def cmd_info(a):
    db = load_db(a.emb, a.model)
    n, f = len(db["names"]), len(db["emb"])
    with_face = len(np.unique(db["owner"]))
    print(f"รูปทั้งหมด {n:,} | มีใบหน้า (ค้นเจอได้) {with_face:,} | ไม่พบใบหน้าตอนสแกน {n - with_face:,} | ใบหน้ารวม {f:,} | โมเดล {db['model']}")
    sk = db.get("skip") or {}
    if sk:
        dup = sum(1 for v in sk.values() if v.startswith("dup:"))
        print(f"รูปที่ข้ามไว้ (ไม่อยู่ในฐานข้อมูล): เบลอ {len(sk) - dup:,} | ซ้ำ {dup:,}")


def _check_npz(path):
    with np.load(path) as z:
        if "names" not in z or not ("emb" in z or "embeddings" in z):
            sys.exit(f"❌ {path} ไม่ใช่ไฟล์ฐานข้อมูลใบหน้า (ไม่มี names/emb)")
        return len(z["names"]), len(z["emb"] if "emb" in z else z["embeddings"])


def cmd_upload(a):
    import supa
    if not supa.configured():
        sys.exit("❌ ต้องตั้ง env SUPABASE_URL และ SUPABASE_SERVICE_KEY ก่อน (ค่าเดียวกับที่ตั้งบน Render)")
    n, f = _check_npz(a.emb)
    mb = os.path.getsize(a.emb) / 1048576
    print(f"อัปโหลด {a.emb} ({n:,} รูป / {f:,} ใบหน้า / {mb:.1f} MB) → Supabase Storage bucket \"{supa.bucket()}\" ไฟล์ {supa.emb_path()}")
    if a.dry_run:
        print("(--dry-run: ยังไม่ได้อัปโหลด)"); return
    supa.storage_upload(a.emb)
    print("✅ อัปโหลดแล้ว — ไปที่หน้าแอดมินกด “โหลดฐานข้อมูลใบหน้าใหม่” (หรือรอรีสตาร์ท) เว็บจะใช้ไฟล์ใหม่")


def cmd_pull(a):
    import supa
    if not supa.configured():
        sys.exit("❌ ต้องตั้ง env SUPABASE_URL และ SUPABASE_SERVICE_KEY ก่อน")
    os.makedirs(os.path.dirname(os.path.abspath(a.emb)), exist_ok=True)
    tmp = a.emb + ".pull"
    supa.storage_download(tmp)
    try:
        n, f = _check_npz(tmp)
    except BaseException:
        os.remove(tmp); raise
    if os.path.exists(a.emb):
        backup_once(a.emb)
    os.replace(tmp, a.emb)
    print(f"✅ ดึงมาแล้ว: {n:,} รูป / {f:,} ใบหน้า → {a.emb}")


def cmd_remove(a):
    ids = ids_from(a.ids, a.file)
    db = load_db(a.emb, a.model)
    db, p, f = purge(db, ids)
    print(f"ตัดออก {p} รูป ({f} ใบหน้า) จากที่ขอ {len(ids)} id")
    if p and not a.dry_run:
        save_db(a.emb, db); print(f"บันทึก {a.emb} แล้ว (เหลือ {len(db['names']):,} รูป)")


REPORT_COLS = ["id", "ชื่อไฟล์", "ลิงก์", "ผล", "ใบหน้าที่พบ", "ใบหน้าที่เก็บ", "ความคมสูงสุด", "หมายเหตุ"]


class Report:
    """รายงาน CSV (เปิดใน Excel ได้) ว่าแต่ละรูปถูกเก็บ/ข้ามเพราะอะไร + ลิงก์ให้กดเปิดตรวจ — ไม่มีข้อมูลใบหน้า (มีแค่ id/ชื่อไฟล์)"""
    def __init__(self, path):
        self.f = self.w = None
        if path:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            fresh = not os.path.exists(path) or os.path.getsize(path) == 0
            self.f = open(path, "a", newline="", encoding="utf-8-sig")
            self.w = csv.writer(self.f)
            if fresh:
                self.w.writerow(REPORT_COLS)

    def add(self, pid, name, result, found=0, kept=0, sharp=None, note=""):
        if self.w:
            self.w.writerow([pid, name, f"https://drive.google.com/file/d/{pid}/view", result, found, kept, "" if sharp is None else round(sharp, 1), note])

    def close(self):
        if self.f:
            self.f.close()


def _pct(v, p):
    return float(np.percentile(v, p))


def _print_analysis(rows, thresholds=(20, 30, 40, 60, 80, 120)):
    """rows = [Scan] ของรูปตัวอย่าง → สรุปการกระจายความคม และบอกว่าถ้าตั้ง --min-sharp ค่าต่างๆ จะตัดกี่ %"""
    with_face = [s for s in rows if s.faces]
    sh = [x for s in with_face for x in s.sharp if x is not None]
    nfaces = sum(len(s.faces) for s in with_face)
    print(f"\nสุ่มวิเคราะห์ {len(rows)} รูป: มีใบหน้า {len(with_face)} รูป | ใบหน้ารวม {nfaces} (ตัดสินความคมได้ {len(sh)}, เล็กเกินตัดสิน {nfaces - len(sh)})")
    if not sh:
        print("ไม่มีใบหน้าที่ตัดสินความคมได้ — ยังบอกค่าแนะนำไม่ได้"); return
    print("ความคมของใบหน้า (ยิ่งสูงยิ่งคม): " + " | ".join(f"{lab} {_pct(sh, p):.0f}" for lab, p in (("ต่ำสุด", 0), ("10%", 10), ("25%", 25), ("50%", 50), ("75%", 75), ("สูงสุด", 100))))
    print("ถ้าตั้ง --min-sharp = …  →  ตัดทั้งรูป / ตัดเฉพาะใบหน้าเบลอ (ในรูปที่ยังเก็บ):")
    for t in thresholds:
        res = [decide_faces(s, t) for s in with_face]
        drop_photo = sum(1 for _, st, _ in res if st == "blur")
        drop_face = sum(n for _, st, n in res if st == "ok")
        print(f"   {t:>4}  →  {drop_photo} รูป ({100 * drop_photo / max(1, len(with_face)):.1f}% ของรูปที่มีใบหน้า) / {drop_face} ใบหน้า")
    print("เลือกค่าที่ตัดเฉพาะรูปที่เบลอจริง แล้วเปิด quality-report.csv ตรวจลิงก์รูปที่ถูกตัดก่อนใช้จริง")


def cmd_sync(a, lister=list_images, fetch=download, detector=None):
    # ตัวกรองคุณภาพ: ถ้า a ไม่มีค่า (เรียกจากโค้ด/เทสต์รุ่นเก่า) = ปิด; จาก CLI ค่าเริ่มต้นเปิด
    min_sharp = float(getattr(a, "min_sharp", 0) or 0)
    dedupe = bool(getattr(a, "dedupe", False))
    dup_dist = int(getattr(a, "dup_dist", 8))
    max_blur_pct = float(getattr(a, "max_blur_pct", 40))
    analyze = int(getattr(a, "analyze", 0) or 0)
    rescan = bool(getattr(a, "rescan_skipped", False))
    report = Report(getattr(a, "report", None))
    is_rebuild = getattr(a, "cmd", "sync") == "rebuild"

    db = load_db(a.emb, a.model)
    known = {str(n) for n in db["names"]}
    exclude = ids_from(None, a.exclude_file) if a.exclude_file else set()
    print("กำลังอ่านรายการรูปจาก Drive …", flush=True)
    current = _listing(lister(a.folder, a.api_key, a.token))
    if not current:
        sys.exit("❌ Drive ไม่คืนรูปเลย — เช็ค folder id / สิทธิ์แชร์ / api key (ยกเลิกเพื่อไม่ให้ฐานข้อมูลถูกล้าง)")
    cur_ids = set(current) - exclude
    skip = {} if rescan else {k: v for k, v in db["skip"].items() if k in cur_ids}          # รูปที่ข้ามไว้และยังอยู่ใน Drive
    for k, v in list(skip.items()):                                                         # ซ้ำกับรูปที่หายไปแล้ว → ลองใหม่
        if v.startswith("dup:") and v[4:] not in cur_ids:
            del skip[k]
    gone = known - cur_ids
    losers = md5_losers(current, cur_ids, known) if dedupe else {}
    new_md5 = {i: w for i, w in losers.items() if i not in skip}
    new = sorted(cur_ids - known - set(skip) - set(losers))
    if dedupe:
        new.sort(key=lambda i: (-int(current[i].get("size") or 0), i))                      # ไฟล์ใหญ่ก่อน → ถ้าซ้ำแบบย่อ/บีบอัดใหม่ ตัวใหญ่สุดได้อยู่
    pct = 100 * len(gone) / max(1, len(known))
    print(f"ใน Drive {len(current):,} รูป | ในฐานข้อมูล {len(known):,} | รูปใหม่ {len(new):,} | จะตัดออก {len(gone):,} ({pct:.1f}%)")
    if dedupe or skip:
        print(f"ข้ามไว้แล้วจากรอบก่อน {len(skip):,} รูป | ไฟล์เหมือนกันเป๊ะ (md5) ที่จะข้ามรอบนี้ {len(new_md5):,} รูป")
    if a.dry_run:
        report.close(); return
    if gone and pct > a.max_purge_pct and not a.force:
        sys.exit(f"❌ จะตัดรูปออกมากกว่า {a.max_purge_pct}% — น่าจะระบุโฟลเดอร์ผิดหรือ Drive ตอบไม่ครบ ถ้าแน่ใจให้เพิ่ม --force")
    if a.limit and gone:                                         # โหมดทดสอบ (--limit) ต้องไม่ลบอะไรเลย — เวอร์ชันก่อนหน้าลบก่อนแล้วค่อยเช็ก --limit
        print(f"โหมดทดสอบ --limit: ข้ามการตัดรูป {len(gone)} รูป (จะตัดเมื่อรันโดยไม่ใส่ --limit)")
        gone = set()
    if analyze:
        new = random.Random(0).sample(new, min(analyze, len(new)))
        gone = set()                                              # โหมดวิเคราะห์ไม่แตะไฟล์
    if gone:
        db, p, f = purge(db, gone)
        print(f"ตัดออกแล้ว {p} รูป ({f} ใบหน้า)")
        db["skip"] = skip
        save_db(a.emb, db)
    db["skip"] = skip
    if a.limit:
        new = new[:a.limit]
    for i, w in new_md5.items():
        skip[i] = "dup:" + w
        report.add(i, current[i].get("name", ""), "ซ้ำ", note=f"ไฟล์เหมือนกันเป๊ะ (md5) กับ {w}")
    if not new:
        if new_md5 and not analyze:
            save_db(a.emb, db)
        report.close()
        print("ไม่มีรูปใหม่ ✔"); return
    detect = detector or make_detector(a.model, a.det_size, a.max_side)

    mask = db["dh_ok"]                                            # hash ของรูปที่เก็บไว้แล้ว ไว้เทียบรูปซ้ำแบบย่อ/บีบอัดใหม่
    H = db["dh"][mask].copy()
    Hids = [str(x) for x in db["names"][mask]]
    t0 = time.time()
    cnt = {"kept": 0, "noface": 0, "blur": 0, "dup": 0, "failed": 0, "faces": 0, "faces_dropped": 0}
    batch_names, batch_faces, batch_hash, scans = [], [], [], []
    done = withface = 0

    def flush():
        nonlocal db, batch_names, batch_faces, batch_hash
        if analyze:
            return
        if batch_names:
            db = append(db, batch_names, batch_faces, batch_hash)
            batch_names, batch_faces, batch_hash = [], [], []
        db["skip"] = skip
        save_db(a.emb, db)

    with ThreadPoolExecutor(a.workers) as ex:
        for s in range(0, len(new), 32):                         # ดาวน์โหลดล่วงหน้าทีละ 32 รูป ไม่กินแรมเกิน
            chunk = new[s:s + 32]
            def grab(pid):
                try:
                    return fetch(pid, a.api_key, a.token)
                except Exception as e:
                    return e
            for pid, data in zip(chunk, ex.map(grab, chunk)):
                done += 1
                nm = current[pid].get("name", "")
                if isinstance(data, urllib.error.HTTPError) and data.code == 401 and a.token:
                    flush(); report.close()                     # token หมดอายุ (อายุ ~1 ชม.) → หยุดทันที ไม่ไล่ล้มทุกรูป ผลที่สแกนแล้วถูกบันทึกไว้
                    sys.exit("❌ token หมดอายุหรือไม่ถูกต้อง (401) — ขอ token ใหม่ (developers.google.com/oauthplayground) แล้ว export GOOGLE_ACCESS_TOKEN ใหม่ "
                             "จากนั้นรันคำสั่งเดิมซ้ำ" + (" พร้อม --resume" if is_rebuild else "") + " (ผลที่สแกนไปแล้วบันทึกไว้แล้ว ไม่ต้องเริ่มใหม่)")
                if isinstance(data, Exception):
                    cnt["failed"] += 1; report.add(pid, nm, "พลาด", note=f"ดาวน์โหลดไม่สำเร็จ: {data}")
                    print(f"  ⚠️ ดาวน์โหลด {pid} ไม่สำเร็จ ({data}) — ข้าม รอบหน้าจะลองใหม่", flush=True); continue
                try:
                    scan = as_scan(detect(data))
                except Exception as e:
                    scan = Scan([], [], None); report.add(pid, nm, "ไม่มีใบหน้า", note=f"อ่านรูปไม่ได้ ({e})")
                    print(f"  ⚠️ อ่านรูป {pid} ไม่ได้ ({e}) — บันทึกเป็นรูปไม่มีใบหน้า", flush=True)
                if analyze:
                    scans.append(scan)                               # เก็บไว้สรุปเฉพาะโหมดวิเคราะห์ (ไม่กินแรมตอนรันจริง)
                faces, status, dropped = decide_faces(scan, min_sharp)
                top = max((x for x in scan.sharp if x is not None), default=None)
                withface += bool(scan.faces)
                if status == "blur":
                    cnt["blur"] += 1; skip[pid] = "blur"
                    report.add(pid, nm, "เบลอ", len(scan.faces), 0, top, f"ทุกใบหน้าคมต่ำกว่า {min_sharp:g}")
                else:
                    dup_of = None
                    if dedupe and scan.dh is not None and hash_informative(scan.dh) and len(H):
                        d = hash_dist(H, scan.dh); j = int(d.argmin())
                        if d[j] <= dup_dist:
                            dup_of = (Hids[j], int(d[j]))
                    if dup_of:
                        cnt["dup"] += 1; skip[pid] = "dup:" + dup_of[0]
                        report.add(pid, nm, "ซ้ำ", len(scan.faces), 0, top, f"หน้าตารูปเหมือนกับ {dup_of[0]} (ต่างกัน {dup_of[1]}/{HASH_N * HASH_N} บิต)")
                    else:
                        batch_names.append(pid); batch_faces.append(faces); batch_hash.append(scan.dh)
                        if dedupe and scan.dh is not None and hash_informative(scan.dh):
                            H = np.vstack([H, np.frombuffer(scan.dh, np.uint8)[None, :]]); Hids.append(pid)
                        cnt["faces"] += len(faces); cnt["faces_dropped"] += dropped
                        if status == "noface":
                            cnt["noface"] += 1
                        else:
                            cnt["kept"] += 1
                        report.add(pid, nm, "ไม่มีใบหน้า" if status == "noface" else "เก็บ", len(scan.faces), len(faces), top, f"ตัดใบหน้าเบลอ {dropped} ใบ" if dropped else "")
                if min_sharp and not analyze and not a.force and withface == 80 and cnt["blur"] * 100 / withface > max_blur_pct:
                    report.close()
                    sys.exit(f"❌ หยุด: รูป 80 รูปแรกที่มีใบหน้า ถูกตัดเพราะเบลอ {cnt['blur']} รูป ({cnt['blur'] * 100 / withface:.0f}% > {max_blur_pct:g}%) สูงผิดปกติ — น่าจะตั้ง --min-sharp {min_sharp:g} สูงไป\n"
                             f"   ลอง --analyze 200 ดูการกระจายค่าความคมก่อน แล้วปรับ --min-sharp (ถ้าแน่ใจว่าถูกแล้วใส่ --force)\n   (ถ้า checkpoint ถูกบันทึกไปแล้ว ให้รันใหม่ด้วย --rescan-skipped)")
                if len(batch_names) >= a.checkpoint:
                    flush()
                if done % 25 == 0:
                    rate = done / (time.time() - t0)
                    print(f"  {done}/{len(new)} รูป | {rate:.1f} รูป/วินาที | เหลือราว {int((len(new) - done) / max(rate, 1e-6) / 60)} นาที | โหลดพลาด {cnt['failed']}", flush=True)
    report.close()
    if analyze:
        _print_analysis(scans)
        print(f"\n(โหมด --analyze: ไม่ได้เขียนไฟล์ฐานข้อมูล)" + (f" รายงานอยู่ที่ {a.report}" if getattr(a, "report", None) else ""))
        return
    flush()
    print(f"เสร็จ: เก็บ {cnt['kept'] + cnt['noface']:,} รูป ({cnt['faces']:,} ใบหน้า, ไม่พบใบหน้า {cnt['noface']:,}) | ตัดใบหน้าเบลอเพิ่มจากรูปที่ยังเก็บ {cnt['faces_dropped']:,} ใบ")
    print(f"      ข้ามเพราะเบลอ {cnt['blur']:,} รูป | ข้ามเพราะซ้ำ {cnt['dup'] + len(new_md5):,} รูป (ไฟล์เหมือนเป๊ะ {len(new_md5):,} + หน้าตาเหมือน {cnt['dup']:,}) | ดาวน์โหลดพลาด {cnt['failed']} | ฐานข้อมูลตอนนี้ {len(db['names']):,} รูป")
    if getattr(a, "report", None):
        print(f"      รายงานรูปที่ถูกข้าม/เก็บ (มีลิงก์ให้ตรวจ): {a.report}")
    if cnt["failed"]:
        print(f"⚠️ มี {cnt['failed']} รูปที่ดาวน์โหลดไม่สำเร็จ (ยังไม่ถูกบันทึก) — รันคำสั่งเดิมซ้ำ" + (" พร้อม --resume" if is_rebuild else "") + " เพื่อลองรูปเหล่านั้นใหม่ · สาเหตุอยู่ในคอลัมน์หมายเหตุของไฟล์รายงาน (--report)")
    if is_rebuild:
        print(f"ขั้นต่อไป: python build_index.py info --emb {a.emb}   → ตรวจจำนวน แล้ว  python build_index.py upload --emb {a.emb}   แล้วกดปุ่ม “โหลดฐานข้อมูลใบหน้าใหม่” ในหน้าแอดมิน")
        print("           (อยากให้ไฟล์ในเครื่องเป็นชุดใหม่ด้วย: python build_index.py pull --emb data/embeddings.npz — ไฟล์เดิมจะถูกสำรองให้อัตโนมัติ)")
    else:
        print("ขั้นต่อไป: python build_index.py upload --emb", a.emb, " แล้วกดปุ่ม “โหลดฐานข้อมูลใบหน้าใหม่” ในหน้าแอดมิน")


def cmd_rebuild(a, **kw):
    """สร้างไฟล์ใหม่ทั้งชุด (เริ่มจากว่าง) โดยใช้ตัวกรองเบลอ/ซ้ำ — ไม่แตะ data/embeddings.npz เดิม"""
    if os.path.exists(a.emb) and os.path.getsize(a.emb) > 0 and not a.resume and not a.analyze and not a.dry_run:
        sys.exit(f"❌ {a.emb} มีอยู่แล้ว — ถ้าเป็นไฟล์ที่ค้างจากการ rebuild ครั้งก่อน ให้ใส่ --resume เพื่อทำต่อ; ถ้าอยากเริ่มใหม่ให้ลบไฟล์นั้นก่อน (หรือใช้ --emb ชื่ออื่น)")
    if a.analyze and not os.path.exists(a.emb):
        pass                                                     # วิเคราะห์ตัวอย่างจากทั้งโฟลเดอร์ (ฐานข้อมูลว่าง) ไม่สร้างไฟล์
    return cmd_sync(a, **kw)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("info", "remove", "sync", "rebuild", "upload", "pull"):
        s = sub.add_parser(name)
        s.add_argument("--emb", default="data/embeddings.new.npz" if name == "rebuild" else "data/embeddings.npz")
        s.add_argument("--model", default=os.getenv("MODEL_NAME", "buffalo_sc"))
        if name not in ("info", "pull"):
            s.add_argument("--dry-run", action="store_true")
        if name == "remove":
            s.add_argument("--ids", nargs="*"); s.add_argument("--file")
        if name in ("sync", "rebuild"):
            s.add_argument("--folder", required=True)
            s.add_argument("--api-key", default=os.getenv("GOOGLE_API_KEY"))
            s.add_argument("--token", default=os.getenv("GOOGLE_ACCESS_TOKEN"))
            s.add_argument("--exclude-file")
            s.add_argument("--det-size", type=int, default=640)
            s.add_argument("--max-side", type=int, default=1600)
            s.add_argument("--workers", type=int, default=2)
            s.add_argument("--checkpoint", type=int, default=300)
            s.add_argument("--limit", type=int, default=0, help="โหมดทดสอบ: เพิ่มแค่ N รูปแรก และไม่ตัดรูปใดออก")
            s.add_argument("--max-purge-pct", type=float, default=20)
            s.add_argument("--force", action="store_true")
            s.add_argument("--min-sharp", type=float, default=40, help="ใบหน้าที่ความคมต่ำกว่านี้ถือว่าเบลอ ไม่เก็บ (0 = ไม่กรองเบลอ)")
            s.add_argument("--no-dedupe", dest="dedupe", action="store_false", help="ไม่กรองรูปซ้ำ")
            s.add_argument("--dup-dist", type=int, default=8, help="รูปที่ dHash ต่างกันไม่เกินกี่บิต (จาก 256) ถือว่าเป็นรูปเดียวกัน")
            s.add_argument("--max-blur-pct", type=float, default=40, help="ถ้า 80 รูปแรกที่มีใบหน้าถูกตัดเพราะเบลอเกินกี่ %% ให้หยุดเตือน (กันตั้งค่าสูงเกิน)")
            s.add_argument("--analyze", type=int, default=0, metavar="N", help="สุ่มวิเคราะห์ N รูปแล้วสรุปการกระจายความคม — ไม่เขียนไฟล์ฐานข้อมูล")
            s.add_argument("--rescan-skipped", action="store_true", help="ตัดสินรูปที่เคยถูกข้าม (เบลอ/ซ้ำ) ใหม่ตามเกณฑ์ปัจจุบัน")
            s.add_argument("--report", default="data/quality-report.csv" if name == "rebuild" else None, help="ไฟล์รายงาน CSV รายรูป (มีลิงก์ Drive ให้ตรวจ)")
        if name == "rebuild":
            s.add_argument("--resume", action="store_true", help="ทำต่อจากไฟล์ที่ค้างจาก rebuild ครั้งก่อน")
    a = p.parse_args(argv)
    if a.cmd in ("sync", "rebuild") and not (a.api_key or a.token):
        sys.exit("ต้องระบุ --api-key (หรือ --token) สำหรับอ่าน Drive")
    {"info": cmd_info, "remove": cmd_remove, "sync": cmd_sync, "rebuild": cmd_rebuild, "upload": cmd_upload, "pull": cmd_pull}[a.cmd](a)


if __name__ == "__main__":
    main()