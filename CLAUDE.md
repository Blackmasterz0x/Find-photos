# STSS STUDIO — ไฟล์ส่งต่องานให้ Claude Code

ไฟล์นี้สรุปสิ่งที่ต้องรู้ก่อนแตะโปรเจกต์นี้ (เขียนจากแชตที่ทำระบบนี้มา) · เจ้าของโปรเจกต์พูดภาษาไทย → **ตอบเป็นภาษาไทย**

## ระบบนี้คืออะไร
เว็บค้นหารูปจากใบหน้า (โรงเรียน) `www.stss.space`
- Backend: FastAPI (`main.py`) + InsightFace `buffalo_sc` (onnxruntime CPU) รันบน **Render แบบ Docker** (`Dockerfile`, Python 3.10 — เขียนโค้ดให้รันบน 3.10 ได้เสมอ เช่น `datetime.fromisoformat` อ่านเศษวินาทีบางแบบไม่ได้ จึงมี `th_time()` เขียนเอง)
- รูปจริงอยู่ใน **Google Drive** (แสดงผ่าน `drive.google.com/thumbnail?id=…`)
- **ข้อมูลทั้งหมดอยู่ใน Supabase** (ตั้งแต่ 2026-12-19; เดิมใช้ Google Sheet + Apps Script) คุยผ่าน REST ด้วย `supa.py` (ใช้แค่ `urllib` ไม่ต้องมีไลบรารีเพิ่ม):
  - ตาราง `search_logs` (ประวัติค้นหา มี IP → ลบเองเมื่อเก่ากว่า `SEARCH_LOG_DAYS`=90) · `admin_logs` (บันทึกแอดมิน) · `hidden_photos` (รูปที่แอดมินสั่งซ่อน) · `admin_faces` (ใบหน้าแอดมิน = ข้อมูลชีวมิติ)
  - Storage bucket `stss-data` (private) เก็บ `embeddings.npz` (int8, ~12,483 รูป / 43,590 ใบหน้า ~16 MB) — เซิร์ฟเวอร์โหลดตอนเริ่มระบบ สำรองด้วย `EMB_URL` แล้วไฟล์ในเครื่อง
  - ทุกตารางเปิด RLS ไม่มี policy (เฉพาะ service_role ของเซิร์ฟเวอร์เข้าถึงได้) — สคีมาอยู่ใน `supabase_schema.sql`
- การค้นหาใบหน้า **ยังทำในหน่วยความจำด้วย numpy** (ตั้งใจ: ไม่ใช้ pgvector เพราะหน่วงต่อคำขอมากกว่า) Supabase ล่ม = ค้นหายังใช้ได้
- เว็บแอดมิน (`admin.html`) **แยกคนละโดเมน** ไม่ได้ถูกเสิร์ฟจาก `main.py` และไม่ลิงก์จากหน้าหลัก → เรียก API ข้ามโดเมน (`const API` ใน admin.html + `ALLOWED_ORIGINS` บน Render) · ไม่คุยกับ Supabase ตรง
- ลบไฟล์ใน Drive (ไม่บังคับ): `apps_script_drive.gs` ตัวเล็ก ทำได้แค่ย้ายเข้าถังขยะ (`DRIVE_SCRIPT_URL` + `DRIVE_SCRIPT_KEY` คนละกุญแจกับ `ADMIN_KEY`)

## ไฟล์
| ไฟล์ | หน้าที่ | อยู่ในอิมเมจ Render |
|---|---|---|
| `main.py` | API ทั้งหมด: `/healthz` `/api/info` `/api/search` `/api/broken` `/api/admin/{login,face,audit,stats,hidden,hide,history,unhide,unhide_auto,reload,auditlog}` | ใช่ |
| `supa.py` | ตัวเชื่อม Supabase (REST + Storage) — select/select_all/count/insert(upsert)/update/delete/storage_* | ใช่ |
| `index.html` | หน้าเว็บหลัก (ไฟล์เดียว) | ใช่ |
| `admin.html` | หน้าแอดมิน (ไฟล์เดียว) | ไม่ (`.dockerignore`) |
| `supabase_schema.sql` | ตาราง + bucket (รันใน SQL Editor ได้ซ้ำ) | ไม่ |
| `apps_script_drive.gs` | Apps Script ตัวเล็ก (trash อย่างเดียว) | ไม่ |
| `build_index.py` | สร้าง/ต่อ/ลบรูปใน `embeddings.npz` + `upload`/`pull` กับ Supabase Storage | ไม่ |
| `enroll_admin.py` | ลงทะเบียน/ตรวจใบหน้าแอดมิน (`add/list/who/remove/push/export-env`) เขียนตาราง `admin_faces` ถ้าตั้ง env Supabase ไม่งั้นใช้ไฟล์ | ไม่ |
| `migrate_from_sheet.py` | ย้ายข้อมูลจากชีตเดิม (รูปที่อนุมัติลบ/ประวัติ/บันทึก) ขึ้น Supabase | ไม่ |
| `archive/delete-request-v1/` | **ระบบขอลบรูปแบบเดิม (ถอดออกแล้ว แต่เก็บไว้เผื่อนำกลับมา)** — ดู README ในโฟลเดอร์นั้น | ไม่ |
| `README.md` / `UPDATE.md` | คู่มือติดตั้งทีละขั้น / สรุปแต่ละรอบ | ไม่ |

## กลไกสำคัญที่ต้องไม่ทำพัง
- **รูปที่ถูกซ่อน** = 2 กลุ่ม: `GONE_AUTO` (ระบบตรวจเจอว่า Drive เปิดไม่ได้ เก็บเฉพาะใน `data/gone.json` ไม่ลง DB — กันความผิดพลาดค้างถาวร) และ `GONE_MANUAL` (แอดมินสั่ง เก็บในตาราง `hidden_photos`, สำรอง `gone.json`) → รวมเป็นหน้ากาก `ix["hide"]` · `load_hidden()` อ่านตารางใหม่ทุก `HIDDEN_REFRESH_SEC` (300) จาก `maintenance()` · **อ่านตารางไม่ได้ = ห้ามล้างรายการเดิม**
- **ซ่อนอัตโนมัติ** (`/api/broken`): ตรวจจากเซิร์ฟเวอร์ 2 รอบ + สุ่มรูปอื่นเทียบว่า Google ยังตอบปกติ + เบรก `AUTOHIDE_MAX_PER_HOUR` (30) · `/api/admin/unhide_auto` คืนทั้งหมด · ปิดด้วย `AUTOHIDE_BROKEN=0` · ทุกครั้งที่ซ่อนจดลง `admin_logs` (ผู้กระทำ "ระบบ")
- **ล็อกอินแอดมิน 2 ขั้น**: `POST /api/admin/login` (รหัส = `ADMIN_KEY`) → pre-token 5 นาที → `POST /api/admin/face` (สแกนหน้า เทียบ `admin_faces`; ทางสำรอง env `ADMIN_FACES`/`admins.json` เมื่อตารางว่าง) → session token (header `X-Admin-Token`) · ยังไม่มีใครลงทะเบียน = รหัสผ่านอย่างเดียว · **fail closed**: `ADMINS_STATE["loaded"]` เป็น False (ยังไม่โหลด/อ่าน Supabase ไม่ได้ตอนเริ่ม) หรือ `broken` → `face_required()` เป็น True และ login ตอบ 503 · ถ้าเคยโหลดสำเร็จแล้วรีโหลดล่ม ใช้ชุดเดิมต่อ · maintenance ลองใหม่ทุก 120 วิ · ผิด 10 ครั้ง/10 นาที/IP → 429
- **เขียนฐานข้อมูลเป็นชุดเบื้องหลัง**: `BatchWriter` (คิว + thread, ชุดละ ≤50 แถว/1.5 วิ, 4xx → ส่งทีละแถว ไม่ให้แถวเสียแถวเดียวทำชุดหาย) ใช้กับ `SEARCHLOG` (→ `search_logs`) และ `AUDIT` (→ `admin_logs`) · `AUDIT_BUF` + `data/admin_log.jsonl` เป็นสำรอง
- `admin_hide` คืน `saved:false` + `save_error` เมื่อบันทึกลง Supabase ไม่สำเร็จ (รูปถูกซ่อนในหน่วยความจำเท่านั้น) และหน้าแอดมินต้องเตือน · `admin_unhide` ล้มเหลว = 502 และรูปยังซ่อนอยู่
- ตัวแปรสภาพแวดล้อม (ชื่ออย่างเดียว ค่าอยู่บน Render): `SUPABASE_URL` `SUPABASE_SERVICE_KEY` (`SUPABASE_BUCKET` `SUPABASE_EMB_PATH`) `ADMIN_KEY` `ADMIN_NAME` `ADMIN_FACES` `ADMIN_REQUIRE_FACE` `ADMIN_SESSION_HOURS` `ADMIN_FACE_MIN_SIM` `TOKEN_SECRET` `ALLOWED_ORIGINS` `DRIVE_SCRIPT_URL` `DRIVE_SCRIPT_KEY` `SEARCH_LOG_DAYS` `HIDDEN_REFRESH_SEC` `EMB_URL` `AUTOHIDE_BROKEN` `AUTOHIDE_MAX_PER_HOUR` `KEEPALIVE` `RATE_PER_MIN` ฯลฯ (ตารางเต็มใน README ข้อ 7) · **เลิกใช้แล้ว**: `SHEET_LOG_URL` `DELETE_SHEET_URL` `REMOVED_URL` `REMOVED_REFRESH_SEC` `NOTIFY_WEBHOOK_URL` `DELETE_MIN_SIM` `DELETE_RATE`
- กุญแจ Supabase: ส่งหัว `apikey` เสมอ ส่ง `Authorization: Bearer` เฉพาะเมื่อกุญแจขึ้นต้น `eyJ` (service_role แบบเดิมเป็น JWT) — กุญแจใหม่ `sb_secret_…` ไม่ใช่ JWT ห้ามส่งใน Authorization · Supabase ตัดผลที่ 1,000 แถวต่อคำขอ → ใช้ `select_all` (แบ่งหน้า) เมื่อต้องการครบ
- เจ้าของใช้บอทภายนอกยิง `/healthz` ทุก 10 นาที → `KEEPALIVE=0`

## ระบบขอลบรูป (ถอดออกแล้ว — 2026-12-19)
เจ้าของสั่งเอาออก (ผู้ใช้ขอลบรูปเองในเว็บ → แอดมินอนุมัติ/ปฏิเสธ) และสั่งให้ **เก็บไว้เผื่อนำกลับมา** → โค้ดเดิมทั้งชุดอยู่ใน `archive/delete-request-v1/` (มี README อธิบายการทำงานและวิธีนำกลับมา — ของเดิมผูกกับ Google Sheet ต้องเขียนใหม่ให้ใช้ Supabase ไม่ใช่แค่ copy กลับ) · ตอนนี้ผู้ขอให้นำรูปออกต้องติดต่อทีม (ข้อกำหนดในหน้าเว็บข้อ 4/6) แล้วแอดมินสั่งซ่อนด้วยรหัสรูป (README ข้อ 12) · **ห้ามเอาโค้ดจาก archive กลับเข้าโค้ดหลักโดยไม่ได้รับคำสั่ง**

## ข้อห้าม / ความปลอดภัย
- `data/embeddings.npz`, `admins.json`, `admin-faces/*.jpg`, ตาราง `admin_faces` คือข้อมูลใบหน้า: **ห้ามพิมพ์เนื้อหา ห้ามแปะในแชต/PR/issue ห้าม push ขึ้น repo สาธารณะ** (ใช้ repo ส่วนตัวเท่านั้น) · ห้ามเอา `admins.json` ตัวอย่างในเครื่องไปทับของจริงของเจ้าของ
- ห้ามใส่ค่า `ADMIN_KEY`, `SUPABASE_SERVICE_KEY`, `DRIVE_SCRIPT_KEY`, URL ของ Apps Script, token ลงในโค้ด/commit/แชต · **`SUPABASE_SERVICE_KEY` ข้าม RLS ได้ทุกอย่าง ใช้ฝั่งเซิร์ฟเวอร์เท่านั้น ห้ามอยู่ในหน้าเว็บ**
- รหัสผ่านทดลอง `adminxkhetnxkon_` เป็นค่าสาธารณะ ต้องเปลี่ยน `ADMIN_KEY` ก่อนใช้จริง (ชื่อนี้ถูกเขียนลง `admin_logs` ตอนเข้าด้วยรหัสผ่านอย่างเดียว)
- สแกนหน้าแอดมิน **ไม่มี liveness** (รูปถ่ายอาจหลอกได้) จึงต้องมีรหัสผ่านเป็นชั้นแรกเสมอ
- ห้ามรัน `build_index.py` / `enroll_admin.py` / `migrate_from_sheet.py` กับข้อมูลจริงโดยไม่ถามเจ้าของก่อน (สำรองไฟล์ให้ แต่ยังควรถาม) · `build_index.py upload` ทับไฟล์บน Storage ที่เว็บใช้อยู่
- ข้อกำหนดและเงื่อนไข (PDPA) ใน `index.html` บอกว่าเก็บสถิติ: เวลา ผลค้นหา จำนวนรูปที่พบ IP — ถ้าเปลี่ยนสิ่งที่เก็บ ต้องแก้ข้อความนั้นด้วย (ข้อ 4 ถูกเขียนใหม่เมื่อถอดระบบขอลบ ควรให้เจ้าของตรวจ)

## วิธีทำงานกับเจ้าของ
- สั่งงานเป็น **ขั้นตอนสั้น ๆ เรียงลำดับ ภาษาไทย 1 คำสั่งต่อ 1 กล่อง** · ส่งเฉพาะไฟล์ที่เปลี่ยน ไม่ส่งทั้งโปรเจกต์
- แก้เสร็จต้อง **ทดสอบจริง** ก่อนบอกว่าเสร็จ และแยกให้ชัดว่า “ทดสอบแล้ว” กับ “ยังไม่ได้ทดสอบกับของจริง” (Supabase/Render/Drive/กล้องจริง)
- วิธีทดสอบที่ใช้มา (สคริปต์ทดสอบอยู่นอก repo): stub โมดูล `fastapi`/`insightface` แล้วเรียกฟังก์ชัน endpoint จริงของ `main.py` กับ `embeddings.npz` จริง · **Supabase จำลองเป็น HTTP server** (PostgREST + Storage: เพดาน 1,000 แถว, `Content-Range`, upsert, ตรวจ NOT NULL/คอลัมน์ผิด, ฉีดความล้มเหลว 5xx) · หน้าเว็บทดสอบด้วย Playwright Chromium (กล้องปลอม `--use-fake-device-for-media-stream --use-fake-ui-for-media-stream`) โดยเสิร์ฟ `admin.html` คนละ origin กับ API · รันซ้ำบน Python 3.10 ด้วย (เวอร์ชันของ Docker)
- ไฟล์ HTML เป็นไฟล์เดียวจบ (CSS/JS อยู่ในไฟล์) · ธีม 3 แบบ (`dark` / `light` / `pink`) ใช้ตัวแปร CSS ผ่าน `data-theme` · หน้าหลักมีลิงก์ Facebook/Instagram ของ STSS STUDIO อยู่ อย่าลบ

## สถานะล่าสุด (2026-12-19)
- ย้ายทั้งระบบไป Supabase + รื้อระบบแอดมิน + ถอดระบบขอลบรูป (ดู `UPDATE.md` บนสุด) — **ทดสอบกับ Supabase/Render ของจริงยังไม่ได้**
- **ปัญหาที่ยังเปิดอยู่**: เจ้าของแจ้งว่าค้นหาแล้ว “ไม่ขึ้นภาพเลย เหมือนฐานข้อมูลพัง” — **ยังไม่ทราบสาเหตุ** (ยังไม่เคยเห็น Logs/`/api/info` ของจริง; การย้ายไป Supabase ไม่ได้แก้เรื่องนี้โดยตรง) ลำดับตรวจ: ① `https://www.stss.space/api/info` (`ready`, `photos`) ② Logs Render หา `⚠️`, `❌`, `[broken]`, `[hidden]` และบรรทัด `พร้อมใช้งาน … ที่มาไฟล์: …` ③ หน้าแอดมินแท็บ “รูปที่ถูกซ่อน” (มี “ระบบซ่อนเอง” เยอะไหม) ④ เปิดลิงก์ thumbnail ของ Drive ตรง ๆ ว่าขึ้นไหม (โฟลเดอร์ต้องแชร์ “ทุกคนที่มีลิงก์”) ⑤ `requirements.txt` ในเครื่องเคยมีข้อความ `pip install` ติดต่อท้ายบรรทัด `insightface==0.7.3` ทำให้ build พัง — ตรวจว่าแก้แล้ว
- งานค้างฝั่งเจ้าของ: รัน `supabase_schema.sql` · ตั้ง env บน Render · `build_index.py upload` · `migrate_from_sheet.py` (ก่อนสลับ) · ลงทะเบียน/ย้ายใบหน้าแอดมิน · `git rm apps_script.gs admins.json` · เปลี่ยน `ADMIN_KEY` · ลบไฟล์ขยะ `26.3` ใน Codespaces
