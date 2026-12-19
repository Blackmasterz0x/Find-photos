# STSS STUDIO — ไฟล์ส่งต่องานให้ Claude Code

ไฟล์นี้สรุปสิ่งที่ต้องรู้ก่อนแตะโปรเจกต์นี้ (เขียนจากแชตที่ทำระบบนี้มา) · เจ้าของโปรเจกต์พูดภาษาไทย → **ตอบเป็นภาษาไทย**

## ระบบนี้คืออะไร
เว็บค้นหารูปจากใบหน้า (โรงเรียน) `www.stss.space`
- Backend: FastAPI (`main.py`) + InsightFace `buffalo_sc` (onnxruntime CPU) รันบน **Render แบบ Docker** (`Dockerfile`)
- รูปจริงอยู่ใน **Google Drive** (แสดงผ่าน `drive.google.com/thumbnail?id=…`) · ฐานข้อมูลใบหน้า = `data/embeddings.npz` (int8, ประมาณ 12,483 รูป / 43,590 ใบหน้า)
- คำขอลบรูป / ประวัติค้นหา / บันทึกแอดมิน เก็บใน **Google Sheet** ผ่าน Apps Script (`apps_script.gs`)
- เว็บแอดมิน (`admin.html`) **แยกคนละโดเมน** ไม่ได้ถูกเสิร์ฟจาก `main.py` และไม่ลิงก์จากหน้าหลัก → เรียก API ข้ามโดเมน (`const API` ใน admin.html + `ALLOWED_ORIGINS` บน Render)

## ไฟล์
| ไฟล์ | หน้าที่ | อยู่ในอิมเมจ Render |
|---|---|---|
| `main.py` | API ทั้งหมด: ค้นหา, ขอลบ, แอดมิน, audit | ใช่ |
| `index.html` | หน้าเว็บหลัก (ไฟล์เดียว) | ใช่ |
| `admin.html` | หน้าแอดมิน (ไฟล์เดียว) | ไม่ (`.dockerignore`) |
| `apps_script.gs` | โค้ด Apps Script (วางในชีตเอง) | ไม่ |
| `build_index.py` | สร้าง/ต่อ/ลบรูปใน `embeddings.npz` | ไม่ |
| `enroll_admin.py` | ลงทะเบียน/ตรวจใบหน้าแอดมิน (`add/list/who/remove/export-env`) | ไม่ |
| `admins.json` | ใบหน้าแอดมิน (**ข้อมูลชีวมิติ**) | ใช่ |
| `README.md` / `UPDATE.md` | คู่มือติดตั้งทีละขั้น / สรุปแต่ละรอบ | ไม่ |

## กลไกสำคัญที่ต้องไม่ทำพัง
- **รูปที่ถูกซ่อน** = 3 กลุ่ม: `GONE_AUTO` (ระบบตรวจเจอว่า Drive เปิดไม่ได้, เก็บใน `data/gone.json`), `GONE_REMOTE` (ชีตอนุมัติลบ, ดึงจาก `REMOVED_URL`), `GONE_MANUAL` (แอดมินสั่ง) → รวมเป็นหน้ากาก `ix["hide"]`, ผลค้นหาไม่คืนรูปที่ถูกซ่อน (ไม่ให้เหลือช่อง “?”)
- **ซ่อนอัตโนมัติ** (`/api/broken`): ตรวจจากเซิร์ฟเวอร์ 2 รอบ + สุ่มรูปอื่นเทียบว่า Google ยังตอบปกติ (`drive_reachable`) + เบรก `AUTOHIDE_MAX_PER_HOUR` (ค่าเริ่มต้น 30) · แอดมินกด “คืนรูปที่ระบบซ่อนอัตโนมัติทั้งหมด” ได้ (`/api/admin/unhide_auto`) · ปิดทั้งระบบด้วย `AUTOHIDE_BROKEN=0`
- **ล็อกอินแอดมิน 2 ขั้น**: `POST /api/admin/login` (รหัส = `ADMIN_KEY`) → pre-token 5 นาที → `POST /api/admin/face` (สแกนหน้า เทียบ `admins.json`/`ADMIN_FACES`) → session token (header `X-Admin-Token`) · ยังไม่มีใครลงทะเบียนใบหน้า = เข้าด้วยรหัสผ่านอย่างเดียว · ไฟล์ใบหน้าพัง = ปิดประตู (503) ไม่ถอยไปใช้รหัสผ่านเฉย ๆ · ผิด 10 ครั้ง/10 นาที/IP → 429
- **Audit**: ทุกการกระทำแอดมินเข้าคิว → POST ไป Apps Script (`type:"admin_log"`, ใส่ `key`) → แท็บ `AdminLog`; สำรอง `data/admin_log.jsonl`
- ตัวแปรสภาพแวดล้อม (ชื่ออย่างเดียว ค่าอยู่บน Render): `ADMIN_KEY` `ADMIN_NAME` `ADMIN_FACES` `ADMIN_REQUIRE_FACE` `ADMIN_SESSION_HOURS` `ADMIN_FACE_MIN_SIM` `TOKEN_SECRET` `ALLOWED_ORIGINS` `DELETE_SHEET_URL` `SHEET_LOG_URL` `REMOVED_URL` `EMB_URL` `NOTIFY_WEBHOOK_URL` `AUTOHIDE_BROKEN` `AUTOHIDE_MAX_PER_HOUR` `KEEPALIVE` `RATE_PER_MIN` ฯลฯ (ตารางเต็มใน README ข้อ 7)
- เจ้าของใช้บอทภายนอกยิง `/healthz` ทุก 10 นาที → `KEEPALIVE=0`

## ข้อห้าม / ความปลอดภัย
- `data/embeddings.npz`, `admins.json`, `admin-faces/*.jpg` คือข้อมูลใบหน้า: **ห้ามพิมพ์เนื้อหา ห้ามแปะในแชต/PR/issue ห้าม push ขึ้น repo สาธารณะ** (ใช้ repo ส่วนตัวเท่านั้น)
- ห้ามใส่ค่า `ADMIN_KEY`, URL ของ Apps Script, webhook, token ลงในโค้ด/commit/แชต
- รหัสผ่านทดลอง `adminxkhetnxkon_` เป็นค่าสาธารณะ ต้องเปลี่ยน `ADMIN_KEY` ก่อนใช้จริง (ชื่อนี้ถูกเขียนลง `AdminLog` ในชีต)
- สแกนหน้าแอดมิน **ไม่มี liveness** (รูปถ่ายอาจหลอกได้) จึงต้องมีรหัสผ่านเป็นชั้นแรกเสมอ
- ห้ามรัน `build_index.py` / `enroll_admin.py` ทับไฟล์จริงโดยไม่ถามเจ้าของก่อน (สองตัวนี้ทำสำเนาสำรองให้ แต่ยังควรถาม)

## วิธีทำงานกับเจ้าของ
- สั่งงานเป็น **ขั้นตอนสั้น ๆ เรียงลำดับ ภาษาไทย 1 คำสั่งต่อ 1 กล่อง** · ส่งเฉพาะไฟล์ที่เปลี่ยน ไม่ส่งทั้งโปรเจกต์
- แก้เสร็จต้อง **ทดสอบจริง** ก่อนบอกว่าเสร็จ และแยกให้ชัดว่า “ทดสอบแล้ว” กับ “ยังไม่ได้ทดสอบกับของจริง” (Render/Drive/Apps Script/กล้องจริง)
- วิธีทดสอบที่ใช้มา (สคริปต์ทดสอบเดิมอยู่นอก repo): stub โมดูล `fastapi`/`insightface` แล้วเรียกฟังก์ชัน endpoint จริงของ `main.py` กับ `embeddings.npz` จริง · Apps Script จำลองเป็น HTTP server (GET+POST) · หน้าเว็บทดสอบด้วย Playwright Chromium (กล้องปลอม `--use-fake-device-for-media-stream --use-fake-ui-for-media-stream`) โดยเสิร์ฟ `admin.html` คนละ origin กับ API
- ไฟล์ HTML เป็นไฟล์เดียวจบ (CSS/JS อยู่ในไฟล์) · ธีม 3 แบบ (`dark` / `light` / `pink`) ใช้ตัวแปร CSS ผ่าน `data-theme` · หน้าหลักมีลิงก์ Facebook/Instagram ของ STSS STUDIO อยู่ อย่าลบ

## สถานะล่าสุด (2026-12-19)
- ลบ “จุดลากหาง” ของแสงตามเมาส์แล้ว เหลือเงาวงกลมด้านหลัง (`.cg`) ทั้งสองหน้า
- เพิ่มตัวกันซ่อนรูปมั่ว + ปุ่มคืนรูปทั้งหมด (ดู `UPDATE.md` บนสุด)
- **ปัญหาที่ยังเปิดอยู่**: เจ้าของแจ้งว่าค้นหาแล้ว “ไม่ขึ้นภาพเลย เหมือนฐานข้อมูลพัง” — **ยังไม่ทราบสาเหตุ** (ยังไม่เคยเห็น Logs/`/api/info` ของจริง) ลำดับตรวจ: ① `https://www.stss.space/api/info` (`ready`, `photos`) ② Logs Render หา `⚠️ ไม่พบ data/embeddings.npz`, `❌`, `[broken]`, `[removed]` ③ หน้าแอดมินแท็บ “รูปที่ถูกซ่อน” (มี “ระบบซ่อนเอง” เยอะไหม) ④ เปิดลิงก์ thumbnail ของ Drive ตรง ๆ ว่าขึ้นไหม (โฟลเดอร์ต้องแชร์ “ทุกคนที่มีลิงก์”) ⑤ `requirements.txt` ในเครื่องเคยมีข้อความ `pip install` ติดต่อท้ายบรรทัด `insightface==0.7.3` ทำให้ build พัง — ตรวจว่าแก้แล้ว
- ในโฟลเดอร์ Codespaces มีไฟล์ขยะชื่อ `26.3` (ไม่ใช่ของระบบ) ลบได้
