-- ════════════════════════════════════════════════════════════════════
-- STSS STUDIO — ตารางทั้งหมดบน Supabase
-- วิธีใช้: Supabase → SQL Editor → New query → วางไฟล์นี้ทั้งไฟล์ → Run (รันซ้ำได้ ไม่ทำข้อมูลเดิมหาย)
-- ความปลอดภัย: เปิด RLS ทุกตารางและ "ไม่สร้าง policy" = กุญแจ anon/public อ่านเขียนไม่ได้เลย
--             มีแต่เซิร์ฟเวอร์บน Render (ใช้ service_role key) ที่เข้าถึงได้ — ห้ามเอา service_role key ไปใส่ในหน้าเว็บ
-- ════════════════════════════════════════════════════════════════════

-- 1) ประวัติการค้นหา ─────────────────────────────────────────────────
create table if not exists public.search_logs (
  id         bigint generated always as identity primary key,
  created_at timestamptz not null default now(),
  ip         text,
  threshold  numeric,
  outcome    text,
  faces      int,
  matches    int,
  ms         int
);
create index if not exists search_logs_time_idx on public.search_logs (created_at desc);

-- 2) บันทึกการใช้งานแอดมิน ───────────────────────────────────────────
create table if not exists public.admin_logs (
  id         bigint generated always as identity primary key,
  created_at timestamptz not null default now(),
  admin      text,
  ip         text,
  action     text,
  detail     text,
  result     text
);
create index if not exists admin_logs_time_idx on public.admin_logs (created_at desc);

-- 3) รูปที่แอดมินสั่งซ่อนถาวร (ใส่รหัสรูปในตารางนี้ตรง ๆ จาก Supabase ก็ได้ เซิร์ฟเวอร์จะอ่านรอบถัดไป) ──
create table if not exists public.hidden_photos (
  photo_id   text primary key,                                -- รหัสไฟล์ใน Google Drive
  trashed    boolean     not null default false,              -- true = ย้ายไฟล์ใน Drive เข้าถังขยะแล้วด้วย
  by_admin   text,
  created_at timestamptz not null default now()
);

-- 4) ใบหน้าแอดมิน (ข้อมูลชีวมิติ — ห้ามเปิดให้ใครอ่านนอกจากเซิร์ฟเวอร์) ──
create table if not exists public.admin_faces (
  id         text primary key,                                -- รหัสสั้น ๆ เช่น a1
  name       text        not null,                            -- ชื่อที่หน้าแอดมินแสดง และที่บันทึกลง admin_logs
  role       text        not null default '',
  note       text        not null default '',
  added      text        not null default '',                 -- วันที่ลงทะเบียน (ข้อความ YYYY-MM-DD)
  embeddings jsonb       not null,                            -- รายการเวกเตอร์ 512 ค่า 1 รูป = 1 เวกเตอร์ (เหมือน admins.json)
  created_at timestamptz not null default now()
);

-- 5) ประกาศ / อัปเดตล่าสุด (แอดมินพิมพ์เองในหน้าแอดมิน → ขึ้นการ์ด "อัปเดตล่าสุด" บนเว็บหลัก) ──
create table if not exists public.announcements (
  id         bigint generated always as identity primary key,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now(),
  title      text        not null,                            -- หัวข้อ เช่น "กิจกรรมกีฬาสี 67 เพิ่มรูปแล้ว"
  body       text        not null default '',                 -- รายละเอียด (ไม่บังคับ)
  kind       text        not null default 'photos',           -- photos = เพิ่มรูปแล้ว | news = ข่าวสาร | update = ปรับปรุงระบบ | notice = แจ้งให้ทราบ
  event_date date,                                            -- วันที่ของกิจกรรม/ประกาศ (ไม่ใส่ = ใช้วันที่สร้าง)
  pinned     boolean     not null default false,              -- ปักหมุดไว้บนสุด
  published  boolean     not null default true,               -- false = ซ่อนไว้ (ยังไม่ขึ้นเว็บ)
  created_by text
);
create index if not exists announcements_time_idx on public.announcements (created_at desc);

-- 5.1) รูปโปรไฟล์แอดมิน (แอดมินอัปโหลดเองในหน้าแอดมิน — เป็นข้อมูลส่วนบุคคล เห็นได้เฉพาะแอดมินที่ล็อกอิน)
create table if not exists public.admin_profiles (
  id         text primary key,                                -- = id แอดมิน (admin_faces.id) · เข้าด้วยรหัสผ่านอย่างเดียวใช้ '_pw'
  name       text,
  avatar     text        not null default '',                 -- รูป JPEG 256×256 เป็น data-URL (เซิร์ฟเวอร์ย่อ/ตัด metadata ให้เอง)
  updated_at timestamptz not null default now()
);

-- ── ความปลอดภัย: เปิด RLS + ถอนสิทธิ์ anon/authenticated ──
alter table public.search_logs   enable row level security;
alter table public.admin_logs    enable row level security;
alter table public.hidden_photos enable row level security;
alter table public.admin_faces   enable row level security;
alter table public.announcements enable row level security;
alter table public.admin_profiles enable row level security;
revoke all on public.search_logs, public.admin_logs, public.hidden_photos, public.admin_faces, public.announcements, public.admin_profiles from anon, authenticated;

-- ให้เซิร์ฟเวอร์ (service_role) เข้าถึงตารางเหล่านี้ได้เสมอ
-- จำเป็นเมื่อสร้างโปรเจกต์โดยไม่ติ๊ก "Grant API access to new tables automatically" (ค่าเริ่มต้นของ Supabase ใหม่ — ตารางใหม่จะไม่มีสิทธิ์ให้ใครเลยจนกว่าจะ grant)
-- ถ้าติ๊กไว้แล้วบรรทัดนี้ก็ไม่เสียหาย (รันซ้ำได้)
grant usage on schema public to service_role;
grant select, insert, update, delete on public.search_logs, public.admin_logs, public.hidden_photos, public.admin_faces, public.announcements, public.admin_profiles to service_role;
grant usage, select on all sequences in schema public to service_role;

-- 6) ที่เก็บไฟล์ฐานข้อมูลใบหน้า (private bucket) ────────────────────
insert into storage.buckets (id, name, public) values ('stss-data', 'stss-data', false)
on conflict (id) do update set public = false;