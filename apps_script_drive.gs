/**
 * Apps Script ตัวเล็กสำหรับระบบ STSS — ทำอย่างเดียว: ย้ายไฟล์ใน Google Drive เข้าถังขยะ (กู้คืนได้ 30 วัน)
 * ที่ต้องมีสคริปต์นี้เพราะ Supabase ลบไฟล์ใน Drive ให้ไม่ได้ (ต้องใช้สิทธิ์ของบัญชี Google เจ้าของไฟล์)
 * ไม่จำเป็นต้องติดตั้ง: ถ้าไม่ตั้ง DRIVE_SCRIPT_URL ปุ่ม "ลบไฟล์ใน Drive ด้วย" ในหน้าแอดมินจะปิด ใช้ "ซ่อนจากการค้นหา" ได้ตามปกติ
 *
 * ติดตั้ง
 *  1) script.google.com → โปรเจกต์ใหม่ → วางโค้ดนี้ทั้งไฟล์ (ใช้บัญชี Google ที่เป็นเจ้าของไฟล์รูป หรือมีสิทธิ์ลบ)
 *  2) Project Settings → Script properties → เพิ่ม  DRIVE_SCRIPT_KEY = รหัสสุ่มยาว ๆ (ห้ามใช้ซ้ำกับ ADMIN_KEY)
 *  3) เลือกฟังก์ชัน authorize_ แล้วกด Run 1 ครั้ง เพื่ออนุญาตสิทธิ์ Drive
 *  4) Deploy → New deployment → Web app → Execute as: Me / Who has access: Anyone → Deploy → คัดลอก URL ที่ลงท้าย /exec
 *  5) บน Render ตั้ง  DRIVE_SCRIPT_URL = URL นั้น   และ   DRIVE_SCRIPT_KEY = รหัสเดียวกับข้อ 2
 *
 * เรียกใช้: GET ?action=trash&id=<DriveFileId>&key=<DRIVE_SCRIPT_KEY>   (ไม่มี key ที่ถูกต้อง = ไม่ทำอะไร)
 */

function json_(o) { return ContentService.createTextOutput(JSON.stringify(o)).setMimeType(ContentService.MimeType.JSON); }

function sameKey_(a, b) {                 // เทียบแบบเวลาเท่ากันทุกกรณี
  a = String(a || ''); b = String(b || '');git ls-files data/
  if (a.length !== b.length) return false;
  var d = 0;
  for (var i = 0; i < a.length; i++) d |= a.charCodeAt(i) ^ b.charCodeAt(i);
  return d === 0;
}

function doGet(e) {
  try {
    var p = (e && e.parameter) || {};
    if (!p.action) return json_({ ok: true, service: 'stss-drive' });
    var key = PropertiesService.getScriptProperties().getProperty('DRIVE_SCRIPT_KEY');
    if (!key || !sameKey_(p.key, key)) return json_({ ok: false, error: 'key ไม่ถูกต้อง หรือยังไม่ได้ตั้ง DRIVE_SCRIPT_KEY ใน Script properties' });
    if (p.action !== 'trash') return json_({ ok: false, error: 'ไม่รู้จัก action: ' + p.action });
    var id = String(p.id || '');
    if (!/^[A-Za-z0-9_-]{20,}$/.test(id)) return json_({ ok: false, error: 'id ไม่ถูกต้อง' });
    DriveApp.getFileById(id).setTrashed(true);
    return json_({ ok: true, photo_id: id });
  } catch (err) {
    return json_({ ok: false, error: String(err.message || err) });
  }
}

// รันฟังก์ชันนี้ 1 ครั้งจากตัวแก้ไข เพื่อให้ Google ขอสิทธิ์ Drive
function authorize_() { DriveApp.getRootFolder(); }
