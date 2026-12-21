"""
parser_passports.py — ПРОДАКШЕН-ВЕРСИЯ (финальная)
"""
import os
import re
import gc
import hashlib
import time
import datetime
import threading
import queue
import mimetypes
import numpy as np
import cv2
import torch
from concurrent.futures import ThreadPoolExecutor, as_completed, TimeoutError
from config import (PASSPORTS_DIR, OUTPUT_DIR, TESSERACT_PATH,
                    ADDR_ABBREV, RF_REGION_CODES, REVIEW_WARN_THRESHOLD,
                    MAX_FILE_SIZE, ALLOWED_EXTENSIONS, MAX_WORKERS, PRIMARY_OCR,
                    QWEN_MODEL_NAME, QWEN_POOL_SIZE, QWEN_MAX_IMAGE_SIZE,
                    QWEN_PDF_DPI, QWEN_MAX_TOKENS)

# ==================== ОПТИМИЗАЦИЯ INTEL CPU ====================
torch.backends.mkldnn.enabled = True
torch.backends.mkldnn.flags()
cpu_count = os.cpu_count() or 20
optimal_threads = max(12, cpu_count - 2)
torch.set_num_threads(optimal_threads)
torch.set_num_interop_threads(1)
print(f"  [CPU] MKL-DNN: {torch.backends.mkldnn.enabled}, "
      f"потоков: {torch.get_num_threads()}, "
      f"interop: {torch.get_num_interop_threads()}, "
      f"ядер: {cpu_count}")

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
    HAS_HEIF = True
except ImportError:
    HAS_HEIF = False

if os.path.isfile(TESSERACT_PATH):
    import pytesseract
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH
    HAS_TESSERACT = True
else:
    HAS_TESSERACT = False

try:
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    HAS_QWEN = True
except ImportError:
    HAS_QWEN = False

# ==================== QWEN VL ПУЛ ====================
_QWEN_POOL = queue.Queue()
_QWEN_POOL_INIT_LOCK = threading.Lock()
_QWEN_POOL_INITIALIZED = False

def _init_qwen_pool():
    global _QWEN_POOL_INITIALIZED
    if _QWEN_POOL_INITIALIZED:
        return
    with _QWEN_POOL_INIT_LOCK:
        if _QWEN_POOL_INITIALIZED:
            return
        if not HAS_QWEN:
            _QWEN_POOL_INITIALIZED = True
            return
        print(f"  [QWEN] Инициализация пула из {QWEN_POOL_SIZE} моделей...")
        for i in range(QWEN_POOL_SIZE):
            try:
                model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    QWEN_MODEL_NAME, torch_dtype=torch.bfloat16,
                    device_map="cpu", low_cpu_mem_usage=True)
                try:
                    model = torch.compile(model, mode="reduce-overhead", backend="aot_eager")
                    print(f"  [COMPILE] Модель {i+1}/{QWEN_POOL_SIZE} скомпилирована")
                except Exception as ex:
                    print(f"  ⚠ [COMPILE] Ошибка компиляции модели {i+1}: {ex}")
                processor = AutoProcessor.from_pretrained(QWEN_MODEL_NAME)
                _QWEN_POOL.put((model, processor))
                print(f"  [QWEN] Модель {i+1}/{QWEN_POOL_SIZE} загружена в пул")
            except Exception as ex:
                print(f"  ⚠ [QWEN] Ошибка загрузки модели {i+1}: {ex}")
        _QWEN_POOL_INITIALIZED = True
        print(f"  [QWEN] Пул готов ({_QWEN_POOL.qsize()} моделей)")

# ==================== ПРОМПТЫ QWEN ====================
_QWEN_PROMPT = """Распознай российский паспорт с изображения. Верни ТОЛЬКО JSON, без пояснений и markdown.
{
  "series_number": "XX XX XXXXXX (10 цифр, серия из 4 + номер из 6)",
  "fio": "Фамилия Имя Отчество",
  "birth_place": "МЕСТО РОЖДЕНИЯ точно как в паспорте (сохраняй регистр, точки, сокращения ГОР., ДЕР., С., П., Р-Н, ОБЛ.)",
  "birth_date": "ДД.ММ.ГГГГ",
  "issue_date": "ДД.ММ.ГГГГ",
  "issue_code": "XXX-XXX",
  "issuer": "Кем выдан (орган выдачи, например: ТП №139 ОТДЕЛА УФМС РОССИИ ПО САНКТ-ПЕТЕРБУРГУ)"
}
Если поле нечитаемо — null. Не выдумывай данные."""

_QWEN_REG_PROMPT = """Ты — система распознавания штампов регистрации в паспортах РФ.
НА СТРАНИЦЕ МОЖЕТ БЫТЬ НЕСКОЛЬКО ШТАМПОВ: "ЗАРЕГИСТРИРОВАН" и "СНЯТ С РЕГИСТРАЦИОННОГО УЧЁТА" (или "ЛИСТ С РЕГИСТРАЦИОННОГО УЧЁТА").

ШАГ 1 — АНАЛИЗ (мысленно):
- Выпиши ВСЕ штампы по порядку: тип (регистрация/снятие), дату, адрес.
- Актуальный адрес = последний ЗАРЕГИСТРИРОВАН, после которого НЕТ снятия.
- Если рукописный штамп нечитаем — так и укажи, НЕ выдумывай.

ПРАВИЛА для адреса:
- Формат: "г Санкт-Петербург, р-н Невский, ул Крыленко, д 37, корп 2, кв 10"
- БЕЗ точек после сокращений (г, д, кв, ул, пр-кт, наб, пер, ш, б-р, с, р-н, м.о.)
- НЕ дублируй регион и город ("Санкт-Петербург, г. Санкт-Петербург" — ошибка!)
- С запятыми между частями адреса

Верни СТРОГО JSON (без markdown):
{
  "address": "актуальный адрес регистрации (последний без снятия)",
  "reg_date": "ДД.ММ.ГГГГ — дата актуальной регистрации",
  "is_current": true,
  "all_stamps": "краткий список всех штампов: тип, дата, адрес",
  "authority": "орган, выдавший актуальный штамп",
  "perf_number": "перфорированный номер (10 цифр), если виден"
}
Если актуальный штамп рукописный/нечитаемый — address: null, is_current: false."""

# ==================== СПРАВОЧНИКИ ====================
UZ_REGIONS = {
    'SURKHAN': 'Сурхандарьинская область', 'TASHKENT': 'Ташкентская область',
    'SAMARKAND': 'Самаркандская область', 'BUKHARA': 'Бухарская область',
    'KHOREZM': 'Хорезмская область', 'FERGANA': 'Ферганская область',
    'ANDIJAN': 'Андижанская область', 'NAMANGAN': 'Наманганская область',
    'JIZZAKH': 'Джизакская область', 'KASHKADARYA': 'Кашкадарьинская область',
    'NAVOI': 'Навоийская область', 'SIRDARYA': 'Сырдарьинская область',
    'KARAKALPAKSTAN': 'Республика Каракалпакстан', 'TASHKENT CITY': 'г. Ташкент',
}
UZ_ISSUING_AUTH = {
    'MIA': 'МВД Республики Узбекистан', 'IIV': 'МВД Республики Узбекистан',
    'MVD': 'МВД Республики Узбекистан', 'IIVB': 'УВД Республики Узбекистан',
    'IIB': 'ОВД', 'GUVD': 'ГУВД', 'UVD': 'УВД', 'DXM': 'Центр государственных услуг',
}
CYR_TO_LAT = {
    'А': 'A', 'В': 'B', 'Е': 'E', 'К': 'K', 'М': 'M', 'Н': 'H', 'О': 'O',
    'Р': 'P', 'С': 'C', 'Т': 'T', 'У': 'Y', 'Х': 'X', 'І': 'I', 'Ј': 'J',
    'Ѕ': 'S', 'З': 'Z',
}
LAT_TO_CYR = {
    'A': 'А', 'B': 'Б', 'V': 'В', 'G': 'Г', 'D': 'Д', 'E': 'Е',
    'ZH': 'Ж', 'Z': 'З', 'I': 'И', 'J': 'Й', 'K': 'К', 'L': 'Л',
    'M': 'М', 'N': 'Н', 'O': 'О', 'P': 'П', 'R': 'Р', 'S': 'С',
    'T': 'Т', 'U': 'У', 'F': 'Ф', 'KH': 'Х', 'TS': 'Ц', 'CH': 'Ч',
    'SH': 'Ш', 'SCH': 'Щ', 'Y': 'Ы', 'YU': 'Ю', 'YA': 'Я', 'Q': 'Ь',
}
UZ_LAT_TO_CYR = {
    'SH': 'Ш', 'CH': 'Ч', 'NG': 'Ң', 'YO': 'Ё', 'YE': 'Е', 'YU': 'Ю', 'YA': 'Я',
    'ZH': 'Ж', 'TS': 'Ц', 'KH': 'Х', 'SHCH': 'Щ',
    'A': 'А', 'B': 'Б', 'V': 'В', 'G': 'Г', 'D': 'Д', 'E': 'Е', 'F': 'Ф',
    'I': 'И', 'J': 'Ж', 'K': 'К', 'L': 'Л', 'M': 'М', 'N': 'Н', 'O': 'О',
    'P': 'П', 'Q': 'Қ', 'R': 'Р', 'S': 'С', 'T': 'Т', 'U': 'У', 'W': 'Ў',
    'X': 'Х', 'Y': 'Й', 'Z': 'З',
}
TJK_LAT_TO_CYR = {
    'SH': 'Ш', 'CH': 'Ч', 'KH': 'Х', 'GH': 'Ғ', 'JH': 'Ҷ',
    'A': 'А', 'B': 'Б', 'V': 'В', 'G': 'Г', 'D': 'Д', 'E': 'Е',
    'F': 'Ф', 'I': 'И', 'J': 'Ҷ', 'K': 'К', 'L': 'Л', 'M': 'М',
    'N': 'Н', 'O': 'О', 'P': 'П', 'Q': 'Қ', 'R': 'Р', 'S': 'С',
    'T': 'Т', 'U': 'У', 'W': 'В', 'X': 'Х', 'Y': 'Й', 'Z': 'З',
}

# ==================== УТИЛИТЫ ====================
def _fix_ru(text):
    if not text:
        return ''
    t = re.sub(r'[OО]\s*0\s*[OО]', '0', text)
    t = re.sub(r'[Ii]', 'и', t)
    t = re.sub(r'[lL]', 'л', t)
    return t

def _dig(s):
    return (s.replace('O', '0').replace('I', '1').replace('L', '1')
            .replace('Z', '2').replace('S', '5').replace('B', '8').replace('G', '6'))

def _mrz_letters(raw):
    if not raw:
        return ''
    s = ''.join(CYR_TO_LAT.get(c, c) for c in raw.upper())
    s = s.replace('3', 'CH').replace('9', 'Q').replace('0', 'O').replace('1', 'I')
    m = re.match(r'[A-Z]+', s)
    return m.group(0) if m else ''

def _translit(text, mapping):
    if not text:
        return ''
    text = text.upper()
    result, i = '', 0
    keys = sorted(mapping.keys(), key=len, reverse=True)
    while i < len(text):
        matched = False
        for key in keys:
            if text[i:i + len(key)] == key:
                result += mapping[key]
                i += len(key)
                matched = True
                break
        if not matched:
            if text[i].isalpha() or text[i] == ' ':
                result += text[i]
            i += 1
    return result.title()

def transliterate_mrz_to_cyrillic(t):
    return _translit(t, LAT_TO_CYR)

def transliterate_uz_to_cyrillic(t):
    return _translit(t, UZ_LAT_TO_CYR)

def transliterate_tjk_to_cyrillic(t):
    return _translit(t, TJK_LAT_TO_CYR)

def _uz_issuing_authority(text):
    t = text.upper()
    m = re.search(r'\b(M[Il1]A|[Il1]{2}VB|[Il1]{2}V|[Il1]{2}B|MVD|DXM|GUVD|UVD)\s*[:-]?\s*(\d{4,6})?', t)
    if m:
        key = re.sub(r'[1l]', 'I', m.group(1))
        base = UZ_ISSUING_AUTH.get(key)
        if base:
            return f"{base}, {m.group(2)}" if m.group(2) else base
    num_m = re.search(r'\b(\d{4,6})\b', t)
    num = num_m.group(1) if num_m else ''
    if re.search(r'VAZIRLIGI|MINISTRY\s+OF\s+INTERNAL', t):
        base = 'МВД Республики Узбекистан'
    elif re.search(r'BOSHQARMASI', t):
        base = 'УВД'
    elif re.search(r"BO'?LIMI|BO'?LIM", t):
        base = 'ОВД'
    elif re.search(r'MARKAZI|STATE\s+SERVICES', t):
        base = 'Центр государственных услуг'
    else:
        return ''
    return f"{base}, {num}" if num else base

# ==================== ОБРАБОТКА ИЗОБРАЖЕНИЙ ====================
def _is_color_image(img, threshold=15):
    if img is None:
        return False
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    return np.mean(hsv[:, :, 1]) > threshold

def _sauvola_threshold(gray, window=25, k=0.2):
    gray_f = gray.astype(np.float64)
    mean = cv2.blur(gray_f, (window, window))
    sq_mean = cv2.blur(gray_f ** 2, (window, window))
    std = np.sqrt(np.maximum(sq_mean - mean ** 2, 0))
    thresh = mean * (1 + k * (std / 128.0 - 1))
    return np.clip(thresh, 0, 255).astype(np.uint8)

def _deskew_image(img, max_angle=5):
    if img is None:
        return img
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    coords = np.column_stack(np.where(gray > 0))
    if len(coords) < 100:
        return img
    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle
    if abs(angle) < 0.5 or abs(angle) > max_angle:
        return img
    h, w = img.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

def _auto_rotate_passport(img):
    if img is None:
        return img, 0
    h, w = img.shape[:2]
    if w > h * 1.2:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE), 90
    return img, 0

def _crop_stamp_region(img):
    if img is None:
        return img
    h, w = img.shape[:2]
    crop = img[int(h * 0.05):int(h * 0.75), int(w * 0.05):int(w * 0.95)]
    return crop if crop.size > 0 else img

# ==================== КЭШИРОВАНИЕ ====================
try:
    _CACHE_DIR = os.path.join(PASSPORTS_DIR, 'ocr_cache')
    os.makedirs(_CACHE_DIR, exist_ok=True)
except OSError:
    _CACHE_DIR = None
_CACHE_LOCK = threading.Lock()

def _cache_key(path):
    with open(path, 'rb') as f:
        return hashlib.md5(f.read()).hexdigest()

def _get_cached_text(path, engine):
    if _CACHE_DIR is None:
        return None
    with _CACHE_LOCK:
        key = _cache_key(path)
        cache_file = os.path.join(_CACHE_DIR, f"{os.path.basename(path)}.{engine}.{key}.txt")
        if os.path.exists(cache_file):
            with open(cache_file, 'r', encoding='utf-8') as f:
                return f.read()
    return None

def _save_cached_text(path, engine, text):
    if _CACHE_DIR is None:
        return
    with _CACHE_LOCK:
        key = _cache_key(path)
        cache_file = os.path.join(_CACHE_DIR, f"{os.path.basename(path)}.{engine}.{key}.txt")
        with open(cache_file, 'w', encoding='utf-8') as f:
            f.write(text)

# ==================== ЗАГРУЗКА И ВАЛИДАЦИЯ ====================
def _validate_file(path):
    if not os.path.isfile(path):
        return False, "файл не существует"
    size = os.path.getsize(path)
    if size == 0:
        return False, "нулевой размер"
    if size > MAX_FILE_SIZE:
        return False, f"слишком большой ({size // 1024 // 1024} МБ)"
    ext = os.path.splitext(path)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        return False, f"недопустимое расширение {ext}"
    mime, _ = mimetypes.guess_type(path)
    if mime and mime.startswith('image/'):
        try:
            img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                return False, "не удалось открыть как изображение"
        except Exception:
            return False, "ошибка при открытии"
    return True, "ok"

def _load_image(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in ('.heic', '.heif') and HAS_HEIF:
        try:
            from PIL import Image
            img_pil = Image.open(path).convert('RGB')
            return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
        except Exception as ex:
            print(f"  ⚠ Ошибка загрузки HEIC: {ex}")
            return None
    if ext in ('.tiff', '.tif'):
        try:
            import pymupdf as fitz
            doc = fitz.open(path)
            pix = doc[0].get_pixmap(matrix=fitz.Matrix(300 / 72, 300 / 72), colorspace=fitz.csRGB)
            arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
            doc.close()
            if pix.n == 4:
                return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
            elif pix.n == 3:
                return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            return arr
        except Exception as ex:
            print(f"  ⚠ Ошибка загрузки TIFF: {ex}")
            return None
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    return img

# ==================== OCR ДВИЖКИ ====================
_EASYOCR_LOCK = threading.Lock()
def _get_easyocr_reader():
    with _EASYOCR_LOCK:
        if not hasattr(_get_easyocr_reader, 'reader'):
            import easyocr
            _get_easyocr_reader.reader = easyocr.Reader(['ru', 'en'], gpu=False)
        return _get_easyocr_reader.reader

def extract_text_easyocr(image_path):
    cached = _get_cached_text(image_path, 'easy')
    if cached is not None:
        return cached
    try:
        img = _load_image(image_path)
        if img is None:
            return ""
        img = _deskew_image(img)
        h, w = img.shape[:2]
        max_side = 2000
        scale = min(max_side / max(h, w), 1.5)
        new_w, new_h = int(w * scale), int(h * scale)
        img_proc = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        res = _get_easyocr_reader().readtext(img_proc)
        text = ' '.join([r[1] for r in res])
        _save_cached_text(image_path, 'easy', text)
        return text
    except Exception as ex:
        print(f"  Ошибка EasyOCR: {ex}")
        return ""

def extract_text_tesseract(image_path, psm=3, use_sauvola=True):
    engine_key = f'tess_psm{psm}{"_sauvola" if use_sauvola else ""}'
    cached = _get_cached_text(image_path, engine_key)
    if cached is not None:
        return cached
    if not HAS_TESSERACT:
        return ""
    try:
        img = _load_image(image_path)
        if img is None:
            return ""
        img = _deskew_image(img)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]
        gray = cv2.resize(gray, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
        if use_sauvola:
            thresh = _sauvola_threshold(gray, window=31, k=0.15)
        else:
            _, thresh = cv2.threshold(gray, 140, 255, cv2.THRESH_BINARY)
        text = pytesseract.image_to_string(thresh, lang='rus+eng', config=f'--psm {psm}')
        _save_cached_text(image_path, engine_key, text)
        return text
    except Exception as ex:
        print(f"  Ошибка Tesseract: {ex}")
        return ""

def _ocr_text_from_image(img):
    try:
        img_proc = _deskew_image(img)
        h, w = img_proc.shape[:2]
        max_side = 2000
        scale = min(max_side / max(h, w), 1.5)
        new_w, new_h = int(w * scale), int(h * scale)
        img_proc = cv2.resize(img_proc, (new_w, new_h), interpolation=cv2.INTER_AREA)
        res = _get_easyocr_reader().readtext(img_proc)
        text = ' '.join([r[1] for r in res])
        if len(text) >= 50:
            return text
    except Exception as ex:
        print(f"  [EasyOCR] ошибка: {ex}")
    if HAS_TESSERACT:
        try:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            gray = cv2.resize(gray, (gray.shape[1]*2, gray.shape[0]*2), interpolation=cv2.INTER_CUBIC)
            thresh = _sauvola_threshold(gray, window=31, k=0.15)
            return pytesseract.image_to_string(thresh, lang='rus+eng', config='--psm 3')
        except Exception as ex:
            print(f"  [Tesseract] ошибка: {ex}")
    return ""

def _has_useful_data(text, ptype):
    if ptype != 'unknown':
        return True
    if len(text) >= 100:
        text_upper = text.upper()
        keywords = ['ПАСПОРТ', 'ФАМИЛИЯ', 'ИМЯ', 'МЕСТО', 'РОЖДЕНИЯ', 'ВЫДАН', 'ЗАРЕГИСТРИРОВАН', 'P<RUS', 'P<UZB']
        return any(kw in text_upper for kw in keywords)
    return False

def extract_perforated_number(image_path):
    if not HAS_TESSERACT:
        return None
    try:
        img = _load_image(image_path)
        if img is None:
            return None
        h, w = img.shape[:2]
        crop = img[int(h * 0.6):, :]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        inv = cv2.bitwise_not(gray)
        clahe = cv2.createCLAHE(3.0, (8, 8)).apply(inv)
        th = cv2.adaptiveThreshold(clahe, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 15)
        k = np.ones((3, 3), np.uint8)
        th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, k, iterations=2)
        for psm in (6, 11, 12):
            txt = pytesseract.image_to_string(th, lang='eng', config=f'--psm {psm} -c tessedit_char_whitelist=0123456789')
            m = re.search(r'(\d{2})\s*(\d{2})\s*(\d{6})', txt)
            if m:
                return f"{m.group(1)} {m.group(2)} {m.group(3)}"
        return None
    except Exception:
        return None

def _normalize_passport_number(raw):
    m = re.search(r'(\d{2})\s*(\d{2})\s*(\d{6})', raw)
    if m:
        digits = m.group(1) + m.group(2) + m.group(3)
        if digits[0] in '4567':
            return f"{digits[:2]} {digits[2:4]} {digits[4:]}"
    all_digits = re.sub(r'\D', '', raw)
    if len(all_digits) < 10:
        return None
    for i in range(len(all_digits) - 9):
        candidate = all_digits[i:i+10]
        if candidate[0] in '4567':
            if not (candidate[:4].startswith('19') or candidate[:4].startswith('20')):
                if 1 <= int(candidate[2:4]) <= 99:
                    return f"{candidate[:2]} {candidate[2:4]} {candidate[4:]}"
    if len(all_digits) == 10 and all_digits[0] in '4567':
        return f"{all_digits[:2]} {all_digits[2:4]} {all_digits[4:]}"
    return None

def _extract_red_number(image_path):
    if not HAS_TESSERACT:
        return None
    try:
        img = _load_image(image_path)
        if img is None:
            return None
        is_color = _is_color_image(img)
        h, w = img.shape[:2]
        crops = [('right_80', img[:, int(w * 0.80):]), ('right_85', img[:, int(w * 0.85):])]
        rotations = [cv2.ROTATE_90_CLOCKWISE]
        for crop_name, crop in crops:
            if crop.size == 0:
                continue
            for rot in rotations:
                rot_img = cv2.rotate(crop, rot) if rot is not None else crop
                if is_color:
                    hsv = cv2.cvtColor(rot_img, cv2.COLOR_BGR2HSV)
                    mask1 = cv2.inRange(hsv, (0, 20, 20), (20, 255, 255))
                    mask2 = cv2.inRange(hsv, (160, 20, 20), (180, 255, 255))
                    mask = cv2.bitwise_or(mask1, mask2)
                    if cv2.countNonZero(mask) < 20:
                        continue
                    kernel = np.ones((3, 3), np.uint8)
                    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
                    clahe = cv2.createCLAHE(4.0, (8, 8)).apply(mask)
                    _, binary = cv2.threshold(clahe, 100, 255, cv2.THRESH_BINARY_INV)
                    binary = cv2.resize(binary, (binary.shape[1] * 5, binary.shape[0] * 5), interpolation=cv2.INTER_CUBIC)
                    for psm in (6, 7, 8, 13):
                        txt = pytesseract.image_to_string(binary, lang='eng', config=f'--psm {psm} -c tessedit_char_whitelist=0123456789')
                        num = _normalize_passport_number(txt)
                        if num:
                            return num
                else:
                    gray = cv2.cvtColor(rot_img, cv2.COLOR_BGR2GRAY)
                    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 10)
                    binary = cv2.resize(binary, (binary.shape[1] * 5, binary.shape[0] * 5), interpolation=cv2.INTER_CUBIC)
                    for psm in (6, 7, 8, 13):
                        txt = pytesseract.image_to_string(binary, lang='eng', config=f'--psm {psm} -c tessedit_char_whitelist=0123456789')
                        num = _normalize_passport_number(txt)
                        if num:
                            return num
        return None
    except Exception as ex:
        print(f"  [NUM] ошибка: {ex}")
        return None

# ==================== АДРЕС РЕГИСТРАЦИИ (КЛАССИЧЕСКИЙ) ====================
_LIT_LAT_TO_CYR = {'A': 'А', 'B': 'Б', 'C': 'Ц', 'E': 'Е', 'H': 'Н', 'K': 'К', 'M': 'М', 'O': 'О', 'P': 'Р', 'T': 'Т', 'X': 'Х'}
_MONTHS_RU = r'(?:ЯНВАРЯ|ФЕВРАЛЯ|МАРТА|АПРЕЛЯ|МАЯ|ИЮНЯ|ИЮЛЯ|АВГУСТА|СЕНТЯБРЯ|ОКТЯБРЯ|НОЯБРЯ|ДЕКАБРЯ)'
_MONTHS_MAP = {'ЯНВАРЯ': 1, 'ФЕВРАЛЯ': 2, 'МАРТА': 3, 'АПРЕЛЯ': 4, 'МАЯ': 5, 'ИЮНЯ': 6, 'ИЮЛЯ': 7, 'АВГУСТА': 8, 'СЕНТЯБРЯ': 9, 'ОКТЯБРЯ': 10, 'НОЯБРЯ': 11, 'ДЕКАБРЯ': 12}

def _parse_date_from_text(text):
    m = re.search(r'(\d{1,2})\s+(' + '|'.join(_MONTHS_MAP.keys()) + r')\s+(\d{4})', text, re.I)
    if m:
        try:
            return datetime.date(int(m.group(3)), _MONTHS_MAP[m.group(2).upper()], int(m.group(1)))
        except ValueError:
            pass
    m = re.search(r'(\d{1,2})[.\-/](\d{1,2})[.\-/](\d{4})', text)
    if m:
        try:
            return datetime.date(int(m.group(3)), int(m.group(2)), int(m.group(1)))
        except ValueError:
            pass
    return None

def _norm_reg_ocr(text):
    t = text.upper()
    homoglyphs = str.maketrans('KTCMHXPABEOY', 'КТСМНХРАВЕОУ')
    cyr = sum(1 for c in t if 'А' <= c <= 'Я')
    lat = sum(1 for c in t if 'A' <= c <= 'Z')
    if cyr > lat:
        t = t.translate(homoglyphs)
    t = (t.replace('—', '-').replace('–', '-').replace('：', ' ').replace('，', ',').replace('。', ' '))
    reps = [
        ('ЗАРЕЕИСТРИРОВАН', 'ЗАРЕГИСТРИРОВАН'), ('ЗАРЕГИСТРИРСЛАЙ', 'ЗАРЕГИСТРИРОВАН'),
        ('ЗАРЕГИСТГИРСОА', 'ЗАРЕГИСТРИРОВАН'), ('ЗАРЕГИСТГИРОВАН', 'ЗАРЕГИСТРИРОВАН'),
        ('SAPECTPMEOBAI', 'ЗАРЕГИСТРИРОВАН'), ('3APE', 'ЗАРЕ'),
        ('НЕТЕРБУРГ', 'ПЕТЕРБУРГ'), ('НЕТЕРРУРГА', 'ПЕТЕРБУРГА'), ('IIETEPBYPP', 'ПЕТЕРБУРГ'),
        ('CAHKT', 'САНКТ'), ('ECAHKT', 'САНКТ'), ('METEPBVPT', 'ПЕТЕРБУРГ'),
        ('KMPOBCKM', 'КИРОВСКИЙ'), ('MOPCKOM', 'МОРСКОЙ'), ('IIEXOTM', 'ПЕХОТЫ'),
        ('ARPOBCKORY', 'КИРОВСКОМУ'), ('PAHOHY', 'РАЙОНУ'),
        ('OPEHBYPICKAA', 'ОРЕНБУРГСКАЯ'), ('OPEHBYPT', 'ОРЕНБУРГ'), ('OPEHВУРГ', 'ОРЕНБУРГ'), ('ОРЕНВУРГ', 'ОРЕНБУРГ'),
        ('UEHTPAJIBHBIM', 'ЦЕНТРАЛЬНЫЙ'), ('ЦЕНТБРАЛЬН', 'ЦЕНТРАЛЬН'), ('ЦЕНТРАЛЬНЫЙЙ', 'ЦЕНТРАЛЬНЫЙ'),
        ('ЦЁНТРАЛЬН', 'ЦЕНТРАЛЬН'), ('ЦЕНТРАЛЬНЫ', 'ЦЕНТРАЛЬНЫЙ'),
        ('OBJI', 'ОБЛ'), ('PANOH', 'РАЙОН'), ('РАНОН', 'РАЙОН'),
        ('P-H', 'Р-Н'), ('P-N', 'Р-Н'), ('Р-N', 'Р-Н'), ('Р-n', 'Р-Н'),
        ('YMWUA', 'УЛИЦА'), ('YJI', 'УЛ'), ('JIMT', 'ЛИТ'), ('ЛУНКТ', 'ПУНКТ'), ('KB.', 'КВ.'), ('A。', 'Д.'),
        ('POCCHN', 'РОССИИ'), ('OBN', 'ОВМ'), ('QTДЕЛ', 'ОТДЕЛ'), ('КАКИЕ', ''), ('МИГРЖЦИЮ', 'МИГРАЦИЮ'),
        ('10 ВОПРОСЫМ', 'ПО ВОПРОСАМ'), ('10 ВОПРОСАМ', 'ПО ВОПРОСАМ'), ('IО ВОПРОСЫМ', 'ПО ВОПРОСАМ'), ('IО ВОПРОСАМ', 'ПО ВОПРОСАМ'),
        ('ПРТЕОБУРГ', 'ПЕТЕРБУРГ'), ('ПЕТЕРЕС', 'ПЕТЕРГОФ'), ('ПР-КТ', 'ПР-КТ'), ('СОБОТБЕНИЙ', 'СОБСТВЕННЫЙ'), ('СОЕСТВЕННЫЙ', 'СОБСТВЕННЫЙ'),
        ('СТДЕЛА', 'ОТДЕЛА'), ('СДЕЛЕНЕ', 'ОТДЕЛЕНИЕ'), ('TETPGARE', 'ПЕТРОДВОРЦОВОМУ'),
        ('ROMY', 'РАЙОНУ'), ('PAL ЯНY', 'РАЙОНУ'), ('PAL', 'РАЙОНУ'), ('ЯНY', 'РАЙОНУ'),
        ('УМ ГУ MI', 'УВМ ГУ МВД'), ('РОССИ ПО CNB', 'РОССИИ ПО СПБ'),
        ('ПЕТЕРЕСМ', 'ПЕТЕРГОФ'), ('ПР-КТ СОБОТБЕНИЙ', 'ПР-КТ СОБСТВЕННЫЙ'),
        ('OTAED', 'ОТДЕЛ'), ('ОТJЕД', 'ОТДЕЛ'), ('бТДЁЛА', 'ОТДЕЛА'),
        ('ХИГРАЦИЕ', 'МИГРАЦИИ'), ('МИГРАЦИE', 'МИГРАЦИИ'),
        ('OPEHEYPICLOR', 'ОРЕНБУРГСКОЕ'), ('OPEHBYРГСКОЕ', 'ОРЕНБУРГСКОЕ'),
        ('ВАИМЕВОЗАВИЕ', 'НАИМЕНОВАНИЕ'), ('ВОГРОСАМ', 'ВОПРОСАМ'), ('WARPAGES', 'МИГРАЦИИ'), ('MBS', 'МВД'),
        ('MY MBS', 'УМВД'), ('OF P', 'ПО'), ('ЛОЮОНС', 'ЛОМОНОСОВСКОМУ'), ('TтHг', 'Г.'),
        ('САНКТ~ПЕТЕРБУРГ', 'САНКТ-ПЕТЕРБУРГ'), ('САНКТ_ПЕТЕРБУРГ', 'САНКТ-ПЕТЕРБУРГ'),
        ('САНКТ-ПРТЕОБУРГ', 'САНКТ-ПЕТЕРБУРГ'), ('САНКТ-НЕТЕРБУРГ', 'САНКТ-ПЕТЕРБУРГ'),
        ('BUSOPTCKMM', 'ВЫБОРГСКИЙ'), ('SnMaBOJDbllOH', 'САМПСОНИЕВСКИЙ'), ('CAMIICOHMEBCKMM', 'САМПСОНИЕВСКИЙ'),
        ('F1 ; f', ''), ('[знян Ya: =', ''), ('JE ( I 0 Ж', ''),
    ]
    for a, b in reps:
        t = t.replace(a, b)
    t = re.sub(r'ЦЕНТРАЛЬНЫ(?!Й)', 'ЦЕНТРАЛЬНЫЙ', t)
    t = re.sub(r'\bНКТ\.?\s*', ' ', t)
    t = re.sub(r'\bНКТ\b', ' ', t)
    t = re.sub(r'\bНЕТ\s*:\s*', ' ', t)
    t = re.sub(r'\bГ\.\s*НГ\b', ' ', t)
    return re.sub(r'\s+', ' ', t)

def _normalize_region(s):
    s = re.sub(r'[\s\-.,]+$', '', s).strip()
    s = re.sub(r'\s+', ' ', s)
    m = re.match(r'^(?:ОБЛ\.?|ОБЛАСТЬ)\s+(.+?)(?:\s+(?:ОБЛ\.?|ОБЛАСТЬ))?$', s, re.I)
    if m:
        return f"{m.group(1).strip()} обл."
    if re.match(r'^(?:Г\.?|ГОР\.?|ГОРОД)\s+', s, re.I):
        m = re.match(r'^(?:Г\.?|ГОР\.?|ГОРОД)\s+(.+)$', s, re.I)
        if m:
            return f"г. {m.group(1).strip()}"
    return s

def _normalize_city(s):
    s = s.strip()
    for pat, pref in [(r'^Г\.?\s+', 'г. '), (r'^ГОР\.?\s+', 'г. '), (r'^ГОРОД\s+', 'г. '), (r'^П\.?\s+', 'п. '), (r'^ПОС\.?\s+', 'п. '), (r'^ПОСЁЛОК\s+', 'п. '), (r'^ПОСЕЛОК\s+', 'п. '), (r'^С\.?\s+', 'с. '), (r'^СЕЛО\s+', 'с. '), (r'^ДЕР\.?\s+', 'дер. '), (r'^ДЕРЕВНЯ\s+', 'дер. ')]:
        m = re.match(pat, s, re.I)
        if m:
            return pref + s[m.end():].strip()
    return s

def _normalize_street(s):
    s = s.strip()
    s = re.sub(r'^(?:УЛ\.?|УЛИЦА)\s+', '', s, flags=re.I)
    for pat, pref in [(r'^Б-?Р\.?\s+', 'б-р '), (r'^БУЛЬВАР\s+', 'б-р '), (r'^ПР-?Т\.?\s+', 'пр-т '), (r'^ПРОСПЕКТ\s+', 'пр-т '), (r'^ПР\.\s+', 'пр-т '), (r'^ПЕР\.?\s+', 'пер. '), (r'^ПЕРЕУЛОК\s+', 'пер. '), (r'^Ш\.?\s+', 'ш. '), (r'^ШОССЕ\s+', 'ш. ')]:
        m = re.match(pat, s, re.I)
        if m:
            return pref + s[m.end():].strip()
    return s

def _parse_stamp_fields(t):
    f = {}
    t = re.sub(r'\b(?:РАЙОН|РАНОН|Р[-\s]?Н)\s*:?\s*Р[-\s]?Н\s*:?\s*', 'РАЙОН ', t, flags=re.I)
    t = re.sub(r'\s*\|\s*', ' ', t)
    t = re.sub(r'\s+', ' ', t).strip()
    m = re.search(r'РЕГ[-\s]?Н\s*:?\s*(.+?)(?=\s+(?:РАЙОН|РАНОН|Р[-\s]?Н|ПУНКТ|ЛУНКТ|УЛИЦА|УЛ\.|Д\.|A\.|ОТДЕЛ|МИГРАЦ|НАИМЕНОВ)|\s*$)', t, re.I | re.DOTALL)
    if m:
        f['region'] = _normalize_region(m.group(1).strip(' .,-'))
    for m in re.finditer(r'(?:РАЙОН|РАНОН|Р[-\s]?Н)\s*:?\s*(?:[-.\s]{0,10})(.+?)(?=\s+(?:ПУНКТ|ЛУНКТ|Р[-\s]?Н|УЛИЦА|УЛ\.|Д\.|A\.|ОТДЕЛ|МИГРАЦ|НАИМЕНОВ)|\s*$)', t, re.I | re.DOTALL):
        val = m.group(1).strip(' .,-')
        if (val and len(val) >= 3 and ':' not in val and not re.match(r'^[-\s.]+$', val) and 'ПУНКТ' not in val.upper() and 'ЛУНКТ' not in val.upper()):
            f['district'] = val
            break
    m = re.search(r'(?:ПУНКТ|ЛУНКТ)\s*:?\s*\d*\s*(.+?)(?=\s+(?:РАЙОН|РАНОН|Р[-\s]?Н|УЛИЦА|УЛ\.|Д\.|A\.|ОТДЕЛ|МИГРАЦ|НАИМЕНОВ)|\s*$)', t, re.I | re.DOTALL)
    if m:
        f['city'] = _normalize_city(re.sub(r'^\d+\s*', '', m.group(1).strip(' .,-')))
    m = re.search(r'(?:УЛИЦА|УЛ\.?)\s*:?\s*(?:УЛ\.?\s*:?\s*)?(.+?)(?=\s+(?:Д\.?\s*\d|A\.?\s*\d|Л\.?\s*\d|К\.?\s*\d|ЛИТ\.|КВ\.|KB\.|ОТДЕЛ|МИГРАЦ|НАИМЕНОВ)|\s*$)', t, re.I | re.DOTALL)
    if m:
        street = _normalize_street(m.group(1).strip(' .,-'))
        if street:
            f['street'] = street
    m = re.search(r'\b(?:Д|Л|A|D|ДОМ)\.?\s*(\d+[А-ЯA-Z]?(?:/\d+)?)\b', t)
    if m:
        f['house'] = m.group(1)
    if f.get('house'):
        m = re.search(r'(?:Д|Л|A|D|ДОМ)\.?\s*' + re.escape(f['house']) + r'.*?\b[КK](?:ОРП|ОДР)?\.?\s*(\d+)', t, re.I)
        if m and m.group(1) != f['house']:
            f['korp'] = m.group(1)
    m = re.search(r'\bЛИТ\.?\s*([А-ЯA-Z])\b', t)
    if m:
        lit = m.group(1)
        f['liter'] = _LIT_LAT_TO_CYR.get(lit, lit) if lit.isascii() else lit
    m = re.search(r'\b(?:KB|КВ|КВ.)\.?\s*(\d+)(?:\s+(\d)(?!\d))?', t)
    if m:
        f['flat'] = m.group(1) + (m.group(2) or '')
    return f

def _build_address_from_fields(f):
    parts = []
    if f.get('region'):
        parts.append(f['region'])
    if f.get('district'):
        parts.append(f"р-н {f['district']}")
    if f.get('city'):
        parts.append(f['city'])
    if f.get('street'):
        s = f['street']
        if not re.match(r'^(?:ул\.|б-р|пр-т|пер\.|ш\.|наб\.)', s, re.I):
            s = f"ул. {s}"
        parts.append(s)
    if f.get('house'):
        parts.append(f"д. {f['house']}")
    if f.get('korp'):
        parts.append(f"к. {f['korp']}")
    if f.get('liter'):
        parts.append(f"лит. {f['liter']}")
    if f.get('flat'):
        parts.append(f"кв. {f['flat']}")
    return ', '.join(parts)

def _has_address_marker(addr):
    return bool(addr and len(addr) >= 20 and re.search(r'(ул|улица|пр-т|проспект|пер|переулок|шоссе|бульвар|б-р|д\.|дом|кв\.|квартира|г\.|город|п\.|пос|дер|село|обл\.|р-н|район|респ)', addr, re.I))

def _is_garbage_address(addr):
    """Проверяет, является ли адрес мусорным."""
    if not addr or len(addr) < 20:
        return True
    if re.match(r'^\d{1,2}\s+(?:ЯНВАРЯ|ФЕВРАЛЯ|МАРТА|АПРЕЛЯ|МАЯ|ИЮНЯ|ИЮЛЯ|АВГУСТА|СЕНТЯБРЯ|ОКТЯБРЯ|НОЯБРЯ|ДЕКАБРЯ|\d{4})', addr, re.I):
        return True
    if re.search(r'(?:РЕСПУБЛНКА|ЧУВАМЯ|ЛУЯКТ|МИО|ЕРЛСКАЯЛДА)', addr, re.I):
        return True
    cyrillic = sum(1 for c in addr if 'А' <= c <= 'я' or c in 'Ёё')
    latin = sum(1 for c in addr if ('A' <= c <= 'Z' or 'a' <= c <= 'z'))
    total_alpha = cyrillic + latin
    if total_alpha == 0:
        return True
    cyrillic_ratio = cyrillic / total_alpha
    if cyrillic_ratio < 0.70:
        return True
    latin_sequences = re.findall(r'[A-Z]{2,}', addr.upper())
    if len(latin_sequences) >= 2:
        return True
    special_chars = sum(1 for c in addr if c in '{}@#"\\[]')
    if special_chars >= 2:
        return True
    return False

def _find_all_stamps(text):
    stamps = []
    pattern = re.compile(r'(ЗАРЕГИСТРИРОВАН[А]?)\s+(.+?)(?=(?:ЗАРЕГИСТРИРОВАН|СНЯТ[С]?|ЗАВЕРИЛ|НАИМЕНОВАНИЕ|$))', re.I | re.DOTALL)
    for m in pattern.finditer(text):
        stamp_text = m.group(0)
        date = _parse_date_from_text(stamp_text)
        stamps.append((date, stamp_text))
    return stamps

def _extract_registration_address(text):
    t = _norm_reg_ocr(text)
    stamps = _find_all_stamps(t)
    if len(stamps) > 1:
        stamps_with_date = [(d, s) for d, s in stamps if d is not None]
        if stamps_with_date:
            stamps_with_date.sort(key=lambda x: x[0], reverse=True)
            t = stamps_with_date[0][1]
        else:
            t = stamps[-1][1]
    fields = _parse_stamp_fields(t)
    addr = _build_address_from_fields(fields)
    if _has_address_marker(addr):
        return addr[:200]
    m = re.search(r'(?:ЗАРЕГИСТРИРОВАН[А]?|МЕСТО\s*ЖИТЕЛЬСТВА|МЕСТО\s*ЖИТ)\s*[-—:]*\s*(.+?)(?:НАИМЕНОВАНИЕ|ПОДРАЗДЕЛЕНИЕ|ЗАВЕРИЛ|Дата|$)', t, re.I | re.DOTALL)
    if not m:
        return ''
    addr = re.sub(r'\s+', ' ', m.group(1))
    addr = re.sub(r'^\d{1,2}\s+' + _MONTHS_RU + r'\s+\d{4}\s*Г?\.?\s*', '', addr, flags=re.I)
    addr = re.sub(r'^\d{1,2}[.\s]\d{1,2}[.\s]\d{4}\s*Г?\.?\s*', '', addr)
    addr = re.sub(r'\b(?:РЕГ[-\s]?Н|РЕГН|РЕГИОН|ПУНКТ|ЛУНКТ)\s*:?\s*[-.\s]{0,15}', ' ', addr, flags=re.I)
    addr = re.sub(r'\b(?:РАЙОН|РАНОН|Р[-\s]?Н)\s*:?\s*[-.\s]{0,10}([А-ЯЁ][А-ЯЁа-яё\-]{2,})', r'р-н \1', addr, flags=re.I)
    addr = re.sub(r'\b(?:УЛИЦА|УЛ\.?)\s*:?\s*(?:УЛ\.?\s*)?', 'ул. ', addr, flags=re.I)
    addr = re.sub(r'\b(?:Д|Л|A|ДОМ)\.?\s*(\d)', r'д. \1', addr)
    addr = re.sub(r'\b(?:KB|КВ)\.?\s*(\d)\s+(\d)\b', r'кв. \1\2', addr, flags=re.I)
    addr = re.sub(r'\b(?:KB|КВ)\.?\s*(\d+)\b', r'кв. \1', addr, flags=re.I)
    addr = re.sub(r'\bЛИТ\.?\s*([А-ЯA-Z])\b', lambda m: 'лит. ' + _LIT_LAT_TO_CYR.get(m.group(1), m.group(1)), addr)
    addr = re.split(r'\s+(?:(?:ПО\s+)?ВОПРОС|ОТДЕЛ[А-Я]?|МИГРАЦ|НАИМЕНОВАНИЕ|ПОДРАЗД|ЗАВЕР|ПОДПИСЬ|УМВД|ГУВД|УФМС|ОВМ|УВМ|РОССИИ|КАКИЕ)', addr, maxsplit=1, flags=re.I)[0]
    addr = re.sub(r'\s+', ' ', addr).strip(' .,;:-')
    if _has_address_marker(addr):
        return addr[:200]
    m = re.search(r'(?:ЗАРЕГИСТРИРОВАН[А]?)\s+(?:\d{1,2}\s+\w+\s+\d{4}\s+г\.?\s*)?(.+?)(?:ОТДЕЛ|НАИМЕНОВАНИЕ|$)', t, re.I | re.DOTALL)
    if m:
        addr_text = m.group(1)
        city_m = re.search(r'(?:Г\.?\s*)?(САНКТ[-~_]?ПЕТЕРБУРГ|ПЕТЕРГОФ)', addr_text, re.I)
        street_m = re.search(r'(?:ПР[-~_]?КТ|ПРОСПЕКТ)\s+(\w+)', addr_text, re.I)
        house_m = re.search(r'(\d+)\s*(?:K|К)\.?\s*(\d+)', addr_text)
        parts = []
        if city_m:
            parts.append(f"г. {city_m.group(1).replace('~', '-').replace('_', '-').title()}")
        if street_m:
            parts.append(f"пр-кт {street_m.group(1).title()}")
        if house_m:
            parts.append(f"д. {house_m.group(1)}, к. {house_m.group(2)}")
        if parts:
            return ', '.join(parts)
    return ''

# ==================== МЕСТО РОЖДЕНИЯ ====================
def _extract_birth_place(t):
    m = re.search(r'(?:МЕСТО\s+РОЖДЕНИ[ЯЙ]?|MECTO\s+[PР][OО][ЖЖ][А-ЯЁA-Za-z]*)\s*[:\-]?\s*([А-ЯЁA-Za-z][А-ЯЁа-яёA-Za-z.\s\-]{3,200})', t)
    if not m:
        return ''
    raw = m.group(1)
    cand = re.split(r'\b(?:ПОЛ|ДАТА\s+РОЖДЕНИЯ|ДАТА\s+ВЫДАЧИ|ВЫДАН|ПАСПОРТ|ОТДЕЛ|КОД|ГРАЖДАНСТВО|МУЖ|ЖЕН|ВЫДАЧА|ДОКУМЕНТ|ЛИЧНАЯ\s+ПОДПИСЬ)\b', raw, maxsplit=1, flags=re.I)[0].strip(' .,;\n')
    cand = re.sub(r'\s+', ' ', cand).strip()
    if len(cand) < 3:
        return ''
    return cand[:200]

# ==================== ДОП. ПОЛЯ ====================
def parse_extra_fields(text):
    t = _fix_ru(text)
    e = {'Место рождения': '', 'Кем выдан': '', 'Дата выдачи': None, 'Код подразделения': ''}
    e['Место рождения'] = _extract_birth_place(t)
    m = re.search(
        r'((?:(?:МЕЖРАЙОННОГО|МЕЖРАЙОННЫЙ|РАЙОННОГО|ГОРОДСКОГО)\s+)?'
        r'(?:ТП\s*№?\s*\d+|ГУ\s+МВД|ГУВД|УМВД|УФМС|МВД|'
        r'ОТДЕЛ[А-Я]?|ОТДЕЛЕНИЕ|Миграционный\s+пункт|'
        r'УПРАВЛЕНИЕМ\s+ВНУТРЕННИХ\s+ДЕЛ))'
        r'[^а-яА-Я]{0,3}[А-Я][а-яА-ЯЁё,.\-\s№0-9]{10,250}',
        t, re.I)
    if m:
        cand = re.sub(r'\s+', ' ', m.group(0)).strip()
        cand = re.split(r'\s*(?:Дата выдачи|ДАТА ВЫДАЧИ|Код подразделения|Личная подпись|Подпись)', cand, flags=re.I)[0]
        if len(cand) >= 15:
            e['Кем выдан'] = cand[:250]
    if e['Кем выдан']:
        e['Кем выдан'] = re.split(r'\s*(?:Паспорт\s+выдан|Паспорт\s+вылан)', e['Кем выдан'], flags=re.I)[0].strip()
        e['Кем выдан'] = re.sub(r'\s+по\s*$', '', e['Кем выдан'], flags=re.I)
        if e['Кем выдан']:
            e['Кем выдан'] = (e['Кем выдан']
                .replace('мВД', 'МВД')
                .replace('УсмС', 'УФМС')
                .replace('ГУ мВД', 'ГУ МВД'))
            e['Кем выдан'] = re.sub(r'\s+\d+$', '', e['Кем выдан'])
            marker = re.compile(
                r'(?:УМВД|ГУВД|УФМС|МВД|ОВМ|УВМ|ГУ\s+МВД|ТП\s*№|'
                r'ОТДЕЛ|ОТДЕЛЕНИЕ|ПУНКТ|ПОДРАЗДЕЛ|'
                r'РАЙОНУ|РАЙОНА\b|РАЙОНЕ\b|ГОРОД[А-Я]?\b|'
                r'УПРАВЛЕНИЕМ\s+ВНУТРЕННИХ\s+ДЕЛ)', re.I)
            if not marker.search(e['Кем выдан']):
                e['Кем выдан'] = ''
        if e['Кем выдан']:
            e['Кем выдан'] = re.sub(
                r'\s*(?:Дата\s*выдач[аи]|Датавидачн|ДАТА\s*ВЫДАЧИ)\s*\d{1,2}[\s.]\d{1,2}[\s.]\d{2,4}',
                '', e['Кем выдан'], flags=re.I)
            e['Кем выдан'] = re.sub(r'\s*\d{3}[-\s]\d{3}\s*$', '', e['Кем выдан'])
            e['Кем выдан'] = re.sub(r'\s*\d{1,2}[\s.]\d{1,2}[\s.]\d{2,4}\s*$', '', e['Кем выдан'])
            e['Кем выдан'] = e['Кем выдан'].strip(' .,;:-')
    m = re.search(r'(?:ВЫДАН[А]?|ДАТА ВЫДАЧИ)[^0-9]{0,20}(\d{1,2})[.\s\-]{1,3}(\d{1,2})[.\s\-]{1,3}(20\d{2})', t, re.I)
    if m:
        try:
            e['Дата выдачи'] = datetime.date(int(m.group(3)), int(m.group(2)), int(m.group(1)))
        except ValueError:
            pass
    m = re.search(r'(?:Код\s*подразделения|КОД\s*ПОДРАЗДЕЛЕНИЯ)[^0-9]{0,20}(\d{3})[\s\-]+(\d{3})', t, re.I)
    if m and 1 <= int(m.group(1)) <= 999:
        code = f"{m.group(1)}-{m.group(2)}"
        region_code = m.group(1)[:2]
        if region_code in RF_REGION_CODES:
            e['Код подразделения'] = code
    else:
        m2 = re.search(r'(\d{3})[\s\-]+(\d{3})', t)
        if m2 and 1 <= int(m2.group(1)) <= 999:
            tail = t[m2.end():m2.end() + 200]
            if not re.search(r'(ЗАВЕРИЛ|НАИМЕНОВАНИЕ|ПОДРАЗДЕЛ|МИГРАЦИ|ВОПРОС)', tail, re.I):
                code = f"{m2.group(1)}-{m2.group(2)}"
                region_code = m2.group(1)[:2]
                if region_code in RF_REGION_CODES:
                    e['Код подразделения'] = code
    return e

# ==================== ПАРСЕРЫ ПАСПОРТОВ ====================
def _parse_rf_number(text, flat, mrz_clean, m_rus):
    """Извлекает номер паспорта РФ. Формат: '40 12 828739' (2+2+6)."""
    candidates = []
    if m_rus:
        idx = m_rus.start()
        before = flat[max(0, idx - 16):idx]
        m_tail = re.search(r'([\dOILZSBG]{10,12})$', before)
        if m_tail:
            digits = _dig(m_tail.group(1))
            if len(digits) >= 10:
                d10 = digits[:10]
                candidates.append(('anchor', f"{d10[:2]} {d10[2:4]} {d10[4:]}"))
    if mrz_clean:
        m_n = re.search(r'<{2,}([\dOILZSBG]{10,12})', mrz_clean)
        if m_n:
            digits = _dig(m_n.group(1))
            if len(digits) >= 10:
                d10 = digits[:10]
                candidates.append(('mrz', f"{d10[:2]} {d10[2:4]} {d10[4:]}"))
    m_red = re.search(r'(\d{2})\s+(\d{2})\s+(\d{6})', text)
    if m_red:
        num = m_red.group(1) + m_red.group(2) + m_red.group(3)
        candidates.append(('red', f"{num[:2]} {num[2:4]} {num[4:]}"))
    m_nospace = re.search(r'\b(\d{4})\s*(\d{6})\b', text)
    if m_nospace and not any(c[0] == 'nospace' for c in candidates):
        num = m_nospace.group(1) + m_nospace.group(2)
        candidates.append(('nospace', f"{num[:2]} {num[2:4]} {num[4:]}"))
    if not candidates:
        return None, "номер не найден"
    seen = set()
    unique_candidates = []
    for method, value in candidates:
        if value not in seen:
            seen.add(value)
            unique_candidates.append((method, value))
    if len(unique_candidates) == 1:
        return unique_candidates[0][1], None
    for method, value in unique_candidates:
        if method == 'red':
            return value, f"MRZ и визуальный номер разошлись: использован визуальный {value}"
    return unique_candidates[0][1], f"методы разошлись: {[v for _, v in unique_candidates]}"

def parse_ru_passport(text, image_path=None):
    r = {'Гражданство': 'Россия', 'Вид документа': 'Гражданский паспорт'}
    mrz_clean = ''
    mrz_match = re.search(r'(P\s*N?\s*R\s*U\s*S\s*[A-ZА-Я0-9\s<]{10,})', text, re.IGNORECASE)
    if not mrz_match:
        mrz_match = re.search(r'(P\s*<\s*R\s*U\s*S\s*[A-ZА-Я0-9\s<]{10,})', text, re.IGNORECASE)
    if mrz_match:
        mrz_clean = re.sub(r'\s+', '', mrz_match.group(1)).upper()
        parts = mrz_clean.split('<<')
        fam_raw = _mrz_letters(re.sub(r'P\s*N?\s*R\s*U\s*S', '', parts[0], flags=re.I))
        fam_latin = re.sub(r'(?<=[BCDFGHKLMNPRSTVZ])J', 'ZH', fam_raw)
        if fam_latin:
            r['Фамилия'] = transliterate_mrz_to_cyrillic(fam_latin)
        if len(parts) > 1:
            sub = parts[1].split('<')
            name_raw = _mrz_letters(sub[0])
            if name_raw.endswith('O') and len(name_raw) <= 6:
                name_raw = name_raw[:-1] + 'J'
            if name_raw:
                r['Имя'] = transliterate_mrz_to_cyrillic(name_raw)
            raw_otch = sub[1] if len(sub) > 1 else (parts[2] if len(parts) > 2 else '')
            if raw_otch:
                o = _mrz_letters(raw_otch)
                o = re.sub(r'Z$', 'CH', o)
                if o:
                    r['Отчество'] = transliterate_mrz_to_cyrillic(o)
        print(f"  [MRZ] {r.get('Фамилия','')} {r.get('Имя','')} {r.get('Отчество','')}")
    flat = re.sub(r'\s+', '', text).upper()
    for c, l in CYR_TO_LAT.items():
        flat = flat.replace(c, l)
    flat = flat.replace('З', '3')
    m_rus = re.search(r'RU[S5](?=[\dOILZSBG]{6})', flat)
    if m_rus:
        idx = m_rus.start()
        m_dob = re.match(r'(\d{2})(\d{2})(\d{2})', _dig(flat[idx + 3:idx + 9]))
        if m_dob:
            try:
                yy = int(m_dob.group(1))
                year = yy + (1900 if yy > 30 else 2000)
                r['Дата рождения'] = datetime.date(year, int(m_dob.group(2)), int(m_dob.group(3)))
            except ValueError:
                pass
    num, warn = _parse_rf_number(text, flat, mrz_clean, m_rus)
    if num:
        r['Серия и номер документа'] = num
        r['_mrz_number'] = num
    if warn:
        r['_review_reason'] = warn
    m_iss = re.search(r'[MF]<{5,}\d(\d{6})(\d{6})', flat)
    if m_iss:
        s = m_iss.group(1)
        try:
            yy = int(s[:2])
            r['Дата выдачи'] = datetime.date(2000 + yy if yy < 50 else 1900 + yy, int(s[2:4]), int(s[4:6]))
        except ValueError:
            pass
        dept = m_iss.group(2)
        r['_mrz_dept_code'] = f"{dept[:3]}-{dept[3:]}"
        r['Код подразделения'] = r['_mrz_dept_code']
    m_sex = re.search(r'(\d{6})\d([MF])', flat)
    if m_sex:
        r['Пол'] = 'Мужской' if m_sex.group(2) == 'M' else 'Женский'
    return r

_VISUAL_STOP_WORDS = {
    'РОССИЯ', 'РОССИИ', 'РОССИЙСКАЯ', 'ФЕДЕРАЦИЯ', 'ФЕДЕРАЦИИ', 'УФМС', 'УМВД', 'ГУВД', 'МВД', 'ОВМ', 'УВМ', 'ГУ', 'ОТДЕЛ', 'ОТДЕЛА', 'ОТДЕЛЕНИЕ', 'ОТДЕЛЕНИЯ', 'УПРАВЛЕНИЕ', 'УПРАВЛЕНИЕМ', 'ВНУТРЕННИХ', 'ДЕЛ', 'ОКРУГА', 'МУРОМ', 'ВЛАДИМИРСКОЙ', 'ОБЛАСТИ', 'ОБЛ', 'НЕВСКОМ', 'РАЙОНЕ', 'РАЙОН', 'ГОР', 'САНКТ', 'ПЕТЕРБУРГУ', 'ЛЕНИНГРАДСКОЙ', 'ЛЕНИНГРАД', 'ПАСПОРТ', 'НАСПОРТ', 'ВЫДАН', 'ВЫЛАН', 'ДАТА', 'ВЫДАЧИ', 'РОЖДЕНИЯ', 'МЕСТО', 'ПОЛ', 'МУЖ', 'ЖЕН', 'ЖЕНСКИЙ', 'МУЖСКОЙ', 'ГОД', 'ГОДА', 'ТП', 'ОБЛ', 'ДЕР', 'СЕЛО', 'ПОСЕЛОК', 'ПОС', 'УЛИЦА', 'УЛ', 'ДОМ', 'КВ', 'КВАРТИРА', 'ЛИТ', 'КОД', 'ПОДРАЗДЕЛЕНИЯ', 'ЛИЧНЫЙ', 'ПЕТЕРБУРГ', 'ПЕТЕРБУРГА', 'ВСЕВОЛОЖСК', 'ВСЕВОЛОЖСКИЙ', 'ВСЕВОЛОЖСКОМ', 'ВСЕВОЛОЖСКОГО', 'ЛАВРИКИ', 'ВОРОНЦОВСКИЙ', 'БУГРЫ', 'КИРОВСКИЙ', 'МОРСКОЙ', 'ПЕХОТЫ', 'ОРЕНБУРГ', 'ОРЕНБУРГСКАЯ', 'ЦЕНТРАЛЬНЫЙ', 'МИСКИНОВА', 'ЯМАШЕВО', 'КАНАШСКИЙ', 'ЧУВАШСКАЯ', 'ЧУВАШИЯ', 'ШИХАЗАНЫ', 'ГОРЛОВКА', 'ДОНЕЦКАЯ', 'УКРАИНА', 'КОСТРОМСКАЯ', 'НИКОЛО', 'ПОЛОМА', 'ПАРФЕНЬЕВСКИЙ', 'ПОБЕДЫ', 'ЛЕТ', 'МИГРАЦИИ', 'ВОПРОСАМ', 'ТИП', 'ТС', 'КАТЕГОРИЯ', 'ЦВЕТ', 'VIN', 'ПЕТЕРГОФ', 'СОБСТВЕННЫЙ', 'ПР-КТ', 'САPECTPMEOBAI', 'ECAHKT', 'METEPBVPT', 'ВАЛАН', 'РАЙСНА', 'АЗТА', 'ВЫЛАЧИ', 'КОЛ', 'АИЧНАЯ', 'ПОЛНИЕЬ', 'СЕНЕ', 'СННКТ', 'ПВТВРВУРГУ', 'ИИИ', 'ФАМИЛИЯ', 'ИМЯ', 'ОТЧЕСТВО', 'НМЯ', 'ЛЕНИНГРАДСКСЙ', 'СЕЛ', 'ФОССИМЯ', 'ЛЕНИНГРАДСКОЙ', 'ААТА', 'ААТЗ', 'ПЛЯ', 'ТСИЯ', 'РАССИЛ', 'СДНКТ', 'ПВТВГВУРГД', 'АЛЕКСЕЕВИЧ', 'ОТТЧЕСТВО', 'ОТЧЕСТВО', 'ОТЧЕСТНА', 'ВИКТОРОВИЧОССИЯ', 'ВИКТОРОВИЧ', 'ЛАРИКИ', 'РЖДЕННЯ',
}

def parse_ru_visual(text, image_path=None):
    r = {'Гражданство': 'Россия', 'Вид документа': 'Гражданский паспорт'}
    text_upper = text.upper()
    for field, key in (('ФАМИЛИЯ', 'Фамилия'), ('ИМЯ', 'Имя'), ('ОТЧЕСТВО', 'Отчество')):
        m = re.search(r'\b' + field + r'[^А-ЯA-Z]{0,60}?' r'([А-ЯЁ][а-яё\-]{2,}|[А-ЯЁ]{3,})', text_upper)
        if m:
            val = m.group(1).strip().title()
            if len(val) >= 2 and val.upper() not in _VISUAL_STOP_WORDS:
                r[key] = val
    if not r.get('Фамилия'):
        clean = re.sub(r'(?:ПАСПОРТ\s+ВЫДАН|ГУ\s+МВД|ГУВД|УМВД|УФМС|ТП\s*№|РОССИИ\s+ПО|ОТДЕЛ[А-Я]?\s+УФМС|УПРАВЛЕНИЕМ\s+ВНУТРЕННИХ\s+ДЕЛ)[^\n]{0,200}', ' ', text_upper)
        clean = re.sub(r'(?:МЕСТО\s+РОЖДЕНИЯ|МЕСТО\s+РОЖД)[^\n]{0,200}', ' ', clean)
        candidates = re.findall(r'\b[А-ЯЁ]{3,}\b', clean)
        fio = [c for c in candidates if c not in _VISUAL_STOP_WORDS]
        for i in range(len(fio) - 2):
            w1, w2, w3 = fio[i], fio[i + 1], fio[i + 2]
            pat = rf'\b{re.escape(w1)}\b[^А-ЯЁ]{{0,25}}\b{re.escape(w2)}\b[^А-ЯЁ]{{0,25}}\b{re.escape(w3)}\b'
            if re.search(pat, text_upper):
                r['Фамилия'], r['Имя'], r['Отчество'] = w1.title(), w2.title(), w3.title()
                break
        if not r.get('Фамилия') and len(fio) >= 2:
            for i in range(len(fio) - 1):
                w1, w2 = fio[i], fio[i + 1]
                pat = rf'\b{re.escape(w1)}\b[^А-ЯЁ]{{0,25}}\b{re.escape(w2)}\b'
                if re.search(pat, text_upper):
                    r['Фамилия'], r['Имя'] = w1.title(), w2.title()
                    break
    m = re.search(r'(?:ДАТА\s+РОЖДЕНИЯ|ДАТА\s*рождения)[^0-9]{0,15}(\d{1,2})[.\s](\d{1,2})[.\s](\d{4})', text, re.I)
    if m:
        try:
            r['Дата рождения'] = datetime.date(int(m.group(3)), int(m.group(2)), int(m.group(1)))
        except ValueError:
            pass
    if image_path:
        num = _extract_red_number(image_path)
        if num:
            r['Серия и номер документа'] = num
            r['_visual_number'] = num
    m = re.search(r'(\d{3})[\s\-]+(\d{3})', text)
    if m:
        code = f"{m.group(1)}-{m.group(2)}"
        region_code = m.group(1)[:2]
        if region_code in RF_REGION_CODES:
            r['Код подразделения'] = code
    return r

def parse_uzbek_passport(text):
    r = {'Гражданство': 'Узбекистан', 'Вид документа': 'Национальный паспорт'}
    flat = re.sub(r'\s+', '', text).upper()
    m = re.search(r'FANILYASI.*?(?:SURHAME|SURNAME)?\s*([A-ZА-Я]{2,})\s+(?:KSMI|ISMI|GIVEN)', text, re.I)
    if m:
        r['Фамилия'] = transliterate_uz_to_cyrillic(re.sub(r'\s+', '', m.group(1)))
    else:
        m = re.search(r'UZB([A-Z]+)<<', flat)
        if m:
            r['Фамилия'] = transliterate_uz_to_cyrillic(m.group(1))
    m = re.search(r'(?:KSMI\s+GIYEN\s+NANES|ISMI\s+GIVEN\s+NAMES)\s+([A-ZА-Я\s]+?)(?:\s+OTAS|FATHER|FUQAROL|$)', text, re.I)
    if m:
        r['Имя'] = transliterate_uz_to_cyrillic(re.sub(r'\s+', '', m.group(1).strip()))
    else:
        m = re.search(r'UZB[A-Z]+<<([A-Z]+)', flat)
        if m:
            r['Имя'] = transliterate_uz_to_cyrillic(m.group(1))
    m = re.search(r"FATHER\S*\s+N[A-ZА-Я]+\s+([A-ZА-Я\s]+?)(?:\s+FUQAROL|NATIONALITY|TUG|$)", text, re.I)
    if m:
        r['Отчество'] = transliterate_uz_to_cyrillic(re.sub(r'\s+', ' ', m.group(1).strip()))
    else:
        m = re.search(r'UZB[A-Z]+<<[A-Z]+<([A-Z<]+?)(?:<{2,}|$)', flat)
        if m:
            r['Отчество'] = transliterate_uz_to_cyrillic(m.group(1).replace('<', ' '))
    m = re.search(r'([A-ZА-Я]{2}\d{7})', text)
    if m:
        num = m.group(1).upper()
        for k, v in CYR_TO_LAT.items():
            num = num.replace(k, v)
        r['Серия и номер документа'] = f"{num[:2]} {num[2:]}"
    m = re.search(r'(?:TUG\s*ILGAN|DATE\s*OF\s*BIRTH)[^0-9]{0,30}(\d{1,2})\s*(\d{1,2})\s*(\d{4})', text, re.I)
    if m:
        try:
            r['Дата рождения'] = datetime.date(int(m.group(3)), int(m.group(2)), int(m.group(1)))
        except ValueError:
            pass
    if not r.get('Дата рождения'):
        m = re.search(r'U[A-Z0-9]{2}(\d{2})(\d{2})(\d{2})', flat)
        if m:
            try:
                yy = int(m.group(1))
                r['Дата рождения'] = datetime.date(yy + (1900 if yy > 30 else 2000), int(m.group(2)), int(m.group(3)))
            except ValueError:
                pass
    for d, mo, y in re.findall(r'(\d{1,2})\s+(\d{1,2})\s+(\d{4})', text):
        try:
            dt = datetime.date(int(y), int(mo), int(d))
        except ValueError:
            continue
        if dt == r.get('Дата рождения'):
            continue
        if 2015 <= dt.year <= 2026 and not r.get('Дата выдачи'):
            r['Дата выдачи'] = dt
        elif dt.year > 2026 and not r.get('Дата окончания'):
            r['Дата окончания'] = dt
    auth = _uz_issuing_authority(text)
    if auth:
        r['Кем выдан'] = auth
    for key, value in UZ_REGIONS.items():
        if key in flat:
            r['Место рождения'] = value
            break
    return r

def parse_tjk_passport(text):
    r = {'Гражданство': 'Таджикистан', 'Вид документа': 'Национальный паспорт'}
    flat = re.sub(r'\s+', '', text).upper()
    mrz_clean = ''
    m = re.search(r'(P\s*<\s*TJK\s*[A-Z0-9\s<]{10,})', text, re.IGNORECASE)
    if m:
        mrz_clean = re.sub(r'\s+', '', m.group(1)).upper()
        parts = mrz_clean.split('<<')
        if parts:
            fam = _mrz_letters(parts[0].replace('P<TJK', '').replace('PTJK', ''))
            if fam:
                r['Фамилия'] = transliterate_tjk_to_cyrillic(fam)
        if len(parts) >= 2:
            nm = _mrz_letters(parts[1])
            if nm:
                r['Имя'] = transliterate_tjk_to_cyrillic(nm)
        if len(parts) >= 3:
            otch = _mrz_letters(parts[2])
            if otch:
                r['Отчество'] = transliterate_tjk_to_cyrillic(otch)
    if mrz_clean:
        m_num = re.search(r'([\d<A-Z]{7,11})(\d)', mrz_clean)
        if m_num:
            digits = re.sub(r'\D', '', m_num.group(1))
            if len(digits) >= 7:
                r['Серия и номер документа'] = digits[:9] if len(digits) >= 9 else digits
    if not r.get('Серия и номер документа'):
        m = re.search(r'([A-ZА-Я]{2}\d{7})', text)
        if m:
            num = m.group(1).upper()
            for k, v in CYR_TO_LAT.items():
                num = num.replace(k, v)
            r['Серия и номер документа'] = f"{num[:2]} {num[2:]}"
        else:
            m = re.search(r'(\d{7})', text)
            if m:
                r['Серия и номер документа'] = m.group(1)
    m = re.search(r'(?:TUGILGAN|DATE\s*OF\s*BIRTH)[^0-9]{0,30}(\d{1,2})\s*(\d{1,2})\s*(\d{4})', text, re.I)
    if m:
        try:
            r['Дата рождения'] = datetime.date(int(m.group(3)), int(m.group(2)), int(m.group(1)))
        except ValueError:
            pass
    m = re.search(r'(?:TUGILGAN\s*JOY|PLACE\s*OF\s*BIRTH)[^A-Z]{0,20}([A-Z\s]{3,50})', text, re.I)
    if m:
        r['Место рождения'] = transliterate_tjk_to_cyrillic(m.group(1).strip())
    return r

# ==================== ДЕТЕКТОР ТИПА ====================
def detect_page_type(text):
    text_upper = text.upper()
    if re.search(r'P\s*[<N]?\s*R\s*U\s*S\s*[A-Z0-9<\s]{10,}', text, re.IGNORECASE):
        return 'main', 'RUS'
    if re.search(r'P\s*N?\s*R\s*U\s*S', text, re.IGNORECASE) and re.search(r'\d{10,}', text):
        return 'main', 'RUS'
    if re.search(r'[P₽F]\s*[<N]?\s*U\s*Z\s*B', text, re.IGNORECASE):
        return 'main', 'UZB'
    if re.search(r'[P₽F]\s*[<N]?\s*T\s*J\s*K', text, re.IGNORECASE):
        return 'main', 'TJK'
    main_visual = ['ФАМИЛИЯ', 'ОТЧЕСТВО', 'ДАТА РОЖДЕНИЯ', 'МЕСТО РОЖДЕНИЯ', 'МУЖ', 'ЖЕН', 'РОССИЙСКАЯ ФЕДЕРАЦИЯ', 'ПАСПОРТ ГРАЖДАНИНА']
    if sum(1 for kw in main_visual if kw in text_upper) >= 2:
        return 'main', 'RUS'
    if any(kw in text_upper for kw in ['SURNAME', 'GIVEN NAMES', 'DATE OF BIRTH']):
        return 'main', 'RUS'
    if any(kw in text_upper for kw in ['ПАСПОРТ ВЫДАН', 'ПАСПОРТ ВЫЛАН', 'ТП №', 'ОТДЕЛ УФМС', 'ОТДЕЛА УФМС', 'ДАТА ВЫДАЧИ', 'ДАТА ВЫЛАН', 'КОД ПОДРАЗДЕЛЕНИЯ', 'ЛИЧНЫЙ КОД', 'УПРАВЛЕНИЕМ ВНУТРЕННИХ ДЕЛ']):
        return 'main', 'RUS'
    if any(kw in text_upper for kw in ['ЗАРЕГИСТРИРОВАН', 'ЗАРЕЕИСТРИРОВАН', 'ЗАРЕЕНСРИРОВА', 'ЗАРКНСТРИНОВАН', 'ЗАРЕГ', 'ЗАРЕГИСТР', 'ЗАРЕГИСТРИРСЛАЙ', 'ЗАРЕГИСТГИРСОА', 'ЗАРЕГИСТГИРОВАН', '3APELHCTPMPOBAH', '3APEIMCTPMPOBAH', '3APEГ', 'SAPECTPMEOBAI', 'МЕСТО ЖИТЕЛЬСТВА', 'МЕСТО ЖИТ', 'XMTEAbCTBA', 'WECTO WHE', 'ПЕТЕРГОФ', 'ПЕТЕРЕС', 'СОБСТВЕННЫЙ', 'СОБОТБЕНИЙ', 'СОЕСТВЕННЫЙ', 'ПР-КТ', 'МИСКИНОВА', 'ОРЕНВУРГ', 'ЦЕНТРАЛЬНЫ', 'ECAHKT', 'METEPBVPT', 'ОБУХОВСКОЙ', 'КРЫЛЕНКО', 'САМПСОНИЕВСКИЙ']):
        return 'registration', None
    for a, b in [('УЛИЦ', 'РАЙОН'), ('УЛИЦ', 'ПУНКТ'), ('УЛИЦ', 'Р-Н'), ('ПУНКТ', 'РАЙОН'), ('УЛ.', 'КВ.'), ('УЛИЦ', 'КВ.'), ('УЛ.', 'РАЙОН'), ('УЛИЦ', 'РЕСП'), ('Б-Р', 'КВ'), ('Б-Р', 'ЛИТ'), ('ПР-Т', 'КВ'), ('ПР-Т', 'ДОМ'), ('РАЙОН', 'КВ'), ('ПУНКТ', 'КВ'), ('МИГРАЦ', 'ПОДРАЗДЕЛ'), ('ВОПРОС', 'МИГРАЦ'), ('НАИМЕНОВ', 'МИГРАЦ'), ('ПР-КТ', 'УЛ'), ('СОБСТВЕН', 'ПР-КТ')]:
        if a in text_upper and b in text_upper:
            return 'registration', None
    return 'unknown', None

# ==================== QWEN ИНТЕГРАЦИЯ ====================
def extract_with_qwen_vl(image_path):
    start = time.time()
    print(f"  [QWEN] Начало обработки {os.path.basename(image_path)}...")
    cached = _get_cached_text(image_path, 'qwen')
    if cached is not None:
        return cached
    if not HAS_QWEN:
        return None
    _init_qwen_pool()
    if _QWEN_POOL.empty():
        return None
    try:
        from PIL import Image
        from qwen_vl_utils import process_vision_info
        model, processor = _QWEN_POOL.get()
        try:
            img = _load_image(image_path)
            if img is None:
                return None
            img, _ = _auto_rotate_passport(img)
            h, w = img.shape[:2]
            if max(h, w) > QWEN_MAX_IMAGE_SIZE:
                scale = QWEN_MAX_IMAGE_SIZE / max(h, w)
                img = cv2.resize(img, (int(w*scale), int(h*scale)), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(rgb)
            messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": _QWEN_PROMPT}]}]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            image_inputs, video_inputs = process_vision_info(messages)
            inputs = processor(text=[text], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt")
            inputs = inputs.to("cpu")
            max_len = 2048
            if inputs['input_ids'].shape[1] > max_len:
                print(f"  [QWEN] Обрезаем вход до {max_len} токенов (было {inputs['input_ids'].shape[1]})")
                for key in inputs:
                    inputs[key] = inputs[key][:, :max_len]
            with torch.no_grad():
                output = model.generate(
                    **inputs,
                    max_new_tokens=QWEN_MAX_TOKENS,
                    temperature=0.1,
                    top_p=0.9,
                    repetition_penalty=1.1
                )
            answer = processor.decode(output[0], skip_special_tokens=True)
            if "assistant" in answer:
                answer = answer.split("assistant")[-1].strip()
            _save_cached_text(image_path, 'qwen', answer)
            elapsed = time.time() - start
            print(f"  [QWEN] Завершено за {elapsed:.1f} сек")
            return answer
        finally:
            _QWEN_POOL.put((model, processor))
            del inputs, output, image, img
            gc.collect()
    except Exception as ex:
        print(f"  ⚠ [QWEN] Ошибка: {ex}")
        return None

def parse_qwen_response(answer):
    if not answer:
        return None
    m = re.search(r'\{.*\}', answer, re.DOTALL)
    if not m:
        return None
    try:
        import json
        data = json.loads(m.group(0))
    except Exception:
        return None
    result = {'Гражданство': 'Россия', 'Вид документа': 'Гражданский паспорт'}
    fio = data.get('fio', '').strip()
    if fio:
        parts = fio.split()
        if len(parts) >= 3:
            result['Фамилия'] = parts[0].title()
            result['Имя'] = parts[1].title()
            result['Отчество'] = ' '.join(parts[2:]).title()
        elif len(parts) == 2:
            result['Фамилия'] = parts[0].title()
            result['Имя'] = parts[1].title()
    bd = data.get('birth_date', '')
    if bd:
        try:
            d, mo, y = bd.split('.')
            result['Дата рождения'] = datetime.date(int(y), int(mo), int(d))
        except Exception:
            pass
    bp = data.get('birth_place', '')
    if bp:
        result['Место рождения'] = bp
    sn = data.get('series_number', '').replace(' ', '')
    if len(sn) == 10 and sn[0] in '4567':
        result['Серия и номер документа'] = f"{sn[:2]} {sn[2:4]} {sn[4:]}"
        result['_qwen_number'] = result['Серия и номер документа']
    id_ = data.get('issue_date', '')
    if id_:
        try:
            d, mo, y = id_.split('.')
            result['Дата выдачи'] = datetime.date(int(y), int(mo), int(d))
        except Exception:
            pass
    ic = data.get('issue_code', '')
    if re.match(r'^\d{3}-\d{3}$', ic):
        result['Код подразделения'] = ic
    issuer = data.get('issuer', '')
    if issuer and len(issuer) >= 15:
        result['Кем выдан'] = issuer
    return result

def extract_reg_with_qwen_vl(image_path):
    cached = _get_cached_text(image_path, 'qwen_reg')
    if cached is not None:
        return cached
    if not HAS_QWEN:
        return None
    _init_qwen_pool()
    if _QWEN_POOL.empty():
        return None
    try:
        from PIL import Image
        from qwen_vl_utils import process_vision_info
        model, processor = _QWEN_POOL.get()
        try:
            img = _load_image(image_path)
            if img is None:
                return None
            img, _ = _auto_rotate_passport(img)
            img = _crop_stamp_region(img)
            h, w = img.shape[:2]
            if max(h, w) > QWEN_MAX_IMAGE_SIZE:
                scale = QWEN_MAX_IMAGE_SIZE / max(h, w)
                img = cv2.resize(img, (int(w*scale), int(h*scale)), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(rgb)
            messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": _QWEN_REG_PROMPT}]}]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            image_inputs, video_inputs = process_vision_info(messages)
            inputs = processor(text=[text], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt")
            inputs = inputs.to("cpu")
            max_len = 2048
            if inputs['input_ids'].shape[1] > max_len:
                for key in inputs:
                    inputs[key] = inputs[key][:, :max_len]
            with torch.no_grad():
                output = model.generate(
                    **inputs,
                    max_new_tokens=QWEN_MAX_TOKENS,
                    temperature=0.1,
                    top_p=0.9,
                    repetition_penalty=1.1
                )
            answer = processor.decode(output[0], skip_special_tokens=True)
            if "assistant" in answer:
                answer = answer.split("assistant")[-1].strip()
            _save_cached_text(image_path, 'qwen_reg', answer)
            return answer
        finally:
            _QWEN_POOL.put((model, processor))
            del inputs, output, image, img
            gc.collect()
    except Exception as ex:
        print(f"  ⚠ [QWEN-REG] Ошибка: {ex}")
        return None

# ==================== ТРЁХЭТАПНЫЙ OCR ====================
def _ocr_page(path):
    img = _load_image(path)
    if img is None:
        return "", "unknown", None, [""]
    ext = os.path.splitext(path)[1].lower()
    fname = os.path.basename(path)
    is_pdf_source = ext in ('.pdf', '.tiff', '.tif') or '_tmp_pdf_' in fname
    results = []
    print(f"  [OCR-1] Чтение без поворота...")
    text1 = _ocr_text_from_image(img)
    ptype1, country1 = detect_page_type(text1)
    results.append((text1, ptype1, country1, 'original'))
    print(f"  [OCR-1] длина={len(text1)}, тип={ptype1}")
    if _has_useful_data(text1, ptype1):
        print(f"  [OCR-1] ✅ Данные найдены, поворот не нужен")
        return text1, ptype1, country1, [text1]
    print(f"  [OCR-2] Данные не найдены, пробуем поворот...")
    img_rotated, angle = _auto_rotate_passport(img)
    if is_pdf_source and angle == 0:
        print(f"  [OCR-2] PDF-источник, принудительный поворот на 90°...")
        img_rotated = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
        angle = 90
    if angle == 0:
        print(f"  [OCR-2] Поворот не требуется (вертикальная ориентация)")
    else:
        print(f"  [OCR-2] Поворот на {angle}° (по часовой)")
        text2 = _ocr_text_from_image(img_rotated)
        ptype2, country2 = detect_page_type(text2)
        results.append((text2, ptype2, country2, f'rotated_{angle}'))
        print(f"  [OCR-2] длина={len(text2)}, тип={ptype2}")
        if _has_useful_data(text2, ptype2):
            print(f"  [OCR-2] ✅ Данные найдены после поворота")
            return text2, ptype2, country2, [text2]
    best = max(results, key=lambda r: len(r[0]))
    print(f"  [OCR] Данные не найдены → нужен Qwen-fallback")
    return best[0], best[1], best[2], [r[0] for r in results]

def _ocr_page_safe(path, timeout=120):
    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(_ocr_page, path)
            try:
                return future.result(timeout=timeout)
            except TimeoutError:
                print(f"  ⚠ OCR завис на {os.path.basename(path)}, fallback на Tesseract")
                text = extract_text_tesseract(path, psm=6, use_sauvola=True)
                ptype, country = detect_page_type(text)
                return text, ptype, country, [text]
    except Exception as ex:
        print(f"  ❌ Ошибка в _ocr_page_safe: {ex}")
        return "", "unknown", None, [""]

# ==================== ПАРСИНГ СТРАНИЦЫ ====================
def _find_unregistration_dates(text):
    dates = []
    t = text.upper()
    for m in re.finditer(r'(?:СНЯТ\s+С\s+РЕГИСТРАЦИИ|ЛИСТ\s+С\s+РЕГИСТРАЦИОННОГО\s+УЧЁТА|ЛИСТ\s+С\s+РЕГИСТРАЦИОННОГО\s+УЧЕТА)', t):
        chunk = t[m.end():m.end() + 120]
        d = _parse_date_from_text(chunk)
        if d:
            dates.append(d)
    return dates

def _parse_qwen_reg_response_v2(answer):
    if not answer:
        return None
    m = re.search(r'\{.*\}', answer, re.DOTALL)
    if not m:
        return None
    try:
        import json
        data = json.loads(m.group(0))
    except Exception:
        return None
    result = {}
    addr = data.get('address') or ''
    if addr and addr.lower() != 'null' and len(addr) >= 10:
        addr = re.sub(r'^г\s+(?:Республика\s+|респ\.\s+)?([А-ЯЁ][а-яё]+(?:ская|ский|ское|стан|ия))',
                      r'\1', addr, flags=re.I)
        addr = re.sub(r'^г\s+([А-ЯЁ][а-яё]+\s+(?:Республика|респ\.|область|обл\.|край))',
                      r'\1', addr, flags=re.I)
        addr = re.sub(r'^(Санкт-Петербург|Ленинградская\s+обл\.?),\s*г\.?\s*Санкт-Петербург',
                      'г Санкт-Петербург', addr, flags=re.I)
        addr = re.sub(r'\b(ул|пр-кт|пр-д|пер|б-р|наб|ш|д|кв|к|корп|п|с|р-н|м\.?о|г)\.\s',
                      r'\1 ', addr, flags=re.I)
        addr = re.sub(r'\b(\d+)\s+Лет\s+', r'\1 лет ', addr)
        parts = [p.strip() for p in addr.split(',')]
        seen, uniq = set(), []
        for p in parts:
            key = re.sub(r'[^а-яёa-z0-9]', '', p.lower())
            if key and key not in seen:
                seen.add(key)
                uniq.append(p)
        addr = ', '.join(uniq)
        result['Адрес регистрации'] = addr
    rd = data.get('reg_date') or ''
    if rd and rd.lower() != 'null':
        rd = re.sub(r'\s*—.*$', '', rd).strip()
        rd = re.sub(r'\s*дата.*$', '', rd, flags=re.I).strip()
        try:
            d, mo, y = rd.split('.')
            result['Дата регистрации'] = datetime.date(int(y), int(mo), int(d))
        except Exception:
            pass
    result['_is_current'] = bool(data.get('is_current', True))
    result['_all_stamps'] = data.get('all_stamps', '')
    perf = data.get('perf_number') or ''
    if perf:
        pc = re.sub(r'\D', '', perf)
        if len(pc) == 10:
            result['Номер паспорта'] = f"{pc[:2]} {pc[2:4]} {pc[4:]}"
            result['_qwen_reg_number'] = result['Номер паспорта']
    return result

def _parse_page(text, ptype, country, path, alts=None):
    if ptype == 'main':
        if country == 'UZB':
            data = parse_uzbek_passport(text)
        elif country == 'TJK':
            data = parse_tjk_passport(text)
        else:
            data = parse_ru_passport(text, image_path=path)
        data['_page_type'] = 'main'
        if not data.get('Фамилия') or not data.get('Серия и номер документа'):
            if country == 'RUS' or not country:
                print(f"  [VISUAL] пробуем визуальный парсер")
                vis = parse_ru_visual(text, image_path=path)
                for f in ('Фамилия', 'Имя', 'Отчество', 'Дата рождения', 'Серия и номер документа'):
                    if vis.get(f) and not data.get(f):
                        data[f] = vis[f]
        mrz_num = (data.get('_mrz_number') or '').replace(' ', '')
        visual_num = (data.get('_visual_number') or '').replace(' ', '')
        current_num = (data.get('Серия и номер документа') or '').replace(' ', '')
        need_qwen = False
        if not current_num:
            need_qwen = True
            print(f"  [QWEN] Номер не найден через OCR")
        elif not data.get('Фамилия'):
            need_qwen = True
            print(f"  [QWEN] ФИО не найдено через OCR")
        elif mrz_num and visual_num and mrz_num != visual_num:
            need_qwen = True
            print(f"  [QWEN] Расхождение: MRZ={mrz_num}, визуальный={visual_num}")
        elif not data.get('Место рождения'):
            need_qwen = True
            print(f"  [QWEN] Место рождения не распознано")
        if need_qwen and HAS_QWEN:
            print(f"  [QWEN] Вызываем Qwen2.5-VL-7B fallback...")
            qwen_answer = extract_with_qwen_vl(path)
            if qwen_answer:
                qwen_data = parse_qwen_response(qwen_answer)
                if qwen_data:
                    for field in ('Фамилия', 'Имя', 'Отчество', 'Серия и номер документа', 'Дата рождения', 'Место рождения', 'Дата выдачи', 'Код подразделения', 'Кем выдан'):
                        if qwen_data.get(field) and not data.get(field):
                            data[field] = qwen_data[field]
                            print(f"  [QWEN] {field}: {qwen_data[field]}")
        if not data.get('Фамилия') or len(data.get('Фамилия', '')) < 2:
            data['_review_reason'] = data.get('_review_reason') or 'не распознано ФИО'
        elif not data.get('Серия и номер документа'):
            data['_review_reason'] = data.get('_review_reason') or 'не распознан номер'
        if data.get('Дата выдачи'):
            if data['Дата выдачи'] > datetime.date.today():
                data['_review_reason'] = data.get('_review_reason') or f"дата выдачи в будущем: {data['Дата выдачи']}"
        if data.get('_review_reason'):
            print(f"  ⚠ review: {data['_review_reason']}")
            return data
        extra = parse_extra_fields(text)
        for k, v in extra.items():
            if k == 'Адрес регистрации':
                continue
            if v and not data.get(k):
                data[k] = v
        if data.get('_mrz_dept_code'):
            if data.get('Код подразделения') != data['_mrz_dept_code']:
                print(f"  [MRZ-CODE] код из MRZ: {data['_mrz_dept_code']} (было: {data.get('Код подразделения', '—')})")
            data['Код подразделения'] = data['_mrz_dept_code']
        print(f"  ✓ {data.get('Гражданство','')}: {data.get('Фамилия','')} {data.get('Имя','')} {data.get('Отчество','')} | №{data.get('Серия и номер документа','')} | ДР {data.get('Дата рождения','')} | МР {data.get('Место рождения','') or '—'} | КВ {data.get('Кем выдан','') or '—'} | код {data.get('Код подразделения','') or '—'}")
        return data

    if ptype == 'registration':
        perf = extract_perforated_number(path) or ''
        addr = ''
        for t in alts or [text]:
            a = _extract_registration_address(t)
            if a and len(a) > len(addr):
                addr = a
        raw = re.sub(r'\s+', ' ', text).strip()
        print(f"  [REG] перфо: {perf or '—'} | адрес OCR: {addr or '—'}")
        need_qwen_reg = False
        if not addr or _is_garbage_address(addr):
            need_qwen_reg = True
            print(f"  [QWEN-REG] Адрес не распознан или мусорный ({len(addr)} символов)")
        qwen_data = None
        if need_qwen_reg and HAS_QWEN:
            print(f"  [QWEN-REG] Вызываем Qwen2.5-VL-7B для штампа...")
            qwen_answer = extract_reg_with_qwen_vl(path)
            if qwen_answer:
                qwen_data = _parse_qwen_reg_response_v2(qwen_answer)
                if qwen_data:
                    if qwen_data.get('Адрес регистрации'):
                        addr = qwen_data['Адрес регистрации']
                        print(f"  [QWEN-REG] Адрес: {addr}")
                    else:
                        addr = ''
                        print(f"  ⚠ [QWEN-REG] Qwen вернул null — мусорный OCR-адрес отброшен")
                    if qwen_data.get('Номер паспорта') and not perf:
                        perf = qwen_data['Номер паспорта']
                        print(f"  [QWEN-REG] Перфо: {perf}")
                    if not qwen_data.get('_is_current', True):
                        print(f"  ⚠ [QWEN-REG] Актуальный штамп нечитаем (рукописный?)")
        reg_date = (qwen_data or {}).get('Дата регистрации')
        if addr and reg_date:
            unreg_dates = _find_unregistration_dates(text)
            later_unregs = [d for d in unreg_dates if d > reg_date]
            if later_unregs:
                print(f"  ⚠ [REG] Адрес неактуален: снятие {max(later_unregs)} > регистрации {reg_date}")
                addr = ''
                qwen_data = qwen_data or {}
                qwen_data['_unreg_after'] = str(max(later_unregs))
        if not addr:
            print(f"  [REG] Итог: адрес не распознан")
            print(f"  [REG] OCR: {raw[:200]!r}")
        return {'_page_type': 'registration', 'Адрес регистрации': addr,
                'Номер паспорта': perf, '_reg_raw': raw[:400],
                '_qwen_reg_number': (qwen_data or {}).get('_qwen_reg_number'),
                '_reg_note': (qwen_data or {}).get('_unreg_after', '')}

    if HAS_QWEN and ptype == 'unknown':
        print(f"  [QWEN] Unknown-страница, пробуем Qwen2.5-VL-7B...")
        qwen_answer = extract_with_qwen_vl(path)
        if qwen_answer:
            qwen_data = parse_qwen_response(qwen_answer)
            if qwen_data and qwen_data.get('Фамилия'):
                qwen_data['_page_type'] = 'main'
                qwen_data['_from_unknown'] = True
                print(f"  [QWEN] Unknown → main: {qwen_data.get('Фамилия')}")
                return qwen_data
            elif qwen_data and qwen_data.get('Место рождения'):
                qwen_data['_page_type'] = 'main'
                qwen_data['_review_reason'] = 'Qwen распознал МР, но не ФИО'
                print(f"  [QWEN] Unknown → main (частично): МР={qwen_data.get('Место рождения')}")
                return qwen_data
            elif qwen_data and qwen_data.get('Адрес регистрации'):
                qwen_data['_page_type'] = 'registration'
                print(f"  [QWEN] Unknown → registration")
                return qwen_data
            else:
                print(f"  [QWEN] Unknown не распознан: {qwen_data}")
        else:
            print(f"  [QWEN] Unknown: Qwen не вернул ответ")
        return None

def _match_by_filename(reg, mains):
    name = reg.get('_source_file', '')
    name_no_ext = os.path.splitext(name)[0].strip()
    base_match = re.match(r'^\d+\.\s*(.+)$', name_no_ext)
    if base_match:
        base_name = base_match.group(1).strip()
    else:
        base_match = re.match(r'^(.+?)\s*\d+\s*$', name_no_ext)
        base_name = base_match.group(1).strip() if base_match else name_no_ext
    for mr in mains:
        if mr.get('Адрес регистрации'):
            continue
        src = mr.get('_source_file', '')
        src_no_ext = os.path.splitext(src)[0].strip()
        src_base_match = re.match(r'^\d+\.\s*(.+)$', src_no_ext)
        if src_base_match:
            src_base = src_base_match.group(1).strip()
        else:
            src_base_match = re.match(r'^(.+?)\s*(?:1)?\s*$', src_no_ext)
            src_base = src_base_match.group(1).strip() if src_base_match else src_no_ext
        if base_name.lower() == src_base.lower():
            return mr
    return None

def _dump_review(review_items):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    p = os.path.join(OUTPUT_DIR, 'review.txt')
    with open(p, 'w', encoding='utf-8') as f:
        f.write('Записи, требующие ручной проверки\n' + '=' * 70 + '\n')
        for item in review_items:
            f.write(f"\nФайл: {item.get('_source_file', '?')}\n")
            f.write(f"Причина: {item.get('_review_reason', 'неизвестно')}\n")
            f.write(f"Данные: {item}\n" + '-' * 70 + '\n')
    print(f"  📝 отчёт review: {p} ({len(review_items)} записей)")

# ==================== КРОСС-ВАЛИДАЦИЯ РАЙОНОВ ====================
def _extract_district_from_addr(addr):
    m = re.search(r'(?:р-н|м\.?о\.?)\s+([А-ЯЁа-яё\-]+)', addr, re.I)
    return m.group(1).lower() if m else ''

def _normalize_district_name(s):
    s = s.lower().replace('ё', 'е')
    s = re.sub(r'(ский|ская|ское)$', '', s)
    return s

def _extract_district_from_birth_place(bp):
    m = re.search(r'([А-ЯЁ][а-яё]+)\s+(?:Р-Н|РАЙОН)', bp, re.I)
    return m.group(1).lower() if m else ''

# ==================== ОСНОВНАЯ ФУНКЦИЯ ====================
def process_passports_folder():
    start_time = time.time()
    print(f"\n⏱ Старт обработки: {time.strftime('%H:%M:%S')}")
    if not os.path.isdir(PASSPORTS_DIR):
        print(f"  ❌ Папка не найдена: {PASSPORTS_DIR}")
        return []
    image_files, pdf_files = [], []
    skipped = []
    for root, _, files in os.walk(PASSPORTS_DIR):
        for f in files:
            if f.startswith('_tmp_') or f.startswith('.'):
                continue
            ext = os.path.splitext(f)[1].lower()
            if ext == '.txt':
                continue
            p = os.path.join(root, f)
            ok, reason = _validate_file(p)
            if not ok:
                skipped.append((f, reason))
                continue
            if ext in ('.heic', '.heif') and not HAS_HEIF:
                skipped.append((f, "HEIC без pillow-heif"))
                continue
            if ext in ('.tiff', '.tif'):
                pdf_files.append(p)
            elif ext == '.pdf':
                pdf_files.append(p)
            else:
                image_files.append(p)
    if skipped:
        print(f"  ⚠ Пропущено файлов: {len(skipped)}")
        for f, reason in skipped[:5]:
            print(f"     - {f}: {reason}")
        if len(skipped) > 5:
            print(f"     ... и ещё {len(skipped) - 5}")
    print(f"  ✓ Найдено изображений: {len(image_files)}, PDF/TIFF: {len(pdf_files)}")
    print(f"  [CONFIG] PRIMARY_OCR={PRIMARY_OCR}, Qwen={'да' if HAS_QWEN else 'нет'}, Tesseract={'да' if HAS_TESSERACT else 'нет'}, workers={MAX_WORKERS}")
    all_data = []
    order_counter = 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {}
        for path in sorted(image_files):
            order_counter += 1
            futures[executor.submit(_ocr_page_safe, path, timeout=120)] = (order_counter, path)
        for future in as_completed(futures):
            idx, path = futures[future]
            file_start = time.time()
            print(f"\nОбработка: {os.path.basename(path)}")
            try:
                text, ptype, country, alts = future.result(timeout=120)
            except Exception as ex:
                print(f"  ❌ Ошибка OCR: {ex}")
                continue
            print(f"  Тип: {ptype}, Страна: {country}")
            if not text:
                continue
            d = _parse_page(text, ptype, country, path, alts)
            if d:
                d['_source_file'] = os.path.basename(path)
                d['_order'] = idx
                all_data.append(d)
            file_elapsed = time.time() - file_start
            print(f"  ⏱ Файл обработан за {file_elapsed:.1f} сек")
    for path in sorted(pdf_files):
        print(f"\nОбработка PDF/TIFF: {os.path.basename(path)}")
        pages = []
        try:
            import pymupdf as fitz
            doc = fitz.open(path)
            for i in range(len(doc)):
                pix = doc[i].get_pixmap(matrix=fitz.Matrix(QWEN_PDF_DPI / 72, QWEN_PDF_DPI / 72), colorspace=fitz.csRGB)
                arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
                if pix.n == 4:
                    bgr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
                elif pix.n == 3:
                    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
                else:
                    bgr = arr
                tmp = os.path.join(PASSPORTS_DIR, f'_tmp_pdf_{os.path.basename(path)}_{i + 1}.png')
                cv2.imencode('.png', bgr)[1].tofile(tmp)
                print(f"  Страница {i + 1}/{len(doc)}")
                text, ptype, country, alts = _ocr_page(tmp)
                print(f"  Тип: {ptype}, Страна: {country}")
                if text:
                    d = _parse_page(text, ptype, country, tmp, alts)
                    if d:
                        pages.append(d)
                try:
                    os.remove(tmp)
                except Exception:
                    pass
            doc.close()
        except Exception as ex:
            print(f"  ❌ Ошибка PDF/TIFF: {ex}")
            continue
        main_page = next((d for d in pages if d.get('_page_type') == 'main'), None)
        reg_page = next((d for d in pages if d.get('_page_type') == 'registration'), None)
        if main_page:
            order_counter += 1
            main_page['_source_file'] = os.path.basename(path)
            main_page['_order'] = order_counter
            if reg_page:
                main_page['_has_reg_page'] = True
                main_page['_reg_raw'] = reg_page.get('_reg_raw', '')
                if reg_page.get('Адрес регистрации') and not main_page.get('Адрес регистрации'):
                    main_page['Адрес регистрации'] = reg_page['Адрес регистрации']
                    print(f"  ✓ адрес из PDF -> {main_page.get('Фамилия','')}")
                if reg_page.get('_reg_raw'):
                    combined_text = text + ' ' + reg_page['_reg_raw']
                    extra_reg = parse_extra_fields(combined_text)
                    for k, v in extra_reg.items():
                        if k == 'Адрес регистрации':
                            continue
                        if v and not main_page.get(k):
                            main_page[k] = v
                            print(f"  [PDF-REG] {k}: {v}")
            all_data.append(main_page)
        elif reg_page:
            order_counter += 1
            reg_page['_source_file'] = os.path.basename(path)
            reg_page['_order'] = order_counter
            all_data.append(reg_page)
    if not all_data:
        return []
    all_data.sort(key=lambda d: d.get('_order', 999999))
    result = merge_records(all_data)
    end_time = time.time()
    elapsed = end_time - start_time
    print(f"\n⏱ Завершено: {time.strftime('%H:%M:%S')}")
    print(f"⏱ Общее время: {elapsed:.1f} сек ({elapsed/60:.1f} мин)")
    return result

def merge_records(all_data):
    try:
        from address_validator import validate_address
        HAS_GAR = True
    except ImportError:
        HAS_GAR = False
        print("  ⚠ address_validator не найден — валидация адресов отключена")
    mains = [d for d in all_data if d.get('_page_type') == 'main']
    regs = [d for d in all_data if d.get('_page_type') == 'registration']
    print(f"\n  [DEBUG] Основных: {len(mains)}, регистраций-сирот: {len(regs)}")
    review, clean_mains = [], []
    for m in mains:
        if m.get('_review_reason'):
            review.append(m)
            print(f"  ⚠ [{m.get('_source_file','?')}] {m.get('Фамилия','?')}: {m['_review_reason']} → review")
        else:
            clean_mains.append(m)
    for reg in regs:
        src = reg.get('_source_file', '?')
        addr = reg.get('Адрес регистрации', '')
        if not addr or addr.lower() == 'null' or len(addr) < 10 or _is_garbage_address(addr):
            note = reg.get('_reg_note', '')
            if note:
                review.append({'_source_file': src,
                               '_review_reason': f'адрес неактуален: снятие с учёта {note} — введите актуальный вручную',
                               '_reg_raw': reg.get('_reg_raw', '')})
            else:
                review.append({'_source_file': src,
                               '_review_reason': 'адрес не распознан (Qwen вернул null) — введите вручную',
                               '_reg_raw': reg.get('_reg_raw', '')})
            continue
        num = (reg.get('Номер паспорта') or '').replace(' ', '')
        qwen_reg_num = (reg.get('_qwen_reg_number') or '').replace(' ', '')
        matched = False
        if num or qwen_reg_num:
            for m in clean_mains:
                if m.get('Адрес регистрации'):
                    continue
                mrz_num = (m.get('Серия и номер документа') or '').replace(' ', '')
                if mrz_num and (mrz_num == num or mrz_num == qwen_reg_num):
                    m['Адрес регистрации'] = addr
                    matched = True
                    print(f"  ✓ по MRZ -> {m.get('Фамилия','')}")
                    break
                if not mrz_num and qwen_reg_num and qwen_reg_num == num:
                    m['Адрес регистрации'] = addr
                    matched = True
                    print(f"  ✓ по Qwen-REG -> {m.get('Фамилия','')}")
                    break
        if not matched:
            m = _match_by_filename(reg, clean_mains)
            if m:
                m['Адрес регистрации'] = addr
                matched = True
                print(f"  ✓ по имени файла -> {m.get('Фамилия','')}")
        if not matched:
            review.append({
                '_source_file': src,
                '_review_reason': 'владелец не определён',
                '_reg_raw': reg.get('_reg_raw', '')
            })
    unmatched_mains = [m for m in clean_mains if not m.get('Адрес регистрации')]
    unmatched_regs = [
        r for r in regs
        if r.get('Адрес регистрации')
        and not any(r.get('_source_file') == rv.get('_source_file') for rv in review)
    ]
    if len(unmatched_mains) == 1 and len(unmatched_regs) == 1:
        unmatched_mains[0]['Адрес регистрации'] = unmatched_regs[0]['Адрес регистрации']
        print(f"  ✓ 1-к-1 -> {unmatched_mains[0].get('Фамилия','')}")
    for m in clean_mains:
        if m.get('_has_reg_page') and not m.get('Адрес регистрации'):
            review.append({
                '_source_file': m.get('_source_file', '?'),
                '_review_reason': 'стр. регистрации в PDF без адреса',
                '_reg_raw': m.get('_reg_raw', '')
            })
    for m in clean_mains:
        if m.get('Место рождения') and m.get('Адрес регистрации'):
            d_addr = _normalize_district_name(_extract_district_from_addr(m['Адрес регистрации']))
            d_mrz = _normalize_district_name(_extract_district_from_birth_place(m['Место рождения']))
            if d_addr and d_mrz and d_addr[:6] != d_mrz[:6]:
                print(f"  ⚠ [{m.get('Фамилия','')}] район в адресе ({d_addr}) ≠ району в МР ({d_mrz}) → review")
                if m not in review:
                    m['_review_reason'] = m.get('_review_reason') or 'районы МР и адреса не совпадают'
                    review.append(m)
    if HAS_GAR:
        for m in clean_mains:
            if m in review:
                continue
            addr = m.get('Адрес регистрации', '')
            if not addr:
                continue
            verified, reason = validate_address(addr)
            if not verified:
                print(f"  ⚠ [{m.get('Фамилия','')}] адрес не подтверждён ГАР: {reason}")
                m['_review_reason'] = m.get('_review_reason') or f'адрес не подтверждён ГАР: {reason}'
                review.append(m)
    for m in clean_mains:
        if not m.get('Место рождения'):
            review.append({
                '_source_file': m.get('_source_file', '?'),
                '_review_reason': 'не распознано место рождения',
                'Фамилия': m.get('Фамилия'),
                'Имя': m.get('Имя'),
                '№': m.get('Серия и номер документа')
            })
            print(f"  ⚠ [{m.get('Фамилия','?')}] место рождения пусто → review")
    if review:
        _dump_review(review)
    for d in all_data:
        for k in ('_page_type', 'Номер паспорта', '_source_file', '_reg_raw',
                  '_has_reg_page', '_mrz_invalid', '_review_reason', '_order',
                  '_from_unknown', '_mrz_number', '_visual_number',
                  '_qwen_number', '_qwen_reg_number'):
            d.pop(k, None)
    return clean_mains

if __name__ == "__main__":
    process_passports_folder()








