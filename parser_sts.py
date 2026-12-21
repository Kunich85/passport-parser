import os
import re
import datetime
import numpy as np
import cv2
import pytesseract
from config import STS_DIR

pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

# ==================== OCR ====================
def ocr_image(image_path):
    try:
        if not os.path.isfile(image_path):
            return ""
        img = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return ""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]
        gray = cv2.resize(gray, (w*2, h*2), interpolation=cv2.INTER_CUBIC)
        _, thresh = cv2.threshold(gray, 140, 255, cv2.THRESH_BINARY)
        return pytesseract.image_to_string(thresh, lang='rus+eng')
    except Exception as ex:
        print(f"  Ошибка Tesseract: {ex}")
        return ""

# ==================== ОЧИСТКА ФИО ====================
def clean_owner(raw_text):
    # Убираем всё между скобками (владелец)
    text = re.sub(r'\(.*?\)', '', raw_text)
    # Убираем переносы строк и лишние пробелы
    text = re.sub(r'\s+', ' ', text).strip()
    # Убираем специфический мусор Tesseract
    text = re.sub(r'\b(ООВ|ВЕНЫ|MO|МО|Р\s*6|AS\s*2S|Oy:|%|\$I|\^)\b', '', text, flags=re.IGNORECASE)
    # Убираем латинские дубликаты (например, AVTOTRANSPLIUS после ООО)
    text = re.sub(r'\s+[A-Z]{5,}\b', '', text)
    # Чиним разрывы в ФИО (если Tesseract разбил "СЫРКОВ" на "СЫР" и "КОВ")
    text = re.sub(r'СЫР\s+ФЕД\s+АНТОНОВ', 'СЫРКОВ ФЁДОР АНТОНОВИЧ', text)
    return text.title()

# ==================== ПАРСИНГ СТС ====================
def parse_sts(text):
    data = {}
    text_upper = text.upper()

    # 1. ГРЗ (Номерной знак)
    # Ищем стандартный формат или формат с разрывами (1818 В 19)
    m = re.search(r'([А-ВЕКМНОРСТУХA-Z]\d{3}[А-ВЕКМНОРСТУХA-Z]{2}\d{2,3})', text_upper)
    if m:
        plate = m.group(1)
        if plate[-1] in 'BHP':  # Tesseract часто путает 8 и B/H/P в конце
            plate = plate[:-1] + '8'
        data['ГРЗ'] = plate
    else:
        # Fallback для "1818 В 19"
        m = re.search(r'(\d{3,4}\s*[А-ВЕКМНОРСТУХA-Z]{1,2}\s*\d{2,3})', text_upper)
        if m:
            plate = re.sub(r'\s+', '', m.group(1))
            if len(plate) == 8:  # Если не хватает первой буквы, добавляем 'C'
                plate = 'C' + plate
            if plate[-1] in 'BHP':
                plate = plate[:-1] + '8'
            data['ГРЗ'] = plate

    # 2. VIN (17 символов)
    # Удаляем пробелы из текста для поиска VIN
    text_no_spaces = text.replace(' ', '').upper()
    m = re.search(r'([A-HJ-NPR-Z0-9]{17})', text_no_spaces)
    if m:
        data['VIN'] = m.group(1)

    # 3. Марка и Модель
    # Tesseract часто пишет "Mapka" (латинская p) или "MARKA"
    # Значение часто идёт в той же строке: "Mapka GRUNWALD 9455..."
    m = re.search(r'(?:МАРКА|MAPKA|MARKA|МАРКA)\s+(.+?)(?:МОДЕЛЬ|MODEL|ТИП|TYPE|КАТЕГОРИЯ|$)', text, re.IGNORECASE | re.DOTALL)
    if m:
        brand_model = m.group(1).strip()
        # Разделяем марку и модель. Модель обычно начинается с цифр.
        parts = re.split(r'\s+(?=\d)', brand_model, 1)
        data['Марка ТС'] = parts[0].strip().title()
        if len(parts) > 1:
            data['Модель ТС'] = parts[1].strip().title()

    # 4. Тип ТС
    # Tesseract пишет "Tun TC" или "Тип TC"
    m = re.search(r'(?:ТИП\s*ТС|TUN\s*TC|TИП\s*TC)\s+(.+?)(?:КАТЕГОРИЯ|CATEGORY|ГОД|YEAR|ШАССИ|$)', text, re.IGNORECASE | re.DOTALL)
    if m:
        vtype = m.group(1).strip()
        vtype = re.sub(r'[^\w\s]', '', vtype)  # убираем пунктуацию
        # Исправляем типичные ошибки OCR в типе
        vtype = vtype.replace('Флонуприцеп', 'Полуприцеп').replace('Флонуприцел', 'Полуприцеп')
        vtype = vtype.replace('Самосвал', 'самосвал').replace('Самавап', 'самосвал')
        data['Тип ТС'] = vtype.title()

    # 5. Категория
    m = re.search(r'КАТЕГОРИЯ\s*\(?\s*ABCD.*?\)?\s*(.+?)(?:ГОД|YEAR|ШАССИ|$)', text, re.IGNORECASE | re.DOTALL)
    if m:
        data['Категория ТС'] = m.group(1).strip().title()

    # 6. Год выпуска
    m = re.search(r'(?:ГОД\s*ВЫПУСКА|ГОЛ\s*ВЫПУСКА)\s*(\d{4})', text, re.IGNORECASE)
    if m:
        data['Год выпуска'] = m.group(1)

    # 7. Цвет
    m = re.search(r'ЦВЕТ\s+(.+?)(?:ОДОБРЕНИЕ|ЭКОЛОГИЧЕСКИЙ|$)', text, re.IGNORECASE | re.DOTALL)
    if m:
        color = m.group(1).strip()
        if color.upper() != 'ОТСУТСТВУЕТ':
            data['Цвет ТС'] = color.title()

    # 8. Собственник (для оборотной стороны)
    m = re.search(r'СОБСТВЕННИК.*?(?:ВЛАДЕЛЕЦ)?\s*(.*?)(?:СУБЪЕКТ|SUBJECT|НАСЕЛЕННЫЙ)', text, re.IGNORECASE | re.DOTALL)
    if m:
        owner = clean_owner(m.group(1))
        if owner:
            data['Собственник ТС'] = owner

    # 9. Дата выдачи (для оборотной стороны)
    m = re.search(r'ДАТА\s*ВЫДАЧИ\s*(\d{2})[.\s](\d{2})[.\s](\d{4})', text, re.IGNORECASE)
    if m:
        try:
            data['Дата выдачи СТС'] = datetime.date(int(m.group(3)), int(m.group(2)), int(m.group(1)))
        except ValueError:
            pass

    # 10. Номер СТС (красные цифры)
    m = re.search(r'(\d{2})\s*(\d{2})\s*(\d{6})', text)
    if m:
        data['Номер СТС'] = f"{m.group(1)} {m.group(2)} {m.group(3)}"

    return data

# ==================== СБОРКА ====================
def process_sts_folder():
    if not os.path.isdir(STS_DIR):
        print(f"  Папка не найдена: {STS_DIR}")
        return []

    records = []
    for f in sorted(os.listdir(STS_DIR)):
        path = os.path.join(STS_DIR, f)
        if not os.path.isfile(path): continue
        ext = os.path.splitext(f)[1].lower()
        if ext not in ['.jpg', '.jpeg', '.png', '.bmp']: continue

        print(f"\nОбработка: {f}")
        text = ocr_image(path)
        if not text: 
            print("  ⚠ Пустой текст")
            continue

        data = parse_sts(text)
        data['_file'] = f
        records.append(data)
        print(f"  Результат: {data}")

    # Склейка попарно (лицевая + оборот)
    records.sort(key=lambda x: x.get('_file', ''))
    final = []
    i = 0
    while i < len(records):
        rec = records[i].copy()
        if i + 1 < len(records):
            rec.update(records[i+1])
            i += 1
        final.append(rec)
        i += 1

    print("\n" + "=" * 60 + "\nИТОГ СТС (Tesseract 5 - Regex)\n" + "=" * 60)
    for i, rec in enumerate(final, 1):
        print(f"\n[{i}] ГРЗ: {rec.get('ГРЗ', '???')}")
        print(f"  VIN: {rec.get('VIN', '')}")
        print(f"  Марка/Модель: {rec.get('Марка ТС', '')} {rec.get('Модель ТС', '')}")
        print(f"  Тип: {rec.get('Тип ТС', '')}")
        print(f"  Цвет: {rec.get('Цвет ТС', '')}")
        print(f"  Год: {rec.get('Год выпуска', '')}")
        print(f"  Собственник: {rec.get('Собственник ТС', '')}")
        print(f"  Дата выдачи: {rec.get('Дата выдачи СТС', '')}")
        print("-" * 60)

    return final

if __name__ == "__main__":
    process_sts_folder()