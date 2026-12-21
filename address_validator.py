"""
address_validator.py — Валидация адресов по ГАР/ФИАС
Не изменяет адрес, только проверяет его существование в справочнике.
"""
import re
import sqlite3
from pathlib import Path
from typing import Tuple

GAR_DB_PATH = Path(__file__).parent / "gar_index.db"

# Маппинг сокращений адреса → уровень ГАР
COMPONENT_LEVELS = {
    'обл': 1, 'область': 1, 'респ': 1, 'республика': 1, 'край': 1,
    'АО': 1, 'автономный округ': 1, 'округ': 1,
    'р-н': 2, 'район': 2, 'м.о': 3, 'муниципальный округ': 3,
    'г': 3, 'город': 3,
    'р-н': 4,
    'п': 5, 'поселок': 5, 'пос': 5, 'с': 5, 'село': 5,
    'д': 5, 'деревня': 5, 'ст': 5, 'станция': 5,
    'х': 5, 'хутор': 5, 'аул': 5, 'ст-ца': 5, 'станица': 5,
    'пгт': 5, 'рп': 5,
    'ул': 8, 'улица': 8, 'пр-кт': 8, 'проспект': 8, 'пр': 8,
    'пер': 8, 'переулок': 8, 'ш': 8, 'шоссе': 8,
    'б-р': 8, 'бульвар': 8, 'наб': 8, 'набережная': 8,
    'туп': 8, 'тупик': 8, 'пр-д': 8, 'проезд': 8,
    'пл': 8, 'площадь': 8, 'алл': 8, 'аллея': 8,
    'дор': 8, 'дорога': 8, 'а/д': 8,
    'тер': 7, 'территория': 7, 'снт': 7, 'днт': 7,
    'мкр': 7, 'микрорайон': 7, 'кв-л': 7, 'квартал': 7,
}


def validate_address(addr: str) -> Tuple[bool, str]:
    """
    Проверяет адрес по ГАР.
    Returns: (verified, reason)
    """
    if not addr or len(addr) < 10:
        return False, "адрес слишком короткий"
    
    if not GAR_DB_PATH.exists():
        return False, f"база ГАР не найдена: {GAR_DB_PATH}"
    
    try:
        conn = sqlite3.connect(f"file:{GAR_DB_PATH}?mode=ro", uri=True)
        components = _split_address(addr)
        
        missing = []
        partial = []
        
        for comp in components:
            found = _find_component(conn, comp)
            if not found:
                missing.append(comp)
            elif found == 'partial':
                partial.append(comp)
        
        conn.close()
        
        if not missing and not partial:
            return True, "адрес подтверждён ГАР"
        elif not missing:
            return True, f"адрес подтверждён (с уточнениями: {', '.join(partial[:2])})"
        else:
            return False, f"не найдено в ГАР: {', '.join(missing[:3])}"
    
    except Exception as ex:
        return False, f"ошибка проверки: {ex}"


def _split_address(addr: str) -> list:
    """Разбивает адрес на компоненты, игнорируя дом/квартиру."""
    parts = [p.strip() for p in addr.split(',')]
    components = []
    
    for part in parts:
        if re.match(r'^\s*(д|дом|кв|квартира|корп|корпус|к|строение|стр)\s*\.?\s*\d', part, re.I):
            continue
        if len(part) >= 3:
            components.append(part)
    
    return components


def _find_component(conn: sqlite3.Connection, component: str) -> str:
    """Ищет компонент адреса в ГАР."""
    m = re.match(r'^([а-яёA-Z0-9.\-]+)\s+(.+)$', component, re.I)
    if not m:
        return _search_by_name(conn, component)
    
    abbrev = m.group(1).lower().rstrip('.')
    name = m.group(2).strip()
    
    level = COMPONENT_LEVELS.get(abbrev)
    norm_name = normalize_name(name)
    
    # 1. Точный поиск по full_name (имя + тип)
    if level:
        cursor = conn.execute(
            """SELECT COUNT(*) FROM gar_objects 
               WHERE full_name = ? AND level = ? AND is_actual = 1""",
            (f"{norm_name} {abbrev}", level)
        )
    else:
        cursor = conn.execute(
            """SELECT COUNT(*) FROM gar_objects 
               WHERE full_name = ? AND is_actual = 1""",
            (f"{norm_name} {abbrev}",)
        )
    
    if cursor.fetchone()[0] > 0:
        return 'exact'
    
    # 2. Поиск по normalized_name + level
    if level:
        cursor = conn.execute(
            """SELECT COUNT(*) FROM gar_objects 
               WHERE normalized_name = ? AND level = ? AND is_actual = 1""",
            (norm_name, level)
        )
    else:
        cursor = conn.execute(
            """SELECT COUNT(*) FROM gar_objects 
               WHERE normalized_name = ? AND is_actual = 1""",
            (norm_name,)
        )
    
    if cursor.fetchone()[0] > 0:
        return 'exact'
    
    # 3. Частичный поиск (LIKE)
    if level:
        cursor = conn.execute(
            """SELECT COUNT(*) FROM gar_objects 
               WHERE normalized_name LIKE ? AND level = ? AND is_actual = 1""",
            (f"%{norm_name}%", level)
        )
    else:
        cursor = conn.execute(
            """SELECT COUNT(*) FROM gar_objects 
               WHERE normalized_name LIKE ? AND is_actual = 1""",
            (f"%{norm_name}%",)
        )
    
    if cursor.fetchone()[0] > 0:
        return 'partial'
    
    # 4. Поиск по полному компоненту
    full_norm = normalize_name(component)
    cursor = conn.execute(
        """SELECT COUNT(*) FROM gar_objects 
           WHERE (full_name LIKE ? OR name LIKE ?) AND is_actual = 1""",
        (f"%{full_norm}%", f"%{name}%")
    )
    if cursor.fetchone()[0] > 0:
        return 'partial'
    
    return ''


def _search_by_name(conn: sqlite3.Connection, text: str) -> str:
    """Поиск по тексту без разделения на тип/название."""
    norm = normalize_name(text)
    cursor = conn.execute(
        """SELECT COUNT(*) FROM gar_objects 
           WHERE (normalized_name = ? OR normalized_name LIKE ? OR full_name LIKE ?) AND is_actual = 1""",
        (norm, f"%{norm}%", f"%{norm}%")
    )
    if cursor.fetchone()[0] > 0:
        return 'exact'
    return ''


def normalize_name(s: str) -> str:
    """Нормализация для поиска."""
    if not s:
        return ''
    s = s.lower().replace('ё', 'е')
    s = re.sub(r'[.\-\s]+', ' ', s).strip()
    return s


if __name__ == "__main__":
    test_addrs = [
        "г Москва, ул Тверская, д 1",
        "Костромская обл., м.о. Парфеньевский, п Николо-Полома, ул Путейская, д 40, кв 3",
        "Чувашская Республика, р-н Канашский, с Шихазаны, ул 40 лет Победы, д 16, кв 5",
        "г Санкт-Петербург, Невский р-н, ул Крыленко, д 37, корп 2, кв 10",
        "г Санкт-Петербург, Петергоф, пр-кт Собственный, д 34, корп 2, кв 6",
    ]
    
    for addr in test_addrs:
        verified, reason = validate_address(addr)
        status = "✅" if verified else "❌"
        print(f"{status} {addr}")
        print(f"   → {reason}\n")