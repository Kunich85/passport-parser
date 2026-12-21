"""
build_gar_index.py — Потоковая конвертация ГАР XML (54 ГБ) → SQLite (~3-5 ГБ)
Поддерживает НОВЫЙ формат ГАР (2026): тег OBJECT без namespace, атрибут TYPENAME.

Использование:
    python build_gar_index.py D:\\GAR\\gar_xml D:\\GAR\\gar_index.db
"""
import os
import sys
import re
import sqlite3
from lxml import etree

# Маппинг сокращений типов адресных объектов → каноническая форма
TYPE_NORMALIZE = {
    'ул': 'ул', 'ул.': 'ул', 'улица': 'ул',
    'пер': 'пер', 'пер.': 'пер', 'переулок': 'пер',
    'пр-кт': 'пр-кт', 'пр-кт.': 'пр-кт', 'проспект': 'пр-кт',
    'пр': 'пр', 'пр.': 'пр', 'пр-д': 'пр-д', 'пр-д.': 'пр-д', 'проезд': 'пр-д',
    'б-р': 'б-р', 'б-р.': 'б-р', 'бульвар': 'б-р',
    'наб': 'наб', 'наб.': 'наб', 'набережная': 'наб',
    'ш': 'ш', 'ш.': 'ш', 'шоссе': 'ш',
    'туп': 'туп', 'туп.': 'туп', 'тупик': 'туп',
    'алл': 'алл', 'алл.': 'алл', 'аллея': 'алл',
    'пл': 'пл', 'пл.': 'пл', 'площадь': 'пл',
    'дор': 'дор', 'дор.': 'дор', 'дорога': 'дор',
    'а/д': 'дор', 'а/д.': 'дор',
    'кв-л': 'кв-л', 'кв-л.': 'кв-л', 'квартал': 'кв-л',
    'мкр': 'мкр', 'мкр.': 'мкр', 'микрорайон': 'мкр',
    'тер': 'тер', 'тер.': 'тер', 'территория': 'тер',
    'тер. снт': 'тер', 'тер. днт': 'тер',
    'снт': 'тер', 'днт': 'тер', 'снт.': 'тер', 'днт.': 'тер',
    'г': 'г', 'г.': 'г', 'город': 'г',
    'пгт': 'пгт', 'пгт.': 'пгт',
    'рп': 'рп', 'рп.': 'рп', 'рабочий поселок': 'рп',
    'п': 'п', 'п.': 'п', 'поселок': 'п', 'пос': 'п', 'пос.': 'п',
    'с': 'с', 'с.': 'с', 'село': 'с',
    'д': 'д', 'д.': 'д', 'деревня': 'д',
    'х': 'х', 'х.': 'х', 'хутор': 'х',
    'ст': 'ст', 'ст.': 'ст', 'станция': 'ст',
    'ст-ца': 'ст', 'станица': 'ст',
    'аул': 'аул', 'аул.': 'аул',
    'с/п': 'с/п', 'с.п.': 'с/п', 'сельское поселение': 'с/п',
    'р-н': 'р-н', 'р-н.': 'р-н', 'район': 'р-н',
    'м.о.': 'м.о', 'муниципальный округ': 'м.о',
    'обл': 'обл', 'обл.': 'обл', 'область': 'обл',
    'край': 'край', 'край.': 'край',
    'респ': 'респ', 'респ.': 'респ', 'республика': 'респ',
    'АО': 'АО', 'автономный округ': 'АО', 'округ': 'окр',
    'г.о.': 'г.о', 'городской округ': 'г.о',
}

# Уровни ГАР
LEVEL_NAMES = {
    1: 'region',          # Субъект РФ
    2: 'district',        # Район/муниципальный округ внутри региона
    3: 'city',            # Город
    4: 'city_district',   # Район города / сельское поселение
    5: 'settlement',      # Населённый пункт (посёлок, село, деревня)
    6: 'settlement_obj',  # Населённый пункт (новый уровень)
    7: 'territory',       # Территория (СНТ, ДНТ, промзона)
    8: 'street',          # Улица/проезд/дорога
}


def create_schema(conn):
    """Создаёт схему SQLite-индекса."""
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS gar_objects (
            object_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            typename TEXT,
            level INTEGER NOT NULL,
            region_code TEXT,
            parent_guid TEXT,
            is_actual INTEGER DEFAULT 1,
            is_active INTEGER DEFAULT 0,
            start_date TEXT,
            end_date TEXT,
            normalized_name TEXT,
            full_name TEXT
        );
        
        CREATE INDEX IF NOT EXISTS idx_gar_full_name ON gar_objects(full_name);
        CREATE INDEX IF NOT EXISTS idx_gar_normalized ON gar_objects(normalized_name);
        CREATE INDEX IF NOT EXISTS idx_gar_region ON gar_objects(region_code);
        CREATE INDEX IF NOT EXISTS idx_gar_level ON gar_objects(level);
        
        CREATE TABLE IF NOT EXISTS type_abbrev (
            abbrev TEXT PRIMARY KEY,
            full_name TEXT NOT NULL
        );
    """)
    
    for abbrev, full in TYPE_NORMALIZE.items():
        conn.execute(
            "INSERT OR IGNORE INTO type_abbrev (abbrev, full_name) VALUES (?, ?)",
            (abbrev.lower(), full)
        )
    conn.commit()


def normalize_name(name: str) -> str:
    """Нормализует название для поиска."""
    if not name:
        return ''
    name = name.lower().replace('ё', 'е')
    name = re.sub(r'[.\-\s]+', ' ', name).strip()
    return name


def normalize_typename(tn: str) -> str:
    """Нормализует тип объекта."""
    if not tn:
        return ''
    return TYPE_NORMALIZE.get(tn.lower().strip(), tn.lower().strip())


def extract_region_code(object_id: str) -> str:
    """Извлекает код региона из OBJECTID (первые 2 цифры для субъектов)."""
    if not object_id or len(object_id) < 2:
        return ''
    return object_id[:2]


def process_addr_obj_file(xml_path: str, conn: sqlite3.Connection, batch_size=50000):
    """Потоково парсит файл AS_ADDR_OBJ_*.xml (новый формат без namespace)."""
    print(f"  📄 Обработка: {os.path.basename(xml_path)}")
    
    count = 0
    batch = []
    
    # Ищем именно тег OBJECT (не ADDRESSOBJECTS)
    tag_name = None
    for event, elem in etree.iterparse(xml_path, events=('start',)):
        if elem.tag.upper() == 'OBJECT' or elem.tag.upper().endswith('}OBJECT'):
            tag_name = elem.tag
            break
        if event == 'start' and count > 100:
            break

    if not tag_name:
        tag_name = 'OBJECT'
    
    print(f"    → Тег: {tag_name}")
    
    context = etree.iterparse(xml_path, events=('end',), tag=tag_name)
    
    for event, elem in context:
        try:
            is_actual = elem.get('ISACTUAL', '0')
            if is_actual != '1':
                elem.clear()
                continue
            
            object_id = elem.get('OBJECTID', '')
            name = elem.get('NAME', '')
            typename_raw = elem.get('TYPENAME', '')
            level = int(elem.get('LEVEL', '0'))
            parent_guid = elem.get('PARENTGUID', '') or elem.get('PARENTOBJID', '')
            start_date = elem.get('STARTDATE', '')
            end_date = elem.get('ENDDATE', '')
            is_active = elem.get('ISACTIVE', '0')
            
            if not name or level == 0:
                elem.clear()
                continue
            
            # Нормализация типа
            typename = normalize_typename(typename_raw)
            
            # Полное имя: "Новая ул" или "Гагарина ул"
            full_name = f"{name} {typename}".strip() if typename else name
            
            # Нормализованное имя для поиска (без типа)
            norm_name = normalize_name(name)
            
            region_code = extract_region_code(object_id) if level == 1 else ''
            
            batch.append((
                object_id, name, typename, level,
                region_code, parent_guid, 1,
                int(is_active), start_date, end_date,
                norm_name, full_name.lower().replace('ё', 'е')
            ))
            count += 1
            
            if len(batch) >= batch_size:
                conn.executemany(
                    """INSERT OR REPLACE INTO gar_objects 
                       (object_id, name, typename, level, region_code, parent_guid, 
                        is_actual, is_active, start_date, end_date, 
                        normalized_name, full_name)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    batch
                )
                conn.commit()
                batch = []
                print(f"    → {count:,} записей", end='\r')
            
            elem.clear()
            while elem.getprevious() is not None:
                del elem.getparent()[0]
        
        except Exception as ex:
            print(f"\n    ⚠ Ошибка на записи: {ex}")
            elem.clear()
            continue
    
    if batch:
        conn.executemany(
            """INSERT OR REPLACE INTO gar_objects 
               (object_id, name, typename, level, region_code, parent_guid, 
                is_actual, is_active, start_date, end_date, 
                normalized_name, full_name)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            batch
        )
        conn.commit()
    
    print(f"\n  ✅ {count:,} актуальных записей из {os.path.basename(xml_path)}")


def fill_region_codes(conn):
    """Заполняет region_code для объектов через parent_guid."""
    print("  🔄 Заполнение кодов регионов через родителей...")
    
    conn.execute("""
        UPDATE gar_objects 
        SET region_code = SUBSTR(parent_guid, 1, 2)
        WHERE level BETWEEN 2 AND 8 
          AND (region_code IS NULL OR region_code = '')
          AND parent_guid IS NOT NULL
          AND LENGTH(parent_guid) >= 2
    """)
    conn.commit()
    print(f"  ✅ Обновлено строк: {conn.total_changes}")


def build_index(gar_xml_dir: str, db_path: str):
    """Главная функция сборки индекса."""
    print(f"🔨 Сборка индекса ГАР из: {gar_xml_dir}")
    print(f"   Целевая БД: {db_path}\n")
    
    if os.path.exists(db_path):
        os.remove(db_path)
    
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA cache_size=-2000000")
    create_schema(conn)
    
    addr_obj_files = []
    for root, _, files in os.walk(gar_xml_dir):
        for f in files:
            if f.upper().startswith('AS_ADDR_OBJ_') and f.upper().endswith('.XML'):
                # Пропускаем файл типов (AS_ADDR_OBJ_TYPES)
                if 'TYPES' in f.upper():
                    continue
                addr_obj_files.append(os.path.join(root, f))
    
    if not addr_obj_files:
        print(f"❌ Файлы AS_ADDR_OBJ_*.xml не найдены в {gar_xml_dir}")
        return False
    
    print(f"📁 Найдено файлов AS_ADDR_OBJ: {len(addr_obj_files)}\n")
    
    for xml_path in sorted(addr_obj_files):
        process_addr_obj_file(xml_path, conn)
    
    fill_region_codes(conn)
    
    print("\n📊 Статистика индекса:")
    for level, name in sorted(LEVEL_NAMES.items()):
        count = conn.execute(
            "SELECT COUNT(*) FROM gar_objects WHERE level = ?", (level,)
        ).fetchone()[0]
        print(f"   Уровень {level} ({name}): {count:,} объектов")
    
    total = conn.execute("SELECT COUNT(*) FROM gar_objects").fetchone()[0]
    print(f"   ВСЕГО: {total:,} объектов")
    
    db_size = os.path.getsize(db_path) / (1024**3)
    print(f"   Размер БД: {db_size:.2f} ГБ")
    
    conn.close()
    print("\n✅ Индекс ГАР готов!")
    return True


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Использование: python build_gar_index.py <путь_к_GAR_XML> <путь_к_БД>")
        print("Пример: python build_gar_index.py D:\\GAR\\gar_xml D:\\GAR\\gar_index.db")
        sys.exit(1)
    
    gar_dir = sys.argv[1]
    db_path = sys.argv[2]
    
    if not os.path.isdir(gar_dir):
        print(f"❌ Директория не найдена: {gar_dir}")
        sys.exit(1)
    
    build_index(gar_dir, db_path)