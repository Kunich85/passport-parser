"""
excel_manager.py — Управление таблицей visitors.xlsx
Колонки A..N (14 шт) заполняются из паспортов.
O..X (организация, ТС) — вручную или из парсера СТС.
"""
import os
import re
import shutil
import datetime
import openpyxl
from openpyxl.utils import get_column_letter
from config import EXCEL_FILE, SHEET_NAME, TABLE_NAME, OUTPUT_DIR

# Поля, заполняемые из паспортов (колонки A..N)
FIELDS = [
    'Фамилия', 'Имя', 'Отчество', 'Дата рождения', 'Место рождения',
    'Гражданство', 'Вид документа', 'Серия и номер документа',
    'Дата выдачи', 'Дата окончания', 'Код подразделения', 'Кем выдан',
    'Адрес регистрации', 'Мобильный телефон'
]

# Канонические имена колонок O..X (по эталону visitors_example)
TAIL_FIELDS = [
    'Наименование организации', 'ИНН организации', 'Должность',
    'Гос. рег. знак транспортного средства (ТС)', 'Тип ТС',
    'Номер прицепа', 'Марка ТС', 'Модель ТС', 'Цвет ТС', 'Собственник ТС'
]

# Колонки с датами (номер колонки → буква)
DATE_COLS = {4: 'D', 9: 'I', 10: 'J'}

# Слова-маркеры мусорных записей
JUNK = {
    'УМВД', 'ГУВД', 'УФМС', 'РОССИЯ', 'РОСИИ', 'ОБЛАСТЬ', 'ОБЛАСТИ',
    'ПАСПОРТ', 'ВЫДАН', 'ЗАРЕГИСТРИРОВАН', 'КОСТРОМСКАЯ', 'ШЕВИН',
    'ГРАЖДАНСКИЙ', 'НАЦИОНАЛЬНЫЙ', 'МЕСТО', 'РОЖДЕНИЯ', 'КОНВЕРСТА',
    'КОНВЕРСТ', 'КОНВЕРС'
}


def _clean_header(v):
    """Убирает комментарии 'Konversta : ...' из заголовков эталона."""
    if v is None:
        return ''
    return str(v).split('Konversta')[0].strip()


def _norm_num(v):
    """Нормализует номер паспорта для сравнения."""
    return re.sub(r'\s+', '', str(v or '')).upper()


def is_valid_record(rec):
    """
    Проверяет, годна ли запись для Excel.
    Требуется: нормальная фамилия + серия/номер документа.
    """
    fam = (rec.get('Фамилия') or '').strip().upper()
    num = _norm_num(rec.get('Серия и номер документа'))
    
    if fam in JUNK or len(fam) < 2:
        return False
    if not num:
        return False
    return True


class ExcelManager:
    def __init__(self):
        if not os.path.exists(EXCEL_FILE):
            raise FileNotFoundError(f"Файл не найден: {EXCEL_FILE}")
        
        self.wb = openpyxl.load_workbook(EXCEL_FILE)
        self.ws = self.wb[SHEET_NAME]
        self.table = self._find_table()
        
        if self.table is None:
            raise RuntimeError(
                f"На листе '{SHEET_NAME}' нет умной таблицы!\n"
                "Выделите A1:X1 -> Ctrl+T -> OK -> задайте имя в config.py"
            )
        
        self.start_col, self.end_col_letter, _ = self._parse_ref()
        self.ncols = (
            openpyxl.utils.column_index_from_string(self.end_col_letter)
            - openpyxl.utils.column_index_from_string(self.start_col)
            + 1
        )
        
        self._backup()
        self._normalize_table()  # сжимаем раздутый диапазон сразу

    # ---------- служебное ----------

    def _find_table(self):
        if TABLE_NAME in self.ws.tables:
            return self.ws.tables[TABLE_NAME]
        if self.ws.tables:
            t = list(self.ws.tables.values())[0]
            print(f"  ! Таблица '{TABLE_NAME}' не найдена, использую '{t.name}'")
            return t
        return None

    def _parse_ref(self):
        a, b = str(self.table.ref).split(':')
        sc = ''.join(c for c in a if c.isalpha())
        ec = ''.join(c for c in b if c.isalpha())
        er = int(''.join(c for c in b if c.isdigit()) or 1)
        return sc, ec, er

    def _last_data_row(self):
        """Последняя строка с фамилией или номером документа (НЕ размер таблицы)."""
        for r in range(self.ws.max_row, 1, -1):
            if self.ws.cell(r, 1).value or self.ws.cell(r, 8).value:
                return r
        return 1

    def _backup(self):
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        name = 'visitors_backup_' + datetime.datetime.now().strftime('%Y%m%d_%H%M%S') + '.xlsx'
        shutil.copy2(EXCEL_FILE, os.path.join(OUTPUT_DIR, name))

    def _normalize_table(self):
        """Подгоняет диапазон таблицы под реальные данные (убирает пустые строки)."""
        _, end_col, old_row = self._parse_ref()
        last = max(2, self._last_data_row())
        ref = f"{self.start_col}1:{end_col}{last}"
        if str(self.table.ref) != ref:
            print(f"  [table] {self.table.ref} -> {ref}")
        self.table.ref = ref
        if self.table.autoFilter is not None:
            self.table.autoFilter.ref = ref

    def _num_index(self):
        """{нормализованный номер: строка} — для дедупликации."""
        idx = {}
        for r in range(2, self.ws.max_row + 1):
            key = _norm_num(self.ws.cell(r, 8).value)
            if key:
                idx[key] = r
        return idx

    def _write_row(self, row, rec):
        """Записывает запись в строку Excel, очищая старые значения."""
        for col, field in enumerate(FIELDS, start=1):
            val = rec.get(field)
            if val is not None and val != '':
                self.ws.cell(row=row, column=col, value=val)
            else:
                # Очищаем ячейку, если значение пустое
                self.ws.cell(row=row, column=col, value=None)
        
        # Форматирование дат
        for col, letter in DATE_COLS.items():
            cell = self.ws[f'{letter}{row}']
            if cell.value is not None:
                cell.number_format = 'DD.MM.YYYY'
        
        # Форматирование телефона (колонка N)
        phone_cell = self.ws[f'N{row}']
        if phone_cell.value is not None:
            phone_cell.number_format = '0'

    # ---------- запись ----------

    def add_passport_data(self, rec):
        """Добавляет или обновляет запись по номеру паспорта."""
        if not is_valid_record(rec):
            print(f"  - пропуск мусорной записи: '{rec.get('Фамилия', '')}'")
            return False
        
        key = _norm_num(rec.get('Серия и номер документа'))
        idx = self._num_index()
        
        if key in idx:
            row, action = idx[key], 'обновлено'
        else:
            row, action = self._last_data_row() + 1, '+'
        
        self._write_row(row, rec)
        self._normalize_table()
        self.save()
        
        print(f"  {action} {rec.get('Фамилия','')} {rec.get('Имя','')} "
              f"{rec.get('Отчество','')} (строка {row})")
        return True

    def add_bulk_data(self, data_list):
        """Добавляет список записей."""
        ok = 0
        for rec in data_list:
            if self.add_passport_data(rec):
                ok += 1
        print(f"  Добавлено/обновлено {ok} из {len(data_list)} записей")
        return ok

    def cleanup(self):
        """Удаляет строки-огрызки: нет ни фамилии, ни номера документа."""
        removed = 0
        for r in range(self.ws.max_row, 1, -1):
            vals = [self.ws.cell(r, c).value for c in range(1, self.ncols + 1)]
            has_data = any(v is not None and str(v).strip() != '' for v in vals)
            if has_data and not self.ws.cell(r, 1).value and not self.ws.cell(r, 8).value:
                self.ws.delete_rows(r)
                removed += 1
        self._normalize_table()
        self.save()
        print(f"  Удалено мусорных строк: {removed}")
        return removed

    # ---------- чтение ----------

    def _keys(self):
        """Ключи = FIELDS (A..N) + очищенные заголовки O..X."""
        keys = list(FIELDS)
        for c in range(len(FIELDS) + 1, self.ncols + 1):
            name = _clean_header(self.ws.cell(1, c).value)
            tail_i = c - len(FIELDS) - 1
            if not name and 0 <= tail_i < len(TAIL_FIELDS):
                name = TAIL_FIELDS[tail_i]
            keys.append(name or get_column_letter(c))
        return keys

    def get_all_data(self):
        """Читает ВСЕ непустые строки, пропуская пустые."""
        keys = self._keys()
        out = []
        for r in range(2, self.ws.max_row + 1):
            vals = [self.ws.cell(r, c).value for c in range(1, len(keys) + 1)]
            if all(v is None or str(v).strip() == '' for v in vals):
                continue
            rec = dict(zip(keys, vals))
            rec['_row'] = r
            out.append(rec)
        return out

    def save(self):
        try:
            self.wb.save(EXCEL_FILE)
        except PermissionError:
            raise PermissionError(
                "!!! visitors.xlsx открыт в Excel. Закройте файл и повторите."
            )

    def close(self):
        self.wb.close()


if __name__ == "__main__":
    m = ExcelManager()
    print("Таблица:", m.table.name, m.table.ref)
    m.cleanup()
    for rec in m.get_all_data():
        print(f"  строка {rec['_row']}: {rec.get('Фамилия')} | {rec.get('Серия и номер документа')}")
    m.close()