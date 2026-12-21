import openpyxl
from config import EXCEL_FILE, SHEET_NAME

wb = openpyxl.load_workbook(EXCEL_FILE)
ws = wb[SHEET_NAME]
print(f"Лист: {SHEET_NAME}")
if ws.tables:
    for t in ws.tables.values():
        print(f"  Имя таблицы: '{t.name}'  Диапазон: {t.ref}  Колонок: {len(t.tableColumns)}")
else:
    print("  УМНЫХ ТАБЛИЦ НЕ НАЙДЕНО!")
    print("  Выделите A1:X1 -> Ctrl+T -> OK -> переименуйте в PassengersTable")