import openpyxl
from config import EXCEL_FILE, SHEET_NAME, TABLE_NAME


# Поля, которые обычно нужно дописывать вручную
REVIEW_FIELDS = [
    'Место рождения', 'Кем выдан', 'Дата выдачи', 'Адрес регистрации',
    'Должность', 'Наименование организации', 'ИНН организации',
    'Мобильный телефон',
    'Гос. рег. знак транспортного средства (ТС)', 'Тип ТС',
    'Номер прицепа', 'Марка ТС', 'Модель ТС', 'Цвет ТС', 'Собственник ТС'
]


def review_data():
    wb = openpyxl.load_workbook(EXCEL_FILE)
    ws = wb[SHEET_NAME]

    # Читаем заголовки
    headers = [c.value for c in ws[1] if c.value]
    if not headers:
        print("❌ Лист пуст или нет заголовков!")
        wb.close()
        return

    # Находим последнюю строку с данными
    last_row = ws.max_row
    data_rows = []
    for r in range(2, last_row + 1):
        vals = [ws.cell(row=r, column=i+1).value for i in range(len(headers))]
        if any(v is not None for v in vals):
            data_rows.append((r, dict(zip(headers, vals))))

    if not data_rows:
        print("⚠ Таблица пустая. Сначала запустите режим 1 (парсинг).")
        wb.close()
        return

    print(f"\nНайдено записей: {len(data_rows)}\n")

    for idx, (row_num, rec) in enumerate(data_rows, start=1):
        fio = f"{rec.get('Фамилия','')} {rec.get('Имя','')} {rec.get('Отчество','')}".strip()
        print(f"\n{'='*60}")
        print(f"ЗАПИСЬ #{idx} (строка {row_num}): {fio}")
        print(f"{'='*60}")

        # Показываем все заполненные поля
        for h in headers:
            v = rec.get(h)
            if v is not None:
                print(f"  {h}: {v}")
            else:
                print(f"  {h}: [ПУСТО]")

        # Спрашиваем, что редактировать
        edit = input(f"\nРедактировать запись #{idx}? (y=да, n=пропустить, q=выход): ").strip().lower()
        if edit == 'q':
            break
        if edit != 'y':
            continue

        # Показываем только поля, которые обычно нужно дописывать
        print("\n--- Поля для заполнения ---")
        for field in REVIEW_FIELDS:
            if field in headers:
                current = rec.get(field, '') or ''
                new_val = input(f"  {field} [{current}]: ").strip()
                if new_val:
                    col_idx = headers.index(field) + 1
                    ws.cell(row=row_num, column=col_idx, value=new_val)
                    print(f"    ✓ Обновлено")

        # Также даём возможность исправить ФИО/даты
        fix = input("\nИсправить ФИО/даты/документ? (y/n): ").strip().lower()
        if fix == 'y':
            for field in ['Фамилия', 'Имя', 'Отчество', 'Дата рождения',
                          'Серия и номер документа', 'Код подразделения',
                          'Кем выдан', 'Место рождения', 'Адрес регистрации']:
                if field in headers:
                    current = rec.get(field, '') or ''
                    if isinstance(current, str) and current:
                        new_val = input(f"  {field} [{current}]: ").strip()
                    else:
                        new_val = input(f"  {field} [{current}]: ").strip()
                    if new_val:
                        col_idx = headers.index(field) + 1
                        ws.cell(row=row_num, column=col_idx, value=new_val)

    wb.save(EXCEL_FILE)
    print(f"\n✅ Данные сохранены в {EXCEL_FILE}")
    wb.close()


if __name__ == "__main__":
    review_data()