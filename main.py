import os
import sys
from parser_passports import process_passports_folder
from excel_manager import ExcelManager, is_valid_record
from konversta_automation import KonverstaAutomation
import datetime


def main():
    print("=" * 60)
    print("СИСТЕМА АВТОМАТИЗАЦИИ ОФОРМЛЕНИЯ ПРОПУСКОВ ПНТ")
    print("=" * 60)
    print("\nВыберите режим работы:")
    print("1. Парсинг паспортов и заполнение Excel")
    print("2. Проверка и редактирование данных")
    print("3. Отправка заявок на сайт")
    print("4. Полный цикл (парсинг + проверка + отправка)")
    print("5. Выход")
    print("6. Парсинг СТС")

    choice = input("\nВведите номер режима (1-6): ").strip()

    if choice == '1':
        process_passports_only()
    elif choice == '2':
        from review_data import review_data
        review_data()
    elif choice == '3':
        submit_applications_only()
    elif choice == '4':
        full_cycle()
    elif choice == '5':
        print("Выход из программы")
        sys.exit(0)
    elif choice == '6':
        print("\n--- ПАРСИНГ СТС ---")
        from parser_sts import process_sts_folder
        process_sts_folder()
    else:
        print("Неверный выбор")


def process_passports_only():
    """Парсинг паспортов и заполнение Excel."""
    from parser_passports import process_passports_folder
    from excel_manager import ExcelManager, is_valid_record
    from config import OUTPUT_DIR
    import os
    
    print("\n--- ПАРСИНГ ПАСПОРТОВ ---")
    passport_data_list = process_passports_folder()
    
    if not passport_data_list:
        print("  ❌ Нет данных для обработки")
        return
    
    excel_mgr = ExcelManager()
    
    # Разделяем на валидные и невалидные
    valid_data = [rec for rec in passport_data_list if is_valid_record(rec)]
    invalid_data = [rec for rec in passport_data_list if not is_valid_record(rec)]
    
    # Записываем валидные
    print("\n--- ЗАПОЛНЕНИЕ EXCEL ---")
    excel_mgr.add_bulk_data(valid_data)
    
    # Невалидные — в review
    if invalid_data:
        review_file = os.path.join(OUTPUT_DIR, 'review.txt')
        with open(review_file, 'a', encoding='utf-8') as f:
            for rec in invalid_data:
                reason = 'нет номера паспорта' if not rec.get('Серия и номер документа') else 'неполные данные'
                f.write(f"\nФайл: {rec.get('_source_file', '?')}\n")
                f.write(f"Причина: {reason}\n")
                f.write(f"Данные: {rec}\n" + '-' * 70 + '\n')
        print(f"  📝 Добавлено в review: {len(invalid_data)} записей")
    
    excel_mgr.close()


def submit_applications_only():
    """Отправка заявок на сайт"""
    print("\n--- ОТПРАВКА ЗАЯВОК ---")
    email = input("Введите email для авторизации: ").strip()
    password = input("Введите пароль (или Enter для входа без пароля): ").strip()
    if not email:
        print("Email не введен")
        return
    
    excel_manager = ExcelManager()
    all_data = excel_manager.get_all_data()
    excel_manager.close()
    
    if not all_data:
        print("Нет данных для отправки")
        return
    
    automation = KonverstaAutomation()
    automation.login(email, password if password else None)
    success_count = 0
    for person_data in all_data:
        if automation.create_pass_application(person_data):
            success_count += 1
    automation.submit_application()
    automation.close()
    print(f"\n✓ Готово! Успешно отправлено {success_count} из {len(all_data)} заявок")


def full_cycle():
    """Полный цикл: парсинг + отправка"""
    print("\n--- ПОЛНЫЙ ЦИКЛ ---")
    process_passports_only()
    print("\nПродолжить с отправкой заявок? (y/n): ")
    if input().strip().lower() == 'y':
        submit_applications_only()


if __name__ == "__main__":
    main()