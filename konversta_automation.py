import time
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.chrome.service import Service
from webdriver_manager.chrome import ChromeDriverManager
from config import KONVERSTA_URL


class KonverstaAutomation:
    def __init__(self):
        options = webdriver.ChromeOptions()
        options.add_argument('--start-maximized')
        # options.add_argument('--headless')  # Раскомментируйте для работы в фоне
        
        self.driver = webdriver.Chrome(
            service=Service(ChromeDriverManager().install()),
            options=options
        )
        self.wait = WebDriverWait(self.driver, 10)
    
    def login(self, email, password=None):
        """Авторизация на сайте"""
        print(f"Открытие сайта: {KONVERSTA_URL}")
        self.driver.get(KONVERSTA_URL)
        time.sleep(3)
        
        # Ввод email
        email_field = self.wait.until(
            EC.presence_of_element_located((By.NAME, "email"))
        )
        email_field.clear()
        email_field.send_keys(email)
        
        # Если есть пароль - вводим
        if password:
            password_field = self.wait.until(
                EC.presence_of_element_located((By.NAME, "password"))
            )
            password_field.clear()
            password_field.send_keys(password)
        
        # Нажатие кнопки входа
        login_button = self.wait.until(
            EC.element_to_be_clickable((By.XPATH, "//button[contains(text(), 'Войти')]"))
        )
        login_button.click()
        
        print("Авторизация выполнена")
        time.sleep(5)
    
    def create_pass_application(self, person_data, pass_type='Личный', purpose='Деловой визит'):
        """Создание заявки на пропуск"""
        print(f"Создание заявки для: {person_data.get('Фамилия', '')} {person_data.get('Имя', '')}")
        
        try:
            # Переход к созданию новой заявки
            # (здесь нужно добавить логику навигации по сайту)
            
            # Заполнение полей формы
            # Фамилия
            self._fill_field("Фамилия", person_data.get('Фамилия', ''))
            
            # Имя
            self._fill_field("Имя", person_data.get('Имя', ''))
            
            # Отчество
            self._fill_field("Отчество", person_data.get('Отчество', ''))
            
            # Дата рождения
            if person_data.get('Дата рождения'):
                self._fill_date_field("Дата рождения", person_data['Дата рождения'])
            
            # Серия и номер документа
            self._fill_field("Серия и номер", person_data.get('Серия и номер документа', ''))
            
            # Код подразделения
            self._fill_field("Код подразделения", person_data.get('Код подразделения', ''))
            
            print("Заявка успешно создана")
            return True
            
        except Exception as e:
            print(f"Ошибка при создании заявки: {e}")
            return False
    
    def _fill_field(self, field_name, value):
        """Заполнение поля формы"""
        if not value:
            return
        
        try:
            # Попытка найти поле по различным селекторам
            field = self.wait.until(
                EC.presence_of_element_located((
                    By.XPATH,
                    f"//label[contains(text(), '{field_name}')]/following::input[1]"
                ))
            )
            field.clear()
            field.send_keys(value)
            print(f"  Заполнено поле '{field_name}': {value}")
        except Exception as e:
            print(f"  Не удалось заполнить поле '{field_name}': {e}")
    
    def _fill_date_field(self, field_name, date_value):
        """Заполнение поля даты"""
        if not date_value:
            return
        
        try:
            field = self.wait.until(
                EC.presence_of_element_located((
                    By.XPATH,
                    f"//label[contains(text(), '{field_name}')]/following::input[1]"
                ))
            )
            field.clear()
            field.send_keys(date_value.strftime('%d.%m.%Y'))
            print(f"  Заполнено поле '{field_name}': {date_value.strftime('%d.%m.%Y')}")
        except Exception as e:
            print(f"  Не удалось заполнить поле '{field_name}': {e}")
    
    def submit_application(self):
        """Отправка заявки"""
        try:
            submit_button = self.wait.until(
                EC.element_to_be_clickable((
                    By.XPATH,
                    "//button[contains(text(), 'Отправить') or contains(text(), 'Сохранить')]"
                ))
            )
            submit_button.click()
            print("Заявка отправлена")
            time.sleep(3)
        except Exception as e:
            print(f"Ошибка при отправке заявки: {e}")
    
    def close(self):
        """Закрытие браузера"""
        self.driver.quit()
        print("Браузер закрыт")


if __name__ == "__main__":
    # Тестовый запуск
    automation = KonverstaAutomation()
    
    # Пример данных
    test_person = {
        'Фамилия': 'Иванов',
        'Имя': 'Иван',
        'Отчество': 'Иванович',
        'Дата рождения': datetime.datetime(1990, 1, 15),
        'Серия и номер документа': '4020 123456',
        'Код подразделения': '780-088'
    }
    
    # Запуск (требует авторизации)
    # automation.login("your_email@example.com", "your_password")
    # automation.create_pass_application(test_person)
    # automation.submit_application()
    
    automation.close()