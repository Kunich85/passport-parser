"""
check_deps.py — Проверка зависимостей системы парсинга паспортов
"""
import os
import sys
import shutil

print(f"Python: {sys.version}")
print(f"Path: {sys.executable}\n")

libs = {
    'numpy': 'numpy',
    'opencv-python-headless': 'cv2',
    'pytesseract': 'pytesseract',
    'pymupdf': 'pymupdf',
    'openpyxl': 'openpyxl',
    'pillow': 'PIL',
    'easyocr': 'easyocr',
    'pillow_heif': 'pillow_heif',
    'tqdm': 'tqdm',
    'selenium': 'selenium',
    'webdriver-manager': 'webdriver_manager',
    'torch': 'torch',
    'transformers': 'transformers',
    'qwen-vl-utils': 'qwen_vl_utils',
    'accelerate': 'accelerate',
    # Удалённые — должны показать ❌
    'paddleocr': 'paddleocr',
    'paddlepaddle': 'paddle',
    'doctr': 'doctr',
}

for pkg_name, import_name in libs.items():
    try:
        mod = __import__(import_name)
        version = getattr(mod, '__version__', None)
        if version is None:
            if import_name == 'cv2':
                version = mod.__version__
            elif import_name == 'PIL':
                version = mod.__version__
            elif import_name == 'pymupdf':
                version = mod.__version__
            elif import_name == 'easyocr':
                version = mod.__version__
        print(f"  ✅ {pkg_name} {version or '(installed)'}")
    except ImportError:
        print(f"  ❌ {pkg_name} — NOT INSTALLED")

tesseract_path = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
if os.path.isfile(tesseract_path):
    import subprocess
    result = subprocess.run([tesseract_path, '--version'], capture_output=True, text=True, timeout=5)
    print(f"  ✅ Tesseract: {result.stdout.split(chr(10))[0]}")
else:
    print(f"  ❌ Tesseract: не найден")

project_dir = r"D:\Shared\Татьяна\МАКРОС-ПНТ"
print(f"\n  {'✅' if os.path.isdir(project_dir) else '❌'} Project: {project_dir}")
for fname in ('config.py', 'parser_passports.py', 'main.py', 'konversta_automation.py'):
    fpath = os.path.join(project_dir, fname)
    print(f"  {'✅' if os.path.isfile(fpath) else '❌'} {fname}")

total, used, free = shutil.disk_usage("D:\\")
print(f"\n  💾 Disk D: total={total // (1024**3)} GB, free={free // (1024**3)} GB")

print("\n" + "=" * 60)
print("РЕЗЮМЕ:")
print("  Основной движок OCR: EasyOCR + Tesseract")
print("  Fallback для сложных случаев: Qwen2.5-VL-7B")
print("  Удалённые (не нужны): paddleocr, paddlepaddle, doctr")
print("  Для отправки заявок: selenium + webdriver-manager")
print("=" * 60)