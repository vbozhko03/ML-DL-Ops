# Используем официальный легковесный образ Python
FROM python:3.10-slim
# Устанавливаем рабочую директорию внутри контейнера
WORKDIR /app
# Копируем файл с зависимостями и устанавливаем их
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt


COPY train.py .
CMD ["python", "train.py"]