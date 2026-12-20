# ML-DL-Ops

Учебный проект по MLOps: прогнозирование стоимости аренды жилья Airbnb в Лондоне и автоматизация жизненного цикла ML-модели.

---

## Задача

Регрессия: предсказать цену за ночь (`price`) объявления Airbnb в Лондоне по координатам, вместимости, числу комнат и кроватей, минимальному сроку аренды, району, типу недвижимости и типу жилья.

**Модель:** `RandomForestRegressor` внутри `sklearn.pipeline.Pipeline` (`ColumnTransformer` + `RandomForestRegressor`).
**Метрики:** MAE, RMSE, R².

---

## Структура проекта

```text
01_read_data.ipynb           чтение CSV из S3
01_training.ipynb            разведка: EDA, разбиение, выбор модели, оценка
02_pipeline.ipynb            итоговый Pipeline, сохранение и загрузка model.pkl
03_mlflow.ipynb              эксперименты с MLflow, сравнение гиперпараметров RandomForest
train.py                     скрипт обучения (читает S3, обучает Pipeline, сохраняет model.pkl)
app.py                       FastAPI-приложение (POST /predict, GET /health)
streamlit_app.py             Streamlit-приложение для анализа предсказаний
make_predictions.py          генерация predictions/baseline.csv и predictions/new.csv из S3
predictions/                 готовые CSV с предсказаниями (baseline.csv, new.csv)
tests/                       pytest-тесты (conftest.py, test_data.py, test_pipeline.py, test_artifact.py, test_api.py)
Dockerfile                   Dockerfile для обучения (сервис train)
Dockerfile.api               Dockerfile для API (сервис api)
compose.yaml                 оба сервиса и общий volume
requirements.txt             основные зависимости
requirements-dev.txt         зависимости для тестов (pytest, httpx, python-dotenv)
pytest.ini                   конфигурация pytest
.env.example                 шаблон переменных окружения
.github/workflows/tests.yml  CI: GitHub Actions, запуск pytest
```

---

## Окружение

- Python 3.11+ (локально использовался 3.13)
- Anaconda / conda
- Jupyter Notebook
- Docker Desktop, Docker Compose

Установка зависимостей:

```bash
pip install -r requirements.txt
pip install -r requirements-dev.txt
```

---

## Данные

- **Источник:** Inside Airbnb, Лондон, три снимка 2026 года: март, июнь, сентябрь.
- **Файл:** `s3://mlops26-course-bucket/prepared/listings.csv`
- **Хранилище:** Yandex Object Storage, endpoint `https://storage.yandexcloud.net`, регион `ru-central1`.
- **Разбиение по `snapshot_date`:**
  - `2026-03-21` — train
  - `2026-06-19` — validation / базовая выборка для Streamlit
  - `2026-09-17` — test / новая выборка для Streamlit

Предобработка: `drop_duplicates()`, фильтрация `price` по 1% и 99% квантилям.

---

## Переменные окружения

Создайте в корне файл `.env` (он в `.gitignore`, в Git не попадает) со следующими переменными:

```dotenv
ACCESS_KEY=<ваш access key Yandex Object Storage>
KEY_ID=<ваш key id Yandex Object Storage>
S3_BUCKET=mlops26-course-bucket
S3_KEY=prepared/listings.csv
```

Шаблон без секретов — в `.env.example`.

> В ноутбуках `01_training.ipynb` и `02_pipeline.ipynb` ключи также могут браться из локального `secretkeys.py` (`ACCESS_KEY`, `KEY_ID`), который добавлен в `.gitignore`. В `train.py`, `make_predictions.py` и `03_mlflow.ipynb` используются переменные окружения из `.env` через `python-dotenv`.

---

## Локальная копия данных

Запасная копия CSV может лежать в `data/listings.csv`. При недоступности S3 `read_data` в `train.py` читает локальный файл. Скачать копию можно из ноутбука:

```python
from pathlib import Path
LOCAL_PATH = Path("data/listings.csv")
LOCAL_PATH.parent.mkdir(exist_ok=True)
s3.download_file(S3_BUCKET, S3_KEY, str(LOCAL_PATH))
```

---

## Запуск ноутбуков

```bash
jupyter lab
```

- `01_read_data.ipynb` — чтение CSV из S3.
- `01_training.ipynb` — разведка, разбиение по снимкам, сравнение RandomForest и CatBoost, оценка на test.
- `02_pipeline.ipynb` — итоговый Pipeline (`ColumnTransformer` + `RandomForestRegressor`), сохранение и загрузка `model.pkl`.
- `03_mlflow.ipynb` — три запуска RandomForest с разными гиперпараметрами, логирование параметров, метрик (val/test) и артефактов Pipeline в MLflow, сравнение через `mlflow.search_runs()`.

---

## Обучение в Docker

```bash
cp .env.example .env   # заполните ACCESS_KEY, KEY_ID
docker compose up --build
```

Сервис `train` читает данные из S3, обучает Pipeline и сохраняет `model.pkl` в общий volume. Сервис `api` стартует после успешного завершения `train` (`depends_on: condition: service_completed_successfully`).

Проверить содержимое volume:

```bash
docker compose run --rm train ls -la /artifacts
```

---

## API в Docker

`docker compose up --build` поднимает оба контейнера: `train` обучает модель, затем стартует `api`.

Пример запроса:

```bash
curl http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "latitude": 51.5,
    "longitude": -0.1,
    "accommodates": 2,
    "bathrooms": 1.0,
    "bedrooms": 1.0,
    "beds": 1.0,
    "minimum_nights": 2,
    "neighbourhood_cleansed": "Westminster",
    "property_type": "Entire rental unit",
    "room_type": "Entire home/apt"
  }'
```

Ответ:

```json
{"predicted_price": 150.0}
```

Проверка сервиса: `http://localhost:8000/health`
Документация: `http://localhost:8000/docs`

---

## MLflow

`03_mlflow.ipynb` — три запуска `RandomForestRegressor` с разными гиперпараметрами (`n_estimators`, `max_depth`, `min_samples_leaf`). В каждом запуске логируются:
- гиперпараметры;
- метрики на validation и test (MAE, RMSE, R²);
- Pipeline как артефакт (`model`) и pickle-артефакт.

Сравнение запусков — через `mlflow.search_runs()` с фильтром по тегу `group='random-forest'` и сортировкой по `val_mae ASC`. Лучшая модель загружается из артефакта и проверяется на test без переобучения.

Хранилище локальное: `mlflow.db` (sqlite) и папка `mlruns/` рядом с ноутбуком, в Git не попадают (в `.gitignore`). Просмотр в браузере (опционально):

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

---

## Тесты

Тесты лежат в `tests/`. Мини-датасет и фикстуры собраны в `tests/conftest.py`, клиент S3 подменяется (`FakeS3`), полное обучение и реальный S3 не требуются.

```bash
pip install -r requirements-dev.txt
python -m pytest -v
```

- `test_data.py` — чтение CSV из S3 (FakeS3), fallback на локальный файл, очистка, разбиение по `snapshot_date`.
- `test_pipeline.py` — заполнение пропусков и число предсказаний Pipeline.
- `test_artifact.py` — сохранение/загрузка Pipeline, совпадение предсказаний.
- `test_api.py` — `POST /predict` и `GET /health` через FastAPI `TestClient`.

---

## CI

GitHub Actions запускает тесты на каждый `push` в `main` и на каждый `pull_request`.

Workflow `.github/workflows/tests.yml`:
- ставит Python 3.11;
- устанавливает `requirements.txt` и `requirements-dev.txt`;
- выполняет `python -m pytest -q`.

CI не требует Docker, S3-секретов, MLflow-сервера или полного обучения модели.

---

## Streamlit: анализ предсказаний

Приложение `streamlit_app.py` показывает распределение предсказаний на базовой (июнь) и новой (сентябрь) выборках, статистики (число объектов, среднее, медиана, стд. отклонение), сравнение распределений и среднее по типу жилья.

Готовые CSV лежат в `predictions/` (`baseline.csv`, `new.csv`).

Запуск приложения:

```bash
streamlit run streamlit_app.py
```

В сайдбаре можно загрузить свой CSV с колонкой `prediction`.

Пересоздать CSV из S3 (нужен `.env` с ключами и `model.pkl`):

```bash
python make_predictions.py
```

---

## Примечание по `model.pkl`

`model.pkl` не хранится в Git (добавлен в `.gitignore`) и создаётся при запуске `02_pipeline.ipynb`, `train.py` или Docker-сервиса `train`.