# **Изначально проект сделан в рамках собственного интереса: предсказание цены объявления на Дроме, затем переведен на данные курса в соответствие с ДЗ.**



# Цена объявления Airbnb в Лондоне

Регрессия: по характеристикам объявления оценить цену за сутки в фунтах.

Данные читаются из Yandex Object Storage через boto3.

Предобработка и модель собраны в одном sklearn Pipeline.

## Задача
Модель — регрессия Ridge.

Обучение: снимок 2026-03-21.

Метрики MAE, RMSE и R2: снимок 2026-09-17.

Случайное разбиение не используется: один listing_id встречается в нескольких снимках.

Числовые и категориальные признаки обрабатываются по-разному, поэтому нужен ColumnTransformer.
Медиана, масштаб и категории оцениваются только на мартовском снимке.

## Данные
Файл курса: s3://mlops26-course-bucket/prepared/listings.csv.

В таблице 20151 объявление Inside Airbnb London и три снимка: 2026-03-21, 2026-06-19, 2026-09-17.

Колонки: listing_id, snapshot_date, latitude, longitude, accommodates, bathrooms, bedrooms, beds, minimum_nights, neighbourhood_cleansed, property_type, room_type, price.
В признаки не входят listing_id и snapshot_date. Пропуски заполняется в Pipeline.

## Настройка S3

Ключи в Git не коммитятся. Код читает их из окружения.

| Переменная | Назначение | Значение |
|---|---|---|
| AWS_ACCESS_KEY_ID | ключ доступа | из выданного файла, только в .env |
| AWS_SECRET_ACCESS_KEY | секретный ключ | из выданного файла, только в .env |
| AWS_DEFAULT_REGION | регион | ru-central1 |
| S3_ENDPOINT_URL | адрес S3 | https://storage.yandexcloud.net |
| S3_BUCKET | бакет | mlops26-course-bucket |
| S3_KEY | файл в бакете | prepared/listings.csv |

Файл .env создаётся локально из .env.example.
Предварительно скачивать CSV не нужно: ноутбуки и src/train.py читают объект из бакета.

## Структура

notebooks/          ноутбуки обучения и Pipeline
src/                чтение из S3, Pipeline, обучение, FastAPI
docker/train/       образ обучения
docker/api/         образ API
examples/           пример JSON-запроса
models/             сюда записывается model.pkl, в Git его нет

## Команды запуска

Окружение:

    py -3.12 -m venv .venv
    .\.venv\Scripts\python -m pip install -r requirements.txt

Ноутбуки, после того как файлы появятся в репозитории:

    .\.venv\Scripts\python -m jupyter notebook notebooks/01_training.ipynb

Локальное обучение и API:

    .\.venv\Scripts\python -m src.train
    .\.venv\Scripts\python -m uvicorn src.api:app --host 127.0.0.1 --port 8000


Docker:

    docker compose up --build

Сначала сервис train читает s3, обучает Pipeline на снимке 2026-03-21 и сохраняет model.pkl в volume models. Метрики считаются на снимке 2026-09-17. После кода 0 поднимается API на порту 8000. Ключи остаются в .env.

Проверка предсказания:

    curl.exe -X POST http://localhost:8000/predict -H "Content-Type: application/json" --data-binary "@examples/listing.json"

Ответ содержит price_gbp.

Остановка:

    docker compose down

## MLflow

Ноутбук notebooks/03_mlflow.ipynb читает данные из S3, обучает 10 вариантов Pipeline и пишет параметры, метрики теста и сам Pipeline в локальный каталог mlflow.db. Сравнение запусков выводится через mlflow.search_runs(). Сервер MLflow не нужен.

    .\.venv\Scripts\python -m pip install -r requirements.txt
    .\.venv\Scripts\python -m jupyter notebook notebooks/03_mlflow.ipynb


## Тесты

Тесты лежат в tests/ и запускаются без S3, без Docker и без полного обучения.

    .\.venv\Scripts\python -m pip install -r requirements.txt
    .\.venv\Scripts\python -m pytest

## CI

GitHub Actions запускает pytest при push и pull_request. Workflow лежит в .github/workflows/tests.yml. Для проверки надо открыть вкладку Actions в репозитории, гже последний запуск tests должен быть зеленым

## Streamlit

Приложение app.py загружает CSV с предсказаниями, показывает число объектов, статистики и распределение predicted_price. Базовая и новая выборки сравниваются на одинаковых интервалах. Если файл не выбран, используются examples/predictions_baseline.csv и examples/predictions_new.csv. Эти CSV создаёт scripts/make_prediction_samples.py

    .\.venv\Scripts\python scripts\make_prediction_samples.py
    .\.venv\Scripts\python -m streamlit run app.py****