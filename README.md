# Цена объявления на Дроме

Регрессия: по характеристикам машины оценить цену объявления в рублях.
Данные читаются из S3. Предобработка и модель будут в одном Pipeline.
Обучение и HTTP API запускаются двумя контейнерами с общим Docker volume.

## Задача
Модель - регрессия Ridge.

Выборка делится 80/20, random_state=42.

На тесте считаются MAE, RMSE и R2.

Числовые и категориальные признаки обрабатываются по-разному, поэтому нужен ColumnTransformer.
У названия машины и типа кузова много редких значений, для них one-hot будет ограничен.
Медиана, масштаб и категории оцениваются только на тренировочной выборке.

## Данные
Архив объявлений Дрома за 2007–2025 годы:

- https://huggingface.co/datasets/zavzyatiy/cars_from_drom.ru_archive_2007-2025

В обучение попадают объявления с датой размещения в 2025 году, колонка "Дата размещения объявления".
Архив обрывается на 14 июля 25 года. 
Полный CSV в Git не хранится. Скрипт подготовки скачает архив, оставит 2025 год и положит файл в S3.
Код обучения читает только объект из S3 через boto3.

Перед обучением отбрасываются цены ниже 50 000 и выше 20 000 000 рублей, год выпуска вне 1980–2026 и пробег вне 0–1 000 000 км.
## Настройка S3

Ключи в Git не коммитятся. Код читает их из окружения.

| Переменная | Назначение | Локальный MinIO |
|---|---|---|
| AWS_ACCESS_KEY_ID | ключ доступа | minioadmin |
| AWS_SECRET_ACCESS_KEY | секретный ключ | minioadmin |
| AWS_DEFAULT_REGION | регион | us-east-1 |
| S3_ENDPOINT_URL | адрес S3 на компьютере | http://localhost:9000 |
| S3_ENDPOINT_URL_DOCKER | адрес S3 из контейнера обучения | http://host.docker.internal:9000 |
| S3_BUCKET | бакет | ml-cars |
| S3_KEY | файл в бакете | data/drom_2025.csv |

Файл .env создаётся локально из .env.example и в репозиторий не добавляется.


Локальное хранилище собирается так:

    docker build -t local-minio docker/minio
    docker run -d --name minio -p 9000:9000 -p 9001:9001 -e MINIO_ROOT_USER=minioadmin -e MINIO_ROOT_PASSWORD=minioadmin local-minio

Консоль: http://localhost:9001. Дальше скрипт загрузит срез 2025 года в бакет ml-cars:

    .\.venv\Scripts\python scripts\upload_dataset.py
## Структура

notebooks/          ноутбуки обучения и Pipeline
src/                чтение из S3, Pipeline, обучение, FastAPI
scripts/            срез 2025 года и загрузка в S3
docker/train/       образ обучения
docker/api/         образ API
docker/minio/       локальное S3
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


Docker, сервис обучения:

    docker compose up --build train

MinIO должен быть уже запущен, файл лежит в бакете ml-cars. Команда завершается сама, код выхода 0. В логе есть source=s3://ml-cars/data/drom_2025.csv, mae, rmse, r2 и saved=/app/models/model.pkl. Ключи читаются из .env и в образ не попадают. model.pkl остаётся в Docker volume models.

HTTP API и пример запроса будут в следующей части.

Проверка предсказания:

    curl.exe -X POST http://localhost:8000/predict -H "Content-Type: application/json" --data-binary "@examples/car.json"

Остановка:

    docker compose down
    docker stop minio
