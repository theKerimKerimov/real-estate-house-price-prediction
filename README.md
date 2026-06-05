# Прогнозирование стоимости жилья (США)

| | |
|---|---|
| ![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white) | ![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.5%2B-F7931E?logo=scikit-learn&logoColor=white) |
| ![Pandas](https://img.shields.io/badge/Pandas-2.x-150458?logo=pandas&logoColor=white) | ![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white) |
| ![LightGBM](https://img.shields.io/badge/LightGBM-4.x-9ACD32?logo=lightgbm&logoColor=white) | ![XGBoost](https://img.shields.io/badge/XGBoost-2.x-3776AB?logo=xgboost&logoColor=white) |
| ![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white) | ![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white) |
| ![Optuna](https://img.shields.io/badge/Optuna-3.4%2B-4B0082) | ![License](https://img.shields.io/badge/License-MIT-yellow.svg) |
| [![GitHub](https://img.shields.io/badge/GitHub-theKerimKerimov-181717?logo=github)](https://github.com/theKerimKerimov/real-estate-house-price-prediction) | ![Status](https://img.shields.io/badge/Status-Completed-success.svg) |

End-to-end ML-решение для прогнозирования цен на жилую недвижимость в США: от EDA и обучения модели до REST API с полным препроцессингом на inference.

**Год:** 2026

---

## Структура проекта

```
├── LICENSE
├── README.md
├── requirements.txt                      # Зависимости для обучения
├── requirements-dev.txt                  # + Jupyter для ноутбука
├── data/
│   └── data.csv                          # Не в git — см. раздел «Датасет»
├── models/
│   └── best_model_final.joblib           # Не в git — после обучения в ноутбуке
├── notebooks/
│   └── housing_price_prediction.ipynb    # EDA → обучение → оценка
└── deployment/                           # REST API (FastAPI)
    ├── .env.example                      # Шаблон конфигурации
    ├── Dockerfile
    ├── requirements.txt
    ├── convert_artifact.py
    ├── prepare_artifacts.py
    ├── test_preprocessing.py
    ├── model/
    │   └── deployment_artifact.joblib      # Не в git — после convert_artifact
    └── app/
        ├── config.py
        ├── schemas.py
        ├── predictor.py
        └── main.py
```

---

## Датасет

Исходный файл `data/data.csv` содержит **~377 000 объявлений** о продаже жилой недвижимости в 39 штатах США.

### Получение данных

Файл **не включён в репозиторий** (объём). Для запуска:

1. Скачайте датасет с [Google Drive](https://drive.google.com/drive/folders/1hqbFz2tW9QcpYOUar9q0hPClFRUAkucH?usp=drive_link)
2. Поместите `data.csv` в папку `data/`

Источник: внешний датасет объявлений о недвижимости (США); в репозитории хранится только ссылка на скачивание.

### Структура данных

| Поле | Описание |
|------|----------|
| `status` | Статус объявления (`Active`, `for sale`, `foreclosure`, …) |
| `propertyType` | Тип недвижимости |
| `sqft` | Площадь (строка: `"2,500 sqft"`) |
| `beds`, `baths`, `stories` | Комнаты / ванные / этажи |
| `state`, `city`, `zipcode` | Геолокация |
| `fireplace` | Камин |
| `private pool`, `PrivatePool` | Бассейн |
| `homeFacts` | JSON с характеристиками дома |
| `schools` | JSON со школами и рейтингами |
| `target` | Цена (`"$418,000"`) |

---

## Ноутбук — основные этапы

Файл: `notebooks/housing_price_prediction.ipynb`

### 1. EDA

Статистика, пропуски, распределение цены → `target_log = log1p(target)`, визуализации, статистические тесты по категориям.

### 2. Очистка и feature engineering

Парсинг строковых полей, нормализация категорий, JSON (`homeFacts`, `schools`), флаги, квантильная фильтрация выбросов, удаление `price_per_sqft` (утечка цели).

### 3. Признаки (19 до OHE → 64 после OHE)

| Тип | Признаки |
|-----|----------|
| Числовые (9) | `sqft_num`, `beds_num`, `baths_num`, `stories_num`, `lotsize_sqft`, `house_age`, `avg_school_rating`, `avg_school_distance`, `sqft_per_room` |
| Бинарные (7) | `is_single_family`, `has_fireplace`, `has_pool`, `has_heating`, `has_cooling`, `has_parking`, `is_new_construction` |
| Категориальные (3) | `state`, `property_type_main`, `status_norm` |

`city_clean` и `zipcode_clean` исключены из-за высокой кардинальности; гео — через `state`.

### 4. Моделирование

После очистки: **~334 500** объектов. Разбиение **70 / 15 / 15** (стратификация по `state`):

| Выборка | Объектов (прибл.) |
|---------|-------------------|
| Train | 234 145 |
| Valid | 50 174 |
| Test | 50 175 |

| Модель | R² (valid, исходная шкала) |
|--------|---------------------------|
| DummyRegressor | −0.04 |
| Ridge | −0.54 |
| RandomForest (Optuna) | 0.50 |
| XGBoost (Optuna) | 0.52 |
| LightGBM (Optuna) | **0.54** |

Подбор гиперпараметров: **Optuna**, 3-fold CV, `neg_root_mean_squared_error`.

### 5. Финальная модель — LightGBM (Optuna)

Метрики на **тестовой** выборке:

| Метрика | Лог-шкала | Исходная шкала |
|---------|-----------|----------------|
| RMSE | 0.5534 | $1,481,058 |
| MAE | 0.3646 | $262,644 |
| R² | 0.7741 | 0.4635 |

---

## Deployment (REST API)

Сервис принимает **сырые записи** как в CSV и выполняет тот же препроцессинг, что при обучении, затем `expm1` для цены в долларах.

### Запуск

```bash
cd deployment
cp .env.example .env
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Docker:

```bash
cd deployment
docker build -t housing-api .
docker run -p 8000:8000 housing-api
```

Документация: `http://localhost:8000/docs`

### Конфигурация (`deployment/.env`)

| Переменная | Описание | По умолчанию |
|------------|----------|--------------|
| `APP_ARTIFACT_PATH` | Путь к артефакту (от `deployment/`) | `model/deployment_artifact.joblib` |
| `APP_MAX_BATCH_SIZE` | Лимит батча | `100` |

### Эндпоинты

- `POST /predict` — батч предсказаний (формат полей как в CSV)
- `GET /health` — статус и загрузка модели

### Артефакт для API

```bash
# из корня проекта, после появления models/best_model_final.joblib
python deployment/convert_artifact.py
```

Альтернатива: ячейка в конце ноутбука по `deployment/prepare_artifacts.py`.

### Проверка препроцессинга

```bash
python deployment/test_preprocessing.py
```

---

## Быстрый старт (с нуля)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate

pip install -r requirements-dev.txt
pip install -r deployment/requirements.txt

# 1) Положить data/data.csv (см. Google Drive выше)
# 2) Открыть и выполнить notebooks/housing_price_prediction.ipynb
#    → сохранится models/best_model_final.joblib

python deployment/convert_artifact.py

cd deployment
cp .env.example .env
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

---

## Стек

**Обучение:** pandas, numpy, scikit-learn, XGBoost, LightGBM, Optuna, matplotlib, seaborn, scipy, joblib.

**API:** FastAPI, uvicorn, Pydantic, pydantic-settings, Docker.

---

## 👤 Автор

**Karim** · 2026

[![GitHub](https://img.shields.io/badge/GitHub-theKerimKerimov-181717?logo=github)](https://github.com/theKerimKerimov)<br>
[![Kaggle](https://img.shields.io/badge/Kaggle-kerimkerimov-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/kerimkerimov)<br>
[![LinkedIn](https://img.shields.io/badge/LinkedIn-kerim--kerimov-0A66C2?logo=linkedin&logoColor=white)](https://www.linkedin.com/in/kerim-kerimov-79323b400)<br>
[![LeetCode](https://img.shields.io/badge/LeetCode-KerimK-FFA116?logo=leetcode&logoColor=black)](https://leetcode.com/u/KerimK)<br>
[![Email](https://img.shields.io/badge/Email-k.kerimow%40yandex.ru-EA4335?logo=gmail&logoColor=white)](mailto:k.kerimow@yandex.ru)<br>
[![Telegram](https://img.shields.io/badge/Telegram-@theDagestani-26A5E4?logo=telegram&logoColor=white)](https://t.me/theDagestani)<br>

📍 Москва