'''Model building, evaluation and persistence for the price forecast.'''

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.preprocessing import (
    CATEGORICAL_FEATURES,
    ENGINEERED_FEATURES,
    METRO_FEATURE,
    NUMERIC_FEATURES,
    MetroPriceEncoder,
)

RANDOM_STATE = 42


def build_pipeline(estimator, scale=False):
    '''Wraps an estimator into the full preprocessing pipeline.

    Все преобразования собраны в один Pipeline намеренно: так кодирование
    станции метро пересчитывается заново на каждом фолде кросс-валидации и
    не подсматривает целевую переменную теста.
    '''
    passthrough_features = NUMERIC_FEATURES + ENGINEERED_FEATURES + [METRO_FEATURE]

    numeric_step = StandardScaler() if scale else 'passthrough'

    column_transformer = ColumnTransformer([
        ('num', numeric_step, passthrough_features),
        ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), CATEGORICAL_FEATURES),
    ])

    return Pipeline([
        ('metro', MetroPriceEncoder()),
        ('features', column_transformer),
        ('model', estimator),
    ])


def get_candidate_models():
    '''Returns the models compared in notebooks/02_modeling.ipynb.

    Линейная регрессия — базовое решение (baseline), с которым сравниваются
    остальные: если сложная модель не обходит её заметно, усложнение не
    оправдано. Случайный лес и градиентный бустинг умеют ловить нелинейности
    и взаимодействия признаков, которых линейная модель не видит.
    '''
    return {
        'Линейная регрессия': build_pipeline(LinearRegression(), scale=True),
        'Случайный лес': build_pipeline(RandomForestRegressor(
            n_estimators=300,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )),
        'Градиентный бустинг': build_pipeline(HistGradientBoostingRegressor(
            max_iter=500,
            learning_rate=0.05,
            random_state=RANDOM_STATE,
        )),
    }


def evaluate(model, X, y):
    '''Scores a fitted model and reports the errors in roubles.

    Модель обучена на log(Price), поэтому метрики считаются дважды: R² в
    логарифмах показывает качество самой регрессии, а MAE/RMSE/MAPE в рублях
    отвечают на практический вопрос «на сколько модель ошибается в деньгах».
    '''
    y_pred_log = model.predict(X)

    # exp() от предсказания в логарифмах даёт медианную, а не среднюю цену —
    # для оценки ошибки в рублях этого достаточно, но при сравнении с
    # фактической выручкой нужна поправка на смещение.
    y_true = np.exp(np.asarray(y))
    y_pred = np.exp(y_pred_log)

    errors = y_true - y_pred
    ss_res = float(np.sum(errors ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))

    log_errors = np.asarray(y) - y_pred_log
    log_ss_res = float(np.sum(log_errors ** 2))
    log_ss_tot = float(np.sum((np.asarray(y) - np.mean(y)) ** 2))

    return {
        'MAE, ₽': float(np.mean(np.abs(errors))),
        'RMSE, ₽': float(np.sqrt(np.mean(errors ** 2))),
        'MAPE, %': float(np.mean(np.abs(errors / y_true)) * 100),
        'R² (₽)': 1 - ss_res / ss_tot,
        'R² (log)': 1 - log_ss_res / log_ss_tot,
    }


def compare_models(models, X_train, y_train, X_test, y_test):
    '''Fits every candidate and returns a comparison table sorted by MAPE.'''
    rows = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        rows[name] = evaluate(model, X_test, y_test)

    table = pd.DataFrame(rows).T

    return table.sort_values('MAPE, %')


def cross_validate_model(model, X, y, n_splits=5):
    '''Runs K-fold cross-validation and returns R² on the log scale per fold.

    Одна случайная разбивка train/test может как повезти, так и нет.
    Кросс-валидация показывает, насколько результат устойчив.
    '''
    folds = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)

    return cross_val_score(model, X, y, cv=folds, scoring='r2', n_jobs=-1)


def save_model(model, path='models/best_model.pkl'):
    '''Persists a fitted pipeline.'''
    import os

    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)

    return path


def load_model(path='models/best_model.pkl'):
    '''Loads a pipeline saved by save_model().'''
    return joblib.load(path)


def predict_price(model, area, rooms, floor, total_floors, metro_station,
                  minutes_to_metro, renovation, is_new_building,
                  living_area=None, kitchen_area=None):
    '''Predicts the price of a single apartment in roubles.

    Обёртка для демо-приложения: принимает параметры квартиры «как их вводит
    пользователь» и сама собирает нужные модели признаки.
    '''
    # Типичные пропорции из обучающей выборки — если пользователь не знает
    # жилую площадь и площадь кухни, подставляем медианные доли.
    if living_area is None:
        living_area = area * 0.55
    if kitchen_area is None:
        kitchen_area = area * 0.19

    row = pd.DataFrame([{
        'Area': area,
        'Living area': living_area,
        'Kitchen area': kitchen_area,
        'Number of rooms': rooms,
        'Floor': floor,
        'Number of floors': total_floors,
        'Minutes to metro': minutes_to_metro,
        'floor_ratio': floor / total_floors,
        'is_first_floor': int(floor == 1),
        'is_last_floor': int(floor == total_floors),
        'living_ratio': living_area / area,
        'kitchen_ratio': kitchen_area / area,
        'is_new_building': int(is_new_building),
        'Renovation': renovation,
        'Metro station': metro_station,
    }])

    return float(np.exp(model.predict(row)[0]))
