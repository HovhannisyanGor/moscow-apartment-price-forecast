'''Cleaning and feature engineering for the Moscow apartment price dataset.

The functions here mirror the exploratory steps from notebooks/01_eda.ipynb so
that the same transformations can be reused in modelling and in the demo app.
'''

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


# Границы отсечения выбросов. Обоснование порогов — в notebooks/01_eda.ipynb:
# выше 100 млн ₽ и 300 м² остаётся менее 1% объявлений (элитный сегмент живёт
# по другим законам ценообразования), а площадь ниже 10 м² — явные ошибки ввода.
MAX_PRICE = 100_000_000
MIN_AREA = 10
MAX_AREA = 300
MAX_ROOMS = 6

# Признаки, которые попадают в модель без преобразований.
NUMERIC_FEATURES = [
    'Area',
    'Living area',
    'Kitchen area',
    'Number of rooms',
    'Floor',
    'Number of floors',
    'Minutes to metro',
]

# Признаки, созданные в add_features().
ENGINEERED_FEATURES = [
    'floor_ratio',
    'is_first_floor',
    'is_last_floor',
    'living_ratio',
    'kitchen_ratio',
    'is_new_building',
]

# Категориальный признак — кодируется one-hot внутри пайплайна.
CATEGORICAL_FEATURES = ['Renovation']

# Станция метро не идёт в модель напрямую (308 категорий), её заменяет
# MetroPriceEncoder на один числовой признак.
LOCATION_FEATURE = 'Metro station'

# Признак, который добавляет MetroPriceEncoder.
METRO_FEATURE = 'metro_price_per_sqm'

TARGET = 'log_price'


def load_raw(path='data/raw/moscow_raw.csv'):
    '''Loads the raw parser output.'''
    return pd.read_csv(path)


def clean_data(df, region='Moscow'):
    '''Filters the raw ads down to a modelling-ready subset.

    Keeps only the requested region, drops price/area/room outliers and
    normalises metro station names.
    '''
    result = df[df['Region'] == region].copy()

    # В выгрузке парсера часть названий станций приходит с ведущим пробелом
    # (' Арбатская' и 'Арбатская' считались разными станциями — 533 уникальных
    # значения вместо 308). Без нормализации ломается кодирование локации.
    result[LOCATION_FEATURE] = result[LOCATION_FEATURE].str.strip()

    result = result[
        (result['Price'] <= MAX_PRICE)
        & (result['Area'].between(MIN_AREA, MAX_AREA))
        & (result['Number of rooms'] <= MAX_ROOMS)
    ]

    return result.reset_index(drop=True)


def add_features(df):
    '''Adds the engineered features used by the models.'''
    result = df.copy()

    # Положение квартиры по высоте дома: первый и последний этажи традиционно
    # дешевле, а сама доля этажа отражает «видовые» верхние этажи.
    result['floor_ratio'] = result['Floor'] / result['Number of floors']
    result['is_first_floor'] = (result['Floor'] == 1).astype(int)
    result['is_last_floor'] = (result['Floor'] == result['Number of floors']).astype(int)

    # Планировочные пропорции: при равной площади квартира с большой кухней и
    # меньшей долей жилой площади обычно новее и дороже.
    result['living_ratio'] = result['Living area'] / result['Area']
    result['kitchen_ratio'] = result['Kitchen area'] / result['Area']

    result['is_new_building'] = (result['Apartment type'] == 'New building').astype(int)

    return result


def build_xy(df):
    '''Splits a prepared frame into the feature matrix X and the target y.

    The target is log(Price): цены распределены логнормально (см. 01_eda.ipynb),
    и логарифмирование делает ошибку модели относительной, а не абсолютной.
    '''
    features = NUMERIC_FEATURES + ENGINEERED_FEATURES + CATEGORICAL_FEATURES + [LOCATION_FEATURE]

    X = df[features].copy()
    y = np.log(df['Price'])

    return X, y


def prepare_dataset(path='data/raw/moscow_raw.csv'):
    '''Runs the full raw -> (X, y) pipeline in one call.'''
    df = clean_data(load_raw(path))
    df = add_features(df)

    return build_xy(df)


class MetroPriceEncoder(BaseEstimator, TransformerMixin):
    '''Replaces the metro station name with the local price level.

    Станция метро — единственный географический признак в данных, но её нельзя
    подать в модель напрямую: 308 категорий при 14 тыс. наблюдений дают
    переобучение на редких станциях. Вместо этого каждая станция заменяется
    медианной ценой за м² вокруг неё.

    Медианы считаются только в fit(), то есть на обучающей выборке. Это
    принципиально: расчёт по всем данным сразу — это утечка целевой переменной
    (target leakage), из-за которой метрики на тесте оказались бы завышенными.

    Parameters
    ----------
    min_count : int
        Минимальное число объявлений у станции. Для более редких станций
        (и для станций, не встретившихся при обучении) подставляется
        глобальная медиана — оценка по 2-3 объявлениям слишком шумная.
    '''

    def __init__(self, min_count=5):
        self.min_count = min_count

    def fit(self, X, y):
        # y — это log(Price), поэтому возвращаемся к рублям.
        price_per_sqm = np.exp(np.asarray(y)) / X['Area'].to_numpy()

        stats = pd.DataFrame({
            'station': X[LOCATION_FEATURE].to_numpy(),
            'price_per_sqm': price_per_sqm,
        })
        grouped = stats.groupby('station')['price_per_sqm'].agg(['median', 'count'])
        reliable = grouped.loc[grouped['count'] >= self.min_count, 'median']

        self.station_medians_ = reliable.to_dict()
        self.global_median_ = float(np.median(price_per_sqm))

        return self

    def transform(self, X):
        result = X.copy()

        result[METRO_FEATURE] = (
            result[LOCATION_FEATURE]
            .map(self.station_medians_)
            .astype('float64')
            .fillna(self.global_median_)
        )

        return result.drop(columns=[LOCATION_FEATURE])

    def get_feature_names_out(self, input_features=None):
        names = [name for name in input_features if name != LOCATION_FEATURE]

        return np.asarray(names + [METRO_FEATURE], dtype=object)
