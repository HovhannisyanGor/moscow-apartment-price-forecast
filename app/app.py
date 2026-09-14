'''Streamlit demo for the apartment price model.

Run from the project root:
    streamlit run app/app.py
'''

import os
import sys

import pandas as pd
import streamlit as st

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.model import load_model, predict_price

MODEL_PATH = 'models/best_model.pkl'
DATA_PATH = 'data/processed/moscow_clean.csv'

# В данных типы ремонта записаны по-английски — показываем пользователю русские названия.
RENOVATION_LABELS = {
    'Без ремонта': 'Without renovation',
    'Косметический': 'Cosmetic',
    'Евроремонт': 'European-style renovation',
    'Дизайнерский': 'Designer',
}


@st.cache_resource
def get_model():
    return load_model(MODEL_PATH)


@st.cache_data
def get_stations():
    df = pd.read_csv(DATA_PATH)

    return sorted(df['Metro station'].dropna().unique())


st.set_page_config(page_title='Оценка стоимости квартиры', page_icon='🏠')

st.title('🏠 Оценка стоимости квартиры в Москве')
st.caption(
    'Модель обучена на объявлениях ЦИАН. Средняя ошибка прогноза — около 10%. '
    'Оценивается цена предложения, а не цена реальной сделки.'
)

if not os.path.exists(MODEL_PATH):
    st.error(
        f'Не найден файл модели `{MODEL_PATH}`. '
        'Сначала выполните ноутбук `notebooks/02_modeling.ipynb` — он обучает и сохраняет модель.'
    )
    st.stop()

model = get_model()
stations = get_stations()

col_left, col_right = st.columns(2)

with col_left:
    st.subheader('Параметры квартиры')
    area = st.number_input('Общая площадь, м²', min_value=10.0, max_value=300.0, value=55.0, step=1.0)
    rooms = st.selectbox(
        'Количество комнат',
        options=[0, 1, 2, 3, 4, 5, 6],
        index=2,
        format_func=lambda x: 'Студия' if x == 0 else str(x),
    )
    renovation_label = st.selectbox('Ремонт', options=list(RENOVATION_LABELS))
    is_new_building = st.checkbox('Новостройка')

with col_right:
    st.subheader('Дом и расположение')
    total_floors = st.number_input('Этажей в доме', min_value=1, max_value=97, value=17, step=1)
    floor = st.number_input('Этаж', min_value=1, max_value=int(total_floors), value=min(7, int(total_floors)), step=1)
    station = st.selectbox('Станция метро', options=stations, index=stations.index('Академическая'))
    minutes_to_metro = st.slider('Минут до метро пешком', min_value=1, max_value=60, value=10)

with st.expander('Уточнить планировку (необязательно)'):
    st.caption('Если не заполнять, будут использованы типичные пропорции для такой площади.')
    use_custom_layout = st.checkbox('Указать жилую площадь и кухню')
    living_area = st.number_input(
        'Жилая площадь, м²', min_value=2.0, max_value=250.0, value=round(area * 0.55, 1), step=1.0,
        disabled=not use_custom_layout,
    )
    kitchen_area = st.number_input(
        'Площадь кухни, м²', min_value=1.0, max_value=90.0, value=round(area * 0.19, 1), step=0.5,
        disabled=not use_custom_layout,
    )

if st.button('Оценить стоимость', type='primary', use_container_width=True):
    price = predict_price(
        model,
        area=area,
        rooms=rooms,
        floor=floor,
        total_floors=total_floors,
        metro_station=station,
        minutes_to_metro=minutes_to_metro,
        renovation=RENOVATION_LABELS[renovation_label],
        is_new_building=is_new_building,
        living_area=living_area if use_custom_layout else None,
        kitchen_area=kitchen_area if use_custom_layout else None,
    )

    st.divider()
    result_left, result_right = st.columns(2)
    result_left.metric('Оценка стоимости', f'{price:,.0f} ₽'.replace(',', ' '))
    result_right.metric('Цена за м²', f'{price / area:,.0f} ₽'.replace(',', ' '))

    # Средняя ошибка модели — 10.5%, показываем реалистичный диапазон вместо одного числа.
    st.info(
        f'Вероятный диапазон цены: '
        f'**{price * 0.9:,.0f} — {price * 1.1:,.0f} ₽**'.replace(',', ' ')
        + '  \nДиапазон построен по средней ошибке модели (±10%).'
    )
