from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
BASELINE_PATH = ROOT / "examples" / "predictions_baseline.csv"
NEW_PATH = ROOT / "examples" / "predictions_new.csv"
PRICE_COLUMN = "predicted_price"


@st.cache_data
def read_csv(source) -> pd.DataFrame:
    return pd.read_csv(source)


def load_predictions(uploaded, fallback: Path, title: str) -> pd.DataFrame:
    source = uploaded if uploaded is not None else fallback
    try:
        frame = read_csv(source)
    except (ValueError, UnicodeError, pd.errors.ParserError) as error:
        st.error(f"Не удалось прочитать {title}: {error}")
        st.stop()
    if frame.empty:
        st.warning(f"В файле {title} нет строк.")
        st.stop()
    if PRICE_COLUMN not in frame.columns:
        st.error(f"В файле {title} нет колонки {PRICE_COLUMN}.")
        st.stop()
    frame = frame.copy()
    frame[PRICE_COLUMN] = pd.to_numeric(frame[PRICE_COLUMN], errors="coerce")
    if frame[PRICE_COLUMN].isna().all():
        st.error(f"В файле {title} нет числовых предсказаний.")
        st.stop()
    return frame.dropna(subset=[PRICE_COLUMN])


def price_share(series: pd.Series, bins) -> pd.Series:
    return pd.cut(series, bins=bins, include_lowest=True).value_counts(
        normalize=True, sort=False
    )


st.set_page_config(page_title="Airbnb predictions", layout="wide")
st.title("Предсказания цены Airbnb")
st.caption("Локальный разбор CSV с готовыми предсказаниями. API для этого экрана не нужен.")

left_upload, right_upload = st.columns(2)
with left_upload:
    baseline_file = st.file_uploader("Базовая выборка, CSV", type=["csv"])
with right_upload:
    new_file = st.file_uploader("Новая выборка, CSV", type=["csv"])

baseline = load_predictions(baseline_file, BASELINE_PATH, "базовой выборки")
current = load_predictions(new_file, NEW_PATH, "новой выборки")

room_types = sorted(set(baseline["room_type"].dropna()) | set(current["room_type"].dropna()))
selected_rooms = st.sidebar.multiselect("Тип жилья", room_types, default=room_types)
if not selected_rooms:
    st.warning("Выберите хотя бы один тип жилья.")
    st.stop()

baseline_view = baseline[baseline["room_type"].isin(selected_rooms)]
current_view = current[current["room_type"].isin(selected_rooms)]
if baseline_view.empty or current_view.empty:
    st.warning("После фильтра в одной из выборок не осталось строк.")
    st.stop()

st.subheader("Базовая выборка")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Объекты", len(baseline_view))
c2.metric("Среднее", f"{baseline_view[PRICE_COLUMN].mean():.2f}")
c3.metric("Медиана", f"{baseline_view[PRICE_COLUMN].median():.2f}")
c4.metric("Максимум", f"{baseline_view[PRICE_COLUMN].max():.2f}")

st.subheader("Новая выборка")
n1, n2, n3, n4 = st.columns(4)
delta = current_view[PRICE_COLUMN].mean() - baseline_view[PRICE_COLUMN].mean()
n1.metric("Объекты", len(current_view))
n2.metric("Среднее", f"{current_view[PRICE_COLUMN].mean():.2f}", f"{delta:+.2f}")
n3.metric("Медиана", f"{current_view[PRICE_COLUMN].median():.2f}")
n4.metric("Максимум", f"{current_view[PRICE_COLUMN].max():.2f}")

left, right = st.columns(2)
with left:
    st.subheader("Распределение предсказаний, базовая выборка")
    baseline_bins = pd.cut(baseline_view[PRICE_COLUMN], bins=8).value_counts().sort_index()
    baseline_bins.index = baseline_bins.index.astype(str)
    st.bar_chart(baseline_bins)
with right:
    st.subheader("Предсказание и число гостей")
    st.scatter_chart(current_view, x="accommodates", y=PRICE_COLUMN, color="room_type")

st.subheader("Сравнение распределений")
combined = pd.concat(
    [baseline_view[PRICE_COLUMN], current_view[PRICE_COLUMN]],
    ignore_index=True,
)
edges = pd.interval_range(
    start=float(combined.min()),
    end=float(combined.max()) + 1e-6,
    periods=8,
)
comparison = pd.DataFrame(
    {
        "Базовая": price_share(baseline_view[PRICE_COLUMN], edges),
        "Новая": price_share(current_view[PRICE_COLUMN], edges),
    }
)
comparison.index = comparison.index.astype(str)
st.bar_chart(comparison, stack=False)

st.subheader("Таблица новой выборки")
st.dataframe(current_view.head(50))