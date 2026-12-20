from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Airbnb Price Predictions", layout="wide")

PREDICTIONS_DIR = Path("predictions")
BASELINE_PATH = PREDICTIONS_DIR / "baseline.csv"
NEW_PATH = PREDICTIONS_DIR / "new.csv"

st.title("Анализ предсказаний модели Airbnb")
st.markdown("Сравнение прогнозов цены на базовой (июнь) и новой (сентябрь) выборках")


@st.cache_data
def load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def show_stats(df: pd.DataFrame, label: str):
    st.subheader(f"{label}: {len(df)} объектов")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Объектов", f"{len(df):,}")
    col2.metric("Среднее предсказание", f"{df['prediction'].mean():.1f}")
    col3.metric("Медиана", f"{df['prediction'].median():.1f}")
    col4.metric("Стд. отклонение", f"{df['prediction'].std():.1f}")


# --- Сайдбар: выбор источника данных ---
st.sidebar.header("Данные")
source = st.sidebar.radio(
    "Источник",
    ["Базовая и новая выборки (из predictions/)", "Загрузить свой CSV"],
)

baseline_df = None
new_df = None
custom_df = None

if source == "Базовая и новая выборки (из predictions/)":
    if BASELINE_PATH.exists():
        baseline_df = load_csv(BASELINE_PATH)
    if NEW_PATH.exists():
        new_df = load_csv(NEW_PATH)
    if baseline_df is None and new_df is None:
        st.error(
            "Файлы predictions/baseline.csv и predictions/new.csv не найдены. "
            "Запустите make_predictions.py."
        )
        st.stop()
else:
    uploaded = st.sidebar.file_uploader("CSV с колонкой prediction", type=["csv"])
    if uploaded is not None:
        custom_df = pd.read_csv(uploaded)
        if "prediction" not in custom_df.columns:
            st.error("В загруженном CSV нет колонки 'prediction'.")
            st.stop()
    else:
        st.info("Загрузите CSV в сайдбаре.")
        st.stop()



if custom_df is not None:
    show_stats(custom_df, "Загруженный файл")

    st.subheader("Распределение предсказаний")
    fig = px.histogram(custom_df, x="prediction", nbins=50, title="Распределение prediction")
    st.plotly_chart(fig, use_container_width=True)

    if "room_type" in custom_df.columns:
        st.subheader("Среднее предсказание по типу жилья")
        by_room = custom_df.groupby("room_type")["prediction"].mean().reset_index()
        fig2 = px.bar(by_room, x="room_type", y="prediction", title="Среднее по room_type")
        st.plotly_chart(fig2, use_container_width=True)
    st.stop()


# baseline + new
tab1, tab2, tab3 = st.tabs(["Базовая (июнь)", "Новая (сентябрь)", "Сравнение"])

with tab1:
    if baseline_df is not None:
        show_stats(baseline_df, "Базовая выборка")
        st.subheader("Распределение предсказаний (базовая)")
        fig = px.histogram(baseline_df, x="prediction", nbins=50)
        st.plotly_chart(fig, use_container_width=True)

        if "room_type" in baseline_df.columns:
            st.subheader("Среднее предсказание по типу жилья (базовая)")
            by_room = baseline_df.groupby("room_type")["prediction"].mean().reset_index()
            fig2 = px.bar(by_room, x="room_type", y="prediction")
            st.plotly_chart(fig2, use_container_width=True)

with tab2:
    if new_df is not None:
        show_stats(new_df, "Новая выборка")
        st.subheader("Распределение предсказаний (новая)")
        fig = px.histogram(new_df, x="prediction", nbins=50)
        st.plotly_chart(fig, use_container_width=True)

        if "room_type" in new_df.columns:
            st.subheader("Среднее предсказание по типу жилья (новая)")
            by_room = new_df.groupby("room_type")["prediction"].mean().reset_index()
            fig2 = px.bar(by_room, x="room_type", y="prediction")
            st.plotly_chart(fig2, use_container_width=True)

with tab3:
    if baseline_df is not None and new_df is not None:
        st.subheader("Сравнение распределений предсказаний")
        compare = pd.concat([
            baseline_df[["prediction"]].assign(dataset="Базовая (июнь)"),
            new_df[["prediction"]].assign(dataset="Новая (сентябрь)"),
        ])
        fig = px.histogram(
            compare,
            x="prediction",
            color="dataset",
            barmode="overlay",
            nbins=50,
            opacity=0.6,
            title="Базовая vs новая выборка",
        )
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Статистики сравнения")
        stats = pd.DataFrame({
            "Базовая (июнь)": baseline_df["prediction"].describe(),
            "Новая (сентябрь)": new_df["prediction"].describe(),
        })
        st.dataframe(stats)

        if "room_type" in baseline_df.columns and "room_type" in new_df.columns:
            st.subheader("Среднее по типу жилья: базовая vs новая")
            by_base = (
                baseline_df.groupby("room_type")["prediction"]
                .mean()
                .reset_index()
                .assign(dataset="Базовая")
            )
            by_new = (
                new_df.groupby("room_type")["prediction"]
                .mean()
                .reset_index()
                .assign(dataset="Новая")
            )
            both = pd.concat([by_base, by_new])
            fig2 = px.bar(
                both, x="room_type", y="prediction", color="dataset", barmode="group"
            )
            st.plotly_chart(fig2, use_container_width=True)