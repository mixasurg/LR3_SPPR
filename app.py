import streamlit as st
import pandas as pd
import numpy as np

from mai import enforce_reciprocal, priority_vector_geomean, consistency_ratio
from utils import to_ndarray
from examples import load_example_mai_variant_15

st.set_page_config(page_title="ЛР-3 — Метод анализа иерархий", layout="wide")
st.title("Лабораторная работа №3 — Метод анализа иерархий (вариант 15)")

# --- Шаг 0. Постановка задачи ---
st.header("Шаг 0. Постановка задачи")

# Таблица с исходными данными
criteria, alternatives, A_crit, A_alt, table_data, experts_text = load_example_mai_variant_15()

st.subheader("Исходные характеристики поставщиков")
st.table(table_data)

st.subheader("Мнения экспертов")
st.write(experts_text)

# --- Шаг 1. Матрица критериев ---
st.header("Шаг 1. Матрица попарных сравнений критериев")
Ac_df = st.data_editor(
    pd.DataFrame(A_crit, index=criteria, columns=criteria),
    use_container_width=True
)

# --- Шаг 2. Матрицы альтернатив ---
st.header("Шаг 2. Матрицы попарных сравнений альтернатив")
Amats_dfs = {}
for k, v in A_alt.items():
    with st.expander(f"Критерий: {k}"):
        Amats_dfs[k] = st.data_editor(
            pd.DataFrame(v, index=alternatives, columns=alternatives),
            use_container_width=True
        )

# --- Шаг 3. Расчёт ---
if st.button("Рассчитать решение"):
    # Веса критериев
    st.subheader("Таблица 1. Веса критериев")
    Acrit = enforce_reciprocal(to_ndarray(Ac_df))
    w_crit = priority_vector_geomean(Acrit)
    CIc, CRc, lambdac = consistency_ratio(Acrit, w_crit)
    df_wcrit = pd.DataFrame({"Критерий": criteria, "Вес": w_crit}).set_index("Критерий")
    st.dataframe(df_wcrit.style.format({"Вес": "{:.3f}"}))
    st.caption(f"λ_max={lambdac:.3f}, CI={CIc:.3f}, CR={CRc:.3f}")

    # Локальные приоритеты
    st.subheader("Таблица 2. Локальные приоритеты альтернатив")
    local_ws = {}
    for k, dfM in Amats_dfs.items():
        A = enforce_reciprocal(to_ndarray(dfM))
        w = priority_vector_geomean(A)
        CI, CR, lam = consistency_ratio(A, w)
        local_ws[k] = w

        df_walt = pd.DataFrame({"Альтернатива": alternatives, f"w({k})": w}).set_index("Альтернатива")
        st.write(f"**Критерий: {k}** (λ_max={lam:.3f}, CI={CI:.3f}, CR={CR:.3f})")
        st.dataframe(df_walt.style.format("{:.3f}"))

    # Глобальные приоритеты
    st.subheader("Таблица 3. Глобальные приоритеты альтернатив")
    Wloc = np.column_stack([local_ws[k] for k in criteria])
    scores = Wloc @ w_crit
    df_scores = pd.DataFrame({"Альтернатива": alternatives, "Глобальный приоритет": scores}).set_index("Альтернатива")
    df_scores = df_scores.sort_values("Глобальный приоритет", ascending=False)
    st.dataframe(df_scores.style.format({"Глобальный приоритет": "{:.3f}"}))

    best_alt = df_scores.index[0]
    st.success(f"Лучшая альтернатива: **{best_alt}**")
