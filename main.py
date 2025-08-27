
import streamlit as st

from service.service import load_model


st.set_page_config(page_title="Агент оценки звонков")
st.title("Агент оценки звонков")
st.write("Загрузите расшифровку телефонного разговора (текст) для анализа тона и получения рекомендаций.")

user_input = st.text_area("Введите текст расшифровки звонка:", height=250)

if st.button("Проанализировать") and user_input:
    with st.spinner('Анализируем тон разговора...'):

        pipeline_1,pipeline_2 = load_model()

        sentiment = pipeline_1.analyse(user_input)

        recommendation = pipeline_2.generate(user_input,sentiment)


    st.success("Анализ завершен!")
    st.metric(label="**Оценка тона общения**", value=sentiment)

    st.subheader("Рекомендации по улучшению:")
    st.info(f"💡 {recommendation}")

elif st.button("Проанализировать"):
    st.warning("Пожалуйста, введите текст для анализа.")

