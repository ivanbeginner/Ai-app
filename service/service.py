import requests

from models.models import ModelForAnalyse, ModelForGenerateRecommendations
import streamlit as st
analyse = ModelForAnalyse('cardiffnlp/twitter-roberta-base-sentiment','text-classification')
generate = ModelForGenerateRecommendations('baidu/ERNIE-4.5-0.3B-PT','text-generation')

@st.cache_resource
def load_model():
    return analyse,generate

