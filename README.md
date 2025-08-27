# Агент для анализа текста звонков

## Используемые модели

1. **Для анализа тона** - [cardiffnlp/twitter-roberta-base-sentiment](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment)
   
   Запускается локально:
   ```python
   model_name = 'cardiffnlp/twitter-roberta-base-sentiment'
   tokenizer = AutoTokenizer.from_pretrained(model_name)
   model = AutoModelForSequenceClassification.from_pretrained(model_name)
   sentiment = pipeline(task='text-classification', model=model, tokenizer=tokenizer)
   ```
    За уделенное время, считаю что быстро разобрался с моделью. Трудностей не возникло
2. **Для рекомендаций по улучшению диалога** - [baidu/ERNIE-4.5-0.3B-PT](https://huggingface.co/baidu/ERNIE-4.5-0.3B-PT)
    Запускается локально:
    ```python
   rec_name_model = 'baidu/ERNIE-4.5-0.3B-PT'
    rec_tokenizer = AutoTokenizer.from_pretrained(rec_name_model)
    rec_model = AutoModelForCausalLM.from_pretrained(rec_name_model)
    rec_pipeline = pipeline(task='text-generation',model=rec_model,tokenizer=rec_tokenizer)
   ```
   В силу ограничения по времени, нашел модель которая лучше обрабатывает информацию на английском языке. 
3. Структура:
   ```
   call-sentiment-analyst/
   ├── 🐍 main.py                     
   ├── 📋 requirements.txt            
   ├── 📖 README.md                   
   ├── 🐳 Dockerfile                  
   ├── 🚫 .gitignore                 
   ├── 📁 models/                     
   │   ├── __init__.py
   │   └── models.py         
   ├── 📁 service/                    
   │   ├── __init__.py 
   │   └── service.py      
   ```

4. Запуск:
   ```bash
      streamlit run main.py
   ```
5. Dockerfile:
   ```bash
   docker build -t ai-app3 .
   docker run -p 8501:8501 ai-app3
   ```
