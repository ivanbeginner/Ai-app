

from transformers import (
    pipeline,
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification)

def load_model():
    model_name = 'cardiffnlp/twitter-roberta-base-sentiment'
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    sentiment = pipeline(task='text-classification', model=model, tokenizer=tokenizer)

    rec_name_model = 'baidu/ERNIE-4.5-0.3B-PT'
    rec_tokenizer = AutoTokenizer.from_pretrained(rec_name_model)
    rec_model = AutoModelForCausalLM.from_pretrained(rec_name_model)
    rec_pipeline = pipeline(task='text-generation',model=rec_model,tokenizer=rec_tokenizer)

    return  sentiment,rec_pipeline


class Model:
    def __init__(self, name, task):
        self.name = name
        self.task = task
        self.tokenizer = None
        self.model = None
        self.pipeline = None

    def _initialize_pipeline(self, model_class):
        """Общий метод инициализации пайплайна"""
        self.tokenizer = AutoTokenizer.from_pretrained(self.name)
        self.model = model_class.from_pretrained(self.name)
        self.pipeline = pipeline(task=self.task, model=self.model, tokenizer=self.tokenizer)

class ModelForAnalyse(Model):
    def __init__(self,name,task):
        super().__init__(name,task)
        self._initialize_pipeline(AutoModelForSequenceClassification)

    def analyse(self,text):
        labels = {'LABEL_0': 'Negative', 'LABEL_1': 'Neutral', 'LABEL_2': 'Positive'}
        result = self.pipeline(text)
        return labels[result[0]['label']]

class ModelForGenerateRecommendations(Model):
    def __init__(self,name,task):
        super().__init__(name,task)
        self._initialize_pipeline(AutoModelForCausalLM)
    def generate(self,text,sentiment):
        prompt = f"""
            You are a professional communication coach.

            Below is a transcript of a phone conversation between an employee and a client.  
            Analyze the conversation and provide two specific recommendations on how the employee could improve their communication — to make it clearer, more polite, and more effective.

            Transcript:
            {text}
            Style:{sentiment}

            Recommendations:
            1.
            """

        messages = [{'role': 'user', 'content': prompt}]

        result = self.pipeline(messages)
        return result[0]['generated_text'][1]['content']