
import pandas as pd
from src.ai_agent import answer_business_question

df = pd.read_csv("data/Sales_data.csv")

questions = [
    "What is the total revenue?",
    "Which product is performing well?",
    "What are the sales trends?",
    "Give me three business recommendations."
]

for question in questions:

    print("\nQuestion:", question)

    answer = answer_business_question(df, question)

    print("AI Agent:", answer)

