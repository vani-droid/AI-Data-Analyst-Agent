
from data_analysis import load_data, analyze_data
from data_cleaning import clean_data
from ai_agent import answer_business_question
from visualization import create_visualizations

# Load original dataset
data = load_data()

# Clean dataset
cleaned_data = clean_data(data)

# Analyze cleaned dataset
analyzed_data = analyze_data(cleaned_data)

# Generate charts
create_visualizations(analyzed_data)

print("\n===== AI DATA ANALYST AGENT =====")

question = input("\nAsk your business question: ")

answer = answer_business_question(
    analyzed_data,
    question
)

print("\nAI Agent:", answer)