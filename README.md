# 📰 Fake News Detection with NLP

## Overview
This project started out as a way for me to experiment with natural language processing and classification. I wanted to see if I could build a system that takes in a news article and predicts whether it’s real or fake.  

I went through a couple of approaches:
- First, I built a baseline machine learning model (TF-IDF + Logistic Regression).
- Then, I moved on to fine-tuning a Transformer (BERT) to see if I could push the accuracy further.
- Finally, I wrapped the model in a FastAPI app so it can serve predictions in real-time.

The main goal for me was to practice **end-to-end ML development**: data cleaning, model training, evaluation, and deployment.

---

## Dataset
I used the [Fake News dataset from Kaggle](https://www.kaggle.com/c/fake-news/data), which has around 40,000 news articles labeled as real or fake.  
The dataset has columns like:
- `title`
- `text`
- `subject`
- `date`

---

## Tech Stack
- **Python**: Pandas, Scikit-learn, PyTorch
- **NLP**: TF-IDF, HuggingFace Transformers (BERT)
- **APIs**: FastAPI
- **Deployment**: Docker (optional for containerization)
- **Visualization**: Streamlit for a simple front-end

---

## Process
1. **Exploration & Cleaning**  
   - Filled in missing text fields  
   - Lowercased everything, removed punctuation/numbers  

2. **Baseline Model**  
   - TF-IDF vectorizer + Logistic Regression  
   - Reached about ~85% accuracy on the test set  

3. **Deep Learning Model**  
   - Fine-tuned `bert-base-uncased` using HuggingFace  
   - Reached ~94% accuracy  

4. **Deployment**  
   - Wrapped the Logistic Regression model in a FastAPI app for quick predictions  
   - Streamlit app for trying out news snippets interactively  

---

## Results
- Logistic Regression (TF-IDF): **85% accuracy**  
- Random Forest: **88% accuracy**  
- BERT: **94% accuracy**  

---

## How to Run
Clone the repo and install dependencies:
```bash
git clone https://github.com/vennela/fake-news-detection.git
cd fake-news-detection
pip install -r requirements.txt
