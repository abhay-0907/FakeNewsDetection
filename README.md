# 📰 Fake News Detection using BERT (Transformer-based Deep Learning)

This project aims to classify news articles as **Fake** or **Real** using a **Transformer-based architecture (BERT)**.  
The model is fine-tuned on the **WELFake dataset (72,134 articles)** and deployed for real-world inference using **Streamlit**.

---

## 📘 Overview

Fake news poses a serious threat to society by spreading misinformation.  
This project leverages **NLP and deep learning** techniques to automatically detect fake news from article titles and content.  
Using **BERT** for contextual understanding helps the model capture the true meaning of words, improving accuracy over traditional machine learning methods.

---

## 🚀 Features

- Preprocessed textual data (title + text) using custom cleaning functions.
- Tokenization and embedding using **BERT Tokenizer**.
- Fine-tuned **BERT model** for binary classification (Fake / Real).
- Model training, evaluation, and saving for further predictions.
- Deployed using **Streamlit** for interactive testing.
- Stored model and tokenizer in **Google Drive** for reuse.

---

## 📊 Dataset

- **Dataset Used:** [WELFake Dataset](https://www.kaggle.com/datasets/saurabhshahane/fake-news-classification)  
- **Total Articles:** 72,134  
- **Columns Used:**  
  - `title`: Headline of the article  
  - `text`: Full article content  
  - `label`: 1 → Fake, 0 → Real  

---

## ⚙️ Project Workflow

1. **Data Preprocessing**  
   - Removed HTML tags, URLs, special symbols, and extra spaces  
   - Combined `title` and `text` columns  

2. **Tokenization**  
   - Used `BERT Tokenizer` (`bert-base-uncased`)  
   - Set `MAX_LEN = 512`  
   - Converted tokens to PyTorch tensors  

3. **Model Training**  
   - Fine-tuned pre-trained **BERT model** (`BertForSequenceClassification`)  
   - Optimized using **AdamW** optimizer and linear learning rate scheduler  
   - Early stopping to prevent overfitting  

4. **Evaluation**  
   - Evaluated using accuracy, precision, recall, and F1-score  

5. **Model Saving**  
   - Saved both **tokenizer** and **fine-tuned BERT model** to Google Drive  

6. **Deployment**  
   - Built a **Streamlit app** for real-time news classification  

---

## 🧠 Model Performance

| Metric              | Value  |
|----------------------|--------|
| Training Accuracy    | ~97%   |
| Validation Accuracy  | ~89%   |
| Test Accuracy        | ~87%   |
| F1-Score             | ~0.86  |

> Note: Accuracy may vary slightly depending on random seed and hardware.

---

## 🧩 Technologies Used

- **Python**
- **PyTorch**
- **Transformers (HuggingFace)**
- **Scikit-learn**
- **Pandas**
- **Matplotlib / Seaborn**
- **Streamlit**

---

## 💾 How to Run the Project

### 1. Clone the Repository
```bash
git clone https://github.com/<your-username>/Fake-News-Detection-BERT.git
cd Fake-News-Detection-BERT
