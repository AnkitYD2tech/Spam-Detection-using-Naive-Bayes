# SMS Spam Detection using Machine Learning

## Project Overview
This project is an SMS Spam Detection system developed using Python and Machine Learning. It classifies text messages into two categories: **Spam** and **Not Spam (Ham)** using Natural Language Processing (NLP) techniques and the Multinomial Naive Bayes algorithm.

The project uses TF-IDF vectorization to convert text messages into numerical features and a machine learning pipeline to simplify model training and prediction.

## Features
- SMS message classification (Spam / Not Spam).
- Text preprocessing and duplicate removal.
- Natural Language Processing (NLP).
- TF-IDF text vectorization.
- Multinomial Naive Bayes classifier.
- Model evaluation using accuracy score.
- Saved machine learning pipeline using Joblib.
- Streamlit integration for a potential interactive web interface.

## Technologies Used
- Python
- Pandas
- Scikit-learn
- NLP
- TF-IDF Vectorizer
- Multinomial Naive Bayes
- Streamlit
- Joblib

## Project Structure

```text
SMS-Spam-Detection/
│
├── spamdetection.py
├── spam.csv
├── spamdetection++.pkl
├── README.md
└── requirements.txt
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/AnkitYD2tech/SMS-Spam-Detection-using-Machine-Learning.git
```

### 2. Navigate to the Project Directory

```bash
cd SMS-Spam-Detection-using-Machine-Learning
```

### 3. Install Dependencies

```bash
pip install pandas scikit-learn streamlit joblib
```

### 4. Run the Python Script

```bash
python spamdetection.py
```

## Machine Learning Workflow

1. Load the SMS dataset using Pandas.
2. Remove duplicate messages.
3. Preprocess and clean the dataset.
4. Split the dataset into training and testing sets.
5. Convert text into numerical features using TF-IDF.
6. Train the Multinomial Naive Bayes classifier.
7. Evaluate model performance.
8. Save the trained pipeline using Joblib.

## Model Used

**Multinomial Naive Bayes**

Multinomial Naive Bayes is a supervised machine learning algorithm commonly used for text classification tasks. It predicts whether a given SMS message is spam or not spam based on learned word patterns.

## Future Improvements
- Build an interactive Streamlit web application.
- Improve text preprocessing.
- Add confusion matrix, precision, recall, and F1-score.
- Experiment with Logistic Regression and Support Vector Machine (SVM).
- Deploy the application online.

## Author

**Ankit Kumar**

- GitHub: [AnkitYD2tech](https://github.com/AnkitYD2tech)
- Portfolio: [ML with Ankit](https://mlwithankit.netlify.app/)

---

⭐ If you find this project useful, consider giving it a star!
