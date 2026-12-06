# SMS Spam Classification

## Project Overview

A machine learning project for classifying SMS messages
as spam or ham (non-spam) using text mining techniques.

## Dataset

- SMS Spam Collection Dataset
- Target classes: Spam and Ham

## Data Preprocessing

- Remove duplicate messages
- Analyze message length
- Convert text to lowercase
- Tokenization
- TF-IDF feature extraction
- Stratified train-test split (80:20)

## Machine Learning Models

- Naive Bayes
- Linear Support Vector Machine (SVM)

## Model Evaluation

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

## Technologies

Python, Pandas, Scikit-learn, and RapidMiner

## Project Structure

```text
SMS-Spam-Classification/
├── MiniProject_2_XML.xml
├── MiniProject_2.py
├── SMSSpamCollection.csv
└── requirements.txt
```

## How to Run

```bash
pip install -r requirements.txt
python MiniProject_2.py
```
