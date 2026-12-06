"""SMS spam classification converted from the RapidMiner MiniProject_2.xml.

Install: pip install pandas scikit-learn numpy
Run: python MiniProject_2.py [path/to/SMSSpamCollection.csv]
"""

import argparse
from pathlib import Path
import re

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import LinearSVC


def tokenize(message):
    # RapidMiner: lower case, tokenize on non-letters; no stop-word removal or stemming.
    return re.findall(r"[^\W\d_]+", message.lower(), flags=re.UNICODE)


def length_summary(data):
    return data.assign(text_length=data['Message'].str.len()).groupby('Label')['text_length'].agg(['mean', 'min', 'max'])


def evaluate(name, expected, predicted):
    # The positive class in the XML is spam.
    scores = {
        'Model': name,
        'Accuracy': accuracy_score(expected, predicted),
        'Precision': precision_score(expected, predicted, pos_label='spam', zero_division=0),
        'Recall': recall_score(expected, predicted, pos_label='spam', zero_division=0),
        'F1': f1_score(expected, predicted, pos_label='spam', zero_division=0),
    }
    matrix = confusion_matrix(expected, predicted, labels=['ham', 'spam'])
    print(f'\n{name} confusion matrix (rows: actual; columns: predicted)')
    print(pd.DataFrame(matrix, index=['ham', 'spam'], columns=['ham', 'spam']))
    return scores


def main(csv_path):
    # 1. Retrieve data and set Label as the target.
    try:
        data = pd.read_csv(csv_path, encoding='utf-8-sig')
    except UnicodeDecodeError:
        data = pd.read_csv(csv_path, encoding='latin-1')
    data = data[['Label', 'Message']].dropna().copy()
    data['Label'] = data['Label'].str.strip().str.lower()
    if set(data['Label']) != {'ham', 'spam'}:
        raise ValueError('Expected both ham and spam labels.')

    # 2. Aggregate message lengths before and after removing duplicate messages.
    print(f'Original rows: {len(data)}')
    print('\nMessage lengths before duplicate removal:')
    print(length_summary(data))
    clean = data.drop_duplicates(subset='Message', keep='first').copy()
    print(f'\nRows after duplicate removal: {len(clean)}')
    print('\nMessage lengths after duplicate removal:')
    print(length_summary(clean))

    # 3. Stratified 80/20 split: same seed as the XML (1992).
    X_train, X_test, y_train, y_test = train_test_split(
        clean['Message'], clean['Label'], test_size=0.2,
        stratify=clean['Label'], random_state=1992,
    )
    print(f'\nTraining rows: {len(X_train)} | Test rows: {len(X_test)}')

    # 4. Lowercase, tokenize, and create TF-IDF vectors without word pruning.
    # Learn the vocabulary and IDF only from training data to prevent leakage.
    vectorizer = TfidfVectorizer(
        tokenizer=tokenize, token_pattern=None, lowercase=False,
        min_df=1, max_df=1.0, norm='l2',
    )
    train_vectors = vectorizer.fit_transform(X_train)
    test_vectors = vectorizer.transform(X_test)
    print(f'Vocabulary size: {len(vectorizer.vocabulary_)}')

    # 5. Naive Bayes: numeric TF-IDF features are modeled as Gaussian variables.
    # RapidMiner and sklearn have different numeric smoothing implementations.
    nb = GaussianNB()
    nb.fit(train_vectors.toarray(), y_train)
    nb_predictions = nb.predict(test_vectors.toarray())

    # 6. Linear SVM: C, tolerance, and iteration limit based on the XML.
    svm = LinearSVC(C=1.0, tol=0.001, max_iter=100000,
                    loss='hinge', dual=True, random_state=1992)
    svm.fit(train_vectors, y_train)
    svm_predictions = svm.predict(test_vectors)

    # 7. Compare both models on the same test split.
    results = pd.DataFrame([
        evaluate('Naive Bayes', y_test, nb_predictions),
        evaluate('Linear SVM', y_test, svm_predictions),
    ])
    print('\nModel comparison:')
    print(results.to_string(index=False, float_format=lambda n: f'{n:.4f}'))
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', nargs='?', type=Path,
                        default=Path(__file__).with_name('SMSSpamCollection.csv'))
    args = parser.parse_args()
    main(args.csv)
