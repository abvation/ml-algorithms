import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from time import time
import nltk

# Загружаем ресурсы до их использования
nltk.download('stopwords')
from nltk.corpus import stopwords
from nltk.tokenize import RegexpTokenizer

from sklearn.metrics import accuracy_score
from sklearn.datasets import fetch_20newsgroups
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer

sns.set_style("whitegrid")
tokenizer = RegexpTokenizer(r'\w+')
stop_words = list(stopwords.words('english'))
stop_words.extend(['s', 't', 'im', '1', '2'])


class naive_bayes:
    def __init__(self, K, D):
        self.K = K  # Количество классов
        self.D = D  # Размер словаря
        self.pi = np.ones(K)  # Априорные вероятности классов (пи)
        self.theta = np.ones((self.D, self.K))  # Параметры (тета)

    def fit(self, X_train, y_train):
        num_docs = X_train.shape[0]  # Общее количество документов (строк) в обучающей выборке

        # Запускаем цикл по каждому классу
        for k in range(self.K):
            X_k = X_train[y_train == k]  # X_k содержит тексты класса «k», X_train[...] вытаскивает из общей таблицы только эти документы, y_train == k находит все индексы документов, которые относятся к текущей теме. X_k — это матрица размерности (N,D), где N — количество документов класса, а D — количество признаков (слов).
            self.pi[k] += X_k.shape[0]  # X_k.shape[0] — это сколько документов данной темы мы нашли, Мы прибавляем это число к нашей «единичке», которую положили в __init__.
            # Bernoulli NB: считаем в скольких документах класса k встретилось слово d
            self.theta[:, k] += np.sum(X_k > 0, axis=0)

        # Нормализация
        self.pi = self.pi / np.sum(self.pi)
        # Знаменатель для theta: кол-во доков в классе + 2 (для сглаживания Лапласа)
        denom = np.array([(y_train == k).sum() + 2 for k in range(self.K)])
        self.theta = self.theta / denom

        # Защита от log(0) и log(1)
        self.theta = np.clip(self.theta, 1e-10, 1 - 1e-10)

    def predict(self, X_test):
        # Быстрое матричное вычисление логарифмов
        # log P(x|y) = x * log(theta) + (1-x) * log(1-theta)
        log_theta = np.log(self.theta)
        log_one_minus_theta = np.log(1 - self.theta)

        # X_test > 0 превращает частоты в 0 и 1 (модель Бернулли)
        X_binary = (X_test > 0).astype(int)

        # Матричное умножение заменяет вложенные циклы
        term1 = X_binary @ log_theta
        term2 = (1 - X_binary) @ log_one_minus_theta

        logp = np.log(self.pi) + term1 + term2
        return np.argmax(logp, axis=1)


if __name__ == "__main__":
    # Загрузка данных
    print("loading 20 newsgroups dataset...")
    tic = time()
    classes = ['sci.space', 'comp.graphics', 'rec.autos', 'rec.sport.hockey']
    dataset = fetch_20newsgroups(shuffle=True, random_state=0,
                                 remove=('headers', 'footers', 'quotes'), categories=classes)

    X_train, X_test, y_train, y_test = train_test_split(dataset.data,
                                                        dataset.target, test_size=0.5, random_state=0)
    print(f"elapsed time: {time() - tic:.4f} sec")

    print("vectorizing input data...")
    cnt_vec = CountVectorizer(tokenizer=tokenizer.tokenize, analyzer='word',
                              ngram_range=(1, 1), max_df=0.8, min_df=2, max_features=1000,
                              stop_words=stop_words, token_pattern=None)

    X_train_vec = cnt_vec.fit_transform(X_train).toarray()
    X_test_vec = cnt_vec.transform(X_test).toarray()

    vocab = cnt_vec.vocabulary_
    print(f"vocab size: {len(vocab)}")

    print("naive bayes model MLE inference...")
    K = len(np.unique(y_train))
    D = len(vocab)
    nb_clf = naive_bayes(K, D)
    nb_clf.fit(X_train_vec, y_train)

    print("naive bayes prediction...")
    tic_pred = time()
    y_pred = nb_clf.predict(X_test_vec)
    print(f"prediction time: {time() - tic_pred:.4f} sec")

    nb_clf_acc = accuracy_score(y_test, y_pred)
    print(f"test set accuracy: {nb_clf_acc:.4f}")
