import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# Используем стандартный генератор numpy
from numpy.random import randint
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_iris
from sklearn.metrics import confusion_matrix


class perceptron:
    def __init__(self, num_epochs, dim):
        self.num_epochs = num_epochs
        self.theta0 = 0
        self.theta = np.zeros(dim)

    def fit(self, X_train, y_train):
        n = X_train.shape[0]
        k = 1
        for epoch in range(self.num_epochs):
            for i in range(n):
                # Исправлено: синтаксис numpy для случайного индекса
                idx = randint(0, n)

                # Условие ошибки
                score = np.dot(self.theta, X_train[idx, :]) + self.theta0
                if (y_train[idx] * score <= 0):
                    # Исправлено: eta уменьшается с ростом k (степень -1)
                    eta = pow(k + 1, -1)
                    k += 1
                    # Обновление весов
                    self.theta = self.theta + eta * y_train[idx] * X_train[idx, :]
                    self.theta0 = self.theta0 + eta * y_train[idx]

            print(f"Epoch {epoch}: theta={self.theta}, theta0={self.theta0}")

    def predict(self, X_test):
        # @ - это матричное умножение (аналог np.dot для матриц)
        scores = X_test @ self.theta + self.theta0
        return np.sign(scores)


if __name__ == "__main__":
    iris = load_iris()
    # Берем только 2 класса для бинарной классификации
    X = iris.data[:100, :]
    y = 2 * iris.target[:100] - 1  # Превращаем {0,1} в {-1, 1}

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    clf = perceptron(num_epochs=10, dim=X.shape[1])
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    cmt = confusion_matrix(y_test, y_pred)
    acc = np.mean(y_test == y_pred)
    print("Accuracy:", acc)

    sns.heatmap(cmt, annot=True, fmt="d", cmap="Blues")
    plt.title(f"Confusion Matrix (Acc: {acc:.2f})")
    plt.xlabel("Предсказанный")
    plt.ylabel("Фактический")
    plt.show()
