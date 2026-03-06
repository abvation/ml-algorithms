import numpy as np
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


class TreeNode:
    def __init__(self, gini, num_samples, num_samples_class, class_label):
        self.gini = gini
        self.num_samples = num_samples
        self.num_samples_class = num_samples_class
        self.class_label = class_label
        self.feature_idx = 0
        self.threshold = 0
        self.left = None
        self.right = None


class DecisionTreeClassifier:
    def __init__(self, max_depth=None, min_samples_split=2):
        self.max_depth = max_depth if max_depth is not None else float('inf')
        self.min_samples_split = min_samples_split

    def _gini(self, num_samples_class, total_samples):
        if total_samples == 0:
            return 0
        return 1.0 - sum((n / total_samples) ** 2 for n in num_samples_class)

    def best_split(self, X_train, y_train):
        m = y_train.size
        if m < self.min_samples_split:
            return None, None

        # Распределение классов в текущем узле
        mk = [np.sum(y_train == k) for k in range(self.num_classes)]
        best_gini = self._gini(mk, m)
        best_idx, best_thr = None, None

        for idx in range(self.num_features):  # Проход по каждому признаку. self.num_features: Это количество колонок (признаков) в ваших данных
            sorted_indices = np.argsort(X_train[:, idx]) # Метод argsort не сортирует сам массив, а возвращает индексы, которые расставили бы элементы по порядку.
            thresholds_sorted = X_train[sorted_indices, idx]
            classes_sorted = y_train[sorted_indices]

            num_left = [0] * self.num_classes  # Создается список длиной в количество классов (например, [0, 0, 0] для Iris), заполненный нулями.
            num_right = mk.copy()  # В начале итерации, когда порог стоит в самом начале, все объекты находятся справа от него.

            for i in range(1, m):
                k = classes_sorted[i - 1]
                num_left[k] += 1
                num_right[k] -= 1

                # Пропускаем одинаковые значения признака
                if thresholds_sorted[i] == thresholds_sorted[i - 1]:
                    continue

                gini_left = self._gini(num_left, i)
                gini_right = self._gini(num_right, m - i)

                # Взвешенный индекс Джини для разбиения
                gini = (i * gini_left + (m - i) * gini_right) / m

                if gini < best_gini:
                    best_gini = gini
                    best_idx = idx
                    best_thr = (thresholds_sorted[i] + thresholds_sorted[i - 1]) / 2

        return best_idx, best_thr

    def fit(self, X_train, y_train):
        self.num_classes = len(np.unique(y_train))  # количество уникальных категорий (меток) в целевой переменной y
        self.num_features = X_train.shape[1]  # Возвращает кортеж (количество_объектов, количество_признаков).
        self.tree = self.grow_tree(X_train, y_train)  # Действие: Вызывает основной рекурсивный метод построения. self.tree: В этой переменной сохраняется корень дерева (объект класса TreeNode). Через этот корень по ссылкам left и right можно будет получить доступ ко всей структуре дерева при предсказании.

    def grow_tree(self, X_train, y_train, depth=0):  #  создает один конкретный узел дерева.

        num_samples_class = [np.sum(y_train == k) for k in range(self.num_classes)]  # считаем, сколько объектов каждого класса в нем сидит.
        class_label = np.argmax(num_samples_class)  # находим индекс самого большого числа.
        current_gini = self._gini(num_samples_class, y_train.size) # считаем индекс Джини для текущего набора данных до того, как начали его делить. Мы будем сравнивать результаты всех будущих разделений с этим числом. Если ни одно разделение не даст Джини меньше, чем current_gini, значит, делить узел не имеет смысла.


        node = TreeNode(
            gini=current_gini,  # Чистоту данных в этой конкретной точке (до разделения)
            num_samples=y_train.size,  # Общее количество объектов, которые «дошли» до этого узла.
            num_samples_class=num_samples_class,  # Список распределения классов (например, [10, 50, 5])
            class_label=class_label,  # Тот самый индекс мажоритарного класса (победителя), который мы нашли через argmax.
        )

        # Условия остановки: глубина, чистота узла или нехватка данных
        if depth < self.max_depth and current_gini > 0:
            idx, thr = self.best_split(X_train, y_train)
            if idx is not None:
                indices_left = X_train[:, idx] < thr
                X_left, y_left = X_train[indices_left], y_train[indices_left]
                X_right, y_right = X_train[~indices_left], y_train[~indices_left]

                node.feature_idx = idx
                node.threshold = thr
                node.left = self.grow_tree(X_left, y_left, depth + 1)
                node.right = self.grow_tree(X_right, y_right, depth + 1)
        return node

    def predict(self, X_test):
        return np.array([self.predict_helper(x) for x in X_test])

    def predict_helper(self, x):
        node = self.tree
        while node.left:
            if x[node.feature_idx] < node.threshold:
                node = node.left
            else:
                node = node.right
        return node.class_label


if __name__ == "__main__":
    iris = load_iris()
    X, y = iris.data[:, [2, 3]], iris.target
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    tree_clf = DecisionTreeClassifier(max_depth=3)
    tree_clf.fit(X_train, y_train)
    y_pred = tree_clf.predict(X_test)

    print(f"Test set accuracy: {accuracy_score(y_test, y_pred):.4f}")