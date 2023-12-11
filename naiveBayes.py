from sklearn import datasets
from sklearn.model_selection import train_test_split
import numpy as np
from sklearn.naive_bayes import GaussianNB

# # load datasets and split into test and train
# iris = datasets.load_iris()
# X = iris.data
# y = iris.target
#
# # 30% de test
# # split train test
# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3)

X_train = np.load('mfccs_a_p.npy')
print(X_train)
y_train = ['a'] * 15
X_test = np.load('mfccsTest_a_g.npy')
y_test = ['a'] * 15
# ################################ TRAIN  ################################ #

# Se crea el modelo de NB
model_NB = GaussianNB()

# Entrenamiento
model_NB.fit(X_train, y_train)

# Media y desviación estándar para las características de cada clase:
print("Media de la gaussiana para cada clase:\n Columnas = Características \n Filas = Clases\n")
print(model_NB.theta_)
print("Desviación estándar de la gaussiana para cada clase:\n Columnas = Características \n Filas = Clases\n")
print(model_NB.sigma_)


# ################################ TEST  ################################ #

# Se predicen las muestras de test, utilizando los valores de la función estimados anteriormente en train
y_hat_NB = model_NB.predict(X_test)

# Se calcula el accuracy (exactitud = nº de actiertos/nº de casos totales)
acc_NB = np.mean(y_test == y_hat_NB)
print(acc_NB)
print(y_hat_NB)
# print(y_test)
# print(X_test)
