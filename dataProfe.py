from sklearn import datasets

iris = datasets.load_iris()

print(iris.data)  # Mostrar las características (atributos)
print(iris.target)  # Mostrar las etiquetas (clases)
print(iris.feature_names)  # Mostrar los nombres de las características
print(iris.target_names)  # Mostrar los nombres de las etiquetas
