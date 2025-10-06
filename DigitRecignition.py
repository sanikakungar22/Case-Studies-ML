# Case Study: Handwritten Digit Recognition using SVM and k-NN

# Step 1: Import Libraries
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

# Step 2: Load Dataset (Digits dataset - 1797 samples, 8x8 images)
digits = datasets.load_digits()

X = digits.data   # Flattened pixel values (64 features per image)
y = digits.target # Digit labels (0-9)

print("Dataset shape:", X.shape)
print("Labels shape:", y.shape)

# Step 3: Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# Step 4: Standardize Data
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Step 5: Train SVM Classifier
svm_clf = SVC(kernel='linear')  # Linear SVM
svm_clf.fit(X_train, y_train)
y_pred_svm = svm_clf.predict(X_test)

print("\n--- Support Vector Machine (SVM) ---")
print("Accuracy:", accuracy_score(y_test, y_pred_svm))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_svm))
print("Classification Report:\n", classification_report(y_test, y_pred_svm))

# Step 6: Train k-NN Classifier
knn_clf = KNeighborsClassifier(n_neighbors=5)
knn_clf.fit(X_train, y_train)
y_pred_knn = knn_clf.predict(X_test)

print("\n--- k-Nearest Neighbors (k-NN) ---")
print("Accuracy:", accuracy_score(y_test, y_pred_knn))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_knn))
print("Classification Report:\n", classification_report(y_test, y_pred_knn))

# Step 7: Visualize some Predictions
fig, axes = plt.subplots(2, 5, figsize=(10, 5))
for i, ax in enumerate(axes.flat):
    ax.imshow(digits.images[i], cmap='gray')
    ax.set_title(f"True: {y[i]}\nSVM: {svm_clf.predict([X[i]])[0]}\nKNN: {knn_clf.predict([X[i]])[0]}")
    ax.axis('off')

plt.show()

