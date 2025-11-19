import os
import numpy as np
import cv2
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings
warnings.filterwarnings("ignore")

# -------------------------------------
# 2. Define dataset path and categories
# -------------------------------------
# 🐱🐶 Make sure this path has subfolders: 'cats/' and 'dogs/'
dataset_path = r"C:\Users\ADMIN\Desktop\josh\cats__and__dogs\train"  # <-- change this to your path
categories = ['cats', 'dogs']

# -------------------------------------
# 3. Load and preprocess the images
# -------------------------------------
data = []
labels = []

img_size = 64  # smaller size for faster training

print("📸 Loading images...")
for category in categories:
    folder = os.path.join(dataset_path, category)
    label = categories.index(category)  # 0 for cat, 1 for dog

    for img_file in tqdm(os.listdir(folder)):
        img_path = os.path.join(folder, img_file)
        try:
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)  # grayscale
            img = cv2.resize(img, (img_size, img_size))        # resize
            data.append(img.flatten())                         # flatten 2D → 1D
            labels.append(label)
        except:
            continue

data = np.array(data)
labels = np.array(labels)

print(f"✅ Loaded {len(data)} images.")

# -------------------------------------
# 4. Split into training and testing sets
# -------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    data, labels, test_size=0.2, random_state=42
)

# -------------------------------------
# 5. Normalize / scale features
# -------------------------------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# -------------------------------------
# 6. Train the SVM classifier
# -------------------------------------
print("🤖 Training SVM model...")
model = SVC(kernel='linear')  # simple linear kernel
model.fit(X_train, y_train)

# -------------------------------------
# 7. Evaluate model performance
# -------------------------------------
y_pred = model.predict(X_test)

print("\n🎯 Accuracy:", accuracy_score(y_test, y_pred))
print("\n📊 Classification Report:\n", classification_report(y_test, y_pred, target_names=categories))
print("\n🧩 Confusion Matrix:\n", confusion_matrix(y_test, y_pred))