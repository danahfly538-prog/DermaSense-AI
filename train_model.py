import os
import gc
import cv2
import joblib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1. قراءة البيانات مباشرة من مجلد Skin v2 المحلي
DATA_PATH = "Skin v2"
image_paths, labels = [], []
valid_folders = {}

for root, dirs, files in os.walk(DATA_PATH):
    imgs = [f for f in files if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))]
    if len(imgs) > 50:
        cls_name = os.path.basename(root)
        if cls_name not in valid_folders:
            valid_folders[cls_name] = len(valid_folders)
        cls_idx = valid_folders[cls_name]
        for f in imgs[:600]:
            image_paths.append(os.path.join(root, f))
            labels.append(cls_idx)

CLASSES = [k for k, v in sorted(valid_folders.items(), key=lambda item: item[1])]
print(f"Detected Classes: {CLASSES} | Total Images: {len(image_paths)}")

# 2. استخراج الميزات البصرية عبر MobileNetV2
base_extractor = MobileNetV2(weights="imagenet", include_top=False, pooling="avg", input_shape=(224, 224, 3))

def extract_in_batches(paths, batch_size=64):
    all_feats, valid_indices = [], []
    batch_imgs, batch_idxs = [], []
    
    for i, p in enumerate(paths):
        img = cv2.imread(p)
        if img is None:
            continue
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, (224, 224))
        batch_imgs.append(img_resized)
        batch_idxs.append(i)
        
        if len(batch_imgs) >= batch_size:
            inp = preprocess_input(np.array(batch_imgs, dtype=np.float32))
            all_feats.append(base_extractor.predict(inp, verbose=0))
            valid_indices.extend(batch_idxs)
            batch_imgs, batch_idxs = [], []
            
    if len(batch_imgs) > 0:
        inp = preprocess_input(np.array(batch_imgs, dtype=np.float32))
        all_feats.append(base_extractor.predict(inp, verbose=0))
        valid_indices.extend(batch_idxs)
        
    gc.collect()
    return np.vstack(all_feats), valid_indices

print("Extracting skin features (takes ~1 minute on laptop)...")
X, valid_idx = extract_in_batches(image_paths)
y = np.array([labels[i] for i in valid_idx])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"Dataset Ready -> Train: {len(X_train)} | Test: {len(X_test)}")

# 3. تدريب ومقارنة نموذجي المنهج (SVM vs Decision Tree)
models = {
    "Support Vector Machine (SVM)": make_pipeline(StandardScaler(), SVC(C=5.0, kernel="rbf", gamma="scale", probability=True, random_state=42)),
    "Decision Tree": DecisionTreeClassifier(max_depth=12, random_state=42)
}

results = {}
print("\n" + "="*55)
for name, clf in models.items():
    clf.fit(X_train, y_train)
    test_acc = accuracy_score(y_test, clf.predict(X_test)) * 100
    results[name] = {"model": clf, "test": test_acc, "preds": clf.predict(X_test)}
    print(f"[{name}] Test Accuracy: {test_acc:.2f}%")
print("="*55)

# 4. حفظ أفضل نموذج وأسماء الفئات للموقع
best_name = max(results, key=lambda k: results[k]["test"])
joblib.dump({"model": results[best_name]["model"], "classes": CLASSES}, "dermasense_best_model.pkl")
print(f"\nBest Model ({best_name}) saved as dermasense_best_model.pkl!")
print(classification_report(y_test, results[best_name]["preds"], target_names=CLASSES))

# 5. حفظ رسم مصفوفة الارتباك للتقرير
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, m_name in zip(axes, models.keys()):
    cm = confusion_matrix(y_test, results[m_name]["preds"])
    sns.heatmap(cm, annot=True, fmt="d", cmap="RdPu", xticklabels=CLASSES, yticklabels=CLASSES, ax=ax)
    ax.set_title(f"{m_name}\nTest Acc: {results[m_name]['test']:.2f}%")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
plt.tight_layout()
plt.savefig("model_comparison_cm.png", dpi=200)
print("Confusion matrix saved as model_comparison_cm.png!")
