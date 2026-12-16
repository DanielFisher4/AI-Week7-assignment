import os
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1. Đọc dữ liệu từ data/iris.csv (tương thích cấu trúc thư mục Week 7)
csv_path = os.path.join("data", "iris.csv")
if os.path.exists(csv_path):
    df = pd.read_csv(csv_path)
    X = df.iloc[:, :4].to_numpy()
    y = df["nhan"].to_numpy()
    target_names = ["setosa", "versicolor", "virginica"]
else:
    iris = load_iris()
    X, y = iris.data, iris.target
    target_names = list(iris.target_names)

# 2. Chia dữ liệu train/test tỷ lệ 70/30 có phân tầng (theo chuẩn Slide 28 & 62)
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# 3. Chuẩn hóa đặc trưng (chỉ học tham số mean/std trên tập train để tránh rò rỉ dữ liệu)
sc = StandardScaler().fit(X_tr)
X_tr_sc = sc.transform(X_tr)
X_te_sc = sc.transform(X_te)

# 4. Khởi tạo và huấn luyện k-NN (k = 5)
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_tr_sc, y_tr)
pred_knn = knn.predict(X_te_sc)
acc_knn = accuracy_score(y_te, pred_knn)

# 5. Khởi tạo và huấn luyện MLP (2 lớp ẩn: 16 và 8 nơ-ron, theo Slide 62)
mlp = MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=2000, random_state=0)
mlp.fit(X_tr_sc, y_tr)
pred_mlp = mlp.predict(X_te_sc)
acc_mlp = accuracy_score(y_te, pred_mlp)

# 6. So sánh độ chính xác trên tập kiểm tra (45 mẫu) và kiểm tra chéo 5 phần (cv=5)
print("=== KẾT QUẢ TRÊN TẬP KIỂM TRA (TEST SET - 30%) ===")
print(f"k-NN (k=5) Accuracy : {acc_knn:.3f} ({int(acc_knn * len(y_te))}/{len(y_te)} mẫu đúng)")
print(f"MLP (16, 8) Accuracy: {acc_mlp:.3f} ({int(acc_mlp * len(y_te))}/{len(y_te)} mẫu đúng)\n")

print("=== KIỂM TRA CHÉO 5 PHẦN (5-FOLD CROSS-VALIDATION) ===")
for name, model in [("k-NN (k=5)", knn), ("MLP (16, 8)", mlp)]:
    scores = cross_val_score(model, sc.transform(X), y, cv=5)
    print(f"{name:12s}: mean = {scores.mean():.3f} (+/- {scores.std():.3f})")

print("\n--- Ma trận nhầm lẫn & Báo cáo chi tiết: k-NN ---")
print(confusion_matrix(y_te, pred_knn))
print(classification_report(y_te, pred_knn, target_names=target_names))

print("--- Ma trận nhầm lẫn & Báo cáo chi tiết: MLP ---")
print(confusion_matrix(y_te, pred_mlp))
print(classification_report(y_te, pred_mlp, target_names=target_names))