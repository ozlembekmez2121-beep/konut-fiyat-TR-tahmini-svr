# konut-fiyat-TR-tahmini-svr
Bu depo, Makine Öğrenmesi dersi kapsamında *Tahmin / Regresyon* problemi olarak *Destek Vektör Regresyonu (Support Vector Regression - SVR)* algoritması ile konut fiyatı tahmini gerçekleştirmek amacıyla hazırlanmıştır.
"""
Destek Vektör Regresyonu (SVR) ile tahmin projesi
Adımlar: veri yükleme -> temizleme -> EDA -> pipeline (encoding+scaling) -> SVR -> değerlendirme
"""
import os
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.svm import SVR
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# ============ AYARLAR (kendi veri setine göre değiştir) ============
CSV_PATH = os.environ.get("CSV_PATH", "data/veri.csv")   # veri seti yolu
TARGET = os.environ.get("TARGET", "price")                # tahmin edilecek sütun
NUMERIC_TEXT_COLS = []   # sayıya çevrilecek metin kolonları, örn: ["m2", "oda_sayisi", "bina_yasi"]
CLIP_Q = (0.01, 0.99)    # fiyatta alt/üst %1 uç değerler atılır (None yaparsan atılmaz)
LOG_TARGET = True        # fiyat çarpık olduğundan log dönüşümü
MAX_ROWS = 5000   # SVR büyük veride yavaştır; daha büyükse örneklem alınır
RANDOM_STATE = 42
FIG_DIR = "figures"
# ====================================================================

os.makedirs(FIG_DIR, exist_ok=True)

# ---------- 1. Veri yükleme ----------
df = pd.read_csv(CSV_PATH)
print("Boyut:", df.shape)
print("\nVeri tipleri:\n", df.dtypes)
print("\nEksik değerler:\n", df.isna().sum()[df.isna().sum() > 0])
print("\nİstatistiksel özet:\n", df.describe().T)

# ---------- 2. Temizleme ----------
def to_number(v):
    """'120 m²' -> 120 ; '3+1' -> 4 ; '1.250' -> 1250 ; çevrilemezse NaN"""
    if pd.isna(v):
        return np.nan
    if isinstance(v, (int, float)):
        return v
    parts = re.findall(r"\d+(?:[.,]\d+)?", str(v))
    if not parts:
        return np.nan
    nums = [float(p.replace(",", ".")) for p in parts]
    return sum(nums) if "+" in str(v) else nums[0]

for c in NUMERIC_TEXT_COLS:
    df[c] = df[c].map(to_number)
if df[TARGET].dtype == object:
    df[TARGET] = df[TARGET].map(to_number)

df = df.drop_duplicates()
df = df.dropna(subset=[TARGET])           # hedefi eksik satırlar atılır
df = df[df[TARGET] > 0]
if CLIP_Q:
    lo, hi = df[TARGET].quantile(CLIP_Q[0]), df[TARGET].quantile(CLIP_Q[1])
    n0 = len(df)
    df = df[(df[TARGET] >= lo) & (df[TARGET] <= hi)]
    print(f"\nUç değer temizliği: {n0 - len(df)} satır atıldı ({lo:.0f} - {hi:.0f} aralığı korundu)")
if len(df) > MAX_ROWS:
    df = df.sample(MAX_ROWS, random_state=RANDOM_STATE)
    print(f"\nSVR hız nedeniyle {MAX_ROWS} satırlık örneklem alındı.")

# ---------- 3. EDA / Görselleştirme ----------
num_df = df.select_dtypes(include=np.number)

plt.figure(figsize=(7, 4))
sns.histplot(df[TARGET], kde=True)
plt.title(f"Hedef değişken dağılımı: {TARGET}")
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/1_hedef_dagilimi.png", dpi=150); plt.close()

plt.figure(figsize=(9, 7))
sns.heatmap(num_df.corr(), annot=True, fmt=".2f", cmap="coolwarm", square=True)
plt.title("Korelasyon ısı haritası")
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/2_korelasyon.png", dpi=150); plt.close()

corr_t = num_df.corr()[TARGET].drop(TARGET).abs().sort_values(ascending=False)
top = corr_t.index[:3]
fig, ax = plt.subplots(1, len(top), figsize=(5 * len(top), 4))
ax = np.atleast_1d(ax)
for a, c in zip(ax, top):
    sns.scatterplot(x=df[c], y=df[TARGET], ax=a, alpha=0.4)
    a.set_title(f"{c} - {TARGET}")
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/3_en_iliskili_degiskenler.png", dpi=150); plt.close()

# ---------- 4. Train-Test ayırma (ölçekleme/encoding'den ÖNCE -> veri sızıntısı yok) ----------
X = df.drop(columns=[TARGET])
y = df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE)

num_cols = X.select_dtypes(include=np.number).columns.tolist()
cat_cols = X.select_dtypes(exclude=np.number).columns.tolist()

# İmputer / scaler / encoder sadece eğitim verisine fit edilir (Pipeline sayesinde)
preprocess = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                      ("sc", StandardScaler())]), num_cols),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                      ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
])

# SVR hedef ölçeğine duyarlıdır: y de standardize edilir, tahmin geri dönüştürülür
model = TransformedTargetRegressor(
    regressor=Pipeline([("prep", preprocess), ("svr", SVR())]),
    transformer=(Pipeline([("log", FunctionTransformer(np.log1p, np.expm1, validate=False)),
                           ("sc", StandardScaler())]) if LOG_TARGET else StandardScaler()))

# ---------- 5. Hiperparametre ayarı (sadece eğitim verisi, 5-kat CV) ----------
param_grid = {
    "regressor_svr_kernel": ["rbf", "linear"],
    "regressor_svr_C": [0.1, 1, 10, 100],
    "regressor_svr_epsilon": [0.01, 0.1, 0.2],
    "regressor_svr_gamma": ["scale", "auto"],
}
grid = GridSearchCV(model, param_grid, cv=5, scoring="r2", n_jobs=-1)
grid.fit(X_train, y_train)
print("\nEn iyi parametreler:", grid.best_params_)
print("CV R2:", round(grid.best_score_, 4))

# ---------- 6. Değerlendirme ----------
best = grid.best_estimator_
for ad, Xs, ys in [("Eğitim", X_train, y_train), ("Test", X_test, y_test)]:
    p = best.predict(Xs)
    print(f"{ad} (orijinal birim): R2={r2_score(ys, p):.4f}  MAE={mean_absolute_error(ys, p):.4f}  "
          f"RMSE={np.sqrt(mean_squared_error(ys, p)):.4f}")

pred = best.predict(X_test)
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
ax[0].scatter(y_test, pred, alpha=0.5)
lim = [min(y_test.min(), pred.min()), max(y_test.max(), pred.max())]
ax[0].plot(lim, lim, "r--"); ax[0].set_xlabel("Gerçek"); ax[0].set_ylabel("Tahmin")
ax[0].set_title("Gerçek vs Tahmin")
sns.histplot(y_test - pred, kde=True, ax=ax[1]); ax[1].set_title("Hata (artık) dağılımı")
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/4_model_sonuc.png", dpi=150); plt.close()
print("\nGrafikler 'figures/' klasörüne kaydedildi.")
