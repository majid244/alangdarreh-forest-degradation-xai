# ==========================================
# ۱. نصب کتابخانه SHAP (در صورت نیاز) و فراخوانی ابزارها
# ==========================================
!pip -q install shap

from google.colab import drive
drive.mount('/content/drive')

import numpy as np
import pandas as pd
import rasterio
import shap
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_curve, auc, confusion_matrix,
    accuracy_score, cohen_kappa_score
)
from sklearn.preprocessing import label_binarize
from xgboost import XGBClassifier

tif_path = '/content/drive/MyDrive/GEE_Exports/Alangdarreh_Forest_Stack.tif'
out_dir  = '/content/drive/MyDrive/GEE_Exports'

band_names = [
    'NDVI_18', 'EVI_18', 'NDRE_18', 'NDMI_18',
    'NDVI_25', 'EVI_25', 'NDRE_25', 'NDMI_25',
    'dNDVI', 'dEVI', 'dNDRE', 'dNDMI',
    'Elevation', 'Slope'
]

with rasterio.open(tif_path) as src:
    stack = src.read().astype(np.float32)
    transform = src.transform
    pixel_area_ha = abs(transform[0] * transform[4]) / 10000.0

bands, rows, cols = stack.shape
X_full = np.moveaxis(stack, 0, -1).reshape(-1, bands)
valid_mask = np.all(np.isfinite(X_full), axis=1) & (np.abs(X_full).sum(axis=1) > 0)
X_valid = X_full[valid_mask]
idx = {name: i for i, name in enumerate(band_names)}

# ==========================================
# ۲. آماده‌سازی برچسب‌ها و داده‌های آموزشی/آزمون
# ==========================================
change_score = (
    0.35 * X_valid[:, idx['dNDVI']] +
    0.25 * X_valid[:, idx['dEVI']]  +
    0.25 * X_valid[:, idx['dNDRE']] +
    0.15 * X_valid[:, idx['dNDMI']]
)

q20, q45, q80 = np.percentile(change_score, [20, 45, 80])
y_valid = np.zeros(len(change_score), dtype=np.int32)
y_valid[(change_score > q20) & (change_score <= q45)] = 1
y_valid[(change_score > q45) & (change_score <= q80)] = 2
y_valid[change_score > q80] = 3

feature_cols = [
    'NDVI_25', 'EVI_25', 'NDRE_25', 'NDMI_25',
    'dNDVI', 'dEVI', 'dNDRE', 'dNDMI',
    'Elevation', 'Slope'
]
X_features = X_valid[:, [idx[c] for c in feature_cols]]

np.random.seed(42)
n_per_class = min(4000, min([np.sum(y_valid == c) for c in range(4)]))

sampled_X, sampled_y = [], []
for c in range(4):
    c_idx = np.where(y_valid == c)[0]
    chosen = np.random.choice(c_idx, size=n_per_class, replace=False)
    sampled_X.append(X_features[chosen])
    sampled_y.append(y_valid[chosen])

X_bal = np.vstack(sampled_X)
y_bal = np.hstack(sampled_y)

X_train, X_test, y_train, y_test = train_test_split(
    X_bal, y_bal, test_size=0.25, random_state=42, stratify=y_bal
)

xgb_model = XGBClassifier(
    n_estimators=250, max_depth=6, learning_rate=0.08,
    subsample=0.8, colsample_bytree=0.8, random_state=42, eval_metric='mlogloss'
)
xgb_model.fit(X_train, y_train)
y_pred = xgb_model.predict(X_test)
y_prob = xgb_model.predict_proba(X_test)

# ==========================================
# ۳. محاسبه SHAP برای مدل XGBoost
# ==========================================
# نمونه‌برداری 1500 رکورد از داده آزمون برای سرعت و وضوح بالای نمودار SHAP
rng = np.random.default_rng(42)
shap_sample_idx = rng.choice(len(X_test), size=min(1500, len(X_test)), replace=False)
X_shap = pd.DataFrame(X_test[shap_sample_idx], columns=feature_cols)

explainer = shap.TreeExplainer(xgb_model)
shap_values = explainer(X_shap)

# برای کلاس 0 (High Loss / Degradation) و همچنین میانگین قدرمطلق SHAP در همه کلاس‌ها
shap_class0 = shap_values[:, :, 0]  # اثر هر ویژگی بر احتمال افت شدید / تخریب
mean_abs_shap_all = np.mean(np.abs(shap_values.values), axis=(0, 2))

# ==========================================
# ۴. رسم شکل ترکیبی ROC چندکلاسه + ماتریس اغتشاش نرمال‌شده
# ==========================================
class_names = ['High Loss (0)', 'Moderate (1)', 'Stable (2)', 'Regrowth (3)']
y_test_bin = label_binarize(y_test, classes=[0, 1, 2, 3])
roc_colors = ['#d73027', '#fc8d59', '#91cf60', '#1a9850']

fig, (ax_roc, ax_cm) = plt.subplots(1, 2, figsize=(13.5, 5.5), dpi=300)

# --- پنل چپ: منحنی ROC چندکلاسه ---
for i, (cname, col) in enumerate(zip(class_names, roc_colors)):
    fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_prob[:, i])
    roc_auc = auc(fpr, tpr)
    ax_roc.plot(fpr, tpr, color=col, lw=2, label=f"{cname} (AUC = {roc_auc:.3f})")

ax_roc.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.6)
ax_roc.set_xlim([0.0, 1.0])
ax_roc.set_ylim([0.0, 1.03])
ax_roc.set_xlabel('False Positive Rate (1 - Specificity)', fontsize=9.5)
ax_roc.set_ylabel('True Positive Rate (Sensitivity)', fontsize=9.5)
ax_roc.set_title('Multi-Class ROC Curves (XGBoost)', fontsize=11, fontweight='bold')
ax_roc.legend(loc='lower right', fontsize=8.5, frameon=True)
ax_roc.grid(alpha=0.3, linestyle='--')

# --- پنل راست: ماتریس اغتشاش نرمال‌شده (درصدی) ---
cm_norm = confusion_matrix(y_test, y_pred, normalize='true') * 100.0
im_cm = ax_cm.imshow(cm_norm, cmap='Blues', vmin=0, vmax=100)
ax_cm.set_xticks(np.arange(4))
ax_cm.set_yticks(np.arange(4))
ax_cm.set_xticklabels(class_names, fontsize=8.5, rotation=20)
ax_cm.set_yticklabels(class_names, fontsize=8.5)
ax_cm.set_xlabel('Predicted Class', fontsize=9.5)
ax_cm.set_ylabel('True Class', fontsize=9.5)
ax_cm.set_title('Normalized Confusion Matrix (%)', fontsize=11, fontweight='bold')

for r in range(4):
    for c in range(4):
        val = cm_norm[r, c]
        txt_col = 'white' if val > 55 else 'black'
        ax_cm.text(c, r, f"{val:.1f}%", ha='center', va='center', color=txt_col, fontsize=9, fontweight='bold')

plt.colorbar(im_cm, ax=ax_cm, fraction=0.046, pad=0.04)
plt.tight_layout()
plt.savefig(f"{out_dir}/Alangdarreh_ROC_CM_300dpi.png", dpi=300, bbox_inches='tight')
plt.show()

# ==========================================
# ۵. رسم نمودار SHAP Beeswarm برای کلاس تخریب شدید (Class 0)
# ==========================================
plt.figure(figsize=(10, 5.5), dpi=300)
shap.plots.beeswarm(shap_class0, max_display=10, show=False)
plt.title('SHAP Beeswarm Plot for High Loss / Degradation Class (XGBoost)', fontsize=11, fontweight='bold')
plt.tight_layout()
plt.savefig(f"{out_dir}/Alangdarreh_SHAP_HighLoss_300dpi.png", dpi=300, bbox_inches='tight')
plt.show()

# ==========================================
# ۶. ساخت جدول جامع آمار مکانی و طیفی/توپوگرافی هر پهنه
# ==========================================
pred_all_valid = xgb_model.predict(X_features)
total_valid_ha = np.sum(pred_all_valid >= 0) * pixel_area_ha

summary_records = []
for c_id, c_label in enumerate(['High Loss / Degradation', 'Moderate Sensitivity', 'Stable Forest', 'Regrowth / Gain']):
    mask_c = (pred_all_valid == c_id)
    px_cnt = int(np.sum(mask_c))
    area_ha = px_cnt * pixel_area_ha
    share_pct = (area_ha / total_valid_ha) * 100.0

    summary_records.append({
        'Class': c_label,
        'Area_ha': round(area_ha, 2),
        'Share_%': round(share_pct, 2),
        'Mean_dEVI': round(float(np.mean(X_valid[mask_c, idx['dEVI']])), 4),
        'Mean_dNDVI': round(float(np.mean(X_valid[mask_c, idx['dNDVI']])), 4),
        'Mean_dNDRE': round(float(np.mean(X_valid[mask_c, idx['dNDRE']])), 4),
        'Mean_Slope_deg': round(float(np.mean(X_valid[mask_c, idx['Slope']])), 2),
        'Mean_Elev_m': round(float(np.mean(X_valid[mask_c, idx['Elevation']])), 1)
    })

df_comprehensive = pd.DataFrame(summary_records)
df_comprehensive.to_csv(f"{out_dir}/Alangdarreh_Comprehensive_Table.csv", index=False)
print("\n=== جدول جامع مشخصات هر پهنه در جنگل النگدره ===")
print(df_comprehensive.to_string(index=False))
