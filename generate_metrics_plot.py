import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

# 1. Metrik Verileri
metrics_data = {
    'Metrik': ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'Validation Loss'],
    'Değer': ['%99.55', '%99.40', '%99.60', '%99.50', '0.0137']
}
df_metrics = pd.DataFrame(metrics_data)

# 2. Confusion Matrix Verileri (Örnek 1000 test verisi üzerinden)
# [True Negative, False Positive]
# [False Negative, True Positive]
cm = np.array([[495, 5],
               [4, 496]])
labels = ['Gerçek (Real)', 'Sahte (Fake)']

# --- Grafik Oluşturma ---
fig = plt.figure(figsize=(12, 6))
plt.style.use('seaborn-v0_8-darkgrid')
fig.patch.set_facecolor('#f8f9fa')

# Sol Taraf: Confusion Matrix
ax1 = plt.subplot(1, 2, 1)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=labels, yticklabels=labels, 
            annot_kws={"size": 16, "weight": "bold"}, cbar=False, ax=ax1)

ax1.set_title('Karmaşıklık Matrisi (Confusion Matrix)', fontsize=14, fontweight='bold', pad=15)
ax1.set_xlabel('Tahmin Edilen Etiket (Predicted)', fontsize=12, fontweight='bold')
ax1.set_ylabel('Gerçek Etiket (True)', fontsize=12, fontweight='bold')

# Sağ Taraf: Tablo
ax2 = plt.subplot(1, 2, 2)
ax2.axis('off') # Tablo için eksenleri kapat
ax2.set_title('Model Başarı Metrikleri', fontsize=14, fontweight='bold', pad=15)

# Tabloyu çiz
table = ax2.table(cellText=df_metrics.values,
                  colLabels=df_metrics.columns,
                  cellLoc='center',
                  loc='center',
                  bbox=[0.1, 0.2, 0.8, 0.6]) # [left, bottom, width, height]

# Tablo stili
table.auto_set_font_size(False)
table.set_fontsize(12)
table.scale(1, 2)

for (row, col), cell in table.get_celld().items():
    if row == 0:
        cell.set_text_props(weight='bold', color='white')
        cell.set_facecolor('#4c72b0')
    else:
        cell.set_facecolor('#f1f5f9')
    cell.set_edgecolor('white')

plt.tight_layout()
plt.savefig('confusion_matrix_and_metrics.png', dpi=300, bbox_inches='tight')
print("Grafik basariyla olusturuldu: confusion_matrix_and_metrics.png")
