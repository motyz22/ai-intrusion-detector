import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import LabelEncoder

# ─────────────────────────────────────────
# STEP 1 — LOAD DATA
# ─────────────────────────────────────────
print("\n" + "="*60)
print("  AI NETWORK INTRUSION DETECTOR")
print("  Built by a SOC Engineer learning AI")
print("="*60)

CSV_PATH = r"C:\Users\Mothish\Documents\AI\AIProject\ml-intrusion-detector\ddos_balanced\final_dataset.csv"

print("\n[1/5] Loading dataset...")
df = pd.read_csv(CSV_PATH)

# Clean column names
df.columns = df.columns.str.strip()

print(f"      ✅ Loaded {len(df):,} records with {len(df.columns)} features")
print(f"\n      Traffic breakdown:")
print(df.iloc[:, -1].value_counts().to_string())

# ─────────────────────────────────────────
# STEP 2 — PREPARE DATA
# ─────────────────────────────────────────
print("\n[2/5] Preparing data...")

# Identify label column (last column)
label_col = df.columns[-1]

# Drop rows with missing values
df = df.dropna()

# Drop infinite values
df = df[~df.isin([float('inf'), float('-inf')]).any(axis=1)]

# Encode label if it's text
le = LabelEncoder()
df[label_col] = le.fit_transform(df[label_col])
class_names = le.classes_

# Features and label
X = df.drop(label_col, axis=1)
y = df[label_col]

# Keep only numeric columns
X = X.select_dtypes(include=['number'])

print(f"      ✅ Features ready: {X.shape[1]} network traffic features")
print(f"      ✅ Classes: {list(class_names)}")

# ─────────────────────────────────────────
# STEP 3 — TRAIN MODEL
# ─────────────────────────────────────────
print("\n[3/5] Training Random Forest model...")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)
print(f"      ✅ Model trained on {len(X_train):,} samples")

# ─────────────────────────────────────────
# STEP 4 — EVALUATE
# ─────────────────────────────────────────
print("\n[4/5] Evaluating model...")

predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print(f"\n      ✅ ACCURACY: {accuracy * 100:.2f}%")
print(f"\n      Detailed Report:")
print(classification_report(y_test, predictions, target_names=class_names))

# ─────────────────────────────────────────
# STEP 5 — VISUALIZE RESULTS
# ─────────────────────────────────────────
print("\n[5/5] Generating visual report...")

# Dark theme
plt.rcParams.update({
    'figure.facecolor': '#080c10',
    'axes.facecolor': '#0d1117',
    'axes.edgecolor': '#21262d',
    'axes.labelcolor': '#c9d1d9',
    'text.color': '#c9d1d9',
    'xtick.color': '#c9d1d9',
    'ytick.color': '#c9d1d9',
    'grid.color': '#21262d',
    'grid.alpha': 0.5
})

fig = plt.figure(figsize=(16, 10))
fig.suptitle('AI Network Intrusion Detector — Results Dashboard',
             fontsize=16, color='#00ff88', fontweight='bold', y=0.98)

# ── Plot 1: Accuracy Gauge ──
ax1 = fig.add_subplot(2, 3, 1)
colors = ['#00ff88' if accuracy >= 0.95 else '#ffd700' if accuracy >= 0.85 else '#ff3366']
bars = ax1.bar(['Model\nAccuracy'], [accuracy * 100], color=colors[0], width=0.4,
               edgecolor='#21262d', linewidth=1.5)
ax1.set_ylim(0, 100)
ax1.set_ylabel('Accuracy %')
ax1.set_title('Model Accuracy', color='#00bfff', pad=10)
ax1.axhline(y=95, color='#21262d', linestyle='--', alpha=0.5, label='95% threshold')
ax1.text(0, accuracy * 100 + 1, f'{accuracy * 100:.1f}%',
         ha='center', fontsize=18, fontweight='bold', color='#00ff88')
ax1.grid(True, axis='y')

# ── Plot 2: Traffic Distribution ──
ax2 = fig.add_subplot(2, 3, 2)
traffic_counts = pd.Series(y).value_counts()
bar_colors = ['#ff3366', '#00ff88', '#00bfff', '#ffd700', '#ff8c00'][:len(traffic_counts)]
bars2 = ax2.bar(
    [class_names[i] for i in traffic_counts.index],
    traffic_counts.values,
    color=bar_colors,
    edgecolor='#21262d',
    linewidth=1.5
)
ax2.set_title('Traffic Distribution', color='#00bfff', pad=10)
ax2.set_ylabel('Sample Count')
ax2.tick_params(axis='x', rotation=15)
ax2.grid(True, axis='y')
for bar, val in zip(bars2, traffic_counts.values):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 100,
             f'{val:,}', ha='center', fontsize=9, color='#c9d1d9')

# ── Plot 3: Confusion Matrix ──
ax3 = fig.add_subplot(2, 3, 3)
cm = confusion_matrix(y_test, predictions)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names, yticklabels=class_names,
            ax=ax3, cbar=False,
            annot_kws={'size': 10, 'color': 'white'})
ax3.set_title('Confusion Matrix', color='#00bfff', pad=10)
ax3.set_ylabel('Actual')
ax3.set_xlabel('Predicted')
ax3.tick_params(axis='x', rotation=15)

# ── Plot 4: Top Feature Importance ──
ax4 = fig.add_subplot(2, 1, 2)
importances = pd.Series(model.feature_importances_, index=X.columns)
top_features = importances.nlargest(15).sort_values()
colors_feat = ['#ff3366' if v > 0.1 else '#00bfff' if v > 0.05 else '#00ff88'
               for v in top_features.values]
bars4 = ax4.barh(top_features.index, top_features.values,
                 color=colors_feat, edgecolor='#21262d', linewidth=1)
ax4.set_title('Top 15 Most Important Features (What the AI looks at)',
              color='#00bfff', pad=10)
ax4.set_xlabel('Feature Importance Score')
ax4.grid(True, axis='x')

# Legend
high = mpatches.Patch(color='#ff3366', label='High importance (>10%)')
med = mpatches.Patch(color='#00bfff', label='Medium importance (5-10%)')
low = mpatches.Patch(color='#00ff88', label='Lower importance (<5%)')
ax4.legend(handles=[high, med, low], loc='lower right',
           facecolor='#0d1117', edgecolor='#21262d')

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig('intrusion_detection_results.png', dpi=150,
            bbox_inches='tight', facecolor='#080c10')
plt.show()

print("\n" + "="*60)
print("  ✅ COMPLETE!")
print(f"  Accuracy: {accuracy * 100:.2f}%")
print(f"  Tested on: {len(X_test):,} network traffic samples")
print(f"  Screenshot saved: intrusion_detection_results.png")
print("="*60 + "\n")
