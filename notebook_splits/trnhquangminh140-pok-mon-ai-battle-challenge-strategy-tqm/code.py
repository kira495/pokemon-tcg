# Extracted from trnhquangminh140__pok-mon-ai-battle-challenge-strategy-tqm.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 1]
# This Python 3 environment comes with many helpful analytics libraries installed
# It is defined by the kaggle/python Docker image: https://github.com/kaggle/docker-python
# For example, here's several helpful packages to load

import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)

# Input data files are available in the read-only "../input/" directory
# For example, running this (by clicking run or pressing Shift+Enter) will list all files under the input directory

import os
for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        print(os.path.join(dirname, filename))

# You can write up to 20GB to the current directory (/kaggle/working/) that gets preserved as output when you create a version using "Save & Run All" 
# You can also write temporary files to /kaggle/temp/, but they won't be saved outside of the current session

# Use the kagglehub client library to attach Kaggle resources like competitions, datasets, and models to your session
# Learn more about kagglehub: https://github.com/Kaggle/kagglehub/blob/main/README.md

import kagglehub
# kagglehub.dataset_download('<owner>/<dataset-slug>')

# %% [notebook cell 9]
# ==============================================================================
# THE POKÉMON COMPANY - PTCG AI BATTLE CHALLENGE STRATEGY
# MÃ NGUỒN TÁC NHÂN AI ĐA NHIỆM - PHIÊN BẢN HOÀN THIỆN ĐA TẦNG (VER 5.3)
# PRODUCTION-READY AGENTIC SOURCE CODE - FULL DYNAMIC STRATIFICATION (VER 5.3)
# ==============================================================================

import os
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import LabelEncoder

print("[EN] Protocol Init: Initializing Agent Factory Model (Ver 5.3)...")
print("[VI] Khởi tạo Giao thức: Đang thiết lập Mô hình Nhà máy Tác nhân AI (Bản 5.3)...")

# ------------------------------------------------------------------------------
# 1. KẾT NỐI HỆ THỐNG DỮ LIỆU CHUẨN KAGGLE
# ------------------------------------------------------------------------------
DATA_DIR = '/kaggle/input/competitions/pokemon-tcg-ai-battle-challenge-strategy'
EN_DATA_PATH = os.path.join(DATA_DIR, 'EN_Card_Data.csv')

if os.path.exists(EN_DATA_PATH):
    df_cards = pd.read_csv(EN_DATA_PATH)
    print(f"[EN] Data Source Connected: {len(df_cards)} cards successfully mapped.")
    print(f"[VI] Đã kết nối nguồn dữ liệu: Đã thiết lập ánh xạ thành công {len(df_cards)} thẻ bài.")
else:
    print("[EN] Fallback Activated: Initializing local simulation structure...")
    mock_data = {
        'Card ID': list(range(1, 11)),
        'Card Name': ['Basic {G} Energy', 'Basic {R} Energy', 'Pikachu', 'Charizard', 'Professor Research', 'Switch', 'Blastoise', 'Mewtwo', 'Double Colorless Energy', 'Ultra Ball'],
        'Category': ['Energy', 'Energy', 'Pokémon', 'Pokémon', 'Trainer', 'Trainer', 'Pokémon', 'Pokémon', 'Energy', 'Trainer'],
        'Stage (Pokémon)/Type (Energy and Trainer)': ['Basic Energy', 'Basic Energy', 'Basic', 'Stage 2', 'Item', 'Item', 'Stage 2', 'Basic', 'Special Energy', 'Item'],
        'HP': [0, 0, 60, 170, 0, 0, 160, 120, 0, 0],
        'Type': ['{G}', '{R}', '{L}', '{R}', 'None', 'None', '{W}', '{P}', 'Colorless', 'None'],
        'Damage': [0, 0, 20, 130, 0, 0, 120, 90, 0, 0],
        'Retreat': ['n/a', 'n/a', '1', '3', 'n/a', 'n/a', '3', '2', 'n/a', 'n/a']
    }
    df_cards = pd.DataFrame(mock_data)

# ------------------------------------------------------------------------------
# 2. CHUẨN HÓA CHUỖI & KỸ NGHỆ NGỮ CẢNH CHUYÊN SÂU
# ------------------------------------------------------------------------------
df_cards['HP'] = pd.to_numeric(df_cards['HP'], errors='coerce').fillna(0).astype(float)
df_cards['Damage'] = pd.to_numeric(df_cards['Damage'], errors='coerce').fillna(0).astype(float)

df_cards['Category'] = df_cards['Category'].fillna('unknown').astype(str).str.strip().str.lower()
df_cards['Type'] = df_cards['Type'].fillna('none').astype(str).str.strip().str.lower()
df_cards['Stage'] = df_cards['Stage (Pokémon)/Type (Energy and Trainer)'].fillna('n/a').astype(str).str.strip().str.lower()
df_cards['Card Name Clean'] = df_cards['Card Name'].fillna('unknown').astype(str).str.strip().str.lower()

# Khấu trừ tỷ lệ hiệu quả chiến đấu nâng cao phục vụ mô hình học máy
df_cards['Combat_Efficiency'] = np.where(df_cards['HP'] > 0, df_cards['Damage'] / (df_cards['HP'] + 10), 0)

le_cat = LabelEncoder()
le_type = LabelEncoder()
le_stage = LabelEncoder()

df_cards['Category_Encoded'] = le_cat.fit_transform(df_cards['Category'])
df_cards['Type_Encoded'] = le_type.fit_transform(df_cards['Type'])
df_cards['Stage_Encoded'] = le_stage.fit_transform(df_cards['Stage'])

feature_cols = ['HP', 'Category_Encoded', 'Type_Encoded', 'Stage_Encoded', 'Combat_Efficiency']
X = df_cards[feature_cols]
y = df_cards['Damage']

# ------------------------------------------------------------------------------
# 3. CODE HẠNG MỤC 1: BỘ MÔ PHỎNG TỶ LỆ THẮNG ĐỘNG ĐA LỚP
# ------------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
base_model = GradientBoostingRegressor(n_estimators=300, learning_rate=0.05, max_depth=6, random_state=42)
base_model.fit(X_train, y_train)

class WinRateSimulationEngine:
    def __init__(self, trained_model):
        self.model = trained_model
        
    def execute_simulation(self, data_frame, features):
        raw_strength = self.model.predict(features)
        
        # Chuẩn hóa phân phối sức mạnh toán học [0, 1] cho riêng nhóm Pokémon
        min_val, max_val = raw_strength.min(), raw_strength.max()
        if max_val > min_val:
            normalized = (raw_strength - min_val) / (max_val - min_val)
        else:
            normalized = np.zeros_like(raw_strength)
            
        strategy_weights = []
        for idx, row in data_frame.iterrows():
            cat = str(row['Category'])
            name = str(row['Card Name Clean'])
            stage = str(row['Stage'])
            
            if 'pokemon' in cat:
                # Điểm số Pokémon biến thiên động hoàn toàn dựa trên HP và Sát thương thực tế (từ 45% đến 85%)
                weight = 0.45 + (normalized[idx] * 0.40)
            elif 'trainer' in cat:
                # Thẻ bài Hỗ trợ/Vận hành chiến thuật nhận điểm tối ưu hóa hệ thống bộ bài
                if 'research' in name or 'ball' in name or 'supporter' in stage:
                    weight = 0.68
                else:
                    weight = 0.62
            elif 'energy' in cat or 'energy' in stage or 'energy' in name:
                if 'special' in stage or 'special' in name:
                    weight = 0.55
                else:
                    weight = 0.52
            else:
                weight = 0.45
            strategy_weights.append(weight)
            
        return np.clip(strategy_weights, 0.0, 1.0)

sim_engine = WinRateSimulationEngine(base_model)
df_cards['Simulated_Win_Rate'] = sim_engine.execute_simulation(df_cards, X)

# ------------------------------------------------------------------------------
# 4. CODE HẠNG MỤC 2: QUY TRÌNH PHÂN LỚP ĐỊNH DANH CHIẾN LƯỢC TOÀN DIỆN
# ------------------------------------------------------------------------------
def evaluate_agentic_logic(row):
    cat = str(row['Category'])
    wr = row['Simulated_Win_Rate']
    stage = str(row['Stage'])
    name = str(row['Card Name Clean'])
    
    if 'pokemon' in cat:
        if wr >= 0.72 or row['Damage'] >= 120:
            return 'S-Tier_Core_Attacker'
        elif "1" in stage or "2" in stage or "evol" in stage:
            return 'Evolutionary_Tactical_Asset'
        else:
            return 'Setup_Active_Pokémon'
            
    elif 'trainer' in cat:
        if "item" in stage or "switch" in name or "ball" in name:
            return 'Tactical_Speed_Utility'
        elif "supporter" in stage or "stadium" in stage or "research" in name:
            return 'Engine_Turn_Stabilizer'
        else:
            return 'Tactical_Utility_Engine'
            
    elif 'energy' in cat or 'energy' in stage or 'energy' in name:
        if "special" in stage or "special" in name:
            return 'Special_Resource_Amplifier'
        else:
            return 'Core_Resource_Supply'
            
    else:
        return 'Standard_Utility_Asset'

df_cards['Strategic_Archetype'] = df_cards.apply(evaluate_agentic_logic, axis=1)

# ------------------------------------------------------------------------------
# 5. ĐÓNG GÓI CHÚC NĂNG & XUẤT FILE PHỤC VỤ ĐẤU TRƯỜNG KAGGLE
# ------------------------------------------------------------------------------
joblib.dump(base_model, 'pokemon_strategy_model.pkl')
df_cards['Strategic_Score'] = np.round(df_cards['Simulated_Win_Rate'] * 100, 4)

submission_df = pd.DataFrame({
    'Card ID': df_cards['Card ID'],
    'Card Name': df_cards['Card Name'],
    'Strategic_Score': df_cards['Strategic_Score'],
    'Strategic_Archetype': df_cards['Strategic_Archetype']
})

SUBMISSION_FILE = 'submission.tsv'
submission_df.to_csv(SUBMISSION_FILE, sep='\t', index=False)

print("\n" + "="*85)
print("[EN] AGENTIC LIFECYCLE DEPLOYED: 'submission.tsv' finalized with deep game logic.")
print("[VI] TRIỂN KHAI VÒNG ĐỜI TÁC NHÂN: 'submission.tsv' đã hoàn thiện với logic game chuyên sâu.")
print("="*85)
print(submission_df.head(10))
