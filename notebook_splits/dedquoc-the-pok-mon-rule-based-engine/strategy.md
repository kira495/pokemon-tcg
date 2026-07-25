# Kaggle Pokémon TCG AI: Technical Summary.

> Extracted from `dedquoc__the-pok-mon-rule-based-engine.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 2 -->

#  Kaggle Pokémon TCG AI: Technical Summary. 
## 1. Local Deployment Structure

The submission must be fully self-contained inside submission.tar.gz to pass the hidden private validation.- 
- 📄 main.py — Core decision logic.
- 📄 deck.csv — 60-card ID list.
- 📂 cg/ — Game Engine Python wrapper.
 - ⚙️ libcg-arm64.so — Critical C++ binary needed for Kaggle's backend server architecture.
## 2.  Critical Bug Fixes

- Path Isolation Error: Removed absolute paths (/kaggle/input/...). All files now read locally
- .Missing ARM64 Binary: Forced the deployment script to copy cg/ from the official competition folder instead of custom datasets.
- Syntax Unpacking Error: Replaced invalid * 60 with safe array expansion [Basic_Fighting_Energy] * 60.
- Missing Argument Crash: Upgraded safe_respond() to accept default None inputs to prevent fatal TypeErrors outside the Main Phase.
- List Attribute Error: Added explicit length checks (len(my_state.active) > 0) before pulling active IDs.
## 3. Strategy Settings
- Primary Attacker: Mega_Lucario_ex (ID: 678).
-  Energy Priority: Basic_Fighting_Energy (ID: 6) forced onto the Active slot.
-  Draw Boosters: Added high weight utility (+3000) for Carmine and Lillie_Determination.

<!-- notebook cell 3 -->

# Data

<!-- notebook cell 5 -->

Đoạn mã quét chi tiết chỉ số kỹ thuật các quân bài chủ lực
  
 Bạn hãy chạy đoạn code này trong một ô mới để trích xuất chính xác thông số chiến đấu:

<!-- notebook cell 7 -->

# EDA

<!-- notebook cell 10 -->

# Main.py

<!-- notebook cell 12 -->

# Packet compression step for system distribution
