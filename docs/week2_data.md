# 第 2 週：訓練資料擷取

- 程式：`ml/03_extract_frames.py`（可中斷重跑，已存在的圖會跳過）
- 抽樣：train 2,400 · val 300 · test 325（全部官方 test），失敗 0 支
- 處理：取標註那一格 → 灰階 → 右下補黑邊成正方形（不變形）→ 縮成 256×256
- 輸出：`data/echolvh_256.zip`（39 MB），內含 `images/*.png` 與 `labels.csv`
- `labels.csv` 欄位：4 個點在 256×256 上的 x,y；IVSd/LVIDd/LVPWd（cm）；`cm_per_px_256`（每個像素幾 cm）
- 驗證：用座標反算三個量測值，與醫師數值平均差 < 0.05 mm
- **重要尺度**：256×256 圖上 1 px ≈ 0.96 mm → 目標誤差 ≤ 3 mm ≈ 模型點位誤差約 3 px 以內

# 第 3 週：模型訓練筆記本

- 筆記本：`ml/04_train_keypoints.ipynb`（在 Google Colab 開啟，T4 GPU）
- 模型：U-Net，編碼器為 ImageNet 預訓練 ResNet18，輸出 4 通道熱力圖
- 損失：空間 softmax 交叉熵（目標為以標註點為中心、σ=2 px 的高斯分布）
  - 一開始用加權 MSE，過擬合測試時 loss 卡住、模型輸出全 0（heatmap collapse）→ 改為 softmax 交叉熵後，32 張圖可學到 0.4 mm
- 本機 CPU 小規模驗證（480 張訓練、無預訓練、2 輪）：val MAE IVSd 2.6 / LVIDd 3.7 / LVPWd 1.6 mm
