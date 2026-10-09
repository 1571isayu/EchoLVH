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

## 第一版模型結果（v1，2,400 張訓練，ResNet18 U-Net，40 輪，最佳在第 17 輪）
| 量測 | MAE (mm) | R² | 原論文 MAE (mm) |
| --- | --- | --- | --- |
| IVSd | 1.75 | 0.56 | 1.4 |
| LVIDd | 2.84 | 0.69 | 2.4 |
| LVPWd | 1.74 | 0.28 | 1.2 |

- 肥厚判斷（≥ 1.1 cm）：準確率 82.2%、敏感度 86.8%、特異度 73.5%（test 325 張）
- 觀察：最佳在第 17 輪之後 val 不再進步 → 資料量是瓶頸；R² 偏低因厚度範圍窄、且 256 px 下 1 px ≈ 1 mm

# 第 4 週：資料量實驗（v2）
- 擷取全部可用訓練資料：train 9,756 張（v1 的 4 倍），val 300、test 325 **與 v1 完全相同** → 可公平比較
- 打包：`data/echolvh_256_full.zip`（137 MB）；v1 的標註備份在 `data/labels_v1_2400.csv`
- 擷取程式新增 `--shard k/n` 平行擷取與 `--no-zip`
- 筆記本：`ZIP_NAME='echolvh_256_full.zip'`、`RUN_NAME='v2_full'`、`EPOCHS=25`，模型存在 `checkpoints/v2_full/`

## 第二版模型結果（v2，9,756 張訓練，25 輪，最佳在第 8 輪；test 與 v1 相同 325 張）
| 量測 | v1 MAE (mm) | v2 MAE (mm) | v1 R² | v2 R² | 原論文 MAE (mm) |
| --- | --- | --- | --- | --- | --- |
| LVPWd | 1.74 | 1.46 | 0.28 | 0.44 | 1.2 |
| LVIDd | 2.84 | 2.31 | 0.69 | 0.78 | 2.4 |
| IVSd | 1.75 | 1.74 | 0.56 | 0.52 | 1.4 |

- 肥厚判斷：準確率 81.2%、敏感度 86.3%、特異度 71.7%（v1：82.2% / 86.8% / 73.5%；差 1% ≈ 3 張，屬誤差範圍）
- 結論：資料量 ×4 → LVPWd 誤差 −16%、LVIDd −19%（優於原論文）；IVSd 不變 → 瓶頸可能是解析度（256 px 下心室中隔約 10 px）
- 最佳在第 8 輪 → 之後過擬合；下一步可試 384 解析度（方案 B）
- 後端改用 v2 的 best.pt

# 第 5 週：Gemini 報告
- 模型：`gemini-3.5-flash-lite`（免費方案），單次報告約 2 秒，數字一致性檢查通過
- 踩雷：`thinking_budget=0` 此模型不接受 → 400 INVALID_ARGUMENT；改為自動降級重試，並預設不送此參數
- Prompt 調整：門檻用「本系統設定的門檻」措辭（避免寫成醫學標準）；白話版需解釋 RWT
- 診斷工具：`GET /gemini/test`

# 第 7 週：AI 報告品質評估（ml/05_eval_reports.py，30 例，分層抽樣）
| 指標 | 結果 |
| --- | --- |
| 數字一致率 | 100% |
| 結論一致率 | 100% |
| 無不當用語 | 100% |
| 附免責聲明 | 100% |
| 報告生成時間 | 平均 12.2 秒 / 最長 23.4 秒 |
- 30 份中 7 份因 Google 伺服器忙碌（503 UNAVAILABLE ×5、504 DEADLINE_EXCEEDED ×2）改用模板 → 新增備用模型自動切換（3.5-flash-lite → 3.1-flash-lite → 2.5-flash-lite），單次逾時 12 秒、總上限 30 秒
- 同批量測誤差：IVSd 1.25 / LVIDd 1.92 / LVPWd 1.21 mm；肥厚判斷與醫師一致 73%（30 例小樣本，多為 1.1 cm 門檻附近案例）
