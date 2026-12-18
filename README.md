# EchoLVH 小助手

**AI 心臟超音波量測 + 生成式 AI 報告的手機 App**

上傳一張心臟超音波（胸骨旁長軸切面，PLAX）圖片，影像模型會自動量出三個心壁尺寸、判斷是否疑似左心室肥厚（LVH），再由 Google Gemini 寫成「專業版」與「白話版」報告，使用者還可以在 App 裡追問 AI。

> ⚠️ **本專案為課程研究用途，不是醫療診斷工具。** 所有結果僅供學習參考，不可取代醫師判讀。


---

## 目錄

- [專案動機](#專案動機)
- [功能](#功能)
- [成果](#成果)
- [系統架構](#系統架構)
- [使用技術](#使用技術)
- [快速開始](#快速開始)
- [使用說明](#使用說明)
- [常見問題](#常見問題)
- [環境變數](#環境變數)
- [重新訓練模型（選做）](#重新訓練模型選做)
- [資料夾結構](#資料夾結構)
- [API](#api)
- [模型說明](#模型說明)
- [生成式 AI 的設計](#生成式-ai-的設計)
- [延伸實驗：改用整段影片](#延伸實驗改用整段影片)
- [已知限制](#已知限制)
- [未來規劃](#未來規劃)
- [資料集與授權](#資料集與授權)
- [參考資料](#參考資料)
- [作者與致謝](#作者與致謝)

---

## 專案動機

- 左心室肥厚常由高血壓、主動脈狹窄等疾病造成，是心血管風險的重要指標。
- 心臟超音波的心壁厚度需要醫師手動點選量測，耗時，而且不同人量會有誤差。
- 量測報告充滿專業術語（IVSd、LVPWd、RWT），一般人看不懂。

本專案用**影像 AI** 自動量測，再用**生成式 AI** 把數字翻譯成看得懂的報告。

## 功能

| 功能 | 說明 |
| --- | --- |
| 自動量測 | 找出 4 個關鍵點，算出心室中隔（IVSd）、左心室內徑（LVIDd）、左心室後壁（LVPWd）與相對壁厚（RWT） |
| 肥厚判斷 | IVSd 或 LVPWd ≥ 1.1 cm → 疑似左心室壁增厚（門檻參考 ASE/EACVI 2015 指引的心壁厚度正常上限） |
| 圖上標示 | 在超音波圖上畫出量測點與三條量測線 |
| AI 報告 | Gemini 產生「專業版」（給醫療人員）與「白話版」（給一般人）報告 |
| 問 AI | 針對這份結果追問，會記得前面的對話；建議問題依結果變化，回答中的數字會檢查 |
| 範例圖 | 內建測試集範例圖，附醫師量測值可直接對照誤差 |
| 分析紀錄 | 結果存在手機，之後可以再打開 |

## 成果

### 影像模型（測試集 325 張，平均絕對誤差，單位 mm）

| 版本 | 改動 | IVSd | LVIDd | LVPWd | 肥厚判斷準確率 |
| --- | --- | --- | --- | --- | --- |
| v1 | U-Net + ResNet18，2,400 張訓練圖 | 1.75 | 2.84 | 1.74 | 82.2% |
| v2 | 訓練資料增為 9,756 張 | 1.74 | 2.31 | 1.46 | 81.2% |
| v3a | 加入厚度損失、資料增強、提早停止 | 1.50 | 2.23 | 1.38 | 83.1% |
| v3b | 解析度 256 → 384（沒幫助，不採用） | 1.70 | 2.31 | 1.32 | 83.4% |
| **v3d（採用）** | **v3a + ResNet34** | **1.52** | **2.14** | **1.24** | **85.2%** |
| 原論文 | 約 2.5 萬支影片、多個心跳 | 1.4 | 2.4 | 1.2 | — |

LVIDd 優於原論文、LVPWd 與論文相當；本專案只用單一畫面，訓練資料量不到論文的一半。詳細紀錄見 [`docs/week2_data.md`](docs/week2_data.md)。

### 生成式 AI 報告（30 個案例）

| 指標 | 結果 |
| --- | --- |
| 數字一致率（報告沒有寫錯數字） | 100% |
| 結論一致率（「有沒有增厚」寫對） | 100% |
| 無不當用語（「診斷為」、「超過標準」等） | 100% |
| 附免責聲明 | 100% |

## 系統架構

系統分成兩個階段：

```text
① 開發階段（離線，只做一次）

  EchoNet-LVH 影片 ──► 擷取標註畫面 ──► Colab 訓練 ──► best.pt
  12,000 支            10,381 張         U-Net +          訓練好的模型
                       256×256           ResNet34

② 使用階段（每次分析）

  手機 App ──圖片──► FastAPI 後端 ──只送數字 JSON──► Gemini API
  (Expo)   ◄─結果──  · 影像 AI 量測  ◄────報告──────  · 寫兩種報告
                     · 檢查報告數字                    · 回答追問
```

- App 只負責上傳與顯示。
- 後端只把量測數字（不含圖片）送給 Gemini，報告回來後先經過程式檢查數字，才傳回 App。

**使用流程**：首頁選圖 → 上傳分析（約 0.2 秒）→ 量測結果 → AI 報告 → 問 AI

## 使用技術

| 層 | 技術 |
| --- | --- |
| 資料處理 | Python、pandas、OpenCV |
| 模型訓練 | PyTorch、segmentation-models-pytorch、Google Colab（T4 GPU） |
| 後端 | FastAPI、Uvicorn |
| 生成式 AI | Google Gemini API（`gemini-3.5-flash-lite`，`google-genai` SDK） |
| 手機 App | Expo SDK 58、React Native、TypeScript、react-native-svg |
| 測試 | pytest |

## 快速開始

### 需要的環境

- Python 3.11 以上（開發時用 3.13）
- Node.js 20 以上（開發時用 24）
- [Gemini API key](https://aistudio.google.com/apikey)（免費方案即可）
- 訓練好的模型 `checkpoints/best.pt`（約 98 MB，**沒有放在 repo**：可依[重新訓練模型](#重新訓練模型選做)自己訓練，或向作者索取）

### 1. 下載專案

```bash
git clone https://github.com/1571isayu/EchoLVH.git
cd EchoLVH
```

### 2. 啟動後端

```bash
cd backend
pip install -r requirements.txt
cp .env.example .env        # Windows PowerShell：copy .env.example .env
```

打開 `.env` 填入 `GEMINI_API_KEY`（見[環境變數](#環境變數)），把模型放到 `checkpoints/best.pt`，再啟動：

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

瀏覽器打開 <http://localhost:8000/docs> 可以直接測試每個 API。

### 3. 啟動 App

另開一個終端機：

```bash
cd app
npm install
npx expo start --web
```

- **電腦瀏覽器（推薦）**：會自動打開，沒有的話自己開 <http://localhost:8081>。
- **手機**：改用 `npx expo start`，安裝 Expo Go 掃 QR code（手機和電腦要在同一個 Wi-Fi）。
- **Android 模擬器**：按 `a`，後端位址用 `10.0.2.2:8000`。

連不到後端時，在 App 首頁「連線狀態 → 設定」手動輸入電腦的 IP。更多說明見 [`app/README.md`](app/README.md)、[`backend/README.md`](backend/README.md)。

### 4. 執行測試

```bash
cd backend
pytest -q
```

沒有 `best.pt` 時會用隨機權重測試流程。

## 使用說明

後端（終端機 1）和網頁（終端機 2）都要開著。打開網頁後：

1. **選圖**：首頁點「範例圖」選一張測試集的圖（附醫師量測值，可以對照誤差）；也可以上傳或拍一張胸骨旁長軸切面、舒張末期的超音波圖。
2. **看量測結果**：圖上會畫出 4 個量測點與三條量測線，下方列出 IVSd、LVIDd、LVPWd、RWT，以及是否疑似左心室壁增厚。範例圖會顯示和醫師量測的差距；上傳的圖沒有比例尺時會標示「估計值」，模型沒把握時會標示「信心度偏低」。
3. **AI 報告**：點「AI 報告」，Gemini 約 2–5 秒寫好「白話版」與「專業版」，並顯示數字檢查是否通過。
4. **問 AI**：在報告頁點「問 AI」，可以點建議問題或自己輸入，也可以接著追問（例如「那這樣要怎麼辦？」）。AI 只做衛教說明，不做診斷。
5. **分析紀錄**：每次分析都會存在首頁，之後可以再打開。

## 常見問題

| 狀況 | 解決方法 |
| --- | --- |
| 啟動後端時出現 `error while attempting to bind on address ('0.0.0.0', 8000)` | 舊的後端還在跑。關掉那個終端機，或在 PowerShell 輸入 `Stop-Process -Id (Get-NetTCPConnection -LocalPort 8000).OwningProcess -Force` 再重新啟動 |
| `uvicorn` 找不到 `app.main` | 要先 `cd backend` 再啟動 |
| 網頁顯示連不到後端 | 確認終端機 1 的後端還開著；在首頁「連線狀態 → 設定」輸入電腦的 IP |
| 量測時出現「模型尚未載入」 | 把 `best.pt` 放到 `checkpoints/`，重新啟動後端 |
| 報告顯示「固定模板（離線）」 | `.env` 沒填 `GEMINI_API_KEY`，或 Gemini 暫時忙碌；量測功能不受影響 |
| 修改後端程式後沒有變化 | 後端要按 `Ctrl + C` 關掉再重新啟動 |
| 手機掃 QR code 後一直轉圈、連不上開發伺服器 | 學校／公共 Wi-Fi 常擋手機連電腦：改用 `npx expo start --tunnel`，或手機開熱點讓電腦連上 |
| 手機 App 打得開，但顯示「連不到後端」 | tunnel 只轉送 App 本身，不轉送後端：在首頁「連線狀態 → 設定」輸入 `http://電腦IP:8000`（電腦 IP 用 `ipconfig` 查「IPv4 位址」）；仍連不到時用手機熱點，或在 Windows 防火牆開放 8000 |
| Windows 上 Expo 出現 `EINVAL: invalid argument, readlink` | 專案放在 OneDrive 同步資料夾會出錯：把 `app/` 複製到非同步的位置（例如 `C:\EchoLVH_app`）再執行 |
| Expo Go 顯示 SDK 版本不相容 | 本專案使用 Expo SDK 58，請把手機上的 Expo Go 更新到最新版 |

## 環境變數

寫在 `backend/.env`（**不會上傳到 GitHub，API key 請勿 commit**）。

| 變數 | 預設值 | 說明 |
| --- | --- | --- |
| `GEMINI_API_KEY` | （必填） | Gemini API 金鑰 |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | 主要使用的 Gemini 模型 |
| `MODEL_PATH` | `checkpoints/best.pt` | 影像模型權重位置 |
| `USE_TTA` | `1` | 測試時增強；實驗顯示沒有幫助，建議設 `0` |
| `GEMINI_TIMEOUT_S` | `12` | 單次呼叫 Gemini 的時間上限（秒） |
| `GEMINI_TOTAL_BUDGET_S` | `30` | 含換備用模型的總時間上限，超過改用模板 |
| `WALL_THRESHOLD_CM` | `1.1` | 心壁增厚門檻（cm） |
| `RWT_THRESHOLD` | `0.42` | 相對壁厚門檻 |

## 重新訓練模型（選做）

1. 從 Stanford AIMI 申請並下載 [EchoNet-LVH](https://echonet.github.io/lvh/)。
2. 資料探勘與擷取訓練畫面：

   ```bash
   pip install -r requirements.txt
   python ml/01_explore_measurements.py --zip "../EchoNet-LVH.zip"
   python ml/02_visualize_samples.py --zip "../EchoNet-LVH.zip" --n 10
   python ml/03_extract_frames.py --zip "../EchoNet-LVH.zip" --n-train 0 --out data/echolvh_256
   ```

3. 把產生的壓縮檔上傳到 Google Drive，在 Colab 執行 [`ml/06_train_v3.ipynb`](ml/06_train_v3.ipynb)（選 `RUN = "v3d"`），下載 `best.pt` 放到 `checkpoints/`。

## 資料夾結構

```text
EchoLVH/
├── ml/                          # 資料與模型
│   ├── 01_explore_measurements.py   # 資料探勘：量測線是否首尾相接
│   ├── 02_visualize_samples.py      # 把醫師標註畫回畫面
│   ├── 03_extract_frames.py         # 從原始壓縮檔擷取標註畫面
│   ├── 04_train_keypoints.ipynb     # v1 / v2 訓練（Colab）
│   ├── 05_eval_reports.py           # Gemini 報告品質評估
│   └── 06_train_v3.ipynb            # v3 消融實驗與最終模型（Colab）
├── backend/                     # FastAPI 後端
│   ├── app/
│   │   ├── main.py      # API 路由
│   │   ├── model.py     # 載入模型、推論
│   │   ├── measure.py   # 關鍵點 → 公分、肥厚判斷
│   │   ├── report.py    # Gemini prompt、數字檢查、備援
│   │   └── config.py    # 設定（門檻、模型、逾時）
│   └── tests/
├── app/                         # Expo 手機 App
│   ├── App.tsx
│   └── src/screens/     # 首頁、範例圖、結果、報告、問 AI
├── docs/                        # 每週紀錄與實驗結果
├── checkpoints/                 # 模型權重（不進 git）
└── data/                        # 資料（不進 git）
```

## API

| 方法 | 路徑 | 用途 |
| --- | --- | --- |
| GET | `/health` | 檢查模型與 Gemini 是否就緒 |
| GET | `/samples` | 範例圖清單（附醫師量測值） |
| GET | `/samples/{id}/image` | 範例圖 |
| POST | `/analyze` | 上傳圖片或指定 `sample_id` → 4 個點、IVSd / LVIDd / LVPWd、RWT、是否疑似肥厚 |
| POST | `/report` | 量測結果 → 專業版 + 白話版報告 |
| POST | `/chat` | 針對結果追問 |
| GET | `/gemini/test` | 測試 Gemini 連線 |

## 模型說明

- **架構**：U-Net，編碼器為 ImageNet 預訓練的 ResNet34。
- **輸入 / 輸出**：256×256 灰階超音波圖 → 4 張熱力圖，每張最亮的位置就是一個量測點（由下往上：後壁外緣、後壁內緣、中隔下緣、中隔上緣）。
- **換算**：相鄰兩點的像素距離 × 比例尺（cm/px）= 三個心壁尺寸。
- **損失函數**：空間 softmax 交叉熵（熱力圖）＋ 厚度 L1 損失（直接比較預測厚度與醫師量測）。
- **資料增強**：旋轉、縮放、平移、gamma、模糊、斑點雜訊；搭配提早停止。
- **推論速度**：筆電 CPU 一張約 0.2 秒，不需要 GPU。

## 生成式 AI 的設計

- **模型**：Google Gemini 3.5 Flash-Lite（Transformer 架構的大型語言模型），透過 API 使用，沒有重新訓練。
- **只給數字、不給圖片**：Gemini 只收到結構化的量測結果（JSON）。
- **Prompt 規則**：只能引用 JSON 裡的數字、不做診斷、門檻寫「本系統設定的門檻」、結尾附免責聲明；另附 few-shot 範例。
- **防止幻覺**：程式抓出報告裡的每個數字，檢查是否都來自量測結果；不一致就重新生成，再失敗改用固定模板。
- **問 AI（第二版）**：每次提問會帶最近 4 輪對話、完整量測結果（哪道牆超過、型態、比例尺、信心度）與白話報告，系統提示內建衛教知識（正常範圍、肥厚型態、常見原因、常見後續檢查、回診可問的問題）；回答中的數字同樣會檢查，不符就重寫一次，再不符改用保守回覆。程式在 [`backend/app/chat.py`](backend/app/chat.py)。
- **穩定性**：遇到 503 / 504 / 429 自動換備用模型（`gemini-3.1-flash-lite`、`gemini-2.5-flash-lite`）；總時間超過 30 秒改用模板，App 不會卡住。

## 延伸實驗：改用整段影片

醫生看診時看的是動態影片，所以測試了「改用整段影片會不會更準」。不重新訓練，用同一個模型逐格量 325 支測試影片（[`ml/07_video_eval.py`](ml/07_video_eval.py)）：

| 方法 | 平均誤差（mm） | 肥厚判斷準確率 |
| --- | --- | --- |
| A 單張：醫師選的那一格（現在的 App） | 1.63 | 85.2% |
| **B 那一格＋前後各 2 格取中位數** | **1.58** | **85.5%** |
| C 讓模型自己找舒張末期 | 2.18 | 80.9% |
| D 多次心跳取中位數 | 2.06 | 80.6% |

只有 B 小幅進步；C、D 反而變差。原因是資料的標準答案只量在單一畫面，模型挑「LVID 最大」的畫面時常挑到自己量太大的那幾格，部分影片探頭也會移動。醫師實際量測時也是凍結畫面、選好那一格再量，所以 App 維持單張輸入。詳細數據見 [`docs/week2_data.md`](docs/week2_data.md)。

## 已知限制

- 只支援胸骨旁長軸切面（PLAX）的舒張末期畫面，不做病因分類（公開資料集沒有診斷標籤）。
- 使用者自己上傳的照片沒有比例尺，公分值是用資料集平均比例尺估計的（App 會標示「估計值」）；RWT 是比值，不受影響。
- 只看單一畫面，需要使用者先選好舒張末期那一格（延伸實驗顯示讓模型自己挑畫面反而更不準）。
- 沒有計算左心室質量（需要身高體重），只用牆厚做初步篩檢，無法區分離心型肥厚。
- 報告由生成式 AI 產生，即使有數字檢查，仍不保證文字完全正確。

## 未來規劃

| 時程 | 方向 | 內容 |
| --- | --- | --- |
| 短期 | 門檻提醒＋手動微調 | 量測值接近門檻時提醒「建議由醫師確認」；醫師可以拖動量測點微調，厚度與報告自動重算 |
| 中期 | 比例尺＋左心室質量 | 自動讀取畫面上的深度刻度當比例尺；輸入身高體重計算左心室質量，做更正式的肥大判斷 |
| 長期 | 病因提醒＋臨床驗證 | 取得有診斷標籤的資料，提醒可能的病因；與醫院合作，用真實病人影像做臨床驗證 |

## 資料集與授權

- 資料來自 [EchoNet-LVH](https://echonet.github.io/lvh/)（Stanford），**限研究與非商業用途**。本 repo 不包含任何原始資料或擷取出的影像，請自行向 Stanford AIMI 申請。
- 模型權重由該資料集訓練，依研究使用協議不公開提供下載；可用 [`ml/06_train_v3.ipynb`](ml/06_train_v3.ipynb) 自行訓練。沒有模型檔時無法量測，完整執行過程請見示範影片。
- 簡報與示範影片中出現的少量超音波圖片皆來自 EchoNet-LVH，僅作研究展示用途。
- `app/` 由 Expo 範本建立，範本本身的授權見 [`app/LICENSE`](app/LICENSE)。

## 參考資料

- Duffy G, et al. *High-Throughput Precision Phenotyping of Left Ventricular Hypertrophy with Cardiovascular Deep Learning.* JAMA Cardiology, 2022. [arXiv:2106.12511](https://arxiv.org/abs/2106.12511)
- Ronneberger O, et al. *U-Net: Convolutional Networks for Biomedical Image Segmentation.* MICCAI 2015.
- Kim YH, et al. *Quantification of left ventricular mass in multiple views of echocardiograms using model-agnostic meta learning in a few-shot setting.* PeerJ Computer Science, 2025.

## 作者與致謝

游苡婕（[@1571isayu](https://github.com/1571isayu)）— 國立臺北教育大學 數位科技設計學系

- 感謝 Stanford AIMI 提供 EchoNet-LVH 資料集。
- 開發過程中使用 AI 協作工具（Claude）輔助資料分析、程式撰寫與除錯。
