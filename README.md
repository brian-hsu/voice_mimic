# Voice Mimic MVP

Windows 本機離線的聲線轉換桌面工具。

你可以：

- 錄製或匯入自己的來源語音
- 匯入一段已授權的參考音
- 在本機執行 voice conversion
- 匯出轉換後音檔

這個公開版 repo 刻意保持精簡：

- 有：原始碼、測試、腳本、文件、依賴設定
- 沒有：模型權重、真實音檔、轉換輸出、第三方 repo 快照、本機虛擬環境

如果你正要把這個專案放上 GitHub，這份 README 就是給公開讀者看的第一入口。

## 1. 這是什麼

`Voice Mimic MVP` 是一個 Windows 桌面原型，目標是讓使用者在本機完成一次最小可用的聲線轉換流程：

1. 錄製或匯入來源音
2. 匯入已授權的參考音
3. 執行 voice conversion
4. 取得輸出音檔

目前定位是：

`授權聲線的離線桌面 voice conversion 工具`

它不是：

- 任意模仿他人聲線的工具
- 雲端 SaaS 平台
- 完整 TTS 聲音克隆平台

## 2. 這個 GitHub Repo 包含什麼

公開版 repo 會保留：

- `src/` 應用程式原始碼
- `tests/` 測試
- `scripts/` 啟動與安裝腳本
- `docs/` 規格與發布文件
- `pyproject.toml` / `uv.lock` 依賴設定

公開版 repo 不會保留：

- `pretrained_models/` 模型權重
- `data/recordings/` 真實來源音
- `data/references/` 真實授權參考音
- `data/outputs/` 轉換輸出
- `outputs/` 研究輸出
- `vendor/` 第三方 repo 快照
- `.venv/` 本機 Python 環境

原因很簡單：

- 這些檔案通常很大
- 有些有授權或隱私風險
- 這些內容都可以靠文件重建

公開發布規則請看：[docs/github-publish.md](docs/github-publish.md)

## 3. 快速開始

### 環境需求

- Windows 10 / 11
- Python 3.11+
- `uv` 0.8+

### 安裝

```powershell
cd E:\conew
uv sync --extra dev --extra neural
```

如果你要啟用 NVIDIA GPU 推論：

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\install_cuda_torch_cu128.ps1
```

安裝後可用這段檢查 CUDA：

```powershell
.\.venv\Scripts\python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"
```

### 啟動 App

```powershell
uv run python -m voice_mimic_app.main
```

或：

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run_dev.ps1
```

如果你要讓一般使用者直接雙擊開啟：

- 直接雙擊專案根目錄的 `Launch-VoiceMimic.cmd`
- 或用 PowerShell 執行 `.\Launch-VoiceMimic.ps1`

### 跑測試

```powershell
uv run pytest -q
```

### 重要限制：CosyVoice-300M VC

如果你使用 `CosyVoice-300M VC`，請先注意這個限制：

- `來源音` 需在 30 秒以內
- `參考音` 需在 30 秒以內

這不是只有 app 端的建議值，而是目前 CosyVoice VC 路徑本身的限制。

如果你拿超過 30 秒的音檔直接跑，可能會看到類似這樣的錯誤：

```text
AssertionError: do not support extract speech token for audio longer than 30s
```

如果你的來源音比較長，建議：

- 先裁成 30 秒內再用 `CosyVoice-300M VC`
- 或改用 `MKL-VC`

## 4. 第一次 Clone 後還要自己準備什麼

這個 repo 可以直接 clone，但不能在完全空白的狀態下直接得到完整轉換能力，因為以下內容不在 Git 裡。

### A. 模型權重

如果你要使用 `CosyVoice-300M VC`，請先把模型放到：

```text
E:\conew\pretrained_models\CosyVoice-300M
```

也可以改用環境變數指定：

```powershell
$env:COSYVOICE_MODEL_DIR = "D:\models\CosyVoice-300M"
```

### B. CosyVoice 外部 Python runtime

如果 CosyVoice 不裝在本專案的 `.venv`，可指定另一個 Python：

```powershell
$env:COSYVOICE_PYTHON = "D:\venvs\cosyvoice311\Scripts\python.exe"
```

### C. 真實音檔

你需要自己準備：

- 來源音
- 已授權的參考音

這些音檔不會出現在公開 repo。

## 5. 使用流程

建議的最短使用路徑：

1. 啟動 App
2. 錄製或選擇來源音
3. 匯入一段已授權參考音
4. 選擇模型
5. 執行轉換
6. 到 `data/outputs/` 查看結果

### 參考音規則

- 建議長度：約 15 秒
- 容許區間：5 到 30 秒
- 建議：單人、乾淨、低噪音、少回音

### 來源音建議

- 連續說話
- 少長停頓
- 背景音越少越好
- 如果你使用 `CosyVoice-300M VC`，來源音也需要在 30 秒內

## 6. 目前支援的模型

| 模型 | 用途 | 備註 |
| --- | --- | --- |
| `MKL-VC` | 預設主模型 | 目前公開版主路徑 |
| `CosyVoice-300M VC` | 可插拔外部 runtime | 需自行準備模型與 runtime，且來源音與參考音都需在 30 秒內 |

如果你只是第一次跑這個專案，建議先用：

- `MKL-VC`

如果你需要切到 `CosyVoice-300M VC`：

- App 會先顯示等待遮罩，檢查模型目錄與 runtime
- 若模型或 external Python 未就緒，狀態會顯示為待設定
- 來源音與參考音都必須在 30 秒內，超過會直接失敗

## 7. Repo 結構

```text
E:\conew
├─ src\voice_mimic_app
│  ├─ config
│  ├─ core
│  ├─ services
│  │  └─ providers
│  └─ ui
├─ data
│  ├─ recordings      # 本機來源音，占位目錄保留
│  ├─ references      # 本機授權參考音，占位目錄保留
│  └─ outputs         # 本機轉換輸出，占位目錄保留
├─ pretrained_models  # 本機模型，不進 Git
├─ docs
├─ tests
└─ scripts
```

## 8. 常用命令

### 安裝依賴

```powershell
uv sync --extra dev --extra neural
```

這個指令也會安裝目前 app 內建 CosyVoice 切換流程需要的 `diffusers==0.29.0`。

### 啟動 GUI

```powershell
uv run python -m voice_mimic_app.main
```

### 用腳本啟動

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run_dev.ps1
```

### 雙擊啟動

- 檔案總管雙擊 `Launch-VoiceMimic.cmd`
- 這個檔案會用 `Launch-VoiceMimic.ps1` 啟動 GUI 主程式

### 跑測試

```powershell
uv run pytest -q
```

## 9. 疑難排解

### 錄音失敗或看到 `PaErrorCode -9999`

請依序檢查：

1. Windows 是否允許桌面應用程式使用麥克風
2. 是否有其他程式占用麥克風
3. 真正的麥克風是否被設為預設輸入裝置
4. 關掉 App 重新啟動再試一次

### CosyVoice 無法使用

請先檢查：

- `COSYVOICE_MODEL_DIR` 是否指到正確模型目錄
- `COSYVOICE_PYTHON` 是否指到可用的 Python
- 該 Python 是否真的裝好了 CosyVoice runtime

如果錯誤訊息裡有：

```text
AssertionError: do not support extract speech token for audio longer than 30s
```

代表你這次送進 `CosyVoice-300M VC` 的音訊太長了。

請確認：

- `來源音` 是否超過 30 秒
- `參考音` 是否超過 30 秒

目前這條 CosyVoice VC 路徑要求兩者都在 30 秒內。

如果錯誤訊息裡有 `No module named 'diffusers'`，先重新執行：

```powershell
uv sync --extra dev --extra neural
```

### clone 下來後發現沒有模型或音檔

這是預期行為。

公開版 repo 的原則就是：

- 不放模型
- 不放真實音檔
- 不放輸出結果
- 不放第三方 repo 快照

重建方式請看：[docs/github-publish.md](docs/github-publish.md)

## 10. 開發與發布建議

如果你要把這個專案公開到 GitHub，建議提交：

- 原始碼
- 測試
- 文檔
- 腳本
- 鎖檔

不要提交：

- `.venv/`
- `pretrained_models/`
- `data/recordings/` 的真實音檔
- `data/references/` 的真實音檔
- `data/outputs/` 的結果音檔
- `outputs/`
- `vendor/`
- `.tmp/`

## 11. 相關文件

- [docs/mvp-spec.md](docs/mvp-spec.md)
- [docs/github-publish.md](docs/github-publish.md)

## 12. 使用與授權提醒

本專案的設計前提是：

- 只使用你有權使用的參考音
- 只在合法、合規、經授權的情境下進行聲線轉換

如果你要公開展示成果，請另外確認：

- 參考音授權
- 輸出內容授權
- 示範素材是否可公開散布
