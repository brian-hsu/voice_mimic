# Voice Mimic MVP

`Voice Mimic MVP` 是一個 Windows 本機離線的桌面聲線轉換原型，讓使用者以自己的來源語音搭配一段已授權的參考音，在本機完成一次 voice conversion 並輸出音檔。

目前專案階段為 `Alpha / MVP`，定位是：

- 單機、離線、Windows 桌面工具
- 以 GUI 為主的最小可用轉換流程
- 只面向合法、合規、已授權的聲線轉換情境

它不是：

- 任意模仿他人聲線的工具
- 雲端 SaaS 平台
- 完整 TTS 聲音克隆平台

## 功能概覽

- 錄製來源音訊，或匯入既有來源音檔
- 匯入已授權的參考音檔
- 在本機執行 voice conversion
- 將轉換結果輸出到 `data/outputs/`
- 支援 `MKL-VC` 與 `CosyVoice-300M VC` 兩條模型路徑
- 提供基本驗證、狀態提示與錯誤訊息

## Screenshots

| 主畫面 | 匯入音訊 |
| --- | --- |
| ![Main window](docs/images/screenshots/main-window.png) | ![Import audio](docs/images/screenshots/import-audio.png) |
| App 主畫面與主要操作區。 | 匯入來源音與已授權參考音。 |

| 模型選擇 | 轉換進行中 |
| --- | --- |
| ![Model selection](docs/images/screenshots/model-selection.png) | ![Progress state](docs/images/screenshots/progress-state.png) |
| 查看可用模型與目前執行狀態。 | 顯示轉換進度與等待狀態。 |

| 轉換結果 |
| --- |
| ![Conversion result](docs/images/screenshots/conversion-result.png) |
| 轉換完成後的結果畫面。 |

## Repository 說明

此 repository 保留的是可重建、可審查的專案內容：

- `src/` 應用程式原始碼
- `tests/` 測試
- `scripts/` 啟動與安裝腳本
- `docs/` 規格與維護文件
- `pyproject.toml` 與 `uv.lock` 依賴設定

以下內容不包含在版本控制內，需由使用者自行準備或在本機產生：

- 模型權重
- 真實來源音檔
- 已授權參考音檔
- 轉換輸出結果
- 第三方 vendor 快照

## 系統需求

- Windows 10 或 Windows 11
- Python 3.11+
- `uv` 0.8+
- NVIDIA GPU（選配，用於 CUDA 推論）

## 快速開始

### 1. 安裝依賴

```powershell
git clone <repo-url>
cd conew
uv sync --extra dev --extra neural
```

如果要啟用 NVIDIA GPU 推論，可執行：

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\install_cuda_torch_cu128.ps1
```

安裝後可用 `uv` 驗證 PyTorch 與 CUDA 狀態：

```powershell
uv run python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"
```

### 2. 啟動應用程式

```powershell
uv run python -m voice_mimic_app.main
```

也可以使用啟動腳本：

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run_dev.ps1
```

若要讓一般使用者直接開啟，可使用：

- `Launch-VoiceMimic.cmd`
- `Launch-VoiceMimic.ps1`

### 3. 執行測試

```powershell
uv run pytest -q
```

## 第一次 clone 後仍需自行準備的內容

### 模型權重

若要使用 `CosyVoice-300M VC`，請先將模型放到：

```text
./pretrained_models/CosyVoice-300M
```

也可改用環境變數指定模型位置：

```powershell
$env:COSYVOICE_MODEL_DIR = "D:\models\CosyVoice-300M"
```

### CosyVoice 外部 Python runtime

如果 CosyVoice 不安裝在本專案的 `uv` 環境內，可指定另一個 Python：

```powershell
$env:COSYVOICE_PYTHON = "D:\venvs\cosyvoice311\Scripts\python.exe"
```

### 音訊素材

你需要自行準備：

- 來源音
- 已授權的參考音

這些音檔不會隨 repository 提供。

## 使用流程

1. 啟動 App。
2. 錄製或匯入來源音。
3. 匯入一段已授權參考音。
4. 選擇模型。
5. 執行轉換。
6. 到 `data/outputs/` 查看結果。

### 參考音建議

- 建議長度：約 15 秒
- 容許區間：5 到 30 秒
- 建議使用單人、低噪音、少回音的乾淨音檔

### 來源音建議

- 連續說話、少長停頓
- 背景噪音越少越好
- 若使用 `CosyVoice-300M VC`，來源音也必須在 30 秒內

## 支援模型

| 模型 | 角色 | 說明 |
| --- | --- | --- |
| `MKL-VC` | 預設主模型 | 目前建議的主要路徑 |
| `CosyVoice-300M VC` | 選配模型 | 需自行準備模型與 runtime，且來源音與參考音都需在 30 秒內 |

### CosyVoice-300M VC 限制

`CosyVoice-300M VC` 目前有明確長度限制：

- 來源音需在 30 秒內
- 參考音需在 30 秒內

若直接送入超過 30 秒的音檔，可能會看到：

```text
AssertionError: do not support extract speech token for audio longer than 30s
```

若你的來源音較長，建議先裁切到 30 秒內，或改用 `MKL-VC`。

## 專案結構

```text
.
├─ src/voice_mimic_app
│  ├─ config/
│  ├─ core/
│  ├─ services/
│  │  └─ providers/
│  └─ ui/
├─ data/
│  ├─ recordings/
│  ├─ references/
│  └─ outputs/
├─ pretrained_models/
├─ docs/
├─ tests/
└─ scripts/
```

## 疑難排解

### 錄音失敗或看到 `PaErrorCode -9999`

請依序檢查：

1. Windows 是否允許桌面應用程式使用麥克風。
2. 是否有其他程式占用麥克風。
3. 正確的麥克風是否為預設輸入裝置。
4. 重新啟動 App 後再試一次。

### CosyVoice 無法使用

請先確認：

- `COSYVOICE_MODEL_DIR` 是否指向正確模型目錄
- `COSYVOICE_PYTHON` 是否指向可用的 Python
- 該 Python 是否已安裝 CosyVoice runtime

如果看到 `No module named 'diffusers'`，請重新同步依賴：

```powershell
uv sync --extra dev --extra neural
```

## 開發文件

- [MVP Spec](docs/mvp-spec.md)
- [GitHub Publish Guide](docs/github-publish.md)

## License

本專案採用 [MIT License](LICENSE)。

## 責任使用與授權提醒

本專案的前提是：

- 只使用你有權使用的參考音
- 只在合法、合規、經授權的情境下進行聲線轉換

若你要公開展示成果，請另外確認：

- 參考音授權
- 輸出內容授權
- 示範素材是否可公開散布
