# GitHub 公開版瘦身指南

本專案的公開版原則是：

- Git 只保留原始碼、測試、腳本、鎖檔與文件。
- 任何可由安裝步驟、官方下載頁、或研究文件重建的內容，都不直接提交到 GitHub。
- 所有使用者錄音、授權參考音、轉換輸出、模型權重、外部 vendor 快照，一律視為本機資產。

## 會進 GitHub 的內容

- `src/`
- `tests/`
- `scripts/`
- `docs/`
- `README.md`
- `pyproject.toml`
- `uv.lock`
- 必要的空目錄占位檔（例如 `data/*/.gitkeep`）

## 不會進 GitHub 的內容

| 路徑 | 原因 | 重建方式 |
| --- | --- | --- |
| `.venv/` | 本機 Python 環境 | `uv sync --extra dev --extra neural` |
| `pretrained_models/` | 大型模型權重，不適合版控 | 依 README / 官方文件下載到指定路徑 |
| `data/recordings/` | 使用者來源音訊，屬於本機素材 | 由使用者自行錄製或匯入 |
| `data/references/` | 授權參考音訊，可能含授權限制 | 由使用者自行準備 |
| `data/outputs/` | App 執行輸出 | 轉換後自動生成 |
| `outputs/` | 研究或比對輸出 | 需要時本機重新跑實驗 |
| `vendor/` | 第三方專案快照 | 改從官方 repo 重新 clone |
| `.tmp/` | 臨時研究資料與實驗快照 | 需要時本機重建 |
| `.agents/` | 本機 AI 工作流設定 | 只保留在開發者本機 |

## 建議重建流程

### 1. 安裝專案環境

```powershell
cd E:\conew
uv sync --extra dev --extra neural
```

如果要用 CUDA 版 PyTorch：

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\install_cuda_torch_cu128.ps1
```

### 2. 準備 CosyVoice 模型權重

本 repo 不提交 `pretrained_models/CosyVoice-300M`。

請依官方來源下載 `CosyVoice-300M` 權重後，放到：

```text
E:\conew\pretrained_models\CosyVoice-300M
```

如果你想放在別處，請改用環境變數：

```powershell
$env:COSYVOICE_MODEL_DIR = "D:\models\CosyVoice-300M"
```

### 3. 準備 CosyVoice runtime

本 repo 不提交 CosyVoice 的整份第三方原始碼快照。

如果需要獨立的 CosyVoice Python 環境，請依官方文件安裝後設定：

```powershell
$env:COSYVOICE_PYTHON = "D:\venvs\cosyvoice311\Scripts\python.exe"
```

### 4. 本機素材與輸出

- 來源音請放在 `data/recordings/`，或直接從 GUI 匯入。
- 授權參考音請放在 `data/references/`，或直接從 GUI 匯入。
- 轉換結果會寫到 `data/outputs/`。

這些檔案都不應提交到 GitHub。

## 發布前自查

發表到 GitHub 前，請確認 `git status --short` 沒有出現以下內容：

- `.venv/`
- `pretrained_models/`
- `data/recordings/` 內的真實音檔
- `data/references/` 內的真實音檔
- `data/outputs/` 內的輸出音檔
- `outputs/`
- `vendor/`
- `.tmp/`
- `tmp_app_stdout.txt`
- `tmp_app_stderr.txt`

## 例外原則

只有在「沒有它就無法理解或建置專案」時，才考慮把大型資產改為：

- 更小的示意檔
- 文件連結
- 自動下載步驟

不要直接把大型二進位、第三方 repo 快照或個人素材放進 Git。
