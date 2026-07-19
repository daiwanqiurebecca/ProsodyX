# ToBI 音调序列识别流水线（MMS-1b-all + Adapter / CTC）

本项目在复旦 NA 语料（`*.Collection` + `all_annotations.csv`）上，从音频预测每个 utterance 的
ToBI 音调序列（如 `L*+H L+H* L-L%`）。

## 环境

- Python 环境：`/Users/feelins/miniforge3/envs/wav2vec`
  （torch 2.9.1 / transformers 4.57.5 / datasets 4.5.0 / evaluate / soundfile）
- Praat CLI：`/Applications/Praat.app/Contents/MacOS/Praat`（用于从 Collection 导出 WAV）
- 基模 `facebook/mms-1b-all`（约 3.5GB `model.safetensors`，首次需联网；代理 `http://127.0.0.1:7897`）

## 数据概况

- 7 个说话人（NAn1–NAn7），261 个 utterance，587 个 tones 标注点，11 类 ToBI 符号。
- 防泄漏拆分（按说话人）：
  - train = NAn1–NAn5（184 条）
  - valid = NAn6（36 条）
  - test  = NAn7（36 条）
- ToBI 多字符符号（如 `L*+H`）映射为唯一占位字符，`|` 分隔，构成 CTC 词表（14 词）。

## 运行步骤

```bash
# 0) 若需联网下载基模，先开代理
export http_proxy=http://127.0.0.1:7897
export https_proxy=http://127.0.0.1:7897

PY=/Users/feelins/miniforge3/envs/wav2vec/bin/python

# 1) 提取音频：7 个 Collection -> wavs/*.wav (16kHz, mono)
$PY 01_extract_audio.py

# 2) 构建数据集：CSV + WAV -> data/*.json + processed_datasets/*_dataset
$PY 02_build_dataset.py

# 3) 训练：MMS-1b-all 基模 + adapter CTC（只训 adapter）
$PY 03_train_mms.py

# 4) 推理 + 评估（序列匹配率 / WER / 各类 F1 / 混淆矩阵 / 多数类基线）
$PY 04_infer_eval.py
```

## 输出

- `wavs/`：导出的 16k 单声道 WAV
- `data/{train,valid,test}.json`：样本明细
- `data/vocab.json`、`data/symbol_map.json`：CTC 词表与占位映射
- `processed_datasets/`：HF Dataset（含 16k audio 列）
- `models/final/`：训练好的模型 + processor
- `eval_report.json`：评估指标与混淆矩阵

## 训练要点（复刻 code_mms/06_train_mms.py）

- `Wav2Vec2ForCTC.from_pretrained("facebook/mms-1b-all", ...)`
- `model.init_adapter_layers()` + `model.freeze_base_model()`：仅训练 adapter
- `Wav2Vec2CTCTokenizer` + `Wav2Vec2FeatureExtractor` + `Wav2Vec2Processor`
- `DataCollatorCTCWithPadding`（标签 pad 位置填 -100）
- `compute_metrics`：WER / CER
- 小数据适配：batch=8、epochs=30、lr=1e-3；Mac(MPS) 自动关闭 fp16/gradient_checkpointing

## 说明

- `extract_collection.praat` / `inspect_collection.praat`：Praat 辅助脚本（音频提取、结构探查）。
- `_download_model.py` / `_smoke_test.py`：临时辅助脚本（下载基模、API 冒烟测试）。
