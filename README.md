# 同形異音字的選擇性 LLM 讀音修正

HW3 迷你論文的實驗程式。研究問題：替日文漢字標註假名時，**只在**遇到同形異音字（同形異音語）才呼叫 LLM，能用多少 API 成本換回多少讀音正確率？

## 快速重現（一個指令）

```bash
python run_all.py              # 從 data/processed 與 LLM 快取重新產生所有表格與圖（不呼叫 API、不花錢，約 5 秒）
python run_all.py --from-raw   # 先從原始語料重建所有資料再重跑（需先執行 scripts/download_data.py，約 3 分鐘）
```

兩種方式產生的結果檔都已驗證與 repo 中的版本逐位元相同。

## 環境

需要 Python 3.10 以上。

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
```

## 資料

使用國立國會圖書館 NDL Lab 公開的「振り仮名注釈コーパス（青空文庫コーパス）」
（[ndl-lab/huriganacorpus-aozora](https://github.com/ndl-lab/huriganacorpus-aozora)，授權標示為 No Copyright）。
正確讀音來自提供給視障者的點字譯本，不是本研究自行標註。

```bash
python scripts/download_data.py      # 下載約 240 MB，解壓後約 1.4 GB，放在 data/raw/
```

## 流程

| 步驟 | 指令 | 產出 |
|---|---|---|
| 1. 解析語料庫 | `python -m src.corpus_build` | `data/interim/sentences.jsonl` |
| 2. 依作品切成 dev 30% / test 70%（種子 42），統計 dev 讀音 | `python -m src.split_and_stats` | `data/interim/split.json`、`dev_reading_counts.json` |
| 3. 建立同形異音字清單（只用 dev） | `python -m src.heteronyms` | `data/processed/heteronyms.json` |
| 4. 建立實驗資料（只用 test） | `python -m src.build_datasets` | `data/processed/set_a.jsonl`、`set_b.jsonl` |
| 5. 傳統工具基準（S0 Sudachi、S1 pyopenjtalk） | `python -m src.run_tools` | `results/predictions/s0_sudachi.jsonl`、`s1_openjtalk.jsonl` |
| 6. 評分（含 95% 信賴區間） | `python -m src.evaluate` | `results/metrics.json`、`results/table_accuracy.md` |
| 7. S2：每句交給 LLM（讀快取，不花錢） | `python -m src.run_llm s2` | `results/predictions/s2_llm_full.jsonl` |
| 8. 少見讀音分類（A：看上下文可判斷／B：意思相同，依 JMdict） | `python -m src.reading_types` | `data/processed/reading_types.csv` |
| 9. S3：只在同形異音字時呼叫 LLM（附候選讀音）；S3-free：不給候選 | `python -m src.run_llm s3`、`python -m src.run_llm s3free` | `results/predictions/s3_select.jsonl`、`s3_free.jsonl` |
| 10. 一般文章的觸發率與 token 成本估算（不呼叫 API） | `python -m src.cost` | `results/cost.json`、`results/table_cost.md` |
| 11. 假設檢定（H1–H3）與錯誤分析 | `python -m src.stats` | `results/stats.json`、`results/table_stats.md` |
| 12. 論文圖表 | `python -m src.figures` | `paper/figures/*.pdf`、`*.png` |
| 13. 論文表格（由結果檔產生，不手打數字） | `python -m src.tables` | `paper/tables/*.tex` |
| 14. 編譯論文（XeLaTeX，日文需要） | `cd paper && latexmk -xelatex main.tex` | `paper/main.pdf` |

`data/processed/` 已放進 repo，只想重現實驗結果時可以跳過步驟 1–4。

## 實驗資料

| 檔案 | 內容 | 用途 |
|---|---|---|
| `set_a.jsonl` | 455 題，涵蓋 40 個同形異音字，每種讀音最多 5 句 | 量讀音正確率 |
| `set_b.jsonl` | 2,000 句隨機抽樣的一般句子 | 量觸發率與 token 成本 |

## LLM 實驗與 API 費用

LLM 的回應存放在 `results/llm_cache/`，並放進 repo。**不加 `--live` 時只讀快取，不會呼叫 API、不花錢**，沒有 API 金鑰也能重現所有數字。

自己重新呼叫 API 時，在專案根目錄建立 `.env`（已列在 `.gitignore`，不會被 commit）：

```
OPENAI_API_KEY=你的金鑰
OPENAI_MODEL=gpt-4.1-mini
```

```bash
python -m src.run_llm s2 --live --limit 10   # 先試跑 10 題，結果在 results/pilot/
python -m src.run_llm s2 --live              # 全部 455 題，預設最多 600 次呼叫
python -m src.run_llm s3 --live
python -m src.run_llm s3free --live
```

模型使用 `temperature=0`，每筆回應都記錄模型版本、token 用量與日期。

## 正確答案抽查

`data/processed/gold_spotcheck.csv`：從測試集隨機抽 50 題（種子 42，`scripts/sample_spotcheck.py`），由 AI 逐句判斷正確答案是否說得通。結果 46 題合理、4 題「另一種讀音較常見但答案仍可能」、0 題明顯錯誤。

## 評分方式

語料庫的正確讀音來自點字，長音寫成「ー」（今日→きょー）。為了符合假名標註「給人閱讀」的用途，每題都用 Sudachi 字典把正確答案還原成標準拼法（`gold_kana`，例如きょう），測試集中 91 組「詞＋讀音」全都能唯一還原。

- **主要指標（嚴格）**：方法的原始輸出必須和 `gold_kana` 完全相同，讀音和拼法都要對。
- **輔助指標（寬鬆）**：兩邊都把長音統一寫成「ー」後再比對，只看讀音選得對不對。

兩者的差距代表「讀音對、但拼法錯」的題數。

## 隨機種子

所有抽樣都使用種子 42（各腳本中的 `SEED`）。

## 專案結構

```
src/        流程程式
scripts/    資料下載
tests/      單元測試（執行：python -m pytest）
results/    各方法的預測與評分結果
data/       processed/ 放進 repo；raw/ 與 interim/ 不放進 repo
paper/      LaTeX 論文：main.tex 組合 sections/ 下各章節檔；figures/、tables/ 由程式產生；模板為 arxiv-style（MIT）
docs/       AI 協作紀錄、論文撰寫紀錄
```
