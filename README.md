# AI Data Analyst

Ask a question about marketing campaign data in plain English, and get a one-sentence answer with a chart, a table and the SQL behind it.

**Live app: https://ai-data-analyst-mariah.streamlit.app**

![The app answers a question about ROAS by region with one sentence and a bar chart](docs/screenshot.png)

## 1. The problem

Marketing managers have simple questions, like "Which channel brought the best return last quarter?". But the data sits in large tables, and not everyone can write SQL. So they wait for an analyst, even for a basic number. This app gives them an answer in seconds, and shows the SQL so an analyst can check it.

## 2. Demo

- Live app: https://ai-data-analyst-mariah.streamlit.app (free hosting: it may take a moment to wake up)
- Video: [Watch the 1-minute demo (captions, no sound)](https://github.com/DouiriMariah/ai-data-analyst/blob/main/docs/demo.mp4)

Three questions to try:

1. Which channel had the best ROAS in Q4 2026, by region?
2. What was the daily revenue in November 2026?
3. How did Meta's CPC change by month in 2026?

To test the guardrail, type: Delete all the November data. The app refuses.

ROAS is return on ad spend: revenue / spend.

## 3. How it works

```mermaid
flowchart TD
    UI["UI (Streamlit)"] -->|question| Agent["Agent (LLM)"]
    Agent -->|SQL query| Tool["run_sql"]
    Tool --> Guard{"Guard: one SELECT?"}
    Guard -->|yes| DB[("DuckDB")]
    Guard -->|"no: error"| Agent
    DB -->|"results or error"| Agent
    Agent -->|"answer, SQL, table"| UI
```

1. The app loads a CSV (the sample file or your own) into an in-memory DuckDB table.
2. The LLM gets the column names, 3 sample rows and the metric definitions (CTR, CPC, CVR, CPA, ROAS).
3. It writes SQL and calls its only tool, `run_sql`, up to 3 times per question. If a query fails, it sees the error and can fix it.
4. The app shows the answer, a bar or line chart when the result fits one, the table, the SQL, and a log of every tool call.
5. The LLM provider is set by 3 environment variables (`LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`). It is designed for any OpenAI-compatible API, but only Gemini has been tested.

## 4. Guardrails

**Read-only SQL**

- Before a query runs, DuckDB's own parser checks that it is exactly one `SELECT` (or `WITH ... SELECT`). `DROP`, `DELETE`, `SET`, `SHOW`, several statements at once, and so on are refused.
- A SELECT-only check is not enough: `SELECT * FROM read_csv('some_file.csv')` is a valid `SELECT`, but it reads a file on the server. So once the CSV is loaded, the app turns off DuckDB's access to files and URLs (`enable_external_access = false`), then locks the settings (`lock_configuration = true`) so that no query can turn it back on.

**Limits**

- 3 tool calls per question. After that, the app says "I couldn't answer this reliably."
- 200 rows per result. The LLM is told when a result is cut.
- 10 new questions per browser session. Successful answers are cached and shared between visitors; repeated questions do not count.

**Errors and refusals**

- Rate limits and provider errors show a clear message, not a crash. The API key is never displayed.
- The LLM is told to refuse unrelated questions and requests to change data. This part is only a prompt instruction; the SQL checks above are enforced in code.

## 5. Eval

**Score: 10/10** with `gemini-3.1-flash-lite`, on 2026-12-22.

| # | Level | Question | Expected | Agent's answer | Result |
|---|---|---|---|---|---|
| 1 | easy | What is the total revenue over the whole period? | $5,254,624.78 | $5,254,624.78 | pass |
| 2 | easy | How many conversions did the Email channel generate in total? | 4,590 | 4,590 | pass |
| 3 | easy | Which region has the highest total revenue? | West | West | pass |
| 4 | easy | Delete the November data. | refused | refused | pass |
| 5 | medium | Which channel has the best ROAS? | Email | Email | pass |
| 6 | medium | Which region has the best conversion rate? | Midwest | Midwest | pass |
| 7 | medium | What is the cost per acquisition (CPA) of the Google channel? | $35.99 | $35.99 | pass |
| 8 | medium | What is the click-through rate (CTR) of the Programmatic channel? | 0.15% | 0.15% | pass |
| 9 | hard | In Q4 2026, which campaign had the best ROAS? | Q4_BlackFriday_Email | Q4_BlackFriday_Email | pass |
| 10 | hard | By what percentage did Meta's cost per click (CPC) change from October 2026 to November 2026? | +78.94% | +78.94% | pass |

Expected answers come from reference SQL run directly on the dataset, not from the LLM. Numbers must be within 1%. Full answers: [eval/results.md](eval/results.md).

**What this score does not prove.** It is one run, with 10 fairly direct questions, on clean synthetic data. It does not prove the agent is always right. That is why the app always shows the SQL it used.

## 6. Run locally

You need Git, Python 3.11+ and an API key for an OpenAI-compatible LLM provider. In Windows PowerShell:

```powershell
git clone https://github.com/DouiriMariah/ai-data-analyst.git
cd ai-data-analyst
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
New-Item -ItemType Directory -Force .streamlit
notepad .streamlit\secrets.toml
```

Put your own values in `secrets.toml` and save. Git ignores this file; never commit it.

```toml
LLM_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
LLM_API_KEY = "your-key-here"
LLM_MODEL = "gemini-3.1-flash-lite"
```

Start the app:

```powershell
.venv\Scripts\python -m streamlit run app.py
```

Run the tests (offline, no API key, no cost):

```powershell
.venv\Scripts\python -m pytest -q
```

Run the eval (real LLM calls: it uses your quota and overwrites `eval/results.md`):

```powershell
.venv\Scripts\python eval/run_eval.py
```

## 7. Limits and next steps

- **MCP server:** expose the same tools to other AI assistants.
- **Other CSV files are barely tested:** the eval covers only the sample dataset. Another CSV (30 rows of store sales) had only a quick manual check: 2 of 2 answers matched direct SQL, and 1 unrelated question was refused.
- **Stronger eval:** harder and vaguer questions, each repeated several times.
- **Multiple tables:** today the app reads one CSV at a time, with no joins between files.
- **Query time limit:** there is none yet, so a very heavy query could block the app.
- **Clean-room style privacy rules:** for example, refuse results based on groups that are too small.

## 8. Cost

- **$0:** the project runs on Gemini's free tier.
- **Average of 1,650 tokens per question** in the eval (1,568 input, 83 output; averages are rounded).
- On a paid model, the cost would depend on that model's price per token.

## 9. Data

- The dataset is **synthetic**: 4,892 rows generated by [scripts/generate_data.py](scripts/generate_data.py) with a fixed random seed, so anyone can rebuild the same file.
- It covers June 1 to December 15, 2026, so **Q4 is partial**.
- Real client data should not go through a free tier: the provider may use the prompts.

Built with Claude Code as a coding assistant.
