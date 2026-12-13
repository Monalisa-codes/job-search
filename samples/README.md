# Sample runs

The assessment asks for two runs in this folder. They must come from **real** runs of the agent
(I have deliberately not fabricated outputs), so generate them once you have your API keys in `.env`:

```bash
# 1. A clear request that goes straight through (no pause)
python run_cli.py --role "Data Analyst" --location "Bangalore" --out samples/01_clear_request

# 2. An ambiguous request that triggers the clarifying pause
#    (you will be asked the questions in the terminal; answer them live)
python run_cli.py --role "Engineer" --location "Texas" --out samples/02_ambiguous_request
```

Each run folder will contain:

| File | Contents |
|---|---|
| `brief.json` | the structured brief (Pydantic `MarketBrief`) |
| `brief.md` | the readable Markdown version |
| `questions.json` | the clarifying questions asked and your answers (`[]` for the clear request) |
| `fetch_log.txt` | every jobs-API call the model made, for traceability |

Commit these folders to the repo once generated.
