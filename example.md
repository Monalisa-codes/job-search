[config] ADZUNA_APP_ID / ADZUNA_APP_KEY missing (free key: https://developer.adzuna.com/)
(.venv) PS C:\Users\harsh\Desktop\mona> py run_cli.py --role "Data Analyst" --location "Bangalore" --out samples/01_clear_request
Running Talent Market Scout...
  -> intake
  -> check_request
  -> plan_search
  -> fetch_postings
  -> prepare_batches
  -> analyse_batch
  -> analyse_batch
  -> merge_analysis
  -> write_brief

======================================================================

# Talent Market Brief: Data Analyst, Bangalore
*Generated 2026-12-13T13:29:21+00:00 from live job postings.*

## Summary
The Bangalore market currently shows 62 relevant Data Analyst postings, with a median posting age of just 9.8 days, indicating fresh demand. Over 51 distinct employers are hiring, but only 5 listings (8.8%) disclose salary, suggesting limited pay transparency.

## Hiring outlook: **Competitive**
51 distinct employers for 62 postings creates strong competition for talent, and only 8.8% of listings disclose pay, making compensation a key differentiator.

## Insights
- **[High]** 62 relevant postings were identified, with 33% (share_last_7_days 0.333) posted in the last week. *(based on 57 postings)*
- **[High]** 51 distinct employers are posting, and the top employer accounts for only 3 postings (share 0.053). *(based on 57 postings)*
- **[Low]** Only 5 postings disclose salary (share_disclosed 0.088), with a median pay of 1,450,000 INR per year. *(based on 5 postings)*
- **[Low]** SQL appears in 5 postings (share 0.088), the most common skill. *(based on 5 postings)*
- **[High]** The median age of postings is 9.8 days, showing very recent activity. *(based on 57 postings)*

## Recommendations
- **Suggested job title:** Data Analyst
- **Salary band (INR/year):** INR 1,100,000 - INR 1,600,000 (median INR 1,450,000)
  - Middle 50% of 5 postings that state pay (9% of analysed postings).
- **Lead the job description with:** SQL, Data Analysis, Reporting, Data Validation, Python, Power BI, Data Governance, Data Warehousing

## Key numbers
| Metric | Value |
|---|---|
| Postings analysed | 57 |
| Distinct employers | 51 |
| Median posting age | 9.8 days |
| Posted in last 7 / 30 days | 33% / 100% |
| Postings disclosing pay | 5 (9%) |
| Total matching ads reported by the jobs API | 63 |

**Top hiring employers:** Eurofins GSC IT DC (3), Target (2), BlackRock (2), Smiths Detection (2), Euromonitor (2), Cisco (1), Future Standard (1), Labcorp (1)

**Most-requested skills** (once per posting; share of postings with skill extraction): SQL (5, 9%), Data Analysis (4, 7%), Reporting (3, 5%), Data Validation (3, 5%), Python (2, 4%), Power BI (2, 4%), Data Governance (2, 4%), Data Warehousing (2, 4%), Data Science (2, 4%), Artificial Intelligence (2, 4%), SAS (1, 2%), Apache Spark (1, 2%)

## Run notes
- No clarifying questions were needed.
- Postings: 71 fetched -> 62 after de-duplication -> 62 title-relevant -> 57 analysed.
- Search broadened 0 time(s) (max 2).
- Warning: Job descriptions from the API are truncated, so skill counts are lower bounds.

## Sample postings behind these numbers
- Data Analyst, Target (Bangalore, Karnataka) - https://www.adzuna.in/details/6002220974?utm_medium=api&utm_source=ade69045
- Data Analyst, Cisco (Bangalore, Karnataka) - https://www.adzuna.in/details/6002218969?utm_medium=api&utm_source=ade69045
- Senior Analyst/Associate - Data Analyst, Future Standard (Bangalore, Karnataka) - https://www.adzuna.in/details/6001429083?utm_medium=api&utm_source=ade69045
- Clinical Data Analyst II, Labcorp (Bangalore, Karnataka) - https://www.adzuna.in/details/6000805333?utm_medium=api&utm_source=ade69045
- Data Analyst, Kyndryl (Bangalore, Karnataka) - https://www.adzuna.in/details/6000805227?utm_medium=api&utm_source=ade69045
- Data Analyst, Insight Global (Bangalore, Karnataka) - https://www.adzuna.in/details/6000804540?utm_medium=api&utm_source=ade69045
- Analyst, Data Management, BlackRock (Bangalore, Karnataka) - https://www.adzuna.in/details/5999171090?utm_medium=api&utm_source=ade69045
- Senior Data Analyst, Scripbox (Richmond Town, Bangalore) - https://www.adzuna.in/details/5997996462?utm_medium=api&utm_source=ade69045
- Lead, Digital Governance and IT Data Analyst, Schneider Electric (Bangalore, Karnataka) - https://www.adzuna.in/details/5996926719?utm_medium=api&utm_source=ade69045
- Senior Data Analyst, Smiths Detection (Bangalore, Karnataka) - https://www.adzuna.in/details/5996767200?utm_medium=api&utm_source=ade69045

---
*Confidence: High >= 30 postings, Medium 10-29, Low < 10; capped at Medium for thin runs or wide pay spreads.*

Saved to samples\01_clear_request
(.venv) PS C:\Users\harsh\Desktop\mona> 