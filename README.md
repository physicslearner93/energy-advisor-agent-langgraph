# EcoHome Energy Advisor: A LangGraph Agent for Energy Cost Savings

Can an AI agent use a home's usage data, time-of-use prices and a weather forecast to tell customers when to run their devices and how much they would save?

## Key findings

- On 12 test questions, an LLM judge gave an average combined score of 9.20 out of 10 (75% answer quality, 25% tool use). 11 of 12 reached the threshold of 7.
- The weakest answer (pool pump, 6.75) skipped the price tool and quoted solar values that were not in the data. Required tools were skipped 3 times across the 12 tests (tool completeness 0.88).
- Savings come from a calculator tool. Moving EV charging from the $0.30 peak rate to the $0.09 off-peak rate saved $8.95 per charge, or $2,326.51 a year at 260 charges. The sample EV uses about 215 kWh a day, which is not realistic for one home, so this dollar figure is large.
- My manual review found errors the judge did not penalize. The battery answer ignores round-trip losses, and the dishwasher answer compares the mid-peak rate instead of the peak rate. The judge's scores overstate accuracy.
- Limits: weather and prices are mock data, and scores vary by a few tenths between runs.

## What I did

- Built a LangGraph agent (`gpt-4o-mini`, temperature 0) with an agent node, a tool node and a conditional edge. The first step must call a tool, so answers rest on the data.
- Wrote mock weather and time-of-use price tools (off-peak $0.09, mid-peak $0.15, weekday peak $0.30, shoulder $0.195, no peak on weekends), a knowledge-base search tool, and a savings calculator that values shifting usage to a cheaper rate.
- Added 6 documents to the knowledge base, for 8 in total and 19 chunks in Chroma.
- Changed the usage tools to return totals, daily averages and a time-of-use split instead of every hourly row. A month of data is 2,160 usage rows.
- Fixed date-range and weekend-peak bugs found in an independent code review, then re-ran all three notebooks.
- Built the evaluation: 12 test cases with expected tools, an LLM judge for accuracy, relevance, completeness and usefulness, tool-use scores, and a report with charts.

## Tools

Python 3.13, LangGraph 0.6.7, LangChain, OpenAI API (`gpt-4o-mini`), Chroma, SQLite, SQLAlchemy, pandas, matplotlib, Jupyter.

## Files

| File | What it is |
|---|---|
| `ecohome_solution/01_db_setup.ipynb` | Database and sample data |
| `ecohome_solution/02_rag_setup.ipynb` | Knowledge base and vector store |
| `ecohome_solution/03_run_and_evaluate.ipynb` | Agent, 12 tests and evaluation report, with outputs |
| `ecohome_solution/agent.py` | LangGraph agent |
| `ecohome_solution/tools.py` | Weather, price, usage, solar, search and savings tools |
| `ecohome_solution/models/energy.py` | Database models |
| `ecohome_solution/data/documents/` | 8 energy-saving documents |
| `ecohome_solution/data/energy_data.db` | Sample usage and solar data (SQLite). Not included: rebuilt by `01_db_setup.ipynb` |
| `ecohome_solution/data/vectorstore/` | Chroma vector store. Not included: rebuilt by `02_rag_setup.ipynb` |
| `ecohome_solution/results/test_results.json` | Every test with its tool calls, tool results and answer |
| `ecohome_solution/results/evaluation_report.json` | Evaluation report |
| `ecohome_solution/README.md` | Implementation notes |
| `ecohome_solution/requirements.txt`, `tested_versions.txt` | Dependencies and tested versions |
| `NOTICE.md` | Terms of use |
