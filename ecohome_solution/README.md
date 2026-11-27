# EcoHome Energy Advisor (solution)

A LangGraph agent that gives data-driven energy advice to EcoHome customers with solar panels, EVs, HVAC and
smart appliances. It combines a weather forecast, time-of-use electricity prices, the customer's usage and solar
history (SQLite), a RAG knowledge base of energy-saving tips (Chroma) and a savings calculator.

All notebooks were executed in the Udacity workspace and are saved **with their outputs**.

## Results (from `03_run_and_evaluate.ipynb`)

| | |
|---|---|
| Test cases | 12 (EV charging, thermostat, usage history, dishwasher savings, pool pump, solar self-consumption, EV savings, 24 h summary, AC scheduling, laundry, home battery, winter heating) |
| Passed (combined score >= 7) | 11 of 12 |
| Average response score (accuracy 8.83, relevance 9.58, completeness 9.17, usefulness 9.00) | 9.15 / 10 |
| Average tool score | 9.38 / 10 (appropriateness 1.00, completeness 0.88) |
| Combined score (75% response, 25% tools) | 9.20 / 10 |

The full report (strengths, weaknesses, recommendations, per-test feedback and a chart) is at the end of the
notebook. `results/test_results.json` stores every test with its tool calls, the full tool results the agent
received and the final answer; `results/evaluation_report.json` stores the report.

## How to run

```bash
# .env
VOCAREUM_API_KEY=your_vocareum_api_key_here
```

Run the notebooks in order: `01_db_setup.ipynb` (database and sample data; it drops and recreates the tables,
so re-running it does not duplicate data), `02_rag_setup.ipynb` (vector store
from all 8 documents), `03_run_and_evaluate.ipynb` (agent, 12 tests, evaluation report).

**Packages.** Everything comes from the provided `requirements.txt` (pre-installed in the workspace), plus one
package I installed: **matplotlib 3.11.2** for the evaluation charts (added to `requirements.txt`). Python 3.13.0.
Exact versions used are in `tested_versions.txt`.

## What was implemented

### Knowledge base (`data/documents/`)
Six documents were added to the two provided ones: `tip_hvac_optimization.txt`, `tip_smart_home_automation.txt`,
`tip_renewable_integration.txt`, `tip_seasonal_energy_management.txt`, `tip_energy_storage_optimization.txt` and
`tip_time_of_use_rates.txt` (HVAC, automation, renewable integration, seasonal management, energy storage, and
time-of-use pricing with worked savings examples). `02_rag_setup.ipynb` loads every `.txt` file, splits it
(1000 characters, 200 overlap), embeds it and persists the Chroma store; it rebuilds the folder from scratch so
re-running it does not duplicate chunks.

### Tools (`tools.py`)
* **`get_weather_forecast(location, days, start_date)`**: mock forecast, as allowed by the rubric. Each day is
  generated from a random generator seeded with location and date, so the same day always has the same
  weather. Hourly temperature (daily curve), condition, solar irradiance (a daylight curve scaled by cloud
  cover), humidity and wind, plus a daily summary (high, low, total irradiance, best solar hours) and current
  conditions. A simple climate profile makes desert cities sunnier and Pacific Northwest cities cloudier.
  `start_date` was added after testing: with only `days`, the agent asked for a 1-day forecast for "tomorrow"
  and got today's weather.
* **`get_electricity_prices(date)`**: mock time-of-use tariff, a base price of 0.15 USD/kWh times period
  weights: off-peak 0.09 (22:00-06:00), mid-peak 0.15 (06:00-16:00), peak 0.30 (16:00-21:00 on weekdays),
  shoulder 0.195 (21:00-22:00). Weekends have no peak (mid-peak 06:00-22:00). `demand_charge` is an
  illustrative extra charge per kW of peak demand, 0 off-peak, not included in `rate` and not used in savings
  calculations (the output says so). It returns the hourly rates, the period definitions and a summary with
  the cheapest hours. Invalid dates return an error message.
* **`search_energy_tips(query, max_results)`**: creates the vector store if it does not exist (load and split
  all documents, embed, persist), otherwise loads it; then runs a similarity search and returns a results dict
  with rank, content, source file, a 0-1 similarity and a high/medium/low label.
* **Changes to provided tools.**
  * `query_energy_usage` and `query_solar_generation` returned every hourly record. A month is 2,160 usage
    rows, far too much for the model's context. They now return totals, daily averages, per-device and
    per-weather breakdowns, an average hourly profile, daily solar totals and a `time_of_use_split`
    (average daily kWh per price period and the share used at peak). Individual records are listed only for
    ranges of up to 48 records.
  * `query_energy_usage` also adds `data_quality_notes` when a device's usage is implausible for one home. The
    sample EV averages about 215 kWh per day.
  * `calculate_energy_savings` could only value using fewer kWh at one price. It now also values shifting the
    same kWh to a cheaper rate (`optimized_price_per_kwh`) and takes `uses_per_year`.
  * `get_recent_energy_summary` reported `"sunny"` for any non-empty data; it now reports the most common
    recorded condition.
  * Date ranges: the provided database queries include their end bound, so a one-day query also picked up
    00:00 of the next day; the tools now stop one second before the next day.
  * The database, documents and vector store paths are resolved relative to `tools.py`, and `.env` is loaded
    when the tools are imported on their own.

### Agent (`agent.py`)
* **LLM:** `ChatOpenAI` (`gpt-4o-mini` by default, temperature 0) via Vocareum, with retries and a timeout.
* **Graph:** an explicit LangGraph `StateGraph`.
  * Schema: `AgentState` with the `messages` list (`add_messages` reducer) and an `llm_calls` counter.
  * Nodes: `agent` (the LLM with tools bound) and `tools` (`ToolNode`, which returns tool errors to the model
    instead of crashing).
  * Edges: `START -> agent`, then a conditional edge (`tools_condition`) to `tools` or `END`, and `tools -> agent`.
* **Contract:** `Agent(instructions, model)` and `invoke(question, context)`, which returns the final state
  (`response["messages"][-1].content` is the answer).
* **Context awareness:** every request gets the current date, time and weekday, and an instruction to resolve
  "tomorrow", "Wednesday" or "this week" to YYYY-MM-DD, plus the caller's context (location).
* **Grounding:** the first step must call at least one tool (`tool_choice="required"`). Without this, the model
  once answered "How can I use more of my own solar power?" from general knowledge without looking at the data.
* **Error handling:** input validation, API errors turned into a readable answer, tool errors fed back to the
  model, and a step limit (after 12 LLM calls, one final no-tools call produces the answer) plus a recursion limit.

### System prompt (`03_run_and_evaluate.ipynb`)
`ECOHOME_SYSTEM_PROMPT` covers who the agent is and its role, the tools as key capabilities, a 4-step method
(understand, gather data with tool-selection rules per question type, analyze, recommend), detailed instructions
for recommendations, and the example questions. The recommendation instructions cover:
* exact time windows and setpoints;
* rates for the chosen and the avoided window;
* savings only through the calculator, using per-use kWh and peak vs off-peak rates;
* the trade-off between solar and price;
* citing knowledge-base source files;
* comfort limits, sanity checks of the data, and stating assumptions.

### Testing and evaluation (`03_run_and_evaluate.ipynb`)
* **12 test cases** with `expected_tools` (required) and `optional_tools` (also acceptable).
* **Transparency:** each entry in `test_results` stores every tool call with its arguments, the tools used,
  tool errors, the number of LLM calls, the duration and the final answer; a table summarises them.
* **`evaluate_response()`:** an LLM judge (`gpt-4o-mini`, structured output) scores ACCURACY, RELEVANCE,
  COMPLETENESS and USEFULNESS from 1 to 10 and gives strengths, weaknesses and written feedback. The judge also
  sees the tool outputs, so it can check the answer's numbers against the retrieved data.
* **`evaluate_tool_usage()`:**
  * tool appropriateness: the share of tools used that were required or acceptable;
  * tool completeness: the share of required tools that were used;
  * a 0-10 tool score and feedback listing missing or unsuitable tools.
* **`generate_evaluation_report()`** computes overall and per-metric averages, the pass rate, the best and
  weakest tests, strengths, weaknesses and recommendations. **`display_evaluation_report()`** prints it with a
  per-test table and feedback, and bar charts visualise the scores.

## Development notes (what testing changed)

Several evaluation runs were made after the first working version; each fixed what the report and a manual
read of the answers showed:
* Savings answers used a month of appliance usage as "one cycle" and average prices instead of peak prices.
  The prompt now asks for per-use kWh and peak vs off-peak rates, and the usage tool shows the peak-hour share.
* Required knowledge-base searches were skipped. The prompt now requires them for thermostat, HVAC, solar,
  battery and best-practice questions.
* The solar question was answered without data, which led to the required first tool call.
* "Tomorrow" questions read today's forecast, which led to `start_date`.
* The judge only saw the first 1,500 characters of each tool result and marked correct numbers as unsupported.
  It now sees up to 12,000 characters per tool.
* An independent code review then found: weekend hours counted as peak in the usage split, one-day queries
  including the next midnight, duplicated data when re-running notebook 01, the working-directory-dependent
  database path, battery savings without round-trip losses, a cooling-only fan tip applied to winter heating,
  and calendar-day totals replacing the 24-hour summary. The code issues were fixed and the prompt and
  knowledge base were given explicit rules for the rest; all three notebooks were then re-run. The model does
  not follow every rule every time (see Known limitations).
* `evaluate_tool_usage()` counts a required tool as used only if at least one of its calls succeeded.

## Known limitations

* Weather and prices are mocks (allowed by the rubric). Results depend on the generated forecast for the day
  the notebook runs.
* The sample usage data from `01_db_setup.ipynb` is unrealistic for one home (the EV uses about 215 kWh a day),
  so savings figures for the recorded data are large. The agent is told to point this out.
* The LLM judge is useful but not perfectly consistent (in an earlier run it called a figure wrong while quoting
  the same figure as correct), and it can miss errors a careful reader would catch. Scores vary by a few
  tenths between runs.
* `gpt-4o-mini` still sometimes skips a required tool (the pool-pump answer did not check prices in the saved
  run); the report lists this as the main weakness.
* A manual review of the saved answers found mistakes that the LLM judge did not penalize. Examples: the battery
  answer ignores round-trip losses despite the rule; the dishwasher answer compares mid-peak (0.15) instead of
  peak (0.30) rates; one EV answer picks 08:00-10:00 as the best solar window when noon is sunnier; and the
  December thermostat answer suggests pre-cooling although the forecast does not call for cooling. These show the
  limits of a small model with prompt rules alone. Next steps would be deterministic post-checks (for example
  recomputing savings from tool outputs) and a stronger judge model.
* The sample data from `01_db_setup.ipynb` (provided code) prices each device by its own "peak hours" and ignores
  weekends, and the 7-day check in that notebook includes today, which has no data yet, so its averages are low.
