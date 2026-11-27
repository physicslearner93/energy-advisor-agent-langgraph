"""
Tools for EcoHome Energy Advisor Agent
"""
import os
import glob
import json
import math
import random
from datetime import datetime, timedelta
from typing import Dict, Any, List, Optional
from langchain_core.tools import tool
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from dotenv import load_dotenv
from models.energy import DatabaseManager

# Load VOCAREUM_API_KEY from .env, also when the tools are imported on their own (e.g. in the setup notebooks)
load_dotenv()

# Paths are resolved relative to this file, so the tools work from any working directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DOCUMENTS_DIR = os.path.join(BASE_DIR, "data", "documents")
VECTORSTORE_DIR = os.path.join(BASE_DIR, "data", "vectorstore")
DB_PATH = os.path.join(BASE_DIR, "data", "energy_data.db")

# Initialize database manager
db_manager = DatabaseManager(DB_PATH)


MAX_DETAIL_RECORDS = 48


def _breakdown(records, key, value=None, value_name="consumption_kwh") -> Dict[str, Dict[str, Any]]:
    """Group records by key; sum the value (consumption by default) and cost where present."""
    value = value or (lambda r: r.consumption_kwh)
    groups: Dict[str, Dict[str, Any]] = {}
    for r in records:
        g = groups.setdefault(key(r), {value_name: 0.0, "records": 0})
        g[value_name] += value(r)
        g["records"] += 1
        if hasattr(r, "cost_usd"):
            g["cost_usd"] = g.get("cost_usd", 0.0) + (r.cost_usd or 0)
    for g in groups.values():
        g[value_name] = round(g[value_name], 2)
        if "cost_usd" in g:
            g["cost_usd"] = round(g["cost_usd"], 2)
    return groups


def _hourly_profile(records, value, num_days: int, label: str) -> List[Dict[str, Any]]:
    """Average value per hour of day across the range (shows when energy is used or generated)."""
    totals = [0.0] * 24
    for r in records:
        totals[r.timestamp.hour] += value(r)
    return [{"hour": h, label: round(totals[h] / num_days, 2)} for h in range(24)]


def _tou_period(hour: int, weekend: bool = False) -> str:
    """Time-of-use period of an hour (same periods as get_electricity_prices; weekends have no peak)."""
    if hour < 6 or hour >= 22:
        return "off_peak"
    if weekend:
        return "mid_peak"
    if 16 <= hour < 21:
        return "peak"
    if hour == 21:
        return "shoulder"
    return "mid_peak"


def _tou_split(records, num_days: int) -> Dict[str, Dict[str, Any]]:
    """Per device type: average daily kWh in each time-of-use period, and the share used in peak hours."""
    split: Dict[str, Dict[str, float]] = {}
    for r in records:
        d = split.setdefault(r.device_type or "unknown",
                             {"off_peak": 0.0, "mid_peak": 0.0, "shoulder": 0.0, "peak": 0.0})
        d[_tou_period(r.timestamp.hour, r.timestamp.weekday() >= 5)] += r.consumption_kwh
    out = {}
    for device, kwh in split.items():
        total = sum(kwh.values())
        out[device] = {f"avg_daily_{k}_kwh": round(v / num_days, 2) for k, v in kwh.items()}
        out[device]["peak_share_pct"] = round(100 * kwh["peak"] / total, 1) if total else 0.0
    return out


# Rough upper bounds for a single household, used only to flag suspicious data
_TYPICAL_MAX_DAILY_KWH = {"EV": 60, "HVAC": 100, "appliance": 30}


def _usage_sanity_notes(records, num_days: int) -> List[str]:
    notes = []
    per_device: Dict[str, float] = {}
    for r in records:
        per_device[r.device_type or "unknown"] = per_device.get(r.device_type or "unknown", 0.0) + r.consumption_kwh
    for device, kwh in per_device.items():
        daily = kwh / num_days
        limit = _TYPICAL_MAX_DAILY_KWH.get(device)
        if limit and daily > limit:
            notes.append(f"{device} averages {daily:.1f} kWh per day, far above a typical household "
                         f"(under {limit} kWh per day). The recorded data may be simulated or include more than one "
                         f"device; present results for the recorded data and also for a typical case.")
    return notes


def _most_common(values: List[Any]) -> Optional[Any]:
    values = [v for v in values if v]
    return max(set(values), key=values.count) if values else None


def _daily_totals(records) -> List[Dict[str, Any]]:
    days: Dict[str, Dict[str, Any]] = {}
    for r in records:
        d = days.setdefault(r.timestamp.date().isoformat(),
                            {"date": r.timestamp.date().isoformat(), "generation_kwh": 0.0,
                             "weather_condition": r.weather_condition})
        d["generation_kwh"] += r.generation_kwh
    for d in days.values():
        d["generation_kwh"] = round(d["generation_kwh"], 2)
    return sorted(days.values(), key=lambda d: d["date"])


def _climate_for(location: str) -> Dict[str, Any]:
    """Rough climate profile used by the mock forecast (sunnier and hotter for desert/southern cities)."""
    loc = (location or "").lower()
    if any(k in loc for k in ["phoenix", "las vegas", "tucson", "arizona", ", az", "nevada", ", nv"]):
        return {"mean_temp_c": 27, "daily_swing_c": 14, "condition_weights": [0.75, 0.15, 0.07, 0.03],
                "peak_irradiance_w_m2": 1000, "humidity": 25, "wind_kmh": 10}
    if any(k in loc for k in ["seattle", "portland", "oregon", ", or", "washington", ", wa"]):
        return {"mean_temp_c": 11, "daily_swing_c": 7, "condition_weights": [0.2, 0.3, 0.3, 0.2],
                "peak_irradiance_w_m2": 750, "humidity": 75, "wind_kmh": 12}
    # Default: mild coastal climate such as San Francisco
    return {"mean_temp_c": 17, "daily_swing_c": 9, "condition_weights": [0.45, 0.3, 0.17, 0.08],
            "peak_irradiance_w_m2": 900, "humidity": 65, "wind_kmh": 15}


@tool
def get_weather_forecast(location: str, days: int = 3, start_date: Optional[str] = None) -> Dict[str, Any]:
    """
    Get weather forecast for a specific location and number of days.
    
    Args:
        location (str): Location to get weather for (e.g., "San Francisco, CA")
        days (int): Number of days to forecast (1-7), starting at start_date
        start_date (str): First forecast day in YYYY-MM-DD format (defaults to today). For "tomorrow" pass
            tomorrow's date with days=1; for "this week" pass today's date with days=7.
    
    Returns:
        Dict[str, Any]: Weather forecast data including temperature, conditions, and solar irradiance
        E.g:
        forecast = {
            "location": ...,
            "forecast_days": ...,
            "current": {
                "temperature_c": ...,
                "condition": random.choice(["sunny", "partly_cloudy", "cloudy"]),
                "humidity": ...,
                "wind_speed": ...
            },
            "hourly": [
                {
                    "hour": ..., # for hour in range(24)
                    "temperature_c": ...,
                    "condition": ...,
                    "solar_irradiance": ...,
                    "humidity": ...,
                    "wind_speed": ...
                },
            ]
        }
    """
    # Mock weather API. The forecast for each day is deterministic for a given location and date (a random
    # generator seeded per day), so repeated questions and test runs see the same weather for the same day.
    try:
        days = max(1, min(int(days), 7))
        location = (location or "Unknown").strip() or "Unknown"
        today = datetime.now().date()
        first_day = datetime.strptime(start_date.strip(), "%Y-%m-%d").date() if start_date else today
        if first_day < today or first_day > today + timedelta(days=14):
            return {"error": f"start_date must be between {today.isoformat()} and "
                             f"{(today + timedelta(days=14)).isoformat()} (forecasts only)."}

        climate = _climate_for(location)
        conditions = ["sunny", "partly_cloudy", "cloudy", "rainy"]
        cloud_factor = {"sunny": 1.0, "partly_cloudy": 0.6, "cloudy": 0.3, "rainy": 0.1}

        hourly = []
        daily_summary = []
        for d in range(days):
            day_date = first_day + timedelta(days=d)
            rng = random.Random(f"{location.lower()}|{day_date.isoformat()}")
            day_condition = rng.choices(conditions, weights=climate["condition_weights"])[0]
            day_mean = climate["mean_temp_c"] + rng.uniform(-3, 3)
            day_hours = []
            for hour in range(24):
                # Hourly condition mostly follows the day's condition, with occasional changes
                condition = day_condition if rng.random() < 0.8 else rng.choice(conditions)
                # Daily temperature curve: coolest around 5:00, warmest around 15:00
                temp = day_mean + climate["daily_swing_c"] / 2 * math.cos((hour - 15) / 24 * 2 * math.pi)
                daylight = max(0.0, math.sin((hour - 6) / 12 * math.pi)) if 6 <= hour <= 18 else 0.0
                irradiance = round(climate["peak_irradiance_w_m2"] * daylight * cloud_factor[condition]
                                   * rng.uniform(0.9, 1.05), 1)
                entry = {
                    "date": day_date.isoformat(),
                    "hour": hour,
                    "temperature_c": round(temp + rng.uniform(-0.8, 0.8), 1),
                    "condition": condition,
                    "solar_irradiance": irradiance,          # W/m2
                    "humidity": int(min(100, max(20, climate["humidity"] + rng.uniform(-10, 10)
                                                 + (15 if condition == "rainy" else 0)))),
                    "wind_speed": round(max(0.0, climate["wind_kmh"] + rng.uniform(-6, 8)), 1),  # km/h
                }
                hourly.append(entry)
                day_hours.append(entry)
            sunniest = sorted(day_hours, key=lambda h: h["solar_irradiance"], reverse=True)[:4]
            daily_summary.append({
                "date": day_date.isoformat(),
                "weekday": day_date.strftime("%A"),
                "main_condition": day_condition,
                "high_c": max(h["temperature_c"] for h in day_hours),
                "low_c": min(h["temperature_c"] for h in day_hours),
                "total_irradiance_wh_m2": round(sum(h["solar_irradiance"] for h in day_hours), 1),
                "best_solar_hours": sorted(h["hour"] for h in sunniest),
            })

        # "current" conditions: the current hour of today's forecast (generated even if start_date is later)
        today_rng = random.Random(f"{location.lower()}|{today.isoformat()}|now")
        now_hour = datetime.now().hour
        current = next((h for h in hourly if h["date"] == today.isoformat() and h["hour"] == now_hour), None) or {
            "temperature_c": round(climate["mean_temp_c"] + today_rng.uniform(-3, 3), 1),
            "condition": today_rng.choices(conditions, weights=climate["condition_weights"])[0],
            "humidity": climate["humidity"], "wind_speed": climate["wind_kmh"]}
        return {
            "location": location,
            "start_date": first_day.isoformat(),
            "forecast_days": days,
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "source": "mock forecast (deterministic per location and date)",
            "units": {"temperature": "C", "solar_irradiance": "W/m2", "wind_speed": "km/h", "humidity": "%"},
            "current": {
                "temperature_c": current["temperature_c"],
                "condition": current["condition"],
                "humidity": current["humidity"],
                "wind_speed": current["wind_speed"],
            },
            "daily_summary": daily_summary,
            "hourly": hourly,
        }
    except ValueError:
        return {"error": f"Invalid start_date '{start_date}'. Use the format YYYY-MM-DD."}
    except Exception as e:
        return {"error": f"Failed to get weather forecast: {str(e)}"}

@tool
def get_electricity_prices(date: Optional[str] = None) -> Dict[str, Any]:
    """
    Get electricity prices for a specific date or current day.
    
    Args:
        date (str): Date in YYYY-MM-DD format (defaults to today)
    
    Returns:
        Dict[str, Any]: Electricity pricing data with hourly rates 
        E.g: 
        prices = {
            "date": ...,
            "pricing_type": "time_of_use",
            "currency": "USD",
            "unit": "per_kWh",
            "hourly_rates": [
                {
                    "hour": .., # for hour in range(24)
                    "rate": ..,
                    "period": ..,
                    "demand_charge": ...
                }
            ]
        }
    """
    # Mock time-of-use tariff: a base price per kWh multiplied by a weight for each period.
    # Off-peak 22:00-06:00, mid-peak 06:00-16:00, peak 16:00-21:00 (weekdays), shoulder 21:00-22:00.
    # Weekends use the off-peak / mid-peak rates only. demand_charge is 0 in off-peak hours.
    # demand_charge is an illustrative extra charge in USD per kW of the household's highest demand in that hour
    # (some utilities bill this monthly). It is NOT included in "rate" and is not used by calculate_energy_savings.
    try:
        if not date:
            date = datetime.now().strftime("%Y-%m-%d")
        day = datetime.strptime(str(date).strip(), "%Y-%m-%d")
        is_weekend = day.weekday() >= 5

        base_price = 0.15  # USD per kWh
        weights = {"off_peak": 0.6, "mid_peak": 1.0, "shoulder": 1.3, "peak": 2.0}
        demand_charges = {"off_peak": 0.0, "mid_peak": 0.02, "shoulder": 0.03, "peak": 0.05}

        hourly_rates = []
        for hour in range(24):
            if hour < 6 or hour >= 22:
                period = "off_peak"
            elif is_weekend:
                period = "mid_peak"
            elif 16 <= hour < 21:
                period = "peak"
            elif hour == 21:
                period = "shoulder"
            else:
                period = "mid_peak"
            hourly_rates.append({
                "hour": hour,
                "rate": round(base_price * weights[period], 4),
                "period": period,
                "demand_charge": demand_charges[period],
            })

        rates = [h["rate"] for h in hourly_rates]
        cheapest = min(rates)
        return {
            "date": day.strftime("%Y-%m-%d"),
            "weekday": day.strftime("%A"),
            "pricing_type": "time_of_use",
            "currency": "USD",
            "unit": "per_kWh",
            "source": "mock time-of-use tariff",
            "base_price": base_price,
            "demand_charge_note": ("demand_charge is USD per kW of peak demand in that hour, billed separately by "
                                   "some utilities; it is not included in rate."),
            "periods": {
                "off_peak": "00:00-06:00 and 22:00-24:00",
                "mid_peak": "06:00-22:00 (weekend)" if is_weekend else "06:00-16:00",
                "peak": "none (weekend)" if is_weekend else "16:00-21:00",
                "shoulder": "none (weekend)" if is_weekend else "21:00-22:00",
            },
            "summary": {
                "min_rate": cheapest,
                "max_rate": max(rates),
                "average_rate": round(sum(rates) / len(rates), 4),
                "cheapest_hours": [h["hour"] for h in hourly_rates if h["rate"] == cheapest],
            },
            "hourly_rates": hourly_rates,
        }
    except ValueError:
        return {"error": f"Invalid date '{date}'. Use the format YYYY-MM-DD."}
    except Exception as e:
        return {"error": f"Failed to get electricity prices: {str(e)}"}

@tool
def query_energy_usage(start_date: str, end_date: str, device_type: str = None) -> Dict[str, Any]:
    """
    Query energy usage data from the database for a specific date range.
    
    Args:
        start_date (str): Start date in YYYY-MM-DD format
        end_date (str): End date in YYYY-MM-DD format
        device_type (str): Optional device type filter (e.g., "EV", "HVAC", "appliance")
    
    Returns:
        Dict[str, Any]: Energy usage data with consumption details
    """
    try:
        start_dt = datetime.strptime(start_date, "%Y-%m-%d")
        end_dt = datetime.strptime(end_date, "%Y-%m-%d") + timedelta(days=1)
        
        # The database query includes its end bound (<=), so stop one second before the next day starts
        records = db_manager.get_usage_by_date_range(start_dt, end_dt - timedelta(seconds=1))

        if device_type:
            # Case-insensitive match, so "ev", "hvac" or "Appliance" also work
            records = [r for r in records if (r.device_type or "").lower() == device_type.lower()]

        total_kwh = sum(r.consumption_kwh for r in records)
        total_cost = sum(r.cost_usd or 0 for r in records)
        num_days = max(1, (end_dt - start_dt).days)
        usage_data = {
            "start_date": start_date,
            "end_date": end_date,
            "device_type": device_type,
            "total_records": len(records),
            "total_consumption_kwh": round(total_kwh, 2),
            "total_cost_usd": round(total_cost, 2),
            "average_daily_consumption_kwh": round(total_kwh / num_days, 2),
            "average_daily_cost_usd": round(total_cost / num_days, 2),
            "average_cost_per_kwh": round(total_cost / total_kwh, 4) if total_kwh else None,
            "device_breakdown": _breakdown(records, key=lambda r: r.device_type or "unknown"),
            "device_name_breakdown": _breakdown(records, key=lambda r: r.device_name or "unknown"),
            "data_quality_notes": _usage_sanity_notes(records, num_days),
            "time_of_use_split": _tou_split(records, num_days),
            "hourly_profile": _hourly_profile(records, value=lambda r: r.consumption_kwh, num_days=num_days,
                                              label="avg_consumption_kwh"),
            "records": []
        }

        # Individual records only for small ranges: a month of hourly data is thousands of rows, which
        # would flood the model's context. The aggregates above summarise every record.
        if len(records) <= MAX_DETAIL_RECORDS:
            for record in records:
                usage_data["records"].append({
                    "timestamp": record.timestamp.isoformat(),
                    "consumption_kwh": record.consumption_kwh,
                    "device_type": record.device_type,
                    "device_name": record.device_name,
                    "cost_usd": record.cost_usd
                })
        else:
            usage_data["records_note"] = (f"{len(records)} records summarised above; individual records are "
                                          f"listed only for ranges with at most {MAX_DETAIL_RECORDS} records.")

        return usage_data
    except Exception as e:
        return {"error": f"Failed to query energy usage: {str(e)}"}

@tool
def query_solar_generation(start_date: str, end_date: str) -> Dict[str, Any]:
    """
    Query solar generation data from the database for a specific date range.
    
    Args:
        start_date (str): Start date in YYYY-MM-DD format
        end_date (str): End date in YYYY-MM-DD format
    
    Returns:
        Dict[str, Any]: Solar generation data with production details
    """
    try:
        start_dt = datetime.strptime(start_date, "%Y-%m-%d")
        end_dt = datetime.strptime(end_date, "%Y-%m-%d") + timedelta(days=1)
        
        records = db_manager.get_generation_by_date_range(start_dt, end_dt - timedelta(seconds=1))
        
        num_days = max(1, (end_dt - start_dt).days)
        generation_data = {
            "start_date": start_date,
            "end_date": end_date,
            "total_records": len(records),
            "total_generation_kwh": round(sum(r.generation_kwh for r in records), 2),
            "average_daily_generation": round(sum(r.generation_kwh for r in records) / num_days, 2),
            "by_weather_condition": _breakdown(records, key=lambda r: r.weather_condition or "unknown",
                                               value=lambda r: r.generation_kwh, value_name="generation_kwh"),
            "hourly_profile": _hourly_profile(records, value=lambda r: r.generation_kwh, num_days=num_days,
                                              label="avg_generation_kwh"),
            "daily_totals": _daily_totals(records),
            "records": []
        }

        if len(records) <= MAX_DETAIL_RECORDS:
            for record in records:
                generation_data["records"].append({
                    "timestamp": record.timestamp.isoformat(),
                    "generation_kwh": record.generation_kwh,
                    "weather_condition": record.weather_condition,
                    "temperature_c": record.temperature_c,
                    "solar_irradiance": record.solar_irradiance
                })
        else:
            generation_data["records_note"] = (f"{len(records)} records summarised above; individual records are "
                                               f"listed only for ranges with at most {MAX_DETAIL_RECORDS} records.")

        return generation_data
    except Exception as e:
        return {"error": f"Failed to query solar generation: {str(e)}"}

@tool
def get_recent_energy_summary(hours: int = 24) -> Dict[str, Any]:
    """
    Get a summary of recent energy usage and solar generation.
    
    Args:
        hours (int): Number of hours to look back (default 24)
    
    Returns:
        Dict[str, Any]: Summary of recent energy data
    """
    try:
        usage_records = db_manager.get_recent_usage(hours)
        generation_records = db_manager.get_recent_generation(hours)
        
        summary = {
            "time_period_hours": hours,
            "usage": {
                "total_consumption_kwh": round(sum(r.consumption_kwh for r in usage_records), 2),
                "total_cost_usd": round(sum(r.cost_usd or 0 for r in usage_records), 2),
                "device_breakdown": {}
            },
            "generation": {
                "total_generation_kwh": round(sum(r.generation_kwh for r in generation_records), 2),
                "average_weather": _most_common([r.weather_condition for r in generation_records]) or "unknown"
            }
        }
        
        # Calculate device breakdown
        for record in usage_records:
            device = record.device_type or "unknown"
            if device not in summary["usage"]["device_breakdown"]:
                summary["usage"]["device_breakdown"][device] = {
                    "consumption_kwh": 0,
                    "cost_usd": 0,
                    "records": 0
                }
            summary["usage"]["device_breakdown"][device]["consumption_kwh"] += record.consumption_kwh
            summary["usage"]["device_breakdown"][device]["cost_usd"] += record.cost_usd or 0
            summary["usage"]["device_breakdown"][device]["records"] += 1
        
        # Round the breakdown values
        for device_data in summary["usage"]["device_breakdown"].values():
            device_data["consumption_kwh"] = round(device_data["consumption_kwh"], 2)
            device_data["cost_usd"] = round(device_data["cost_usd"], 2)
        
        return summary
    except Exception as e:
        return {"error": f"Failed to get recent energy summary: {str(e)}"}

def _load_and_split_documents(documents_dir: str = DOCUMENTS_DIR) -> List[Any]:
    """Load every .txt file in the knowledge-base folder and split it into overlapping chunks."""
    documents = []
    for doc_path in sorted(glob.glob(os.path.join(documents_dir, "*.txt"))):
        documents.extend(TextLoader(doc_path, encoding="utf-8").load())
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200,
                                              separators=["\n\n", "\n", " ", ""])
    return splitter.split_documents(documents)


def _embeddings() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        base_url="https://openai.vocareum.com/v1",
        api_key=os.getenv("VOCAREUM_API_KEY")
    )


def get_vectorstore(persist_directory: str = VECTORSTORE_DIR, rebuild: bool = False) -> Chroma:
    """
    Return the Chroma vector store of energy tips.
    Creates it (load + split all documents, embed, persist) if it does not exist yet or rebuild=True;
    otherwise loads the existing persisted store.
    """
    exists = os.path.exists(os.path.join(persist_directory, "chroma.sqlite3"))
    if rebuild and exists:
        import shutil
        shutil.rmtree(persist_directory)
        exists = False
    os.makedirs(persist_directory, exist_ok=True)
    if not exists:
        splits = _load_and_split_documents()
        if not splits:
            raise FileNotFoundError(f"No .txt documents found in {DOCUMENTS_DIR}")
        return Chroma.from_documents(documents=splits, embedding=_embeddings(),
                                     persist_directory=persist_directory)
    return Chroma(persist_directory=persist_directory, embedding_function=_embeddings())


@tool
def search_energy_tips(query: str, max_results: int = 5) -> Dict[str, Any]:
    """
    Search for energy-saving tips and best practices using RAG.
    The knowledge base covers device scheduling, EV charging, HVAC and thermostats, smart home automation,
    solar and renewable integration, seasonal energy management, home batteries and time-of-use rates.

    Args:
        query (str): Search query for energy tips
        max_results (int): Maximum number of results to return

    Returns:
        Dict[str, Any]: Relevant energy tips and best practices
    """
    try:
        if not query or not str(query).strip():
            return {"error": "Query must not be empty."}
        max_results = max(1, min(int(max_results), 10))

        vectorstore = get_vectorstore()

        # Search for relevant documents; relevance scores are normalised to 0-1 (higher is more relevant)
        docs_and_scores = vectorstore.similarity_search_with_relevance_scores(query, k=max_results)

        results = {
            "query": query,
            "total_results": len(docs_and_scores),
            "tips": []
        }

        for i, (doc, score) in enumerate(docs_and_scores):
            results["tips"].append({
                "rank": i + 1,
                "content": doc.page_content,
                "source": os.path.basename(doc.metadata.get("source", "unknown")),
                "relevance_score": "high" if score >= 0.80 else "medium" if score >= 0.70 else "low",
                "similarity": round(float(score), 3),
            })

        return results
    except Exception as e:
        return {"error": f"Failed to search energy tips: {str(e)}"}

@tool
def calculate_energy_savings(device_type: str, current_usage_kwh: float,
                           optimized_usage_kwh: float, price_per_kwh: float = 0.12,
                           optimized_price_per_kwh: Optional[float] = None,
                           uses_per_year: int = 365) -> Dict[str, Any]:
    """
    Calculate potential energy and cost savings from an optimization, for ONE use (one day, one cycle,
    one charge), and scale it to a year.

    Covers both kinds of optimization:
    - using less energy (optimized_usage_kwh < current_usage_kwh), and
    - shifting the same energy to cheaper hours (set optimized_price_per_kwh to the new rate, e.g. the off-peak
      rate from get_electricity_prices, and keep optimized_usage_kwh equal to current_usage_kwh).

    Args:
        device_type (str): Type of device being optimized
        current_usage_kwh (float): Current energy usage in kWh per use
        optimized_usage_kwh (float): Optimized energy usage in kWh per use
        price_per_kwh (float): Current price per kWh (default 0.12)
        optimized_price_per_kwh (float): Price per kWh after the change (defaults to price_per_kwh)
        uses_per_year (int): How many times per year the use happens (365 = daily, 52 = weekly)

    Returns:
        Dict[str, Any]: Savings calculation results
    """
    try:
        current_usage_kwh = float(current_usage_kwh)
        optimized_usage_kwh = float(optimized_usage_kwh)
        price_per_kwh = float(price_per_kwh)
        new_price = float(optimized_price_per_kwh) if optimized_price_per_kwh is not None else price_per_kwh
        uses_per_year = int(uses_per_year)
        if min(current_usage_kwh, optimized_usage_kwh, price_per_kwh, new_price) < 0 or uses_per_year < 0:
            return {"error": "Usage, prices and uses_per_year must not be negative."}

        current_cost = current_usage_kwh * price_per_kwh
        optimized_cost = optimized_usage_kwh * new_price
        savings_kwh = current_usage_kwh - optimized_usage_kwh
        savings_usd = current_cost - optimized_cost
        savings_percentage = (savings_usd / current_cost) * 100 if current_cost > 0 else 0

        return {
            "device_type": device_type,
            "current_usage_kwh": current_usage_kwh,
            "optimized_usage_kwh": optimized_usage_kwh,
            "price_per_kwh": price_per_kwh,
            "optimized_price_per_kwh": new_price,
            "current_cost_usd": round(current_cost, 2),
            "optimized_cost_usd": round(optimized_cost, 2),
            "savings_kwh": round(savings_kwh, 2),
            "savings_usd": round(savings_usd, 2),
            "savings_percentage": round(savings_percentage, 1),
            "uses_per_year": uses_per_year,
            "annual_savings_kwh": round(savings_kwh * uses_per_year, 2),
            "annual_savings_usd": round(savings_usd * uses_per_year, 2),
        }
    except Exception as e:
        return {"error": f"Failed to calculate savings: {str(e)}"}

TOOL_KIT = [
    get_weather_forecast,
    get_electricity_prices,
    query_energy_usage,
    query_solar_generation,
    get_recent_energy_summary,
    search_energy_tips,
    calculate_energy_savings
]
