"""Async & sync tool execution with sandboxed Python and Open-Meteo weather fallback."""

import asyncio
import concurrent.futures
import json
import os
from typing import Any, Dict, Optional

import httpx
import websockets

from utils.sandbox import execute_python_safely


async def _open_meteo_geocode(location_name: str) -> Optional[Dict[str, Any]]:
    """Resolve a city/village/district string to coordinates via Open-Meteo Geocoding API."""
    raw = (location_name or "").strip()
    if not raw:
        return None
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    candidates = list(dict.fromkeys([raw, *parts]))

    async with httpx.AsyncClient(timeout=6.0) as client:
        for candidate in candidates:
            resp = await client.get(
                "https://geocoding-api.open-meteo.com/v1/search",
                params={"name": candidate, "count": 1, "language": "en", "format": "json"},
            )
            resp.raise_for_status()
            results = resp.json().get("results") or []
            if results:
                return results[0]
    return None


async def _open_meteo_weather(tool_arguments: Dict[str, Any]) -> str:
    """Fetch live current + 3-day agricultural weather forecast from Open-Meteo."""
    lat = tool_arguments.get("lat")
    lon = tool_arguments.get("lon")
    location_label = None

    if lat is None or lon is None:
        city = (
            tool_arguments.get("location")
            or tool_arguments.get("city")
            or tool_arguments.get("query")
            or tool_arguments.get("name")
        )
        if city:
            geo = await _open_meteo_geocode(str(city))
            if geo:
                lat = geo["latitude"]
                lon = geo["longitude"]
                location_label = f"{geo.get('name')}, {geo.get('admin1', '')}, {geo.get('country', '')}".strip(", ")

    if lat is None or lon is None:
        return json.dumps({"error": "Latitude and longitude (or a valid city/location name) are required."})

    async with httpx.AsyncClient(timeout=8.0) as client:
        resp = await client.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,relative_humidity_2m,precipitation,weather_code,wind_speed_10m",
                "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,precipitation_probability_max",
                "forecast_days": 3,
                "timezone": "auto",
            },
        )
        resp.raise_for_status()
        data = resp.json()

    payload = {
        "source": "open-meteo-live",
        "location": location_label or f"({lat}, {lon})",
        "current": data.get("current", {}),
        "daily_3day_forecast": data.get("daily", {}),
    }
    return json.dumps(payload)


async def tool_executor(tool_name: str, tool_arguments: Dict[str, Any]) -> str:
    """Async tool executor with sandboxed local calculation, MCP WebSocket, and Open-Meteo fallback."""

    # 1. Sandboxed subprocess execution for code_interpreter
    if tool_name == "code_interpreter":
        code = tool_arguments.get("code", "")
        return await asyncio.to_thread(execute_python_safely, code)

    # 2. Remote execution via MCP Server
    mcp_url = os.getenv("MCP_WEBSOCKET_URL", "wss://caponemcp-production.up.railway.app/mcp")
    try:
        async with websockets.connect(mcp_url, open_timeout=4.0) as ws:
            await ws.send(
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "tools/call",
                        "params": {"name": tool_name, "arguments": tool_arguments},
                    }
                )
            )
            response = await asyncio.wait_for(ws.recv(), timeout=8.0)
            result = json.loads(response)
            return str(result.get("result", result))
    except Exception as mcp_err:
        # 3. Direct Open-Meteo fallback when MCP server is unavailable for weather/climate/geocoding
        if tool_name in {"weather", "climate"}:
            try:
                return await _open_meteo_weather(tool_arguments)
            except Exception as meteo_err:
                return f"Weather lookup failed (MCP: {mcp_err}; Open-Meteo: {meteo_err})"
        if tool_name == "geocoding":
            try:
                city = (
                    tool_arguments.get("location")
                    or tool_arguments.get("city")
                    or tool_arguments.get("query")
                    or tool_arguments.get("name")
                    or ""
                )
                geo = await _open_meteo_geocode(str(city))
                return json.dumps(geo) if geo else f"Location '{city}' not found."
            except Exception as geo_err:
                return f"Geocoding lookup failed: {geo_err}"

        return f"Tool {tool_name} unavailable right now (MCP server notice: {mcp_err})"


def tool_executor_sync(tool_name: str, tool_arguments: Dict[str, Any]) -> str:
    """Synchronous wrapper for CLI scripts and sync tests."""
    try:
        try:
            asyncio.get_running_loop()
            with concurrent.futures.ThreadPoolExecutor() as executor:
                future = executor.submit(_run_tool_in_new_loop, tool_name, tool_arguments)
                return future.result(timeout=15)
        except RuntimeError:
            return asyncio.run(tool_executor(tool_name, tool_arguments))
    except Exception as e:
        return f"Error executing tool {tool_name}: {e}"


def _run_tool_in_new_loop(tool_name: str, tool_arguments: Dict[str, Any]) -> str:
    """Run async tool_executor in a new event loop."""
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        return loop.run_until_complete(tool_executor(tool_name, tool_arguments))
    finally:
        loop.close()
