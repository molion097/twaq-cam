"""airquality: image + weather estimation of PM2.5, PM10 and AQI from MOENV station camera frames."""

TARGETS = ("pm25", "pm10", "aqi")
STATIONS = ("037", "041", "049", "052", "075")
WEATHER_COLS = ("humidity", "temperature", "wind_speed")  # model input order (also recorded in the exported sidecar)
