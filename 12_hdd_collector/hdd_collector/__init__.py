"""HDD Data Collector: a small Windows agent that records SMART data daily.

It reads every disk once a day with smartctl (smartmontools), keeps one row
per drive per day in a local SQLite file, and exports the history as a CSV
in the dashboard's upload format and as an Excel workbook.
"""

__version__ = "1.0.0"

APP_NAME = "HDDCollector"
TARGET_DAYS = 30
