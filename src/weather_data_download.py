"""
Weather station data download utilities for AEMET API (fully object-oriented
to share client, paths, retry logic, and gap detection across methods).
"""

import os
import pandas as pd
import time
import json
import random
from typing import Union, Dict, List, Optional


class WeatherDataDownloader:
    def __init__(
        self,
        client,
        csv_dir: str,
        schema_path: str,
        max_retries: int = 6,
        sleep_seconds: int = 20,
        persistent_retries: bool = True,
        exclude_recent_days: int = 7,
    ):
        """Initialize downloader with shared state (client, paths, params) to
        enable code sharing across download, cast, gap detection and batch update methods.
        """
        self.client = client
        self.csv_dir = csv_dir
        self.schema_path = schema_path
        self.max_retries = max_retries
        self.sleep_seconds = sleep_seconds
        self.persistent_retries = persistent_retries
        self.exclude_recent_days = exclude_recent_days

    def download_station_data(
        self,
        station_id,
        start_date,
        end_date=None,
        max_retries=None,
        sleep_seconds=None,
        exclude_recent_days=None,
        persistent_retries=None,
    ):
        """
        Downloads weather station data from a given start date until current date
        (or until end_date, if provided). Queries data in 180-day batches.

        Args:
            station_id: AEMET station ID (e.g., "0367")
            start_date: Start date as string (format: "YYYY-MM-DD")
            end_date: Optional end date as string (format: "YYYY-MM-DD"). If provided,
                rows beyond this date are trimmed and download stops.
            max_retries: Number of retries for failed queries (default from init)
            sleep_seconds: Seconds to sleep between queries (default from init)
            exclude_recent_days: Number of recent days to exclude from download (default from init)
            persistent_retries: Continue from the next batch after repeated failures.

        Returns:
            DataFrame with all retrieved data, deduplicated by 'fecha'
        """
        if max_retries is None:
            max_retries = self.max_retries
        if sleep_seconds is None:
            sleep_seconds = self.sleep_seconds
        if exclude_recent_days is None:
            exclude_recent_days = self.exclude_recent_days
        if persistent_retries is None:
            persistent_retries = self.persistent_retries

        all_data = pd.DataFrame()
        current_start = start_date
        n_dias = 179
        end_date_ts = pd.to_datetime(end_date).normalize() if end_date is not None else None

        while True:
            # Calculate end date (179 days from current start)
            query_end_date = (pd.to_datetime(current_start) + pd.Timedelta(days=n_dias)).strftime("%Y-%m-%d")

            # Try to fetch with retries
            retries = 0
            data_batch = None

            while retries < max_retries:
                try:
                    print(f"Fetching data for station {station_id} from {current_start} to {query_end_date}...")
                    data_batch = pd.DataFrame(self.client.fetch_station_history(station_id, current_start, query_end_date))

                    if len(data_batch) > 0:
                        first_date = data_batch["fecha"].iloc[0]
                        last_date = data_batch["fecha"].iloc[-1]
                        print(f"✓ Retrieved {len(data_batch)} records (from {first_date} to {last_date})")
                    else:
                        print("✓ Retrieved 0 records")
                    break

                except Exception as e:
                    retries += 1
                    print(f"✗ Error: {str(e)} (Retry {retries}/{max_retries})")
                    if retries < max_retries:
                        if "No datos URL" in str(e):
                            sleep_seconds = 0.1
                        else:
                            sleep_seconds = max(1, sleep_seconds + random.uniform(-5, 4))
                        time.sleep(sleep_seconds)

            # If all retries failed, either continue from the next batch or exit
            if data_batch is None:
                print(f"Failed to retrieve data after {max_retries} retries.")
                next_start_dt = pd.to_datetime(query_end_date) + pd.Timedelta(days=1)

                # Preserve existing logic when end_date is not provided
                recent_cutoff = pd.Timestamp.today().normalize() - pd.Timedelta(days=exclude_recent_days)
                if end_date_ts is None and next_start_dt >= recent_cutoff:
                    print(f"Reached recent dates (<{exclude_recent_days} days). Stopping.")
                    break

                # Stop when next batch would start after end_date
                if end_date_ts is not None and next_start_dt > end_date_ts:
                    print(f"Reached end_date ({end_date_ts.date()}). Stopping.")
                    break

                if persistent_retries:
                    current_start = next_start_dt.strftime("%Y-%m-%d")
                    print(f"Continuing from {current_start}")
                    continue
                print("Stopping.")
                break

            # If no data retrieved, we've reached the end
            if len(data_batch) == 0:
                print("No more data available. Stopping.")
                break

            # Prepare datetime for clipping/flow control
            batch_fecha = pd.to_datetime(data_batch["fecha"], errors="coerce")
            max_batch_fecha = batch_fecha.max()

            # If end_date is provided and batch exceeds it, trim and stop
            if end_date_ts is not None and pd.notna(max_batch_fecha) and max_batch_fecha > end_date_ts:
                data_batch = data_batch.loc[batch_fecha <= end_date_ts].copy()
                print(f"Reached end_date ({end_date_ts.date()}). Trimmed rows beyond end_date and stopping.")
                if len(data_batch) > 0:
                    all_data = pd.concat([all_data, data_batch], ignore_index=True)
                break

            # Append batch to all_data
            all_data = pd.concat([all_data, data_batch], ignore_index=True)

            # If end_date is provided and we've reached it exactly, stop
            if end_date_ts is not None and pd.notna(max_batch_fecha) and max_batch_fecha >= end_date_ts:
                print(f"Reached end_date ({end_date_ts.date()}). Stopping.")
                break

            # Update start date for next query (next day after last retrieved date)
            last_fecha = pd.to_datetime(data_batch["fecha"].iloc[-1])
            current_start = (last_fecha + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

            # Preserve original "recent days cutoff" only when end_date is not provided
            if end_date_ts is None:
                if pd.to_datetime(current_start) >= (
                    pd.Timestamp.today().normalize() - pd.Timedelta(days=exclude_recent_days)
                ):
                    print(f"Reached recent dates (<{exclude_recent_days} days). Stopping.")
                    break

            # With end_date, avoid unnecessary next fetch
            if end_date_ts is not None and pd.to_datetime(current_start) > end_date_ts:
                print(f"Reached end_date ({end_date_ts.date()}). Stopping.")
                break

            # Sleep before next query
            time.sleep(sleep_seconds)

        # Remove duplicates based on 'fecha'
        if len(all_data) > 0:
            initial_count = len(all_data)
            all_data = all_data.drop_duplicates(subset=["fecha"], keep="first")
            duplicates_removed = initial_count - len(all_data)
            if duplicates_removed > 0:
                print(f"\nRemoved {duplicates_removed} duplicate records")
            print(f"{station_id} - Saved {len(all_data)} records\n")

        return all_data.reset_index(drop=True)

    def cast_columns(
        self, df: pd.DataFrame, schema: Union[Dict[str, str], str] = None
    ) -> pd.DataFrame:
        """
        Cast dataframe columns based on a schema.

        Parameters
        - df: DataFrame to cast (modified in-place and returned).
        - schema: dict mapping column -> dtype (e.g. "datetime", "string", "Int64", "float")
                  or a path to a JSON file containing such dict (uses self.schema_path if None).

        Returns
        - The same DataFrame with casted columns.
        """
        if schema is None:
            schema = self.schema_path
        if isinstance(schema, str):
            with open(schema, "r", encoding="utf-8") as f:
                schema = json.load(f)

        date_cols = [col for col, dtype in schema.items() if dtype == "datetime"]
        text_cols = [col for col, dtype in schema.items() if dtype == "string"]
        int_cols = [col for col, dtype in schema.items() if dtype == "Int64"]
        float_cols = [col for col, dtype in schema.items() if dtype == "float"]

        for col in date_cols:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], format="%Y-%m-%d", errors="coerce")

        for col in text_cols:
            if col in df.columns:
                df[col] = df[col].astype("string").str.strip()

        for col in int_cols:
            if col in df.columns:
                df[col] = (
                    pd.to_numeric(df[col].astype("string").str.replace(",", ".", regex=False), errors="coerce")
                    .astype("Int64")
                )

        for col in float_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col].astype("string").str.replace(",", ".", regex=False), errors="coerce")

        return df

    def get_longest_gap_dates(self, df, start_date, end_date):
        """Return (start_str, end_str) for longest consecutive missing dates in range, or (None, None)."""
        if len(df) == 0 or "fecha" not in df.columns:
            return start_date, end_date
        fechas = pd.to_datetime(df["fecha"], errors="coerce").dt.normalize()
        existing_dates = set(fechas.dropna())
        date_range = pd.date_range(start=start_date, end=end_date, freq="D")
        missing = [d for d in date_range if d not in existing_dates]
        if not missing:
            return None, None
        missing_sorted = sorted(missing)
        max_length = 0
        best_start = missing_sorted[0]
        best_end = missing_sorted[0]
        curr_start = missing_sorted[0]
        curr_end = missing_sorted[0]
        for curr in missing_sorted[1:]:
            if (curr - curr_end).days == 1:
                curr_end = curr
            else:
                length = (curr_end - curr_start).days + 1
                if length > max_length:
                    max_length = length
                    best_start = curr_start
                    best_end = curr_end
                curr_start = curr
                curr_end = curr
        length = (curr_end - curr_start).days + 1
        if length > max_length:
            best_start = curr_start
            best_end = curr_end
        return best_start.strftime("%Y-%m-%d"), best_end.strftime("%Y-%m-%d")

    def update_historical_data(
        self,
        station_ids: List[str],
        start_date: str,
        end_date: str,
        max_downloads: Optional[int] = None,
        exceptions: Optional[List[str]] = None,
        coverage_threshold: float = 0.8,
    ):
        """Integrates the regular update logic from notebook last cell. Uses list of
        location IDs (no dataframe). Shares code with other methods via self. Performs
        exactly the same operations as the original notebook loop with minimum changes.
        """
        if exceptions is None:
            exceptions = []
        downloads = 0
        for station_id in [str(sid) for sid in station_ids]:
            # Skip exceptions
            if station_id in exceptions:
                print(f"Skipping {station_id}: in exceptions list")
                continue
            # stop early if max_downloads is set and already reached
            if max_downloads is not None and downloads >= int(max_downloads):
                print(f"Reached max_downloads ({max_downloads}); stopping.")
                break

            out_path = os.path.join(self.csv_dir, f"{station_id}_hist.csv")
            if os.path.exists(out_path):
                try:
                    df_existing = pd.read_csv(out_path)
                    df_existing = self.cast_columns(df_existing)
                    # Count ONLY records that fall within [start_date, end_date]
                    date_col = pd.to_datetime(df_existing["fecha"], errors="coerce").dt.normalize()
                    in_range_mask = (date_col >= pd.to_datetime(start_date)) & (date_col <= pd.to_datetime(end_date))
                    num_records = len(df_existing[in_range_mask].drop_duplicates(subset=["fecha"]))
                    total_days = (pd.to_datetime(end_date) - pd.to_datetime(start_date)).days + 1
                    threshold = coverage_threshold * total_days
                    if num_records > threshold:
                        print(f"Skipping {station_id}: {num_records}/{total_days} records in range")
                        continue
                    print(f"Updating {station_id}: {num_records}/{total_days} records in range")
                    gap_start, gap_end = self.get_longest_gap_dates(df_existing, start_date, end_date)
                    if gap_start is None or gap_end is None:
                        print(f"No gaps identified for {station_id}, skipping.")
                        continue
                    print(f"Longest gap identified: {gap_start} to {gap_end}")
                    df_gap = self.download_station_data(
                        station_id=station_id,
                        start_date=gap_start,
                        end_date=gap_end,
                    )
                    if df_gap is None or df_gap.empty:
                        print(f"No data retrieved for gap in {station_id}")
                        continue
                    df_gap = self.cast_columns(df_gap)
                    df_combined = pd.concat([df_existing, df_gap], ignore_index=True)
                    df_combined = df_combined.drop_duplicates(subset=["fecha"], keep="first")
                    df_combined = df_combined.sort_values("fecha").reset_index(drop=True)
                    df_combined.to_csv(out_path, index=False)
                    downloads += 1
                    print(f"Updated {out_path} with gap data, now {len(df_combined)} records ({downloads} processed)")
                except Exception as e:
                    print(f"Error processing existing file for {station_id}: {e}")
                    continue
            else:
                try:
                    df_loc = self.download_station_data(
                        station_id=station_id,
                        start_date=start_date,
                        end_date=end_date,
                    )
                    if df_loc is None or df_loc.empty:
                        print(f"No data for {station_id}")
                        continue
                    df_loc = self.cast_columns(df_loc)
                    df_loc.to_csv(out_path, index=False)
                    downloads += 1
                    print(f"Saved {out_path} ({downloads} downloads)")
                except Exception as e:
                    print(f"Error downloading {station_id}: {e}")

            # check again after a successful download or update
            if max_downloads is not None and downloads >= int(max_downloads):
                print(f"Reached max_downloads ({max_downloads}); stopping.")
                break

            time.sleep(3)