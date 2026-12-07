"""Copy app configuration and camera areas from SQLite to PostgreSQL."""

import argparse
import sqlite3
from contextlib import closing
from pathlib import Path

from backend.storage import connect, create_schema, lock_postgres_schema, postgres_dsn


def read_settings(path):
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as source:
        source.execute("BEGIN")
        settings = source.execute("SELECT config FROM traffic_settings WHERE id=1").fetchone()
        if settings is None:
            raise ValueError("SQLite tidak berisi konfigurasi traffic_settings.")
        columns = {row[1] for row in source.execute("PRAGMA table_info(camera_regions)")}
        points = "points_json" if "points_json" in columns else "NULL"
        regions = source.execute(
            f"SELECT slug,source,x,y,width,height,{points} FROM camera_regions "
            "ORDER BY slug COLLATE BINARY,source COLLATE BINARY"
        ).fetchall()
    return settings[0], regions


def migrate_settings(path, dsn):
    if not dsn:
        raise ValueError("TRAFFIC_DATABASE_URL harus menunjuk ke PostgreSQL.")
    config, regions = read_settings(path)
    region_columns = "slug,source,x,y,width,height,points_json"
    with connect(None, dsn) as target:
        lock_postgres_schema(target)
        create_schema(target, postgres=True)
        target.execute("LOCK TABLE traffic_settings, camera_regions IN SHARE ROW EXCLUSIVE MODE")
        previous = target.execute("SELECT config FROM traffic_settings WHERE id=1").fetchone()
        installed = [
            tuple(row.values()) for row in target.execute(
                f"SELECT {region_columns} FROM camera_regions ORDER BY slug COLLATE \"C\",source COLLATE \"C\""
            )
        ]
        if previous or installed:
            if previous and previous["config"] == config and installed == regions:
                return f"Sudah cocok: 1 konfigurasi dan {len(regions)} area deteksi."
            raise ValueError("Konfigurasi PostgreSQL sudah terisi dan berbeda; tidak ada data yang ditimpa.")

        target.execute("INSERT INTO traffic_settings(id,config) VALUES(1,?)", (config,))
        for region in regions:
            target.execute(
                f"INSERT INTO camera_regions({region_columns}) VALUES(?,?,?,?,?,?,?)", region
            )
    return f"Tersalin: 1 konfigurasi dan {len(regions)} area deteksi."


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite_path", type=Path)
    args = parser.parse_args()
    dsn = postgres_dsn()
    if not dsn:
        parser.error("TRAFFIC_DATABASE_URL harus menunjuk ke PostgreSQL.")
    try:
        print(migrate_settings(args.sqlite_path, dsn))
    except (sqlite3.Error, ValueError) as exc:
        parser.exit(1, f"Migrasi gagal: {exc}\n")


if __name__ == "__main__":
    main()
