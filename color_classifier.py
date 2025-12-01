import time
from typing import Dict

import numpy as np

from database_utils import DatabaseConnector
from color_features import blob_to_hist


TABLE_NAME = "dbo.ColorRefs"


class ColorRefStore:
    def __init__(self):
        self.db = DatabaseConnector()

    def ensure_table(self):
        conn = self.db.ini_db_engine()
        if conn is None:
            print("No DB connection for ColorRefStore.")
            return False
        try:
            cur = conn.cursor()
            cur.execute(f"""
                IF OBJECT_ID('{TABLE_NAME}', 'U') IS NULL
                BEGIN
                    CREATE TABLE {TABLE_NAME} (
                        id INT IDENTITY(1,1) PRIMARY KEY, -- noqa
                        label NVARCHAR(255) NOT NULL, -- noqa
                        ref_hist VARBINARY(MAX) NOT NULL, -- noqa
                        hbins INT NOT NULL, -- noqa
                        sbins INT NOT NULL, -- noqa
                        version INT NOT NULL, -- noqa
                        n_samples INT NOT NULL, -- noqa
                        updated_at BIGINT NOT NULL -- unix ns ts
                    )
                END
            """)
            conn.commit()
            return True
        except Exception as e:
            print(f"Error ensuring ColorRefs table: {e}")
            return False
        finally:
            self.db.close_connection(conn)

    def load_refs(self, hbins: int, sbins: int, version: int) -> Dict[str, np.ndarray]:
        conn = self.db.ini_db_engine()
        if conn is None:
            return {}
        try:
            cur = conn.cursor()
            self.ensure_table()
            cur.execute(
                f"SELECT label, ref_hist FROM {TABLE_NAME} WHERE hbins=? AND sbins=? AND version=?",
                (hbins, sbins, version),
            )
            rows = cur.fetchall()
            refs = {}
            for row in rows:
                label = row.label if hasattr(row, 'label') else row[0]
                blob = row.ref_hist if hasattr(row, 'ref_hist') else row[1]
                # We cannot decode without dimensions here; caller must pass them to blob_to_hist.
                refs[label] = blob
            return refs
        except Exception as e:
            print(f"Error loading color refs: {e}")
            return {}
        finally:
            self.db.close_connection(conn)

