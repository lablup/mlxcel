# Copyright 2026 Lablup Inc.
# SPDX-License-Identifier: Apache-2.0
"""Count row-copy and wide QMV dispatches in rocprofv3 result databases."""

import glob
import sqlite3
import sys

for d in sys.argv[1:]:
    for db in sorted(glob.glob(f"{d}/**/*results.db", recursive=True)):
        try:
            rows = (
                sqlite3.connect(db)
                .execute("select name, count(*) from kernels group by name")
                .fetchall()
            )
        except sqlite3.Error as e:
            print(db, e)
            continue
        copies = sum(n for k, n in rows if "strided_row_copy" in k)
        wide = sum(n for k, n in rows if "qmv_wide_kernel" in k and "gather" not in k)
        print(
            d,
            db.split("/")[-1],
            "row_copy",
            copies,
            "qmv_wide",
            wide,
            "total",
            sum(n for _, n in rows),
        )
