"""Load the cleaned tables into SQLite and run the business queries in sql/queries.sql.
Results are written to reports/sql_results/Qn.csv"""
import re
import sqlite3
import pandas as pd
from config import CLEAN, DB_PATH, REPORTS, SQL_DIR


def build_db():
    if DB_PATH.exists():
        DB_PATH.unlink()
    con = sqlite3.connect(DB_PATH)
    for name in ["transactions_master", "users", "attractions", "attraction_types", "visit_modes",
                 "cities", "countries", "regions", "continents"]:
        pd.read_csv(CLEAN / f"{name}.csv").to_sql(name, con, index=False)
    con.execute("CREATE INDEX idx_txn_user ON transactions_master(UserId)")
    con.execute("CREATE INDEX idx_txn_attr ON transactions_master(AttractionId)")
    con.commit()
    return con


def main():
    con = build_db()
    out = REPORTS / "sql_results"
    out.mkdir(exist_ok=True, parents=True)
    sql = (SQL_DIR / "queries.sql").read_text()
    blocks = re.split(r"(?m)^-- (Q\d+)\. ", sql)[1:]
    for qid, body in zip(blocks[0::2], blocks[1::2]):
        title, _, query = body.partition("\n")
        df = pd.read_sql_query(query.strip().rstrip(";"), con)
        df.to_csv(out / f"{qid}.csv", index=False)
        print(f"\n{qid}: {title}\n{df.head(6).to_string(index=False)}")
    con.close()


if __name__ == "__main__":
    main()
