"""
MariaDB 스키마 추출 유틸리티
실제 MariaDB 서버에서 테이블 스키마를 추출하여 프롬프트용 DDL 생성
"""

import pymysql


def get_connection(host: str = "localhost", port: int = 3306,
                   user: str = "root", password: str = "",
                   database: str = None) -> pymysql.Connection:
    return pymysql.connect(
        host=host, port=port, user=user, password=password,
        database=database, charset="utf8mb4",
    )


def get_tables(conn: pymysql.Connection) -> list[str]:
    with conn.cursor() as cur:
        cur.execute("SHOW TABLES")
        return [row[0] for row in cur.fetchall()]


def get_create_table_ddl(conn: pymysql.Connection, table: str) -> str:
    with conn.cursor() as cur:
        cur.execute(f"SHOW CREATE TABLE `{table}`")
        row = cur.fetchone()
        return row[1] if row else ""


def extract_schema(host: str = "localhost", port: int = 3306,
                   user: str = "root", password: str = "",
                   database: str = None) -> str:
    """MariaDB 데이터베이스의 전체 스키마를 DDL 문자열로 추출"""
    conn = get_connection(host, port, user, password, database)
    try:
        tables = get_tables(conn)
        ddls = []
        for table in tables:
            ddl = get_create_table_ddl(conn, table)
            ddls.append(ddl + ";")
        return "\n\n".join(ddls)
    finally:
        conn.close()


def extract_schema_summary(host: str = "localhost", port: int = 3306,
                           user: str = "root", password: str = "",
                           database: str = None) -> str:
    """경량 스키마 요약 (컬럼명, 타입, 키 정보만)"""
    conn = get_connection(host, port, user, password, database)
    try:
        tables = get_tables(conn)
        lines = []
        for table in tables:
            with conn.cursor() as cur:
                cur.execute(f"DESCRIBE `{table}`")
                cols = cur.fetchall()
            col_defs = []
            for col in cols:
                name, dtype, null, key = col[0], col[1], col[2], col[3]
                parts = [f"`{name}` {dtype}"]
                if key == "PRI":
                    parts.append("PRIMARY KEY")
                elif key == "MUL":
                    parts.append("INDEX")
                if null == "NO":
                    parts.append("NOT NULL")
                col_defs.append(" ".join(parts))
            lines.append(f"CREATE TABLE `{table}` (\n  " + ",\n  ".join(col_defs) + "\n);")
        return "\n\n".join(lines)
    finally:
        conn.close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Extract MariaDB schema")
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=3306)
    parser.add_argument("--user", default="root")
    parser.add_argument("--password", default="")
    parser.add_argument("--database", required=True)
    parser.add_argument("--summary", action="store_true", help="Output compact summary")
    args = parser.parse_args()

    if args.summary:
        schema = extract_schema_summary(args.host, args.port, args.user,
                                        args.password, args.database)
    else:
        schema = extract_schema(args.host, args.port, args.user,
                                args.password, args.database)
    print(schema)
