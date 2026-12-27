"""Runs the whole test suite against a throwaway local Postgres (no Docker, no sudo).

Usage: python -m scripts.run_tests_on_postgres [pytest args]
Needs `pip install pgserver`. Proves the code works on the database used in deployment.
"""
import os
import subprocess
import sys
import tempfile

import pgserver

with tempfile.TemporaryDirectory() as data_directory:
    server = pgserver.get_server(data_directory)
    try:
        socket_directory = os.path.dirname(os.path.dirname(server.get_uri().split("host=")[-1] + "/x"))
        # SQLAlchemy URL for asyncpg over the server's unix socket
        socket_path = server.get_uri().split("host=")[-1]
        database_url = f"postgresql+asyncpg://postgres@/postgres?host={socket_path}"
        print("testing against", database_url)
        environment = {**os.environ, "TEST_DATABASE_URL": database_url}
        result = subprocess.run([sys.executable, "-m", "pytest", "-q", *sys.argv[1:]], env=environment)
    finally:
        server.cleanup()
sys.exit(result.returncode)
