"""One-time database role setup, run with the dedicated bootstrap task role."""
import json
import os


def main():
    import boto3
    import psycopg
    from psycopg import sql

    env = os.environ
    secrets = boto3.client("secretsmanager")
    def credentials(name):
        return json.loads(secrets.get_secret_value(SecretId=env[name])["SecretString"])

    master = credentials("DB_MASTER_SECRET_ARN")
    app = credentials("DB_SECRET_ARN")
    if app["username"] != "monte_app" or app["username"] == master["username"]:
        raise ValueError("invalid application database role")
    identifier = sql.Identifier(app["username"])
    password = sql.Literal(app["password"])
    with psycopg.connect(host=env["DB_HOST"], port=int(env["DB_PORT"]), dbname=env["DB_NAME"],
                         user=master["username"], password=master["password"], sslmode="verify-full",
                         sslrootcert=env["DB_CA_PATH"], connect_timeout=10) as db:
        db.execute("SELECT pg_advisory_xact_lock(681294104)")
        if db.execute("SELECT 1 FROM pg_roles WHERE rolname=%s", (app["username"],)).fetchone():
            db.execute(sql.SQL("ALTER ROLE {} LOGIN PASSWORD {}").format(identifier, password))
        else:
            db.execute(sql.SQL("CREATE ROLE {} LOGIN PASSWORD {}").format(identifier, password))
        db.execute(sql.SQL("GRANT CONNECT ON DATABASE {} TO {}").format(sql.Identifier(env["DB_NAME"]), identifier))
        db.execute(sql.SQL("GRANT USAGE, CREATE ON SCHEMA public TO {}").format(identifier))


if __name__ == "__main__":
    main()
