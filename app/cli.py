"""Manage API keys locally: python -m app.cli create-key "pixel-phone" | list-keys | revoke-key <id>"""
import argparse
import datetime as dt

from .config import Settings
from .db import Database


def main():
    p = argparse.ArgumentParser(prog="app.cli")
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("create-key"); c.add_argument("name")
    sub.add_parser("list-keys")
    r = sub.add_parser("revoke-key"); r.add_argument("key_id")
    a = p.parse_args()
    db = Database(Settings.from_env().db_path)
    if a.cmd == "create-key":
        kid, key = db.create_api_key(a.name)
        print(f"id:      {kid}\nname:    {a.name}\napi_key: {key}\n\nShown once - share it with the client now.")
    elif a.cmd == "list-keys":
        for k in db.list_api_keys():
            ts = lambda x: dt.datetime.fromtimestamp(x).isoformat(" ", "seconds") if x else "-"
            print(f"{k['id']}  {k['name']:<20} {k['key_prefix']}...  created={ts(k['created_at'])} "
                  f"last_used={ts(k['last_used_at'])} {'REVOKED' if k['revoked_at'] else 'active'}")
    else:
        print("revoked" if db.revoke_api_key(a.key_id) else "not found / already revoked")


if __name__ == "__main__":
    main()
