import sqlite3
import hashlib
import secrets
from contextlib import contextmanager

DATABASE = "users.db"

def _hash(pw, salt):
    return hashlib.sha256((salt + pw).encode()).hexdigest()

@contextmanager
def _conn():
    c = sqlite3.connect(DATABASE)
    c.row_factory = sqlite3.Row
    try: yield c
    finally: c.close()

def init_db():
    with _conn() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS users (id INTEGER PRIMARY KEY AUTOINCREMENT, login TEXT UNIQUE NOT NULL, password_hash TEXT NOT NULL, salt TEXT NOT NULL, role TEXT NOT NULL, name TEXT NOT NULL, surname TEXT NOT NULL, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)""")
        c.commit()
        if c.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 0:
            s = secrets.token_hex(16)
            c.execute("INSERT INTO users (login, password_hash, salt, role, name, surname) VALUES (?,?,?,'admin',?,?)", ("admin", _hash("admin", s), s, "Админ", "Системы"))
            c.commit()

def create_user(login, password, name, surname, role="user"):
    if not name or not surname: return False
    s = secrets.token_hex(16)
    try:
        with _conn() as c:
            c.execute("INSERT INTO users (login, password_hash, salt, role, name, surname) VALUES (?,?,?,?,?,?)", (login, _hash(password, s), s, role, name.strip(), surname.strip()))
            c.commit()
        return True
    except sqlite3.IntegrityError: return False

def check_user(login, password):
    with _conn() as c:
        r = c.execute("SELECT id, login, password_hash, salt, role, name, surname FROM users WHERE login=?", (login,)).fetchone()
    if not r or _hash(password, r["salt"]) != r["password_hash"]: return None
    return {"id": r["id"], "login": r["login"], "role": r["role"], "name": r["name"], "surname": r["surname"]}

def get_all_users():
    with _conn() as c:
        return [dict(x) for x in c.execute("SELECT id, login, role, name, surname, created_at FROM users ORDER BY id").fetchall()]
