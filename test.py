import os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import db

def test_db():
    old = db.DATABASE
    fd, db.DATABASE = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    db.init_db()
    assert db.create_user("t", "t", "A", "B")
    u = db.check_user("t", "t")
    assert u and u["login"] == "t" and u["role"] == "user"
    assert db.check_user("admin", "admin") and db.check_user("admin", "admin")["role"] == "admin"
    assert not db.create_user("t", "x", "C", "D")
    assert not db.create_user("x", "p", "", "Y")
    if os.path.isfile(db.DATABASE): os.unlink(db.DATABASE)
    db.DATABASE = old

def test_data():
    path = os.path.join(os.path.dirname(__file__), "Data.npz")
    if not os.path.isfile(path): return
    import data_utils
    tx, ty, vx, vy, names, nc = data_utils.load_and_restore_labels(path)
    assert tx.ndim == 3 and len(ty) == len(tx) and vx.shape[0] == len(vy) and nc == len(names)

if __name__ == "__main__":
    test_db()
    test_data()
    print("OK")
