import numpy as np

def load_and_restore_labels(path):
    d = np.load(path, allow_pickle=True)
    tx = np.array(d["train_x"], dtype=np.float32)
    ty_r = np.array(d["train_y"], dtype=object)
    vx = np.array(d["valid_x"], dtype=np.float32)
    vy_r = np.array(d["valid_y"], dtype=object)
    d.close()
    all_l = np.concatenate([ty_r, vy_r])
    uniq = np.unique(all_l)
    lid = {l: i for i, l in enumerate(uniq)}
    return tx, np.array([lid[x] for x in ty_r], dtype=np.int32), vx, np.array([lid[x] for x in vy_r], dtype=np.int32), uniq.tolist(), len(uniq)

def load_test_npz(path, label_to_id=None):
    d = np.load(path, allow_pickle=True)
    tx = np.array(d["test_x"], dtype=np.float32)
    ty_r = np.array(d["test_y"], dtype=object)
    d.close()
    if label_to_id is not None:
        ty = np.array([label_to_id.get(x, -1) for x in ty_r], dtype=np.int32)
        return tx, ty, ty_r
    return tx, ty_r, ty_r
