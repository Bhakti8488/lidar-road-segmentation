import numpy as np

X_RANGE, Y_RANGE = 40, 20
for seq, n in [("04", 271), ("00", 300), ("07", 300)]:
    lat, per_scan = [], []
    for i in range(n):
        d = f"data/dataset/sequences/{seq}"
        pts = np.fromfile(f"{d}/velodyne/{i:06d}.bin", dtype=np.float32).reshape(-1, 4)[:, :3]
        lab = np.fromfile(f"{d}/labels/{i:06d}.label", dtype=np.uint32) & 0xFFFF
        keep = (np.abs(pts[:, 0]) < X_RANGE) & (np.abs(pts[:, 1]) < Y_RANGE)
        road = np.isin(lab[keep], [40, 44])
        lat.append(np.abs(pts[keep][road, 1])); per_scan.append(road.sum())
    lat = np.concatenate(lat)
    shares = [100 * np.mean((lat >= a) & (lat < b)) for a, b in [(0, 3), (3, 6), (6, 10), (10, 20.01)]]
    print(f"seq {seq}: road points per scan {np.mean(per_scan):.0f} | share of road at |y| 0-3 m "
          f"{shares[0]:.0f}%, 3-6 m {shares[1]:.0f}%, 6-10 m {shares[2]:.0f}%, 10-20 m {shares[3]:.0f}%")