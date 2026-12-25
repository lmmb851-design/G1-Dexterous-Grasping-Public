from dataset import *
from scipy.spatial.distance import pdist

X = features(read(D / "candidates.csv"))
print(X.shape)
s = read(D / "candidates.csv")
rows = []
for k, g in s.groupby("object_id"):
    m = np.vstack(g.palm_relative_pose.map(json.loads))
    dr = 2 * np.arccos(np.clip(abs(m[:, 3:] @ m[:, 3:].T), 0, 1))
    u = np.triu_indices(len(m), 1)
    same = (pdist(m[:, :3]) <= 0.002) & (dr[u] <= np.deg2rad(3))
    near = same.copy()
    for key in ["hand_pregrasp_6d", "hand_close_6d"]:
        near &= pdist(np.vstack(g[key].map(json.loads)), metric="chebyshev") <= 0.03
    rows.append(
        dict(
            object_id=k,
            close_pose_pairs=same.sum(),
            close_pose_and_hand_pairs=near.sum(),
            min_translation_mm=1000 * pdist(m[:, :3]).min(),
        )
    )
print(rows)
pd.DataFrame(rows).to_csv("TABLES/diversity.csv", index=False)
