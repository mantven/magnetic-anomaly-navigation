"""Export magnetic descriptors and the original global STGRL match."""
import numpy as np
import torch
import joblib
from predict import D, RESULT, SEEDS, TEST, query, robust_raw, normalize
from network import Encoder, embed
from train import coarse, search


def main():
    folder = RESULT / "local"
    folder.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    for seed in SEEDS:
        model = D / "models" / str(seed) / "robust"
        net = Encoder(8)
        net.load_state_dict(torch.load(model / "encoder.pt", map_location="cpu", weights_only=True))
        forest = joblib.load(model / "forest.joblib")
        forest.n_jobs = 1
        with np.load(model / "map.npz") as data:
            xy, bank, cells = data["xy"], data["bank"], data["cells"]
            for route in TEST:
                times, raw = query(route)
                x = normalize(robust_raw(raw), data["mean"], data["scale"])
                z = embed(net, x)
                idx, _ = search(z, bank, cells, coarse(forest, x))
                with np.load(RESULT / f"{seed}_{route}.npz") as baseline:
                    np.testing.assert_array_equal(times, baseline["timestamp"])
                    np.testing.assert_array_equal(xy[idx], baseline["STGRL"][:, :2])
                tmp = folder / f"{seed}_{route}.tmp.npz"
                np.savez(tmp, timestamp=times, xy=xy, bank=bank, query=z, anchors=xy[idx])
                tmp.replace(folder / f"{seed}_{route}.npz")
                print(seed, route, len(times), flush=True)


if __name__ == "__main__":
    main()
