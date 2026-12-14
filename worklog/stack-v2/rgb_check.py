"""Check initial Stack RGB masks without assuming a front camera pose."""
import sys
from pathlib import Path
from track1.stack_demos import episodes
from track1.front_cube import FrontCubeLocator
import av
import json
import numpy as np
from track1.stack_v2 import ConsoleLocator


def check(root):
    info = json.loads((root/"meta/info.json").read_text())
    key = "observation.images.front"
    files = {}
    for i, row, *_ in episodes(root):
        prefix = "videos/" + key + "/"
        path = root / info["video_path"].format(video_key=key, chunk_index=row[prefix+"chunk_index"],
                                               file_index=row[prefix+"file_index"])
        files.setdefault(path, {})[round(row[prefix+"from_timestamp"] * 30)] = i
    values = []
    for path, remaining in files.items():
        with av.open(str(path)) as video:
            for f in video.decode(video=0):
                index = round(f.time*30)
                if index not in remaining:
                    continue
                i = remaining.pop(index)
                image = f.to_ndarray(format="rgb24")
                bounds = FrontCubeLocator._bounds(image,"red")
                refined = ConsoleLocator._bounds(image, "red")
                assert refined is not None
                values.append([i, max(bounds[2:]-bounds[:2]), max(refined[2:]-refined[:2])])
        assert not remaining
    x = np.array(values)
    for subset in (x[x[:,0]%5!=4], x[x[:,0]%5==4]):
        print(len(subset), np.percentile(subset[:,1:], [0,50,100], axis=0))


if __name__ == "__main__":
    check(Path(sys.argv[1]))
