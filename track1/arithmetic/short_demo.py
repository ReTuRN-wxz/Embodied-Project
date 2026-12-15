"""Cut a 30-second excerpt from either verified replay without retiming."""
import argparse
import json
from fractions import Fraction
from pathlib import Path

import av

# Frame ranges at 20 fps: drop and T, clearances, S and STOP, FOOT,
# then reuse for SOAP and the two wrist readings of A.
CLIPS = ((0,158),(452,510),(778,848),(868,900),(912,1009),
         (1029,1060),(1073,1099),(1280,1364),(1396,1440))
# Survey, wrist recheck, boundary recovery, G orientation, final answers.
FLOW_CLIPS = ((0,126),(1520,1614),(1651,1742),(1762,1794),(1806,1899),
              (1919,1944),(1963,1989),(2043,2112),(2132,2176))


def export(root):
    episode = json.loads((root/"metrics.json").read_text(encoding="utf-8"))["episodes"][0]
    expected = {
        (2024,"digits"):(["STOP","FOOT","SOAP"],["2301","5003","2001"],6398,CLIPS,"four-digits"),
        (3286,"flow"):(["SAID","GOAT","VIEW"],["2083","6003","5846"],10589,FLOW_CLIPS,"flow"),
    }
    key = episode["seed"],episode["method"]
    if key not in expected:
        raise ValueError("Expected digits seed 2024 or flow seed 3286")
    words,answers,ticks,clips,label = expected[key]
    if (episode["words"]!=words or not episode["success"] or
            [q["answer"] for q in episode["questions"]]!=answers or episode["ticks"]!=ticks):
        raise ValueError("Unexpected episode outcome or timing")
    target = root/f"SO-101-{label}-30s.mp4"
    if target.exists():
        raise FileExistsError(target)
    with av.open(str(root/"replay/sequence.mp4")) as source:
        video = source.streams.video[0]
        if video.frames!=clips[-1][1] or video.average_rate!=20:
            raise ValueError("Unexpected timing in original video")
        with av.open(str(target),"w",options={"movflags":"+faststart"}) as output:
            output.metadata["title"] = "SO-101 | Four digits | Simulation highlights"
            stream = output.add_stream("libx264",rate=20)
            stream.width,stream.height = video.width,video.height
            stream.pix_fmt = "yuv420p"
            stream.options = {"crf":"17", "preset":"veryfast"}
            count = 0
            for index,frame in enumerate(source.decode(video)):
                if any(start<=index<stop for start,stop in clips):
                    frame.pts = count
                    frame.time_base = Fraction(1,20)
                    frame.pict_type = 0
                    for packet in stream.encode(frame):
                        output.mux(packet)
                    count += 1
            for packet in stream.encode():
                output.mux(packet)
    with av.open(str(target)) as output:
        stream = output.streams.video[0]
        times = [frame.pts*frame.time_base for frame in output.decode(stream)]
        if len(times)!=600 or any(t*20!=i for i,t in enumerate(times)):
            raise ValueError("Unexpected timing in highlights")
    print(target, target.stat().st_size, "bytes, 600 verified frames")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path,help="Folder containing metrics.json and replay/")
    export(parser.parse_args().root)
