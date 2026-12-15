"""Cut a 30-second excerpt from the verified seed 2024 replay, without retiming."""
import argparse
import json
from fractions import Fraction
from pathlib import Path

import av

# Frame ranges at 20 fps: drop and T, clearances, S and STOP, FOOT,
# then reuse for SOAP and the two wrist readings of A.
CLIPS = ((0,158),(452,510),(778,848),(868,900),(912,1009),
         (1029,1060),(1073,1099),(1280,1364),(1396,1440))


def export(root):
    episode = json.loads((root/"metrics.json").read_text(encoding="utf-8"))["episodes"][0]
    if (episode["seed"]!=2024 or episode["method"]!="digits" or
            episode["words"]!=["STOP","FOOT","SOAP"] or not episode["success"] or
            [q["answer"] for q in episode["questions"]]!=["2301","5003","2001"] or
            episode["ticks"]!=6398):
        raise ValueError("Expected the original digital episode on seed 2024")
    target = root/"SO-101-four-digits-30s.mp4"
    if target.exists():
        raise FileExistsError(target)
    with av.open(str(root/"replay/sequence.mp4")) as source:
        video = source.streams.video[0]
        if video.frames!=1440 or video.average_rate!=20:
            raise ValueError("Unexpected timing in original video")
        with av.open(str(target),"w",options={"movflags":"+faststart"}) as output:
            output.metadata["title"] = "SO-101 | Four digits | Simulation highlights"
            stream = output.add_stream("libx264",rate=20)
            stream.width,stream.height = video.width,video.height
            stream.pix_fmt = "yuv420p"
            stream.options = {"crf":"17", "preset":"veryfast"}
            count = 0
            for index,frame in enumerate(source.decode(video)):
                if any(start<=index<stop for start,stop in CLIPS):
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
